#!/usr/bin/env python3
r"""Thin ROS 2 publisher and rosbag2 writer benchmark bridge.

This script uses the same low-level EdgeSyncDAQ hardware handlers and writes
records through rosbag2_py so the comparison measures middleware overhead.
It only runs when rclpy and rosbag2_py are installed on the Raspberry Pi.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True)
    parser.add_argument("--duration", type=float, default=15.0)
    parser.add_argument("--storage", choices=["sqlite3", "mcap"], default="sqlite3")
    parser.add_argument("--qos", choices=["reliable", "best_effort"], default="reliable")
    parser.add_argument("--compression", choices=["none", "zstd"], default="none")
    parser.add_argument("--output", required=True)
    args = parser.parse_args(argv)

    try:
        import rclpy  # type: ignore
        from rclpy.node import Node  # type: ignore
        from rclpy.qos import QoSProfile, ReliabilityPolicy  # type: ignore
        from rclpy.serialization import serialize_message  # type: ignore
        from rosbag2_py import (  # type: ignore
            ConverterOptions,
            SequentialWriter,
            StorageOptions,
            TopicMetadata,
        )
        from std_msgs.msg import Float64MultiArray, UInt8MultiArray  # type: ignore
    except Exception as exc:
        print(f"ROS 2 Python packages are unavailable: {exc}", file=sys.stderr)
        return 2

    with open(args.config, "r", encoding="utf-8") as handle:
        config = json.load(handle)

    # Late hardware imports so this file can be checked without hardware.
    from edgesyncdaq.core.config import CollectorConfig
    from edgesyncdaq.core.frame_storage import FrameEncoder
    from edgesyncdaq.core.hardware.board_handler import BoardHandler
    from edgesyncdaq.core.hardware.camera_handler import CameraHandler
    from edgesyncdaq.core.hardware.gps_handler import GPSHandler
    from edgesyncdaq.core.hardware.lwir_handler import (
        LwirCameraHandler as LwirOpenCVCameraHandler,
    )
    from edgesyncdaq.core.hardware.lwir_handler_v4l2 import (
        LwirCameraHandler as LwirV4L2CameraHandler,
    )
    from edgesyncdaq.core.hardware.sensor_handler import SensorHandler
    from edgesyncdaq.utils.common import TimeKeeper

    cfg = CollectorConfig.from_dict(config)
    encoder = FrameEncoder(
        cfg.compress_frames, cfg.compression_quality, cfg.jpeg_encoder
    )
    out_dir = Path(args.output)
    out_dir.mkdir(parents=True, exist_ok=True)
    writer = SequentialWriter()
    storage_options = StorageOptions(
        uri=str(out_dir / "bag"),
        storage_id=args.storage,
        serialization_format="cdr",
    )
    converter_options = ConverterOptions(
        input_serialization_format="cdr",
        output_serialization_format="cdr",
    )
    if args.compression == "zstd":
        try:
            writer.set_compression_options(
                compression_mode=2, compression_format="zstd"
            )
        except Exception:
            pass
    writer.open(storage_options, converter_options)
    camera_type = "std_msgs/msg/UInt8MultiArray"
    float_type = "std_msgs/msg/Float64MultiArray"
    topics = (
        ("/imu", float_type),
        ("/mag", float_type),
        ("/bmp", float_type),
        ("/gps", float_type),
        ("/board", float_type),
        ("/camera/frame_m", camera_type),
        ("/camera/frame_t", camera_type),
    )
    for topic_id, (topic, kind) in enumerate(topics):
        try:
            metadata = TopicMetadata(
                name=topic,
                type=kind,
                serialization_format="cdr",
            )
        except TypeError:
            metadata = TopicMetadata(
                id=topic_id,
                name=topic,
                type=kind,
                serialization_format="cdr",
            )
        writer.create_topic(metadata)

    rclpy.init()
    node = Node("edgesyncdaq_ros2_bridge")
    qos = QoSProfile(
        depth=10,
        reliability=(
            ReliabilityPolicy.RELIABLE
            if args.qos == "reliable"
            else ReliabilityPolicy.BEST_EFFORT
        ),
    )
    publishers = {
        "/imu": node.create_publisher(Float64MultiArray, "/imu", qos),
        "/mag": node.create_publisher(Float64MultiArray, "/mag", qos),
        "/bmp": node.create_publisher(Float64MultiArray, "/bmp", qos),
        "/gps": node.create_publisher(Float64MultiArray, "/gps", qos),
        "/board": node.create_publisher(Float64MultiArray, "/board", qos),
        "/camera/frame_m": node.create_publisher(
            UInt8MultiArray, "/camera/frame_m", qos
        ),
        "/camera/frame_t": node.create_publisher(
            UInt8MultiArray, "/camera/frame_t", qos
        ),
    }

    import queue
    import threading

    write_q: "queue.Queue" = queue.Queue(maxsize=1000)
    captured_counts = {"camera_m": 0, "camera_t": 0}
    written_counts = {"camera_m": 0, "camera_t": 0}
    published_counts: dict[str, int] = {}
    dropped_counts: dict[str, int] = {}
    camera_queue_dropped = 0
    grab_failures = 0

    def _encode_frame(img):
        # Use the same encoder settings as the EdgeSyncDAQ comparison path.
        arr = np.asarray(img)
        payload, _ext = encoder.encode(arr)
        return payload

    def publish(topic: str, msg, ts=None):
        # Publish to the ROS 2 middleware on the capture path; decouple the
        # rosbag2 disk write to a dedicated writer thread via write_q.
        nonlocal camera_queue_dropped
        publishers[topic].publish(msg)
        try:
            serialized = serialize_message(msg)
        except Exception:
            serialized = None
        if serialized is None:
            dropped_counts[topic] = dropped_counts.get(topic, 0) + 1
            if topic.startswith("/camera/"):
                camera_queue_dropped += 1
            return
        record_ts = int(ts) if ts is not None else TimeKeeper.get_time_ns()
        try:
            write_q.put((topic, serialized, record_ts), timeout=0.01)
        except queue.Full:
            dropped_counts[topic] = dropped_counts.get(topic, 0) + 1
            if topic.startswith("/camera/"):
                camera_queue_dropped += 1
            return
        published_counts[topic] = published_counts.get(topic, 0) + 1

    producers_done = threading.Event()

    def writer_loop():
        while not producers_done.is_set() or not write_q.empty():
            try:
                topic, data, ts = write_q.get(timeout=0.1)
            except queue.Empty:
                continue
            try:
                writer.write(topic, data, ts)
                if topic == "/camera/frame_m":
                    written_counts["camera_m"] += 1
                elif topic == "/camera/frame_t":
                    written_counts["camera_t"] += 1
            except Exception:
                pass

    sensor = SensorHandler(
        imu_rate=cfg.target_imu_rate,
        use_fifo=cfg.use_imu_FIFO,
        fifo_max_samples=cfg.fifo_max_samples,
        fifo_min_samples=cfg.fifo_min_samples,
    )
    cam = CameraHandler(
        exposure_interval=cfg.exposure_interval,
        max_fps_limit=cfg.cam1_fps_limit,
        offset_avg_size=cfg.cam1_offset_avg_size,
        calibration_frames=cfg.cam1_calibration_frames,
        use_outlier_rejection=cfg.use_cam1_outlier_rejection,
        exposure_us=cfg.cam1_exposure,
        gain=cfg.cam1_gain,
        target_brightness=80,
        exposure_tolerance=10,
        max_exposure_change=2.0,
        use_lower_envelope=cfg.use_cam1_lower_envelope,
        enable_auto_exposure=cfg.enable_auto_exposure,
        enable_software_auto_exposure=cfg.enable_software_auto_exposure,
    ) if cfg.enable_basler_cam else None
    cam2 = None
    if cfg.enable_thermal_cam:
        lwir_cls = (
            LwirV4L2CameraHandler
            if str(cfg.lwir_backend).lower() == "v4l2"
            else LwirOpenCVCameraHandler
        )
        cam2 = lwir_cls(
            max_fps_limit=cfg.cam2_fps_limit,
            offset_avg_size=cfg.cam2_offset_avg_size,
            calibration_frames=cfg.cam2_calibration_frames,
            use_outlier_rejection=cfg.use_cam2_outlier_rejection,
            camera_index=cfg.lwir_camera_index,
            use_lower_envelope=cfg.use_cam2_lower_envelope,
        )
    if cam2 is not None and hasattr(cam2, "start"):
        cam2.start()
    gps = None
    if cfg.enable_gps:
        try:
            gps = GPSHandler(
                baudrate=cfg.gps_baudrate,
                gps_protocol=cfg.gps_protocol,
                gps_rate_hz=cfg.gps_rate_hz,
                gps_gnss_profile=cfg.gps_gnss_profile,
                gps_dynamic_model=cfg.gps_dynamic_model,
            )
        except Exception:
            gps = None
    board = None
    if cfg.enable_board_temperature:
        try:
            board = BoardHandler()
        except Exception:
            board = None
    try:
        from pypylon import pylon  # type: ignore
    except Exception:
        pylon = None
    if cam is not None and pylon is not None:
        try:
            cam.camera.StartGrabbing(pylon.GrabStrategy_OneByOne)
        except Exception:
            pass

    TimeKeeper.reset_anchor()
    try:
        sensor.flush_fifo()
    except Exception:
        pass
    if gps is not None:
        try:
            gps.flush_buffer()
        except Exception:
            pass
    for _cam, _frames in (
        (cam, cfg.cam1_calibration_frames),
        (cam2, cfg.cam2_calibration_frames),
    ):
        if _cam is None:
            continue
        try:
            if hasattr(_cam, "reset_offset"):
                _cam.reset_offset()
            _cam.calibrate_offset(_frames)
        except Exception:
            pass
    try:
        stop = threading.Event()

        def imu_loop():
            while not stop.is_set():
                if cfg.use_imu_FIFO:
                    samples = sensor.read_fifo()
                else:
                    samples = sensor.read_direct() or []
                if not samples:
                    time.sleep(0.008 if cfg.use_imu_FIFO else 0.0005)
                    continue
                for sample in samples:
                    if sample:
                        msg = Float64MultiArray()
                        msg.data = [float(v) for v in sample[:7]]
                        publish("/imu", msg, ts=int(sample[0]))

        def mag_loop():
            period = 1.0 / max(1, int(cfg.target_mag_rate))
            next_t = time.monotonic()
            while not stop.is_set():
                sample = None
                try:
                    sample = sensor.read_mag()
                except Exception:
                    sample = None
                if sample:
                    msg = Float64MultiArray()
                    msg.data = [float(v) for v in sample[:4]]
                    publish("/mag", msg)
                next_t += period
                if next_t > time.monotonic():
                    stop.wait(next_t - time.monotonic())
                else:
                    next_t = time.monotonic()

        def bmp_loop():
            period = 1.0 / max(1, int(cfg.target_bmp_rate))
            next_t = time.monotonic()
            while not stop.is_set():
                sample = None
                try:
                    sample = sensor.read_bmp()
                except Exception:
                    sample = None
                if sample:
                    msg = Float64MultiArray()
                    msg.data = [float(v) for v in sample[:3]]
                    publish("/bmp", msg)
                next_t += period
                if next_t > time.monotonic():
                    stop.wait(next_t - time.monotonic())
                else:
                    next_t = time.monotonic()

        def gps_loop():
            period = 1.0 / max(1, int(cfg.gps_rate_hz or 1))
            next_t = time.monotonic()
            while not stop.is_set() and gps is not None:
                try:
                    data = gps.read_gps_data()
                except Exception:
                    data = None
                if isinstance(data, dict):
                    msg = Float64MultiArray()
                    msg.data = [
                        float(data.get("latitude") or 0.0),
                        float(data.get("longitude") or 0.0),
                        float(data.get("altitude") or 0.0),
                    ]
                    publish("/gps", msg)
                next_t += period
                delay = next_t - time.monotonic()
                if delay > 0:
                    stop.wait(delay)
                else:
                    next_t = time.monotonic()

        def board_loop():
            while not stop.is_set() and board is not None:
                temp_c = None
                try:
                    reading = board.read_board_temperature()
                    if reading and reading[1] is not None:
                        temp_c = float(reading[1])
                except Exception:
                    pass
                try:
                    data = board.read_cpu_telemetry()
                except Exception:
                    data = None
                if isinstance(data, dict):
                    msg = Float64MultiArray()
                    msg.data = [
                        0.0 if temp_c is None else temp_c,
                        float(data.get("cpu_percent") or 0.0),
                        float(data.get("cpu_freq_mhz") or 0.0),
                    ]
                    publish("/board", msg)
                stop.wait(1.0)

        def _pace(next_t, period):
            """Wait only the remaining part of the frame period."""
            if period <= 0:
                return time.monotonic()
            next_t += period
            delay = next_t - time.monotonic()
            if delay > 0:
                stop.wait(delay)
                return next_t
            return time.monotonic()

        def basler_cam_loop():
            nonlocal grab_failures
            period = (
                1.0 / float(cfg.cam1_fps_limit)
                if cfg.cam1_fps_limit else 0.0
            )
            next_t = time.monotonic()
            while not stop.is_set():
                if cam is None or pylon is None:
                    time.sleep(0.01)
                    continue
                try:
                    grab = cam.camera.RetrieveResult(
                        200, pylon.TimeoutHandling_ThrowException
                    )
                    if grab is not None and grab.GrabSucceeded():
                        img = grab.Array
                        captured_counts["camera_m"] += 1
                        payload = _encode_frame(img)
                        msg = UInt8MultiArray()
                        msg.data = payload
                        publish("/camera/frame_m", msg)
                    if grab is not None:
                        grab.Release()
                except Exception:
                    grab_failures += 1
                    time.sleep(0.001)
                    continue
                next_t = _pace(next_t, period)
                if period <= 0:
                    time.sleep(0.001)

        def lwir_cam_loop():
            period = (
                1.0 / float(cfg.cam2_fps_limit)
                if cfg.cam2_fps_limit else 0.0
            )
            next_t = time.monotonic()
            while not stop.is_set():
                if cam2 is None:
                    time.sleep(0.01)
                    continue
                captured = False
                try:
                    ret, img = cam2.read()
                    if ret and img is not None:
                        captured = True
                        captured_counts["camera_t"] += 1
                        payload = _encode_frame(img)
                        msg = UInt8MultiArray()
                        msg.data = payload
                        publish("/camera/frame_t", msg)
                except Exception:
                    pass
                if captured or period <= 0:
                    next_t = _pace(next_t, period)
                    if period <= 0:
                        time.sleep(0.001)


        writer_thread = threading.Thread(target=writer_loop, daemon=True)
        producer_threads = [
            threading.Thread(target=imu_loop, daemon=True),
            threading.Thread(target=mag_loop, daemon=True),
            threading.Thread(target=bmp_loop, daemon=True),
            threading.Thread(target=gps_loop, daemon=True),
            threading.Thread(target=board_loop, daemon=True),
        ]
        if cam is not None:
            producer_threads.append(
                threading.Thread(target=basler_cam_loop, daemon=True)
            )
        if cam2 is not None:
            producer_threads.append(
                threading.Thread(target=lwir_cam_loop, daemon=True)
            )
        writer_thread.start()
        for thread in producer_threads:
            thread.start()
        start = time.monotonic()
        while time.monotonic() - start < args.duration:
            rclpy.spin_once(node, timeout_sec=0.01)
        stop.set()
        for thread in producer_threads:
            thread.join(timeout=30.0)
        # Drain all frames queued by the producers before stopping the writer.
        producers_done.set()
        writer_thread.join(timeout=30.0)
    finally:
        try:
            summary = {
                "frames": {
                    "basler_captured": int(captured_counts.get("camera_m", 0)),
                    "basler_written": int(written_counts.get("camera_m", 0)),
                    "thermal_captured": int(captured_counts.get("camera_t", 0)),
                    "thermal_written": int(written_counts.get("camera_t", 0)),
                    "basler_dropped": max(
                        0,
                        int(captured_counts.get("camera_m", 0))
                        - int(written_counts.get("camera_m", 0)),
                    ),
                    "thermal_dropped": max(
                        0,
                        int(captured_counts.get("camera_t", 0))
                        - int(written_counts.get("camera_t", 0)),
                    ),
                    "queue_dropped": int(camera_queue_dropped),
                    "basler_grab_failures": int(grab_failures),
                    "dropped": max(
                        0,
                        int(captured_counts.get("camera_m", 0))
                        - int(written_counts.get("camera_m", 0)),
                    ) + max(
                        0,
                        int(captured_counts.get("camera_t", 0))
                        - int(written_counts.get("camera_t", 0)),
                    ),
                },
                "sensors": {
                    "imu_count": int(published_counts.get("/imu", 0)),
                    "mag_count": int(published_counts.get("/mag", 0)),
                    "bmp_count": int(published_counts.get("/bmp", 0)),
                    "gps_count": int(published_counts.get("/gps", 0)),
                    "board_count": int(published_counts.get("/board", 0)),
                    "imu_write_drops": int(dropped_counts.get("/imu", 0)),
                    "sensors_dropped": int(sum(
                        count for topic, count in dropped_counts.items()
                        if not topic.startswith("/camera/")
                    )),
                },
            }
            (out_dir / "record_summary.json").write_text(
                json.dumps(summary, indent=2), encoding="utf-8"
            )
        except Exception:
            pass
        writer.close()
        try:
            if cam is not None:
                try:
                    cam.camera.StopGrabbing()
                except Exception:
                    pass
                cam.close()
            if cam2 is not None:
                cam2.close()
            if gps is not None:
                gps.close()
            if board is not None:
                board.close()
            sensor.close()
        except Exception:
            pass
        node.destroy_node()
        rclpy.shutdown()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
