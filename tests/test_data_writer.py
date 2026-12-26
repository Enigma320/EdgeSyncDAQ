"""Unit tests for the sensor CSV line format in DataWriter.

No hardware is used. The tests write to a temporary folder only.
"""

import queue
import threading
import time
from unittest import mock

import pytest

from edgesyncdaq.core.data_writer import DataWriter, _SENSOR_FILES


def make_writer(path, sensor_q=None, buffer_size=1000):
    diag = {"errors": []}
    return DataWriter(
        data_dir=str(path),
        sensor_q=sensor_q,
        frame_q=None,
        diagnostics=diag,
        sensor_write_buffer_size=buffer_size,
    )


def read_lines(path):
    with open(path, "r", encoding="utf-8") as f:
        return f.read().splitlines()


# ------------------------------------------------------------------- headers

def test_headers_match_the_sensor_file_map(tmp_path):
    writer = make_writer(tmp_path)
    writer.open_sync_files()
    writer.close_sync_files()

    for typ, (filename, header) in _SENSOR_FILES.items():
        lines = read_lines(tmp_path / filename)
        assert lines[0] == header.strip(), typ


# --------------------------------------------------------- synchronous lines

def test_imu_line_has_seven_fields_plus_jitter(tmp_path):
    writer = make_writer(tmp_path)
    writer.open_sync_files()
    writer.save_sensor_synchronously("imu", (10, 1, 2, 3, 4, 5, 6, 0.25))
    writer.close_sync_files()

    assert read_lines(tmp_path / "imu.csv")[1] == "10000000000,1,2,3,4,5,6"
    assert read_lines(tmp_path / "jitter.csv")[1] == "10000000000,imu,0.25"


def test_mag_line_has_four_fields_plus_jitter(tmp_path):
    writer = make_writer(tmp_path)
    writer.open_sync_files()
    writer.save_sensor_synchronously("mag", (20, 11.5, -2.5, 33.0, 0.5))
    writer.close_sync_files()

    assert read_lines(tmp_path / "mag.csv")[1] == "20000000000,11.5,-2.5,33.0"
    assert read_lines(tmp_path / "jitter.csv")[1] == "20000000000,mag,0.5"


def test_bmp_line_has_three_fields_plus_jitter(tmp_path):
    writer = make_writer(tmp_path)
    writer.open_sync_files()
    writer.save_sensor_synchronously("bmp", (30, 21.75, 1008.5, 0.125))
    writer.close_sync_files()

    assert read_lines(tmp_path / "bmp.csv")[1] == "30000000000,21.75,1008.5"
    assert read_lines(tmp_path / "jitter.csv")[1] == "30000000000,bmp,0.125"


def test_gps_line_has_nine_fields_in_order(tmp_path):
    writer = make_writer(tmp_path)
    writer.open_sync_files()
    writer.save_sensor_synchronously(
        "gps",
        {
            "latitude": 53.35,
            "longitude": -6.26,
            "altitude": 20.0,
            "altitude_units": "M",
            "num_sats": 9,
            "gps_qual": 1,
            "horizontal_dil": 0.9,
            "utc_timestamp": 100.0,
            "sys_timestamp": 100.4,
        },
    )
    writer.close_sync_files()

    assert read_lines(tmp_path / "gps.csv")[1] == (
        "100000000000,53.35,-6.26,20.0,M,9,1,0.9,100400000000"
    )


def test_gps_line_uses_receive_time_without_utc_stamp(tmp_path):
    writer = make_writer(tmp_path)
    writer.open_sync_files()
    writer.save_sensor_synchronously(
        "gps", {"sys_timestamp": 200.5, "latitude": 1, "longitude": 2}
    )
    writer.close_sync_files()

    fields = read_lines(tmp_path / "gps.csv")[1].split(",")
    assert len(fields) == 9
    assert fields[0] == "200500000000"
    assert fields[-1] == "200500000000"
    # Missing fields are written as empty columns, not as "None".
    assert fields[3:8] == ["", "", "", "", ""]


def test_board_line_writes_empty_cells_for_none(tmp_path):
    writer = make_writer(tmp_path)
    writer.open_sync_files()
    writer.save_sensor_synchronously("board", (40, None, 12.5))
    writer.close_sync_files()

    assert read_lines(tmp_path / "board.csv")[1] == (
        "40000000000,,12.5,,,,,,"
    )


def test_camera_line_writes_outlier_flag_as_int(tmp_path):
    writer = make_writer(tmp_path)
    writer.open_sync_files()
    writer.save_sensor_synchronously("camera", ("cam", 50, 0.002, True))
    writer.save_sensor_synchronously("camera", ("cam", 51, 0.003, False))
    writer.close_sync_files()

    lines = read_lines(tmp_path / "camera.csv")
    assert lines[1] == "cam,50,0.002,1"
    assert lines[2] == "cam,51,0.003,0"


def test_bad_sample_is_logged_and_counted_as_dropped(tmp_path):
    writer = make_writer(tmp_path)
    writer.open_sync_files()
    writer.save_sensor_synchronously("imu", (1, 2, 3))  # too few fields
    writer.close_sync_files()

    assert writer.diag["sensors_dropped"] == 1
    assert len(writer.diag["errors"]) == 1


# ------------------------------------------------------------- queued path

def test_queued_loop_writes_the_same_line_format(tmp_path):
    sensor_q = queue.Queue()
    writer = make_writer(tmp_path, sensor_q=sensor_q, buffer_size=1000)

    sensor_q.put(("imu", (10, 1, 2, 3, 4, 5, 6, 0.25)))
    sensor_q.put(("mag", (20, 11.5, -2.5, 33.0, 0.5)))
    sensor_q.put(("bmp", (30, 21.75, 1008.5, 0.125)))
    sensor_q.put(None)  # EOS sentinel

    stop_event = threading.Event()
    writer.sensor_saver_loop(stop_event)

    assert read_lines(tmp_path / "imu.csv")[1] == "10000000000,1,2,3,4,5,6"
    assert read_lines(tmp_path / "mag.csv")[1] == "20000000000,11.5,-2.5,33.0"
    assert read_lines(tmp_path / "bmp.csv")[1] == "30000000000,21.75,1008.5"
    assert read_lines(tmp_path / "jitter.csv")[1:] == [
        "10000000000,imu,0.25",
        "20000000000,mag,0.5",
        "30000000000,bmp,0.125",
    ]


def test_queued_loop_formats_imu_batch(tmp_path):
    sensor_q = queue.Queue()
    writer = make_writer(tmp_path, sensor_q=sensor_q, buffer_size=1000)
    batch = [
        (10, 1, 2, 3, 4, 5, 6, 0.25),
        (11, 7, 8, 9, 10, 11, 12, 0.5),
    ]
    sensor_q.put(("imu_batch", batch))
    sensor_q.put(None)  # EOS sentinel

    stop_event = threading.Event()
    writer.sensor_saver_loop(stop_event)

    assert read_lines(tmp_path / "imu.csv")[1:] == [
        "10000000000,1,2,3,4,5,6",
        "11000000000,7,8,9,10,11,12",
    ]
    assert read_lines(tmp_path / "jitter.csv")[1:] == [
        "10000000000,imu,0.25",
        "11000000000,imu,0.5",
    ]


def test_synchronous_imu_batch_writes_all_rows(tmp_path):
    writer = make_writer(tmp_path)
    writer.open_sync_files()
    writer.save_sensor_synchronously(
        "imu_batch",
        [
            (10, 1, 2, 3, 4, 5, 6, 0.25),
            (11, 7, 8, 9, 10, 11, 12, 0.5),
        ],
    )
    writer.close_sync_files()

    assert read_lines(tmp_path / "imu.csv")[1:] == [
        "10000000000,1,2,3,4,5,6",
        "11000000000,7,8,9,10,11,12",
    ]
    assert read_lines(tmp_path / "jitter.csv")[1:] == [
        "10000000000,imu,0.25",
        "11000000000,imu,0.5",
    ]


def test_queued_loop_writes_gps_and_camera_lines(tmp_path):
    sensor_q = queue.Queue()
    writer = make_writer(tmp_path, sensor_q=sensor_q)

    sensor_q.put(
        (
            "gps",
            {
                "latitude": 1,
                "longitude": 2,
                "altitude": 3,
                "altitude_units": "M",
                "num_sats": 4,
                "gps_qual": 1,
                "horizontal_dil": 0.5,
                "utc_timestamp": 100.0,
                "sys_timestamp": 100.2,
            },
        )
    )
    sensor_q.put(("camera", ("cam", 50, 0.002, True)))
    sensor_q.put(("board", (40, 50.0, None)))
    sensor_q.put(None)  # EOS sentinel

    stop_event = threading.Event()
    writer.sensor_saver_loop(stop_event)

    assert read_lines(tmp_path / "gps.csv")[1] == "100000000000,1,2,3,M,4,1,0.5,100200000000"
    assert read_lines(tmp_path / "camera.csv")[1] == "cam,50,0.002,1"
    assert read_lines(tmp_path / "board.csv")[1] == (
        "40000000000,50.0,,,,,,,"
    )


def test_latency_row_is_written_synchronously(tmp_path):
    writer = make_writer(tmp_path)
    writer.open_sync_files()
    writer.save_sensor_synchronously("latency", (50, "lwir", 0.02))
    writer.close_sync_files()

    assert read_lines(tmp_path / "jitter.csv")[1] == "50,lwir,0.02"


def test_error_history_is_a_bounded_deque(tmp_path):
    writer = make_writer(tmp_path)
    for i in range(250):
        writer._log_error(f"e{i}")

    assert len(writer.diag["errors"]) == 200
    assert list(writer.diag["errors"])[0] == "e50"
    assert list(writer.diag["errors"])[-1] == "e249"


def test_latency_row_is_written_through_the_queue(tmp_path):
    sensor_q = queue.Queue()
    writer = make_writer(tmp_path, sensor_q=sensor_q)
    sensor_q.put(("latency", (50, "lwir", 0.02)))
    sensor_q.put(None)  # EOS sentinel

    stop_event = threading.Event()
    writer.sensor_saver_loop(stop_event)

    assert read_lines(tmp_path / "jitter.csv")[1] == "50,lwir,0.02"


def test_sensor_loop_flushes_on_max_flush_interval_below_buffer_size(tmp_path):
    sensor_q = queue.Queue()
    writer = make_writer(tmp_path, sensor_q=sensor_q, buffer_size=1000)
    writer.max_flush_interval = 0.05
    stop_event = threading.Event()

    writes = []
    real_open = open

    class SpyFile:
        def __init__(self, file_obj, name):
            self._file = file_obj
            self._name = name

        def write(self, data):
            if not data.startswith(("ts_ns", "cam_id")):
                writes.append((self._name, data))
            return self._file.write(data)

        def __enter__(self):
            return self

        def __exit__(self, *exc):
            return self._file.__exit__(*exc)

        def __getattr__(self, name):
            return getattr(self._file, name)

    def spy_open(file, mode="r", *args, **kwargs):
        f = real_open(file, mode, *args, **kwargs)
        if mode == "w" and str(file).endswith(".csv"):
            return SpyFile(f, str(file))
        return f

    with mock.patch("builtins.open", new=spy_open):
        thread = threading.Thread(
            target=writer.sensor_saver_loop, args=(stop_event,), daemon=True
        )
        thread.start()
        sensor_q.put(("imu", (10, 1, 2, 3, 4, 5, 6, 0.25)))

        deadline = time.monotonic() + 2.0
        flushed = False
        while time.monotonic() < deadline:
            if any(name.endswith("imu.csv") for name, _ in writes):
                flushed = True
                break
            time.sleep(0.01)

        # The flush came from max_flush_interval, before stop_event is set.
        assert flushed
        assert not stop_event.is_set()
        sensor_q.put(None)  # EOS sentinel ends the loop
        thread.join(timeout=2.0)
        assert not thread.is_alive()


def test_sensor_loop_survives_malformed_sample(tmp_path):
    sensor_q = queue.Queue()
    writer = make_writer(tmp_path, sensor_q=sensor_q, buffer_size=1000)
    sensor_q.put(("imu", (1, 2, 3)))  # Malformed: too few fields.
    sensor_q.put(("imu", (10, 1, 2, 3, 4, 5, 6, 0.25)))
    sensor_q.put(None)  # EOS sentinel

    stop_event = threading.Event()
    writer.sensor_saver_loop(stop_event)

    assert writer.diag["sensors_dropped"] == 1
    assert read_lines(tmp_path / "imu.csv")[1:] == [
        "10000000000,1,2,3,4,5,6"
    ]


# --------------------------------------------------------------- frame save

def make_frame_writer(path, compress_frames=True):
    (path / "frame_t").mkdir(parents=True, exist_ok=True)
    (path / "frame_m").mkdir(parents=True, exist_ok=True)
    return DataWriter(
        data_dir=str(path),
        sensor_q=None,
        frame_q=None,
        diagnostics={"errors": []},
        sensor_write_buffer_size=10,
        compress_frames=compress_frames,
    )


def test_uint16_thermal_frame_is_saved_as_lossless_png(tmp_path):
    import numpy as np
    from PIL import Image

    writer = make_frame_writer(tmp_path, compress_frames=True)
    frame = np.array([[100, 2000], [4000, 65535]], dtype=np.uint16)

    writer._save_frame("frame_t", frame, 123)

    saved = tmp_path / "frame_t" / "123.png"
    assert saved.exists()
    assert not (tmp_path / "frame_t" / "123.jpg").exists()
    with Image.open(saved) as img:
        assert img.mode in ("I;16", "I")
        assert np.array_equal(np.asarray(img), frame)
    assert writer.diag["write_count"] == 1


def test_bgr_frame_is_saved_as_rgb_jpeg(tmp_path):
    import numpy as np
    from PIL import Image

    writer = make_frame_writer(tmp_path, compress_frames=True)
    bgr = np.zeros((16, 16, 3), dtype=np.uint8)
    bgr[:, :] = (255, 0, 0)  # OpenCV blue

    writer._save_frame("frame_t", bgr, 124)

    with Image.open(tmp_path / "frame_t" / "124.jpg") as img:
        r, g, b = img.convert("RGB").getpixel((8, 8))
    assert b > 200
    assert r < 50


def test_frame_workers_save_small_batch_without_stalling(tmp_path):
    import numpy as np

    frame_q = queue.Queue()
    writer = DataWriter(
        data_dir=str(tmp_path),
        sensor_q=None,
        frame_q=frame_q,
        diagnostics={"errors": []},
        sensor_write_buffer_size=10,
        frame_writer_batch_size=16,
    )
    (tmp_path / "frame_m").mkdir(parents=True, exist_ok=True)

    stop_event = threading.Event()
    workers = [
        threading.Thread(
            target=writer.frame_saver_loop,
            args=(stop_event,),
            daemon=True,
        )
        for _ in range(4)
    ]
    for worker in workers:
        worker.start()

    frame = np.zeros((4, 4), dtype=np.uint8)
    timestamps = (100, 101, 102)
    for ts in timestamps:
        frame_q.put(("frame_m", frame, ts))

    deadline = time.monotonic() + 2.0
    while time.monotonic() < deadline:
        if all(
            (tmp_path / "frame_m" / f"{ts}.jpg").exists()
            for ts in timestamps
        ):
            break
        time.sleep(0.01)

    # All frames are saved while stop_event is still clear.
    assert all(
        (tmp_path / "frame_m" / f"{ts}.jpg").exists()
        for ts in timestamps
    )
    assert writer.diag.get("frames_dropped", 0) == 0

    # One EOS sentinel per saver thread ends the workers.
    for _ in workers:
        frame_q.put(None)
    for worker in workers:
        worker.join(timeout=2.0)
        assert not worker.is_alive()


def test_uncompressed_frame_keeps_npy_and_uint16_values(tmp_path):
    import numpy as np

    writer = make_frame_writer(tmp_path, compress_frames=False)
    frame = np.array([[100, 2000], [4000, 65535]], dtype=np.uint16)

    writer._save_frame("frame_t", frame, 125)

    saved = tmp_path / "frame_t" / "125.npy"
    assert saved.exists()
    assert np.array_equal(np.load(str(saved)), frame)
    assert writer.diag["write_count"] == 1
