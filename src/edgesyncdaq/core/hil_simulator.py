r"""Deterministic hardware-in-the-loop (HIL) session simulator.

This module expands dry-run mode into a repeatable synthetic multi-sensor
generator. It writes a complete EdgeSyncDAQ session (CSV files, camera frames,
record summary, and manifest) from a seed. Reviewers and CI pipelines can set
jitter, clock drift, USB stalls, and disk latency without physical hardware.
"""
from __future__ import annotations

import csv
import json
import math
import os
import random
import struct
import zlib
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from .config import CollectorConfig

DEFAULT_EPOCH_NS = 1_700_000_000_000_000_000

_HEADERS = {
    "imu": "ts_ns,ax,ay,az,gx,gy,gz,latency_s",
    "mag": "ts_ns,mx_uT,my_uT,mz_uT,latency_s",
    "bmp": "ts_ns,temp,pressure,latency_s",
    "gps": (
        "ts_ns,latitude,longitude,altitude,altitude_units,num_sats,"
        "gps_qual,horizontal_dil,rx_ts_ns,utc_ns,t_acc_ns,h_acc_mm,"
        "v_acc_mm,pdop,vel_n_mps,vel_e_mps,vel_d_mps"
    ),
    "board": (
        "ts_ns,temp,cpu_util,cpu_per_core,cpu_freq_mhz,throttled,"
        "iowait,dirty_kb,writeback_kb"
    ),
    "camera": "cam_id,ts_ns,delta,is_outlier,delivery_ns",
}


def _png_bytes(width: int, height: int, seed: int) -> bytes:
    r"""Create a small deterministic 8-bit grayscale PNG without dependencies."""
    rng = random.Random(seed)
    rows = []
    for y in range(height):
        row = bytearray([0])  # filter type 0
        for x in range(width):
            value = (x * 17 + y * 29 + seed) % 256
            if rng.random() < 0.05:
                value = 255 - value
            row.append(value & 0xFF)
        rows.append(bytes(row))
    raw = b"".join(rows)

    def chunk(kind: bytes, data: bytes) -> bytes:
        r"""Encode one PNG chunk with length and CRC."""
        return (
            struct.pack(">I", len(data)) + kind + data
            + struct.pack(">I", zlib.crc32(kind + data) & 0xFFFFFFFF)
        )

    return (
        b"\x89PNG\r\n\x1a\n"
        + chunk(b"IHDR", struct.pack(">IIBBBBB", width, height, 8, 0, 0, 0, 0))
        + chunk(b"IDAT", zlib.compress(raw, 6))
        + chunk(b"IEND", b"")
    )


@dataclass
class HILSimulationConfig:
    r"""Parameters for one deterministic synthetic recording.

    Durations are in seconds, rates in hertz, and timestamps, jitter, and
    clock drift use nanoseconds or parts per million. ``usb_stall_prob`` is
    the probability of a USB stall starting at each camera frame slot.
    ``disk_latency_ms`` adds write latency to camera delivery timestamps.
    """
    duration: float = 10.0
    seed: int = 12345
    imu_rate_hz: float = 1000.0
    mag_rate_hz: float = 100.0
    bmp_rate_hz: float = 10.0
    gps_rate_hz: float = 1.0
    board_rate_hz: float = 1.0
    camera_fps: float = 30.0
    jitter_ns: int = 50_000
    clock_drift_ppm: float = 5.0
    usb_stall_prob: float = 0.0
    usb_stall_ms: float = 120.0
    disk_latency_ms: float = 0.5
    frame_storage: str = "directory"
    frame_width: int = 8
    frame_height: int = 6
    base_epoch_ns: int = DEFAULT_EPOCH_NS
    gps_rate_hz_override: Optional[float] = None

    def __post_init__(self):
        if self.duration <= 0:
            raise ValueError("duration must be greater than 0")
        for name in (
            "imu_rate_hz", "mag_rate_hz", "bmp_rate_hz", "gps_rate_hz",
            "board_rate_hz", "camera_fps",
        ):
            if getattr(self, name) <= 0:
                raise ValueError(f"{name} must be greater than 0")
        if self.jitter_ns < 0:
            raise ValueError("jitter_ns must not be negative")
        if not 0.0 <= self.usb_stall_prob <= 1.0:
            raise ValueError("usb_stall_prob must be between 0 and 1")
        if self.usb_stall_ms < 0:
            raise ValueError("usb_stall_ms must not be negative")
        if self.disk_latency_ms < 0:
            raise ValueError("disk_latency_ms must not be negative")
        if self.gps_rate_hz_override is not None and (
            self.gps_rate_hz_override <= 0
        ):
            raise ValueError("gps_rate_hz_override must be greater than 0")
        if self.frame_storage not in {"directory", "blob", "tar", "mcap"}:
            raise ValueError("frame_storage must be directory, blob, tar, or mcap")
        if self.frame_width < 1 or self.frame_height < 1:
            raise ValueError("frame dimensions must be positive")

    def to_dict(self) -> Dict[str, Any]:
        r"""Return all simulator settings as a dictionary.

        Returns:
            dict[str, Any]: All configuration fields keyed by field name.
        """
        return asdict(self)


class HILSimulator:
    r"""Generate one synthetic session folder in deterministic simulated time.

    Args:
        config (HILSimulationConfig | CollectorConfig | dict, optional):
            Simulator settings. Collector config HIL fields are read when a
            :class:`CollectorConfig` is given.
        data_dir (str | os.PathLike): Output session folder.
        sensor_config (dict, optional): Sensor rate and enable settings.
    """

    def __init__(
        self,
        data_dir: str | os.PathLike,
        config: Optional[Any] = None,
        *,
        duration: Optional[float] = None,
        seed: Optional[int] = None,
        overrides: Optional[Dict[str, Any]] = None,
    ):
        r"""Initialize the simulator and resolve its configuration."""
        if isinstance(config, HILSimulationConfig):
            hil = HILSimulationConfig(**config.to_dict())
        elif isinstance(config, CollectorConfig):
            gps_rate = getattr(config, "gps_rate_hz", None)
            if not gps_rate:
                gps_rate = getattr(config, "target_gps_rate", 1)
            hil = HILSimulationConfig(
                duration=float(config.duration if config.duration and config.duration > 0 else 10.0),
                seed=int(getattr(config, "hil_seed", 12345)),
                imu_rate_hz=float(getattr(config, "target_imu_rate", 1000)),
                mag_rate_hz=float(getattr(config, "target_mag_rate", 100)),
                bmp_rate_hz=float(getattr(config, "target_bmp_rate", 10)),
                gps_rate_hz=float(gps_rate),
                camera_fps=float(
                    getattr(config, "cam1_fps_limit", None) or 30.0
                ),
                jitter_ns=int(getattr(config, "hil_jitter_ns", 50_000)),
                clock_drift_ppm=float(getattr(config, "hil_clock_drift_ppm", 5.0)),
                usb_stall_prob=float(getattr(config, "hil_usb_stall_prob", 0.0)),
                usb_stall_ms=float(getattr(config, "hil_usb_stall_ms", 120.0)),
                disk_latency_ms=float(getattr(config, "hil_disk_latency_ms", 0.5)),
                frame_storage=str(getattr(config, "frame_storage", "directory")),
            )
        elif isinstance(config, dict):
            known = {f.name for f in HILSimulationConfig.__dataclass_fields__.values()}
            options = {k: v for k, v in config.items() if k in known}
            if options.get("gps_rate_hz") is None:
                target = config.get("target_gps_rate")
                if target is not None:
                    options["gps_rate_hz"] = target
            hil = HILSimulationConfig(**options)
        else:
            hil = HILSimulationConfig()
        if duration is not None:
            hil.duration = float(duration)
        if seed is not None:
            hil.seed = int(seed)
        if overrides:
            for key, value in overrides.items():
                if hasattr(hil, key):
                    setattr(hil, key, value)
        hil.__post_init__()
        self.config = hil
        self.data_dir = Path(data_dir)
        self.sensor_config: Dict[str, Any] = {}
        if isinstance(config, CollectorConfig):
            self.sensor_config = config.to_dict()
        elif isinstance(config, dict):
            self.sensor_config = dict(config)
        self.sensor_config.update(hil.to_dict())
        self.sensor_config["dry_run"] = True
        self.sensor_config["hil_simulate"] = True
        self.results: Dict[str, Any] = {}

    # ----------------------------------------------------------- helpers
    def _rng(self, stream: int) -> random.Random:
        return random.Random(int(self.config.seed) * 1009 + int(stream))

    def _stall_windows(self) -> List[Tuple[int, int]]:
        hil = self.config
        if hil.usb_stall_prob <= 0 or hil.usb_stall_ms <= 0:
            return []
        rng = self._rng(1)
        n_frames = max(1, int(round(hil.duration * hil.camera_fps)))
        period_ns = int(round(1e9 / hil.camera_fps))
        windows: List[Tuple[int, int]] = []
        busy_until = -1
        for index in range(n_frames):
            t = hil.base_epoch_ns + index * period_ns
            if t < busy_until:
                continue
            if rng.random() < hil.usb_stall_prob:
                stall_ns = int(round(hil.usb_stall_ms * 1e6))
                windows.append((t, t + stall_ns))
                busy_until = t + stall_ns
        return windows

    @staticmethod
    def _in_window(ts: int, windows: List[Tuple[int, int]]) -> bool:
        for start, end in windows:
            if start <= ts < end:
                return True
        return False

    def _write_csv(self, name: str, header: str, rows: List[List[Any]]) -> None:
        path = self.data_dir / f"{name}.csv"
        with path.open("w", encoding="utf-8", newline="") as handle:
            handle.write(header + "\n")
            writer = csv.writer(handle, lineterminator="\n")
            writer.writerows(rows)

    def _camera_rows(
        self, cam_id: int, windows: List[Tuple[int, int]]
    ) -> Tuple[List[List[Any]], List[Tuple[int, bytes]], Dict[str, Any]]:
        hil = self.config
        rng = self._rng(10 + cam_id)
        n_frames = max(1, int(round(hil.duration * hil.camera_fps)))
        period_ns = 1e9 / hil.camera_fps
        jitter_ns = max(0, min(hil.jitter_ns, int(period_ns * 0.4)))
        drift_slope_ns_s = -float(hil.clock_drift_ppm) * 1000.0
        disk_latency_ns = int(round(hil.disk_latency_ms * 1e6))
        rows: List[List[Any]] = []
        frame_payloads: List[Tuple[int, bytes]] = []
        dropped = 0
        prev_ts = -1
        for index in range(n_frames):
            ideal = hil.base_epoch_ns + int(round(index * period_ns))
            if self._in_window(ideal, windows):
                dropped += 1
                continue
            jitter = rng.randint(-jitter_ns, jitter_ns) if jitter_ns else 0
            ts = ideal + jitter
            if ts <= prev_ts:
                ts = prev_ts + 1
            prev_ts = ts
            elapsed_s = (ideal - hil.base_epoch_ns) / 1e9
            delta = int(
                2_000_000.0
                + drift_slope_ns_s * elapsed_s
                + rng.uniform(-jitter_ns * 0.2, jitter_ns * 0.2)
            )
            delivery = int(max(
                0.0,
                disk_latency_ns
                + abs(rng.gauss(0.0, max(1.0, jitter_ns * 0.25))),
            ))
            is_outlier = 1 if rng.random() < 0.002 else 0
            payload = _png_bytes(
                hil.frame_width, hil.frame_height,
                hil.seed + cam_id * 100000 + index,
            )
            frame_payloads.append((ts, payload))
            rows.append([cam_id, ts, delta, is_outlier, delivery])
        stats = {
            "rows": len(rows),
            "dropped": dropped,
            "outliers": sum(1 for row in rows if row[3]),
        }
        return rows, frame_payloads, stats

    # -------------------------------------------------------------- run
    def run(self, *, write_summary: bool = True) -> Dict[str, Any]:
        r"""Generate all files and return a result dictionary.

        Args:
            write_summary (bool, optional): Write ``summary.json`` when
                ``True``. Default: ``True``.

        Returns:
            dict[str, Any]: Paths, counts, and comparison diagnostics.
        """
        hil = self.config
        self.data_dir.mkdir(parents=True, exist_ok=True)
        start_ns = hil.base_epoch_ns
        windows = self._stall_windows()
        end_ns = start_ns + int(round(hil.duration * 1e9))

        # ---------------- IMU ----------------
        rng_imu = self._rng(2)
        rows_imu = []
        imu_dropped = 0
        period = 1e9 / hil.imu_rate_hz
        max_jitter = max(0, min(hil.jitter_ns, int(period * 0.4)))
        n_imu = max(1, int(round(hil.duration * hil.imu_rate_hz)))
        prev = -1
        for i in range(n_imu):
            ideal = start_ns + int(round(i * period))
            if self._in_window(ideal, windows):
                imu_dropped += 1
                continue
            ts = ideal + (rng_imu.randint(-max_jitter, max_jitter) if max_jitter else 0)
            if ts <= prev:
                ts = prev + 1
            prev = ts
            t = i / hil.imu_rate_hz
            ax = 0.02 * math.sin(2.0 * math.pi * 0.5 * t) + rng_imu.gauss(0, 1e-4)
            ay = 0.02 * math.cos(2.0 * math.pi * 0.3 * t) + rng_imu.gauss(0, 1e-4)
            az = 1.0 + rng_imu.gauss(0, 1e-4)
            gx = rng_imu.gauss(0, 2e-3)
            gy = rng_imu.gauss(0, 2e-3)
            gz = rng_imu.gauss(0, 2e-3)
            latency = (max(1.0, abs(rng_imu.gauss(0, max_jitter or 1))) / 1e9)
            rows_imu.append([
                ts, f"{ax:.6f}", f"{ay:.6f}", f"{az:.6f}",
                f"{gx:.6f}", f"{gy:.6f}", f"{gz:.6f}", f"{latency:.9f}",
            ])
        self._write_csv("imu", _HEADERS["imu"], rows_imu)

        # ---------------- MAG ----------------
        rng_mag = self._rng(3)
        rows_mag = []
        mag_dropped = 0
        period = 1e9 / hil.mag_rate_hz
        max_jitter = max(0, min(hil.jitter_ns, int(period * 0.4)))
        n_mag = max(1, int(round(hil.duration * hil.mag_rate_hz)))
        prev = -1
        for i in range(n_mag):
            ideal = start_ns + int(round(i * period))
            if self._in_window(ideal, windows):
                mag_dropped += 1
                continue
            ts = ideal + (rng_mag.randint(-max_jitter, max_jitter) if max_jitter else 0)
            if ts <= prev:
                ts = prev + 1
            prev = ts
            t = i / hil.mag_rate_hz
            rows_mag.append([
                ts,
                f"{20.0 + 2.0 * math.sin(t) + rng_mag.gauss(0, 0.05):.4f}",
                f"{-10.0 + 1.5 * math.cos(t) + rng_mag.gauss(0, 0.05):.4f}",
                f"{42.0 + rng_mag.gauss(0, 0.05):.4f}",
                f"{max(1.0, abs(rng_mag.gauss(0, max_jitter or 1))) / 1e9:.9f}",
            ])
        self._write_csv("mag", _HEADERS["mag"], rows_mag)

        # ---------------- BMP ----------------
        rng_bmp = self._rng(4)
        rows_bmp = []
        bmp_dropped = 0
        period = 1e9 / hil.bmp_rate_hz
        n_bmp = max(1, int(round(hil.duration * hil.bmp_rate_hz)))
        for i in range(n_bmp):
            ideal = start_ns + int(round(i * period))
            if self._in_window(ideal, windows):
                bmp_dropped += 1
                continue
            rows_bmp.append([
                ideal,
                f"{24.5 + rng_bmp.gauss(0, 0.02):.3f}",
                f"{1013.25 + rng_bmp.gauss(0, 0.05):.3f}",
                f"{max(0.0001, abs(rng_bmp.gauss(0.0005, 0.0002))):.6f}",
            ])
        self._write_csv("bmp", _HEADERS["bmp"], rows_bmp)

        # ---------------- GPS ----------------
        rng_gps = self._rng(5)
        rows_gps = []
        gps_dropped = 0
        gps_rate = hil.gps_rate_hz_override or hil.gps_rate_hz
        period = 1e9 / gps_rate
        n_gps = max(1, int(round(hil.duration * gps_rate)))
        for i in range(n_gps):
            ideal = start_ns + int(round(i * period))
            if self._in_window(ideal, windows):
                gps_dropped += 1
                continue
            rx = ideal + rng_gps.randint(-1000, 1000)
            utc = rx + 700_000 + rng_gps.randint(-1000, 1000)
            rows_gps.append([
                rx, f"{35.0 + i * 1e-6:.7f}", f"{51.0 + i * 1e-6:.7f}",
                f"{120.0 + rng_gps.gauss(0, 0.05):.3f}", "M",
                10, 1, "0.9", rx, utc, 15_000_000, 2500, 4000,
                "1.1", "0.01", "-0.02", "0.00",
            ])
        self._write_csv("gps", _HEADERS["gps"], rows_gps)

        # ---------------- BOARD ----------------
        rng_board = self._rng(6)
        rows_board = []
        period = 1e9 / hil.board_rate_hz
        n_board = max(1, int(round(hil.duration * hil.board_rate_hz)))
        for i in range(n_board):
            ts = start_ns + int(round(i * period))
            t = i / hil.board_rate_hz
            temp = 44.0 + 4.0 * (t / max(hil.duration, 1e-6)) + rng_board.gauss(0, 0.05)
            util = 35.0 + 12.0 * math.sin(t * 0.7) + rng_board.gauss(0, 0.5)
            throttle = "0x0"
            if hil.usb_stall_prob > 0 and i > 0 and (i % 7 == 0):
                throttle = "0x0"
            rows_board.append([
                ts, f"{temp:.2f}", f"{max(0.0, min(100.0, util)):.2f}",
                "8.5;9.0;7.5;8.0", f"{1500 + rng_board.randint(-30, 30):.0f}",
                throttle, "0.10", rng_board.randint(0, 64),
                rng_board.randint(0, 32),
            ])
        self._write_csv("board", _HEADERS["board"], rows_board)

        # ---------------- CAMERAS + FRAME STORE ----------------
        from .frame_storage import open_frame_store

        rows_m, payloads_m, stats_m = self._camera_rows(0, windows)
        rows_t, payloads_t, stats_t = self._camera_rows(1, windows)
        store = open_frame_store(
            hil.frame_storage, self.data_dir, fsync_mode="end"
        )
        camera_header = _HEADERS["camera"]
        has_offsets = bool(getattr(store, "has_offsets", False))
        if has_offsets:
            camera_header += ",byte_offset,byte_length"
        camera_rows: List[List[Any]] = []
        try:
            for cam_id, rows, payloads in (
                (0, rows_m, payloads_m), (1, rows_t, payloads_t)
            ):
                payload_by_ts = dict(payloads)
                for row in rows:
                    ts = int(row[1])
                    payload = payload_by_ts.get(ts, b"")
                    if has_offsets:
                        offset, length = store.append(
                            "frame_m" if cam_id == 0 else "frame_t",
                            ts, payload, ".png",
                        )
                        row = list(row) + [offset, length]
                    else:
                        # Directory store writes files through its helper.
                        pass
                    camera_rows.append(row)
            if not has_offsets:
                # DirectoryFrameStore has append too; write with it for paths.
                camera_rows = []
                for cam_id, rows, payloads in (
                    (0, rows_m, payloads_m), (1, rows_t, payloads_t)
                ):
                    payload_by_ts = dict(payloads)
                    for row in rows:
                        ts = int(row[1])
                        store.append(
                            "frame_m" if cam_id == 0 else "frame_t",
                            ts, payload_by_ts.get(ts, b""), ".png",
                        )
                        camera_rows.append(row)
        finally:
            store.close()
        self._write_csv("camera", camera_header, camera_rows)

        total_dropped_frames = stats_m["dropped"] + stats_t["dropped"]
        total_frames_written = stats_m["rows"] + stats_t["rows"]
        total_sensor_dropped = (
            imu_dropped + mag_dropped + bmp_dropped + gps_dropped
        )
        start_s = start_ns / 1e9
        end_s = end_ns / 1e9 + 0.001
        if not write_summary:
            self.results = {
                "data_dir": str(self.data_dir),
                "frames_written": total_frames_written,
                "frames_dropped": total_dropped_frames,
            }
            return self.results

        summary: Dict[str, Any] = {
            "schema_version": 2,
            "record": {
                "start_timestamp": start_s - 0.001,
                "end_timestamp": end_s,
                "elapsed_time": hil.duration,
                "duration_seconds": hil.duration,
            },
            "dry_run": {
                "enabled": False,
                "simulated": True,
            },
            "frames": {
                "basler_enqueued": stats_m["rows"],
                "basler_written": stats_m["rows"],
                "thermal_enqueued": stats_t["rows"],
                "thermal_written": stats_t["rows"],
                "queue_dropped": 0,
                "drain_dropped": 0,
                "dropped": total_dropped_frames,
                "basler_write_failures": 0,
                "thermal_write_failures": 0,
                "reconciliation": {
                    "enqueued": total_frames_written,
                    "written": total_frames_written,
                    "unaccounted": 0,
                    "ok": True,
                },
            },
            "sensors": {
                "imu_count": len(rows_imu),
                "mag_count": len(rows_mag),
                "bmp_count": len(rows_bmp),
                "gps_count": len(rows_gps),
                "board_count": len(rows_board),
                "imu_fifo_overflows": len(windows),
                "imu_partial_drain_bursts": 0,
            },
            "temperature": {
                "start": 44.0,
                "end": 48.0,
                "avg": 46.0,
            },
            "data_quality": {
                "sensors_dropped": total_sensor_dropped,
                "frames_queue_dropped": 0,
                "frames_dropped": total_dropped_frames,
                "frames_drain_dropped": 0,
            },
            "error_table": [],
            "hil_simulation": {
                "seed": hil.seed,
                "jitter_ns": hil.jitter_ns,
                "clock_drift_ppm": hil.clock_drift_ppm,
                "usb_stall_prob": hil.usb_stall_prob,
                "usb_stall_ms": hil.usb_stall_ms,
                "usb_stalls": len(windows),
                "disk_latency_ms": hil.disk_latency_ms,
                "frame_storage": hil.frame_storage,
                "frames_written": total_frames_written,
                "frames_dropped": total_dropped_frames,
                "sensors_dropped": total_sensor_dropped,
                "gps_dropped": gps_dropped,
                "deterministic": True,
            },
            "config": self.sensor_config,
        }
        try:
            from .manifest import MANIFEST_SCHEMA_VERSION, build_session_manifest
            summary["schema_version"] = MANIFEST_SCHEMA_VERSION
            summary["preflight"] = {
                "all_passed": True,
                "skipped": "hil_simulator",
                "results": [],
            }
            summary["manifest"] = build_session_manifest(
                config=self.sensor_config,
                hardware={"simulated": True, "seed": hil.seed},
                preflight=summary["preflight"],
                summary=summary,
                data_dir=str(self.data_dir),
            )
        except Exception:
            summary.setdefault("preflight", {"all_passed": True, "results": []})
        (self.data_dir / "record_summary.json").write_text(
            json.dumps(summary, indent=2, default=str), encoding="utf-8"
        )
        self.results = {
            "data_dir": str(self.data_dir),
            "duration": hil.duration,
            "seed": hil.seed,
            "frames_written": total_frames_written,
            "frames_dropped": total_dropped_frames,
            "sensors_dropped": total_sensor_dropped,
            "usb_stalls": len(windows),
            "rows": {
                "imu": len(rows_imu),
                "mag": len(rows_mag),
                "bmp": len(rows_bmp),
                "frame_m": stats_m["rows"],
                "frame_t": stats_t["rows"],
                "gps": len(rows_gps),
                "board": len(rows_board),
                "camera": len(camera_rows),
            },
        }
        return self.results


def simulate_session(
    output_dir: str | os.PathLike,
    *,
    duration: float = 10.0,
    seed: int = 12345,
    jitter_ns: int = 50_000,
    clock_drift_ppm: float = 5.0,
    usb_stall_prob: float = 0.0,
    usb_stall_ms: float = 120.0,
    disk_latency_ms: float = 0.5,
    frame_storage: str = "directory",
    **extra: Any,
) -> Dict[str, Any]:
    r"""Run one deterministic HIL simulation and return its row counts.

    Args:
        output_dir (str | os.PathLike): Folder that receives the session.
        duration (float, optional): Simulated length in seconds. Default: ``10.0``.
        seed (int, optional): Random seed. Default: ``12345``.
        jitter_ns (int, optional): Simulated jitter in ns. Default: ``50_000``.
        clock_drift_ppm (float, optional): Clock drift in ppm. Default: ``5.0``.
        usb_stall_prob (float, optional): Stall probability per frame (0 to 1).
            Default: ``0.0``.
        usb_stall_ms (float, optional): Stall length in ms. Default: ``120.0``.
        disk_latency_ms (float, optional): Disk latency in ms. Default: ``0.5``.
        frame_storage (str, optional): ``directory``, ``blob``, ``tar``, or
            ``mcap``. Default: ``"directory"``.
        **extra: Extra :class:`HILSimulationConfig` fields.

    Returns:
        dict: Simulation result with row counts per stream.

    Raises:
        ValueError: If a setting is outside its valid range.
    """
    config = HILSimulationConfig(
        duration=duration,
        seed=seed,
        jitter_ns=jitter_ns,
        clock_drift_ppm=clock_drift_ppm,
        usb_stall_prob=usb_stall_prob,
        usb_stall_ms=usb_stall_ms,
        disk_latency_ms=disk_latency_ms,
        frame_storage=frame_storage,
        **extra,
    )
    return HILSimulator(output_dir, config).run()
