#!/usr/bin/env python3
r"""Low-overhead 1 Hz system telemetry monitor for benchmark comparisons.

Reads ``/proc/stat``, ``/proc/meminfo``, the target worker process tree,
thermal zones, SD block stats, and ``vcgencmd get_throttled``. Can run as a
standalone script or be imported.

Memory fields:
    * ``sys_mem_used_mb`` is whole-system used memory from
      ``/proc/meminfo`` (``MemTotal - MemAvailable``).
    * ``rss_used_mb`` is the summed ``VmRSS`` of the worker process tree.
      Pass ``--pid`` or ``--pid-file`` to set the worker PID.
"""
from __future__ import annotations

import argparse
import csv
import re
import subprocess
import time
from pathlib import Path
from typing import Any, Dict, List, Optional


def _read_text(path: str) -> Optional[str]:
    try:
        return Path(path).read_text(encoding="utf-8", errors="replace")
    except OSError:
        return None


def read_proc_stat(path: str = "/proc/stat") -> Dict[str, Any]:
    text = _read_text(path)
    if not text:
        return {}
    line = text.splitlines()[0]
    parts = line.split()
    if not parts or parts[0] != "cpu":
        return {}
    values = [int(v) for v in parts[1:]]
    idle = values[3] + (values[4] if len(values) > 4 else 0)
    total = sum(values)
    return {"total": total, "idle": idle}


def read_meminfo(path: str = "/proc/meminfo") -> Dict[str, Any]:
    text = _read_text(path)
    if not text:
        return {}
    mem_total = mem_available = None
    for line in text.splitlines():
        if line.startswith("MemTotal:"):
            mem_total = int(line.split()[1])
        elif line.startswith("MemAvailable:"):
            mem_available = int(line.split()[1])
    if mem_total is None:
        return {}
    available = mem_available if mem_available is not None else 0
    return {
        "mem_total_kb": mem_total,
        "mem_available_kb": available,
        "sys_mem_used_mb": (mem_total - available) / 1024.0,
    }


def _read_vmrss_kb(pid: int) -> int:
    text = _read_text(f"/proc/{pid}/status")
    if not text:
        return 0
    for line in text.splitlines():
        if line.startswith("VmRSS:"):
            try:
                return int(line.split()[1])
            except (IndexError, ValueError):
                return 0
    return 0


def _child_pids(pid: int) -> List[int]:
    children: List[int] = []
    task_dir = Path(f"/proc/{pid}/task")
    try:
        tasks = list(task_dir.iterdir())
    except OSError:
        return children
    for task in tasks:
        try:
            text = (task / "children").read_text(
                encoding="utf-8", errors="replace"
            )
        except OSError:
            continue
        for token in text.split():
            if token.isdigit():
                children.append(int(token))
    return children


def read_process_tree_rss_mb(root_pid: Optional[int]) -> Optional[float]:
    r"""Return summed VmRSS in MiB for ``root_pid`` and its children."""
    if not root_pid:
        return None
    seen = set()
    stack = [int(root_pid)]
    total_kb = 0
    while stack:
        pid = stack.pop()
        if pid in seen:
            continue
        seen.add(pid)
        total_kb += _read_vmrss_kb(pid)
        stack.extend(_child_pids(pid))
    if total_kb <= 0:
        return None
    return total_kb / 1024.0


def read_temperature(path: str = "/sys/class/thermal/thermal_zone0/temp") -> Optional[float]:
    text = _read_text(path)
    if not text:
        return None
    try:
        value = float(text.strip())
    except ValueError:
        return None
    return value / 1000.0 if value > 1000 else value


def read_disk_stats(path: str = "/sys/block/mmcblk0/stat") -> Dict[str, int]:
    text = _read_text(path)
    if not text:
        return {}
    parts = text.split()
    if len(parts) < 7:
        return {}
    try:
        # field 3 is sectors read, field 7 is sectors written (1-based)
        return {
            "sectors_read": int(parts[2]),
            "sectors_written": int(parts[6]),
        }
    except ValueError:
        return {}


def read_throttled() -> Optional[int]:
    try:
        result = subprocess.run(
            ["vcgencmd", "get_throttled"],
            capture_output=True, text=True, timeout=1.0,
        )
    except Exception:
        return None
    match = re.search(r"throttled=(0x[0-9a-fA-F]+|\d+)", result.stdout)
    if not match:
        return None
    return int(match.group(1), 0)


def read_thermal_zones() -> Dict[str, float]:
    zones = {}
    base = Path("/sys/class/thermal")
    if not base.is_dir():
        return zones
    for zone in sorted(base.glob("thermal_zone*")):
        type_path = zone / "type"
        temp_path = zone / "temp"
        zone_type = _read_text(str(type_path))
        temp = read_temperature(str(temp_path))
        if zone_type and temp is not None:
            zones[zone_type.strip()] = temp
    return zones


class Poller:
    def __init__(
        self,
        paths_enabled: bool = True,
        target_pid: Optional[int] = None,
        pid_file: Optional[str] = None,
    ) -> None:
        self.paths_enabled = paths_enabled
        self.target_pid = int(target_pid) if target_pid else None
        self.pid_file = pid_file
        self.prev_cpu = None
        self.prev_ts = None

    def _target_pid(self) -> Optional[int]:
        if self.target_pid:
            return self.target_pid
        if self.pid_file:
            try:
                text = Path(self.pid_file).read_text(encoding="utf-8").strip()
                return int(text) if text else None
            except (OSError, ValueError):
                return None
        return None

    def sample(self) -> Dict[str, Any]:
        now = time.time()
        row: Dict[str, Any] = {
            "timestamp": now,
            "cpu_percent": None,
            "sample_interval_s": None,
            "rss_used_mb": None,
        }
        cpu = read_proc_stat() if self.paths_enabled else {}
        if cpu and self.prev_cpu is not None and self.prev_ts is not None:
            dt_total = cpu["total"] - self.prev_cpu["total"]
            dt_idle = cpu["idle"] - self.prev_cpu["idle"]
            if dt_total > 0:
                row["cpu_percent"] = 100.0 * (1.0 - dt_idle / dt_total)
                if self.prev_ts:
                    row["sample_interval_s"] = now - self.prev_ts
        if cpu:
            self.prev_cpu = cpu
        self.prev_ts = now
        if self.paths_enabled:
            row.update(read_meminfo())
            target_pid = self._target_pid()
            if target_pid:
                rss = read_process_tree_rss_mb(target_pid)
                if rss is not None:
                    row["rss_used_mb"] = rss
            temp = read_temperature()
            if temp is not None:
                row["soc_temp_c"] = temp
            row["thermal_zones"] = read_thermal_zones()
            row.update(read_disk_stats())
            throttled = read_throttled()
            if throttled is not None:
                row["throttled"] = throttled
        return row


def _flatten(row: Dict[str, Any]) -> Dict[str, Any]:
    out = {}
    for key, value in row.items():
        if isinstance(value, dict):
            for subkey, subvalue in value.items():
                out[f"{key}_{subkey}"] = subvalue
        else:
            out[key] = value
    return out


def run_monitor(
    output: str,
    duration_s: float = 0.0,
    interval_s: float = 1.0,
    ready_file: Optional[str] = None,
    target_pid: Optional[int] = None,
    pid_file: Optional[str] = None,
) -> None:
    poller = Poller(
        paths_enabled=True, target_pid=target_pid, pid_file=pid_file
    )
    out_path = Path(output)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    start = time.monotonic()
    if ready_file:
        Path(ready_file).write_text("ready", encoding="utf-8")
    rows: List[Dict[str, Any]] = []
    with out_path.open("w", newline="", encoding="utf-8") as handle:
        writer = None
        try:
            while True:
                row = _flatten(poller.sample())
                rows.append(row)
                if writer is None:
                    writer = csv.DictWriter(
                        handle, fieldnames=list(row.keys()), extrasaction="ignore"
                    )
                    writer.writeheader()
                writer.writerow(row)
                handle.flush()
                if duration_s > 0 and time.monotonic() - start >= duration_s:
                    break
                time.sleep(max(0.05, interval_s))
        except KeyboardInterrupt:
            pass


def summarize_telemetry(path: str) -> Dict[str, Any]:
    try:
        with open(path, "r", encoding="utf-8", newline="") as handle:
            rows = list(csv.DictReader(handle))
    except OSError:
        return {}
    if not rows:
        return {}
    def values(key):
        result = []
        for row in rows:
            try:
                result.append(float(row[key]))
            except (KeyError, TypeError, ValueError):
                pass
        return result
    def mean(vals):
        return sum(vals) / len(vals) if vals else None
    def p95(vals):
        if not vals:
            return None
        ordered = sorted(vals)
        idx = min(len(ordered) - 1, int(round(0.95 * (len(ordered) - 1))))
        return ordered[idx]
    cpu = values("cpu_percent")
    temp = values("soc_temp_c")
    rss = values("rss_used_mb")
    sectors = values("sectors_written")
    throttles = values("throttled")
    # Raspberry Pi throttle flags are independent bit positions, so combine
    # all observed bitmasks with a bitwise OR rather than taking max().
    throttled_union = 0
    for value in throttles:
        throttled_union |= int(value)
    return {
        "samples": len(rows),
        "duration_s": (float(rows[-1]["timestamp"]) - float(rows[0]["timestamp"]))
            if len(rows) > 1 else 0.0,
        "cpu_mean_percent": mean(cpu),
        "cpu_p95_percent": p95(cpu),
        "rss_mean_mb": mean(rss),
        "rss_max_mb": max(rss) if rss else None,
        "soc_temp_mean_c": mean(temp),
        "soc_temp_max_c": max(temp) if temp else None,
        "sectors_written_delta": (sectors[-1] - sectors[0]) if len(sectors) > 1 else 0,
        "throttled_any": bool(any(v for v in throttles)),
        "throttled_max": throttled_union,
        "throttled_union": throttled_union,
    }


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description="1 Hz EdgeSyncDAQ telemetry monitor")
    parser.add_argument("--output", required=True)
    parser.add_argument("--duration", type=float, default=0.0)
    parser.add_argument("--interval", type=float, default=1.0)
    parser.add_argument("--ready-file", default=None)
    parser.add_argument("--pid", type=int, default=None)
    parser.add_argument("--pid-file", default=None)
    args = parser.parse_args(argv)
    run_monitor(
        args.output, args.duration, args.interval, args.ready_file,
        target_pid=args.pid, pid_file=args.pid_file,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
