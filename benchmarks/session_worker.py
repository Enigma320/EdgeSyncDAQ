#!/usr/bin/env python3
r"""Run one DataCollector session for benchmark and fault-test scripts."""
from __future__ import annotations

import argparse
import json
import math
import signal
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from edgesyncdaq import DataCollector
from edgesyncdaq.core.config import CollectorConfig


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True, help="Path to JSON config")
    parser.add_argument("--duration", type=float, default=None)
    args = parser.parse_args(argv)
    with open(args.config, "r", encoding="utf-8") as handle:
        raw = json.load(handle)
    cfg = CollectorConfig.from_dict(raw)
    if args.duration is not None:
        if not math.isfinite(args.duration) or args.duration < 0:
            parser.error("--duration must be a finite non-negative number")
        cfg.duration = float(args.duration)
    collector = DataCollector(config=cfg)

    def _on_signal(signum, frame):
        collector.stop_event.set()

    signal.signal(signal.SIGTERM, _on_signal)
    signal.signal(signal.SIGINT, _on_signal)
    print(f"DATA_DIR={collector.data_dir}", flush=True)
    started = time.monotonic()
    if not collector.start_async():
        print("START_FAILED", flush=True)
        return 1
    print(f"STARTED_S={time.monotonic() - started:.6f}", flush=True)
    try:
        if collector.duration and collector.duration > 0:
            collector.stop_event.wait(collector.duration)
        else:
            while not collector.stop_event.wait(0.5):
                pass
    finally:
        t_stop = time.monotonic()
        collector.stop_async()
        print(f"FLUSH_S={time.monotonic() - t_stop:.6f}", flush=True)
        print(f"SUMMARY={Path(collector.data_dir) / 'record_summary.json'}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
