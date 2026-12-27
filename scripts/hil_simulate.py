#!/usr/bin/env python3
r"""Generate a deterministic synthetic HIL session for CI and benchmarks.

Usage:
    python scripts/hil_simulate.py out/session --duration 10 --seed 42 \
        --jitter-ms 0.05 --drift-ppm 5 --usb-stall-prob 0.01 \
        --usb-stall-ms 120 --disk-latency-ms 0.5
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from edgesyncdaq.core.hil_simulator import HILSimulationConfig, HILSimulator


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(
        description="Generate a deterministic EdgeSyncDAQ HIL session."
    )
    parser.add_argument("output", help="Output session folder.")
    parser.add_argument("--duration", type=float, default=10.0)
    parser.add_argument("--seed", type=int, default=12345)
    parser.add_argument("--jitter-ms", type=float, default=0.05)
    parser.add_argument("--jitter-ns", type=int, default=None)
    parser.add_argument("--drift-ppm", type=float, default=5.0)
    parser.add_argument("--usb-stall-prob", type=float, default=0.0)
    parser.add_argument("--usb-stall-ms", type=float, default=120.0)
    parser.add_argument("--disk-latency-ms", type=float, default=0.5)
    parser.add_argument(
        "--storage",
        choices=["directory", "blob", "tar", "mcap"],
        default="directory",
    )
    parser.add_argument("--camera-fps", type=float, default=30.0)
    parser.add_argument("--imu-rate", type=float, default=1000.0)
    parser.add_argument("--quiet", action="store_true")
    args = parser.parse_args(argv)
    jitter_ns = (
        args.jitter_ns if args.jitter_ns is not None
        else int(round(args.jitter_ms * 1e6))
    )
    try:
        config = HILSimulationConfig(
            duration=args.duration,
            seed=args.seed,
            jitter_ns=jitter_ns,
            clock_drift_ppm=args.drift_ppm,
            usb_stall_prob=args.usb_stall_prob,
            usb_stall_ms=args.usb_stall_ms,
            disk_latency_ms=args.disk_latency_ms,
            frame_storage=args.storage,
            camera_fps=args.camera_fps,
            imu_rate_hz=args.imu_rate,
        )
        result = HILSimulator(args.output, config).run()
    except Exception as exc:
        print(f"HIL simulation failed: {exc}", file=sys.stderr)
        return 1
    if not args.quiet:
        print(json.dumps(result, indent=2, default=str))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
