r"""Preflight hardware checks for safe-mode recordings.

The preflight check reuses :func:`run_connectivity_checks` to probe every
enabled device (SPI chip IDs, cameras, GPS port, disk space, thermal
headroom) before the collector opens hardware. The result is stored in
``record_summary.json`` under ``"manifest": {"preflight": ...}``.
"""
from __future__ import annotations

import datetime
import logging
from typing import Any, Dict, List, Optional

logger = logging.getLogger(__name__)


def _preflight_config(config: Optional[Dict[str, Any]]) -> Dict[str, Any]:
    cfg = dict(config or {})
    lwir_backend = str(cfg.get("lwir_backend", "opencv")).lower()
    adapted: Dict[str, Any] = {
        "enable_basler": bool(cfg.get("enable_basler_cam", True)),
        "enable_lwir": bool(cfg.get("enable_thermal_cam", True)),
        "enable_imu": bool(cfg.get("enable_imu", True)),
        "enable_mag": bool(cfg.get("enable_mag", True)),
        "enable_bmp": bool(cfg.get("enable_bmp", True)),
        "enable_gps": bool(cfg.get("enable_gps", True)),
        "enable_board": bool(
            cfg.get("enable_board_temperature", True)
            or cfg.get("enable_cpu_monitor", True)
        ),
        "lwir_backend": lwir_backend,
        "lwir_camera_index": int(cfg.get("lwir_camera_index", 0)),
        "min_free_disk_gb": float(cfg.get("min_free_disk_gb", 2.0)),
    }
    # Keep device routing settings so preflight probes the same port, baud
    # rate, and camera device that the collector will open.
    for key in ("data_dir", "gps_port", "gps_baudrate", "gps_timeout_s",
                "gps_protocol", "lwir_device"):
        if cfg.get(key) is not None:
            adapted[key] = cfg[key]
    return adapted


def run_preflight_check(config: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    r"""Run the connectivity check for all enabled devices.

    Args:
        config: Collector configuration dictionary or ``CollectorConfig``.

    Returns:
        dict: JSON-serializable preflight report with ``all_passed``,
        ``has_failures``, ``failures``, ``warnings``, ``counts``, and the
        per-device ``results`` list.
    """
    from ..utils.connectivity_check import run_connectivity_checks

    if hasattr(config, "to_dict"):
        config = config.to_dict()
    adapted = _preflight_config(config)
    logger.info("[Preflight] Running safe-mode hardware preflight check")
    try:
        report = run_connectivity_checks(
            devices=None,
            config=adapted,
            force=True,
            respect_enabled_flags=True,
        )
        data = report.to_dict()
    except Exception as exc:  # pragma: no cover - defensive
        logger.exception("[Preflight] Preflight check crashed")
        return {
            "all_passed": False,
            "has_failures": True,
            "daemon_busy": False,
            "total_elapsed_ms": 0.0,
            "counts": {"PASS": 0, "WARN": 0, "FAIL": 1, "SKIP": 0},
            "results": [
                {
                    "device": "preflight",
                    "label": "Preflight check",
                    "status": "FAIL",
                    "summary": str(exc),
                    "elapsed_ms": 0.0,
                    "metrics": {},
                }
            ],
            "failures": [
                {"device": "preflight", "summary": str(exc)}
            ],
            "warnings": [],
            "checked_at_utc": datetime.datetime.now(
                datetime.timezone.utc
            ).isoformat(),
        }
    failures: List[Dict[str, Any]] = [
        item for item in data.get("results", [])
        if item.get("status") == "FAIL"
    ]
    warnings: List[Dict[str, Any]] = [
        item for item in data.get("results", [])
        if item.get("status") == "WARN"
    ]
    data["has_failures"] = bool(data.get("all_passed") is False or failures)
    data["failures"] = failures
    data["warnings"] = warnings
    data["checked_at_utc"] = datetime.datetime.now(
        datetime.timezone.utc
    ).isoformat()
    return data


def format_preflight_failure(report: Optional[Dict[str, Any]]) -> str:
    r"""Return a compact error message for a failed preflight report.

    Args:
        report (dict | None): Preflight report, or ``None``.

    Returns:
        str: One-line message that lists each failed device and summary.
    """
    if not isinstance(report, dict):
        return "Preflight check failed"
    parts = []
    for item in report.get("failures", []):
        label = item.get("label") or item.get("device") or "device"
        summary = item.get("summary") or "failed"
        parts.append(f"{label}: {summary}")
    if not parts:
        parts.append("one or more checks failed")
    return "Preflight check failed: " + "; ".join(parts)
