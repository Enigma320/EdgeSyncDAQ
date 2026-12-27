r"""Full run manifest for reproducible EdgeSyncDAQ sessions.

The manifest is embedded in ``record_summary.json`` under ``"manifest"``.
It records the exact configuration, software versions, host information,
hardware identities, storage model, preflight result, and temperatures.
"""
from __future__ import annotations

import datetime
import json
import os
import platform
import subprocess
import sys
from pathlib import Path
from typing import Any, Dict, Optional

MANIFEST_SCHEMA_VERSION = "edgesyncdaq.session.v2"

# Packages whose versions are useful for artifact review. Missing packages
# are recorded as None instead of failing the summary.
_TRACKED_PACKAGES = (
    "numpy",
    "opencv-python",
    "opencv-python-headless",
    "pypylon",
    "pyserial",
    "pynmea2",
    "spidev",
    "psutil",
    "linuxpy",
    "pillow",
    "streamlit",
    "plotly",
    "pandas",
    "matplotlib",
    "pytest",
)

_PROJECT_ROOT = Path(__file__).resolve().parents[3]


def _read_text(path) -> Optional[str]:
    try:
        with open(path, "r", encoding="ascii", errors="replace") as f:
            return f.read().strip()
    except OSError:
        return None


def _package_versions() -> Dict[str, Optional[str]]:
    versions: Dict[str, Optional[str]] = {}
    try:
        from importlib import metadata
    except Exception:  # pragma: no cover - very old Python
        metadata = None
    for name in _TRACKED_PACKAGES:
        value = None
        if metadata is not None:
            try:
                value = metadata.version(name)
            except Exception:
                value = None
        versions[name] = value
    # OpenCV exposes its version even when the package metadata name differs.
    if versions.get("opencv-python") is None and versions.get(
        "opencv-python-headless"
    ) is None:
        try:
            import cv2  # type: ignore

            versions["opencv"] = getattr(cv2, "__version__", None)
        except Exception:
            versions["opencv"] = None
    return versions


def _git_info() -> Dict[str, Any]:
    info: Dict[str, Any] = {
        "sha": os.environ.get("EDGESYNCDAQ_GIT_SHA"),
        "dirty": None,
        "branch": None,
    }
    git = None
    try:
        import shutil

        git = shutil.which("git")
    except Exception:
        git = None
    if not git:
        return info
    try:
        result = subprocess.run(
            [git, "rev-parse", "HEAD"],
            cwd=str(_PROJECT_ROOT),
            capture_output=True,
            text=True,
            timeout=2.0,
        )
        if result.returncode == 0:
            info["sha"] = result.stdout.strip() or info["sha"]
        result = subprocess.run(
            [git, "rev-parse", "--abbrev-ref", "HEAD"],
            cwd=str(_PROJECT_ROOT),
            capture_output=True,
            text=True,
            timeout=2.0,
        )
        if result.returncode == 0:
            info["branch"] = result.stdout.strip() or None
        result = subprocess.run(
            [git, "status", "--porcelain"],
            cwd=str(_PROJECT_ROOT),
            capture_output=True,
            text=True,
            timeout=2.0,
        )
        if result.returncode == 0:
            info["dirty"] = bool(result.stdout.strip())
    except Exception:
        pass
    return info


def _cpu_model() -> Optional[str]:
    text = _read_text("/proc/cpuinfo")
    if not text:
        return platform.processor() or None
    for line in text.splitlines():
        if line.lower().startswith(("model name", "hardware", "model")):
            if ":" in line:
                return line.split(":", 1)[1].strip()
    return platform.processor() or None


def _host_info() -> Dict[str, Any]:
    uname = None
    try:
        u = os.uname()
        uname = {
            "sysname": u.sysname,
            "nodename": u.nodename,
            "release": u.release,
            "version": u.version,
            "machine": u.machine,
        }
    except Exception:
        pass
    return {
        "platform": platform.platform(),
        "system": platform.system(),
        "release": platform.release(),
        "machine": platform.machine(),
        "uname": uname,
        "cpu_model": _cpu_model(),
        "cpu_count": os.cpu_count(),
        "python": {
            "version": sys.version,
            "version_info": list(sys.version_info[:3]),
            "implementation": platform.python_implementation(),
            "executable": sys.executable,
        },
    }


def _sd_card_info() -> Dict[str, Any]:
    """Read SD card identity from Linux sysfs when available."""
    info: Dict[str, Any] = {
        "device": "mmcblk0",
        "model": None,
        "name": None,
        "manfid": None,
        "oemid": None,
        "serial": None,
        "date": None,
        "fwrev": None,
        "hwrev": None,
    }
    base = Path("/sys/block/mmcblk0/device")
    if not base.is_dir():
        return info
    for key in ("name", "manfid", "oemid", "serial", "date", "fwrev", "hwrev"):
        value = _read_text(base / key)
        if value is not None:
            info[key] = value
    info["model"] = info["name"]
    return info


def _temperature_block(summary: Dict[str, Any]) -> Dict[str, Any]:
    temp = summary.get("temperature", {}) if isinstance(summary, dict) else {}
    ambient = os.environ.get("EDGESYNCDAQ_AMBIENT_C")
    ambient_value = None
    if ambient is not None:
        try:
            ambient_value = float(ambient)
        except ValueError:
            ambient_value = None
    return {
        "ambient_c": ambient_value,
        "soc_start_c": temp.get("start"),
        "soc_end_c": temp.get("end"),
        "soc_avg_c": temp.get("avg"),
    }


def build_session_manifest(
    config: Optional[Dict[str, Any]] = None,
    hardware: Optional[Dict[str, Any]] = None,
    preflight: Optional[Dict[str, Any]] = None,
    summary: Optional[Dict[str, Any]] = None,
    data_dir: Optional[str] = None,
    dry_run: bool = False,
    extra: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    r"""Build the JSON-serializable run manifest dictionary.

    Args:
        config: Full collector configuration snapshot.
        hardware: Hardware identity data gathered from the handlers.
        preflight: Result of the connectivity preflight check, or ``None``.
        summary: The partially built ``record_summary`` dictionary.
        data_dir: Session output folder.
        dry_run: ``True`` when no payload files were written.
        extra: Optional extra top-level fields.

    Returns:
        dict: Manifest ready to store under ``summary["manifest"]``.
    """
    summary = summary or {}
    try:
        from .._version import __version__ as package_version
    except Exception:
        package_version = None
    manifest: Dict[str, Any] = {
        "schema_version": MANIFEST_SCHEMA_VERSION,
        "created_at_utc": datetime.datetime.now(
            datetime.timezone.utc
        ).isoformat(),
        "dry_run": bool(dry_run),
        "data_dir": str(data_dir) if data_dir is not None else None,
        "software": {
            "edgesyncdaq_version": package_version,
            "git": _git_info(),
            "packages": _package_versions(),
        },
        "host": _host_info(),
        "storage": {
            "sd_card": _sd_card_info(),
        },
        "config": config if isinstance(config, dict) else {},
        "hardware": hardware if isinstance(hardware, dict) else {},
        "preflight": preflight,
        "temperature": _temperature_block(summary),
    }
    if extra:
        manifest.update(extra)
    # Guarantee the manifest is JSON serializable.
    return json.loads(json.dumps(manifest, default=str))
