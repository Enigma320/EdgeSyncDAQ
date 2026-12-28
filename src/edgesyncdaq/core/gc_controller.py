r"""Garbage-collector pause control and pause-event recording.

The controller installs a ``gc.callbacks`` hook that stores pause windows in
memory only. The events are written once at shutdown, so logging never does
disk I/O during acquisition.
"""
from __future__ import annotations

import csv
import gc
import logging
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from ..utils.common import TimeKeeper

logger = logging.getLogger(__name__)

GC_MODES = ("default", "tuned", "freeze_only", "freeze_disable")


class GCController:
    r"""Control Python GC policy and record pause events.

    Modes:
        ``default``: keep interpreter GC settings, record events.
        ``tuned``: apply ``thresholds`` and record events.
        ``freeze_only``: collect and freeze import objects, keep GC on.
        ``freeze_disable``: collect, freeze, and disable cyclic GC.

    Args:
        mode (str, optional): Mode name from :data:`GC_MODES`.
            Default: ``"default"``.
        thresholds (tuple[int, int, int], optional): GC generation thresholds.
            Default: ``(700, 10, 10)``.
        log_events (bool, optional): Keep a list of GC pause events.
            Default: ``True``.

    Raises:
        ValueError: If ``mode`` is unknown or ``thresholds`` does not have
        three values.
    """

    def __init__(
        self,
        mode: str = "default",
        thresholds: Tuple[int, int, int] = (700, 10, 10),
        log_events: bool = True,
    ) -> None:
        r"""Initialize the GC policy controller (see class docstring)."""
        self.mode = str(mode or "default").lower()
        if self.mode not in GC_MODES:
            raise ValueError(f"Unknown gc_mode: {mode}")
        self.thresholds = tuple(int(v) for v in thresholds)
        if len(self.thresholds) != 3:
            raise ValueError("gc_thresholds must have three values")
        self.log_events = bool(log_events)
        self.events: List[Dict[str, int]] = []
        self._active = False
        self._callback_installed = False
        self._current_start_ns: Optional[int] = None
        self._current_generation = 0
        self._original_thresholds = gc.get_threshold()
        self._original_enabled = gc.isenabled()

    def _callback(self, phase: str, info: Dict[str, Any]) -> None:
        if not self._active:
            return
        ts_ns = TimeKeeper.get_time_ns()
        if phase == "start":
            self._current_start_ns = ts_ns
            self._current_generation = int(info.get("generation", 0) or 0)
            return
        if phase != "stop":
            return
        start_ns = self._current_start_ns
        if start_ns is None:
            return
        self._current_start_ns = None
        self.events.append({
            "start_ns": int(start_ns),
            "stop_ns": int(ts_ns),
            "duration_ns": int(max(0, ts_ns - start_ns)),
            "generation": int(self._current_generation),
            "collected": int(info.get("collected", 0) or 0),
            "uncollectable": int(info.get("uncollectable", 0) or 0),
        })

    def start(self) -> "GCController":
        r"""Apply the selected GC policy and start recording pauses.

        Returns:
            GCController: This controller instance.
        """
        if self._active:
            return self
        self._original_thresholds = gc.get_threshold()
        self._original_enabled = gc.isenabled()
        self._current_start_ns = None
        if self.log_events and self._callback not in gc.callbacks:
            gc.callbacks.append(self._callback)
            self._callback_installed = True
        if self.mode == "tuned":
            gc.set_threshold(*self.thresholds)
        elif self.mode in ("freeze_only", "freeze_disable"):
            # Move imported libraries and driver objects into the permanent
            # generation before acquisition starts.
            gc.collect()
            gc.freeze()
        if self.mode == "freeze_disable":
            gc.disable()
        self._active = True
        return self

    def finish(self) -> Dict[str, Any]:
        r"""Stop logging, restore GC settings, and return pause statistics.

        Returns:
            dict[str, Any]: Pause statistics from :meth:`get_stats`.
        """
        if self._active and self._callback_installed:
            try:
                gc.callbacks.remove(self._callback)
            except ValueError:
                pass
            self._callback_installed = False
        if self.mode in ("freeze_disable",):
            if self._original_enabled:
                gc.enable()
            else:
                gc.disable()
        if self.mode in ("freeze_only", "freeze_disable"):
            try:
                gc.unfreeze()
            except Exception:
                pass
        if self.mode in ("tuned", "freeze_only", "freeze_disable"):
            try:
                gc.set_threshold(*self._original_thresholds)
            except Exception:
                pass
        if self.mode != "default" or self._active:
            # Final collection after persistence queues drain.
            gc.collect()
        self._active = False
        return self.get_stats()

    def get_stats(self) -> Dict[str, Any]:
        r"""Return pause counts, durations, and recorded events.

        Returns:
            dict[str, Any]: Counts, durations in ``ns`` and ``ms``, and events.
        """
        durations = [event["duration_ns"] for event in self.events]
        return {
            "mode": self.mode,
            "thresholds": list(self.thresholds),
            "log_gc_events": self.log_events,
            "pause_count": len(durations),
            "total_pause_ns": int(sum(durations)),
            "total_pause_ms": sum(durations) / 1e6,
            "max_pause_ns": int(max(durations)) if durations else 0,
            "max_pause_ms": (max(durations) / 1e6) if durations else 0.0,
            "p99_pause_ns": _percentile(durations, 99),
            "events": list(self.events) if self.log_events else [],
        }

    def write_events_csv(self, path: str | Path) -> bool:
        r"""Write recorded GC pause events to CSV.

        Args:
            path (str | pathlib.Path): Output CSV file path.

        Returns:
            bool: ``True`` on success, otherwise ``False``.
        """
        if not self.log_events:
            return False
        path = Path(path)
        try:
            with path.open("w", newline="", encoding="utf-8") as handle:
                fields = [
                    "start_ns", "stop_ns", "duration_ns",
                    "generation", "collected", "uncollectable",
                ]
                writer = csv.DictWriter(handle, fieldnames=fields)
                writer.writeheader()
                for event in self.events:
                    writer.writerow(event)
            return True
        except OSError as exc:
            logger.warning("[GCController] Could not write %s: %s", path, exc)
            return False


def _percentile(values, pct):
    if not values:
        return 0
    ordered = sorted(values)
    rank = (pct / 100.0) * (len(ordered) - 1)
    lo = int(rank)
    hi = min(len(ordered) - 1, lo + 1)
    return int(ordered[lo] + (ordered[hi] - ordered[lo]) * (rank - lo))
