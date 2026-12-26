r"""Core orchestration, persistence, diagnostics, and IPC for EdgeSyncDAQ."""
from __future__ import annotations

from .data_collector import DataCollector
from .state_manager import StateManager


__all__  = [
    "DataCollector",
    "StateManager",
]
