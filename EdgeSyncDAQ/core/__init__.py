r"""Core orchestration, persistence, diagnostics, and IPC for EdgeSyncDAQ."""

from .data_collector import DataCollector
from .state_manager import StateManager


__all__  = [
    "DataCollector",
    "StateManager",
]
