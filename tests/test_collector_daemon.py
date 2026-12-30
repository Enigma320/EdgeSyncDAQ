"""Unit tests for the daemon PID handling in collector_daemon.py.

No process or hardware is started. A small state manager stand-in keeps the
PID and state in memory.
"""

import importlib
import sys
import threading
from unittest import mock

import pytest


class FakeStateManager:
    """In-memory stand-in for StateManager."""

    def __init__(self):
        self.pid = None
        self.state = {"status": "idle"}
        self.config = None
        self.history = []

    def save_pid(self, pid):
        self.pid = pid

    def load_pid(self):
        return self.pid

    def clear_pid(self):
        self.pid = None

    def save_config(self, config):
        self.config = config

    def load_config(self):
        return self.config

    def save_state(self, state_data):
        self.state = dict(state_data)
        return True

    def load_state(self):
        return dict(self.state)

    def add_to_history(self, record):
        self.history.append(record)


@pytest.fixture
def daemon_module(tmp_path, monkeypatch):
    # The module opens collector_daemon.log in the current directory on import.
    monkeypatch.chdir(tmp_path)
    sys.modules.pop("collector_daemon", None)
    module = importlib.import_module("collector_daemon")
    yield module
    sys.modules.pop("collector_daemon", None)


def make_daemon(module, pid=4242):
    state_manager = FakeStateManager()
    state_manager.save_pid(pid)
    daemon = object.__new__(module.PersistentCollector)
    daemon.state_manager = state_manager
    daemon.collector = None
    daemon.running = False
    daemon.pid = pid
    daemon.config = {"duration": 5}
    return daemon, state_manager


def test_stop_keeps_pid_file_and_sets_idle_state(daemon_module):
    daemon, state_manager = make_daemon(daemon_module)
    daemon.collector = mock.Mock()
    daemon.running = True

    daemon.stop()

    assert state_manager.load_pid() == 4242
    assert state_manager.load_state()["status"] == "idle"
    # Manual stop must add one history record before the collector clears.
    assert len(state_manager.history) == 1
    assert state_manager.history[0]["Backend"] == "python"


def test_completion_keeps_pid_file_and_sets_completed_state(daemon_module):
    daemon, state_manager = make_daemon(daemon_module)
    collector = mock.Mock()
    collector.get_diagnostics.return_value = {}
    collector.duration = 5
    daemon.collector = collector
    daemon.running = True

    daemon._handle_completion()

    assert state_manager.load_pid() == 4242
    assert state_manager.load_state()["status"] == "completed"


def test_start_failure_keeps_pid_file(daemon_module):
    daemon, state_manager = make_daemon(daemon_module)

    with mock.patch.object(
        daemon_module, "DataCollector", side_effect=RuntimeError("no camera")
    ):
        ok = daemon.start_with_config({"duration": 1})

    assert ok is False
    assert state_manager.load_pid() == 4242
    assert state_manager.load_state()["status"] == "error"
    # Invalid config must not overwrite the last saved config.
    assert state_manager.config is None


def test_apply_cli_overrides_preserves_custom_handlers(daemon_module):
    original = {
        "cpu_scheduling": {
            "preset": "custom",
            "mlock_ram": False,
            "handlers": {
                "imu": {"cores": [2], "policy": "RR", "priority": 40}
            },
        }
    }
    updated = daemon_module.apply_cli_overrides(
        original, backend="rust", cpu_preset="custom"
    )
    assert updated["backend"] == "rust"
    assert updated["cpu_scheduling"]["preset"] == "custom"
    assert updated["cpu_scheduling"]["mlock_ram"] is False
    assert "imu" in updated["cpu_scheduling"]["handlers"]
    # The original mapping must not be changed.
    assert "backend" not in original


def test_state_fields_include_board_temperature_history_key(daemon_module):
    daemon, _ = make_daemon(daemon_module)
    collector = mock.Mock()
    collector.data_dir = "data/session"
    daemon.collector = collector

    fields = daemon._diagnostic_state_fields(
        {"board_temperature_history": [{"timestamp": 1, "temp": 42.0}]}
    )

    assert fields["board_temperature_history"] == [
        {"timestamp": 1, "temp": 42.0}
    ]
    assert not any("NOTES" in key for key in fields)


def test_signal_handler_only_requests_shutdown(daemon_module):
    daemon, state_manager = make_daemon(daemon_module)
    daemon.collector = mock.Mock()
    daemon.running = True
    daemon.shutdown_event = threading.Event()

    daemon._signal_handler(15, None)

    assert daemon.shutdown_event.is_set()
    assert daemon.collector.stop_async.call_count == 0
    assert state_manager.load_pid() == 4242
