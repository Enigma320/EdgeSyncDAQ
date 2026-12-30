"""Unit tests for optional CPU affinity and thread priority."""

import os
import threading
from unittest import mock

import pytest

from edgesyncdaq.core import data_collector as dc_module
from edgesyncdaq.core.config import (
    CPU_SCHEDULING_HANDLERS,
    build_cpu_scheduling_preset,
)
from edgesyncdaq.core.data_collector import DataCollector
from edgesyncdaq.utils.common import apply_current_thread_scheduling


def make_collector(pin_threads=True):
    collector = object.__new__(DataCollector)
    collector.pin_threads = pin_threads
    collector.acquisition_cores = (0, 1)
    collector.frame_saver_cores = (2, 3)
    collector.elevate_imu_priority = True
    return collector


@mock.patch.object(dc_module, "elevate_current_thread_priority")
@mock.patch.object(dc_module, "set_current_thread_affinity")
def test_acquisition_threads_are_pinned_and_elevated(mock_aff, mock_prio):
    collector = make_collector(pin_threads=True)
    target = mock.Mock(return_value="done")

    for name in ("imu_fifo", "basler_loop", "lwir_loop"):
        mock_aff.reset_mock()
        mock_prio.reset_mock()
        assert collector._thread_entry(name, target, 7) == "done"
        mock_aff.assert_called_once_with((0, 1))
        mock_prio.assert_called_once_with()
        target.assert_called_with(7)


@mock.patch.object(dc_module, "elevate_current_thread_priority")
@mock.patch.object(dc_module, "set_current_thread_affinity")
def test_saver_threads_are_confined_without_priority_change(
    mock_aff, mock_prio
):
    collector = make_collector(pin_threads=True)
    target = mock.Mock()

    for name in ("dsaver_frame_0", "dsaver_frame_1", "dsaver_sensor"):
        mock_aff.reset_mock()
        mock_prio.reset_mock()
        collector._thread_entry(name, target)
        mock_aff.assert_called_once_with((2, 3))
        mock_prio.assert_not_called()


@mock.patch.object(dc_module, "elevate_current_thread_priority")
@mock.patch.object(dc_module, "set_current_thread_affinity")
def test_other_threads_are_not_pinned(mock_aff, mock_prio):
    collector = make_collector(pin_threads=True)

    collector._thread_entry("mag_loop", mock.Mock())

    mock_aff.assert_not_called()
    mock_prio.assert_not_called()


@mock.patch.object(dc_module, "elevate_current_thread_priority")
@mock.patch.object(dc_module, "set_current_thread_affinity")
def test_pin_threads_false_uses_default_cfs(mock_aff, mock_prio):
    collector = make_collector(pin_threads=False)
    target = mock.Mock(return_value=42)

    for name in ("imu_fifo", "basler_loop", "lwir_loop",
                 "dsaver_frame_0", "dsaver_sensor"):
        assert collector._thread_entry(name, target) == 42

    mock_aff.assert_not_called()
    mock_prio.assert_not_called()
    assert collector._cpu_scheduling_metadata() == {
        "mode": "default_cfs",
        "pin_threads": False,
        "acquisition_cores": [],
        "frame_saver_cores": [],
        "elevate_priority": False,
    }


def test_cpu_scheduling_metadata_for_core_isolated_mode():
    collector = make_collector(pin_threads=True)

    assert collector._cpu_scheduling_metadata() == {
        "mode": "core_isolated",
        "pin_threads": True,
        "acquisition_cores": [0, 1],
        "frame_saver_cores": [2, 3],
        "elevate_priority": True,
    }


def test_spawn_threads_wraps_targets_with_affinity_entry():
    collector = make_collector(pin_threads=True)
    collector.enable_basler_cam = True
    collector.enable_thermal_cam = False
    collector.enable_imu = True
    collector.enable_mag = False
    collector.enable_bmp = False
    collector.enable_gps = False
    collector.board = None
    collector.sensor_q = object()
    collector.frame_q = object()
    collector.background_save_mode = "enabled"
    collector.num_frame_saver_threads = 2
    collector.stop_event = object()
    collector.writer = mock.Mock()

    created = []

    class DummyThread:
        def __init__(self, **kwargs):
            self.kwargs = kwargs
            self.name = kwargs.get("name")
            self.started = False
            created.append(self)

        def start(self):
            self.started = True

    with mock.patch.object(dc_module.threading, "Thread", DummyThread):
        collector._spawn_threads()

    names = [t.name for t in created]
    assert names == [
        "basler_loop",
        "imu_fifo",
        "dsaver_sensor",
        "dsaver_frame_0",
        "dsaver_frame_1",
    ]
    for t in created:
        assert t.kwargs["target"] == collector._thread_entry
        assert t.kwargs["args"][0] == t.name
        assert t.kwargs["daemon"] is True
        assert t.started is True


def test_cpu_scheduling_presets_are_not_noops():
    presets = {
        name: build_cpu_scheduling_preset(name).to_dict()["handlers"]
        for name in ("unpinned", "subsystem", "hybrid_recommended", "pipeline")
    }
    for handlers in presets.values():
        assert tuple(handlers.keys()) == CPU_SCHEDULING_HANDLERS
        assert len(handlers) == 12
    assert presets["unpinned"]["imu"]["cores"] == [0, 1, 2, 3]
    assert presets["hybrid_recommended"]["imu"]["cores"] == [1]
    assert presets["hybrid_recommended"]["basler_grab"]["cores"] == [2]
    assert presets["pipeline"]["basler_grab"]["cores"] == [1]
    assert presets["subsystem"]["basler_encode"]["cores"] == [2]
    assert presets["hybrid_recommended"]["basler_encode"]["cores"] == [3]
    assert presets["hybrid_recommended"] != presets["subsystem"]
    assert presets["subsystem"] != presets["pipeline"]
    assert presets["unpinned"] != presets["hybrid_recommended"]


@pytest.mark.skipif(
    not hasattr(os, "sched_getaffinity"),
    reason="Linux CPU affinity API is not available",
)
def test_effective_affinity_masks_match_presets():
    available = set(os.sched_getaffinity(0))
    if not {0, 1, 2, 3}.issubset(available):
        pytest.skip("CPU cores 0..3 are not available on this host")

    def _run(affinity):
        outcome = {}

        def _worker():
            outcome["applied"] = apply_current_thread_scheduling(
                affinity.cores, affinity.policy, affinity.priority
            )
            outcome["mask"] = sorted(os.sched_getaffinity(0))

        thread = threading.Thread(target=_worker)
        thread.start()
        thread.join(timeout=5.0)
        assert not thread.is_alive()
        return outcome

    seen = {}
    for preset in ("unpinned", "subsystem", "hybrid_recommended", "pipeline"):
        config = build_cpu_scheduling_preset(preset)
        seen[preset] = {}
        for handler in ("imu", "basler_grab", "basler_encode", "sensor_writer"):
            affinity = config.handlers[handler]
            outcome = _run(affinity)
            assert outcome["mask"] == sorted(affinity.cores)
            seen[preset][handler] = tuple(outcome["mask"])
    assert seen["unpinned"]["imu"] == (0, 1, 2, 3)
    assert len(seen["unpinned"]["imu"]) > 1
    assert seen["hybrid_recommended"]["imu"] == (1,)
    assert seen["hybrid_recommended"]["basler_grab"] == (2,)
    assert seen["pipeline"]["basler_grab"] == (1,)
    assert seen["subsystem"]["basler_encode"] == (2,)
    assert seen["hybrid_recommended"]["basler_encode"] == (3,)
    assert seen["hybrid_recommended"] != seen["subsystem"]
    assert seen["subsystem"] != seen["pipeline"]
