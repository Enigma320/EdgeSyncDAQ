"""Unit tests for optional CPU affinity and thread priority."""

from unittest import mock

from edgesyncdaq.core import data_collector as dc_module
from edgesyncdaq.core.data_collector import DataCollector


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
