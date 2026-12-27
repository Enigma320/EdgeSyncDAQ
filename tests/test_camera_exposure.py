"""Unit tests for the Basler auto-exposure path.

No camera hardware is used. Nodes and the camera are small stand-ins.
"""

import queue
import threading
import time

import numpy as np

from edgesyncdaq.core.hardware.camera_handler import CameraHandler


class FakeAutoNode:
    def __init__(self, value="Off", fail_set=False):
        self.value = value
        self.fail_set = fail_set
        self.set_values = []
        self.get_value = value

    def GetValue(self):
        return self.get_value

    def SetValue(self, value):
        self.set_values.append(value)
        if self.fail_set:
            raise RuntimeError("USB control transfer failed")
        self.value = value
        self.get_value = value


class FakeExposureNode:
    def __init__(self, value=1000.0, minimum=100.0, maximum=100000.0,
                 writable=True, delay=0.0):
        self.value = value
        self.minimum = minimum
        self.maximum = maximum
        self.writable = writable
        self.delay = delay
        self.set_event = threading.Event()
        self.set_values = []

    def IsWritable(self):
        return self.writable

    def GetValue(self):
        return self.value

    def GetMin(self):
        return self.minimum

    def GetMax(self):
        return self.maximum

    def SetValue(self, value):
        if self.delay:
            time.sleep(self.delay)
        self.set_values.append(value)
        self.value = value
        self.set_event.set()


class FakeCamera:
    def __init__(self, fail_auto=True, set_delay=0.0):
        self.ExposureAuto = FakeAutoNode(fail_set=fail_auto)
        self.ExposureTime = FakeExposureNode(delay=set_delay)
        self.closed = False
        self.grabbing_stopped = False

    def StopGrabbing(self):
        self.grabbing_stopped = True

    def Close(self):
        self.closed = True


def make_exposure_handler(fail_auto=True, set_delay=0.0, interval=1):
    h = object.__new__(CameraHandler)
    h.exposure_interval = interval
    h.target_brightness = 80
    h.exposure_tolerance = 10
    h.max_exposure_change = 2.0
    h.exposure_frame_count = 0
    h.brightness_values = []
    h.enable_auto_exposure = True
    h.enable_software_auto_exposure = True
    h.hardware_auto_exposure = False
    h.software_auto_exposure_active = False
    h._exposure_queue = queue.Queue(maxsize=1)
    h._exposure_stop = threading.Event()
    h._exposure_worker = None
    h.camera = FakeCamera(fail_auto=fail_auto, set_delay=set_delay)
    return h


def test_hardware_auto_exposure_failure_uses_software_fallback():
    h = make_exposure_handler(fail_auto=True)
    h.enable_auto_exposure = True

    h._configure_auto_exposure()

    assert h.hardware_auto_exposure is False
    assert h.software_auto_exposure_active is True


def test_disabled_auto_exposure_turns_persisted_register_off():
    h = make_exposure_handler(fail_auto=False)
    h.enable_auto_exposure = False
    # Simulate a register left on by a previous session.
    h.camera.ExposureAuto.value = "Continuous"
    h.camera.ExposureAuto.get_value = "Continuous"

    h._configure_auto_exposure()

    assert h.camera.ExposureAuto.set_values == ["Off"]
    assert h.camera.ExposureAuto.GetValue() == "Off"
    assert h.hardware_auto_exposure is False
    assert h.software_auto_exposure_active is False


def test_hardware_auto_exposure_success_skips_software():
    h = make_exposure_handler(fail_auto=False)

    h._configure_auto_exposure()

    assert h.hardware_auto_exposure is True
    assert h.software_auto_exposure_active is False


def test_hardware_failure_with_software_disabled_keeps_it_off():
    h = make_exposure_handler(fail_auto=True)
    h.enable_software_auto_exposure = False

    h._configure_auto_exposure()

    assert h.hardware_auto_exposure is False
    assert h.software_auto_exposure_active is False


def test_roi_is_subsampled_before_brightness_mean():
    h = make_exposure_handler(interval=10)
    frame = np.zeros((8, 8), dtype=np.uint8)
    # Central ROI rows/cols 2..5. The 4x subsample keeps only frame[2, 2].
    frame[2, 2] = 200
    frame[3, 3] = 255

    h.control_exposure(frame)

    assert h.brightness_values == [200.0]


def test_disabled_software_computation_does_no_work():
    h = make_exposure_handler(interval=1)
    h.enable_software_auto_exposure = False
    frame = np.full((16, 16), 20, dtype=np.uint8)

    h.control_exposure(frame)

    assert h.exposure_frame_count == 0
    assert h.brightness_values == []
    assert h._exposure_queue.empty()
    assert h._exposure_worker is None
    assert h.camera.ExposureTime.set_values == []


def test_hardware_auto_exposure_skips_software_computation():
    h = make_exposure_handler(interval=1)
    h.hardware_auto_exposure = True
    frame = np.full((16, 16), 20, dtype=np.uint8)

    h.control_exposure(frame)

    assert h.exposure_frame_count == 0
    assert h.brightness_values == []


def test_exposure_write_runs_off_the_grab_thread():
    h = make_exposure_handler(set_delay=0.2, interval=1)
    frame = np.full((16, 16), 40, dtype=np.uint8)

    start = time.perf_counter()
    h.control_exposure(frame)
    elapsed = time.perf_counter() - start

    # The grab-thread call must not wait for the slow USB write.
    assert elapsed < 0.1
    assert h.camera.ExposureTime.set_event.wait(1.0)
    assert h.camera.ExposureTime.set_values == [2000.0]
    assert h.camera.ExposureAuto.GetValue() == "Off"

    h.close()
    assert h.camera.closed is True
