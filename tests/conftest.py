"""Shared setup for the unit tests.

Some modules of edgesyncdaq import hardware libraries. These libraries do not
exist on a development PC, but the logic under test does not call them. This
file adds a small stand-in module for each missing library, so the tests can
run on a PC. On the Raspberry Pi the real libraries are used.
"""

import importlib
import sys
import types
from pathlib import Path

_ROOT = Path(__file__).resolve().parents[1]
for _path in (_ROOT, _ROOT / "src", _ROOT / "scripts"):
    if str(_path) not in sys.path:
        sys.path.insert(0, str(_path))


def _install_stub(name):
    """Add an empty module called ``name`` if the real one is not available."""
    try:
        importlib.import_module(name)
        return
    except Exception:
        pass
    module = types.ModuleType(name)
    module.__doc__ = f"Stand-in for the missing package {name!r} during tests."
    sys.modules[name] = module


for _name in ("cv2", "spidev", "serial", "pynmea2", "linuxpy"):
    _install_stub(_name)


# The cv2 stub needs the JPEG encode call used by DataWriter._save_frame.
_cv2 = sys.modules["cv2"]
if not hasattr(_cv2, "imencode"):
    import io as _io

    import numpy as _np
    from PIL import Image as _Image

    _cv2.IMWRITE_JPEG_QUALITY = 1
    _cv2.IMWRITE_PNG_COMPRESSION = 16
    _cv2.IMREAD_UNCHANGED = -1
    _cv2.NORM_MINMAX = 32
    _cv2.COLORMAP_INFERNO = 20
    _cv2.WINDOW_NORMAL = 0

    def _imencode(ext, img, params=None):
        arr = _np.asarray(img)
        if str(ext).lower().endswith(".png"):
            buf = _io.BytesIO()
            _Image.fromarray(arr).save(buf, format="PNG")
            return True, _np.frombuffer(buf.getvalue(), dtype=_np.uint8)
        if arr.ndim == 3 and arr.shape[2] == 3:
            arr = arr[..., ::-1]
        quality = 95
        if params and len(params) >= 2:
            quality = int(params[1])
        buf = _io.BytesIO()
        _Image.fromarray(arr).save(buf, format="JPEG", quality=quality)
        return True, _np.frombuffer(buf.getvalue(), dtype=_np.uint8)

    _cv2.imencode = _imencode

if not hasattr(_cv2, "error"):
    class _Cv2Error(Exception):
        pass

    _cv2.error = _Cv2Error

if not hasattr(_cv2, "imread"):
    def _imread(path, flags=None):
        try:
            with _Image.open(path) as image_obj:
                arr = _np.array(image_obj)
        except Exception:
            return None
        if arr.ndim == 3:
            arr = arr[..., ::-1]
        return _np.ascontiguousarray(arr)

    _cv2.imread = _imread

# linuxpy.video.device is imported by the optional V4L2 thermal backend.
# The frame decoder tests do not open a device, so empty stand-ins are enough.
try:
    importlib.import_module("linuxpy.video.device")
except Exception:
    _linuxpy = types.ModuleType("linuxpy")
    _linuxpy_video = types.ModuleType("linuxpy.video")
    _linuxpy_device = types.ModuleType("linuxpy.video.device")

    class _Placeholder:
        pass

    _linuxpy_device.Device = _Placeholder
    _linuxpy_device.VideoCapture = _Placeholder
    _linuxpy_device.BufferType = _Placeholder
    _linuxpy_video.device = _linuxpy_device
    _linuxpy.video = _linuxpy_video
    sys.modules["linuxpy"] = _linuxpy
    sys.modules["linuxpy.video"] = _linuxpy_video
    sys.modules["linuxpy.video.device"] = _linuxpy_device

# "from pypylon import pylon" needs a module attribute, not only a module name.
if "pypylon" not in sys.modules:
    try:
        importlib.import_module("pypylon")
    except Exception:
        _pypylon = types.ModuleType("pypylon")
        _pylon = types.ModuleType("pypylon.pylon")
        _pypylon.pylon = _pylon
        sys.modules["pypylon"] = _pypylon
        sys.modules["pypylon.pylon"] = _pylon
