r"""Sphinx configuration for the EdgeSyncDAQ API documentation."""

import pathlib
import sys

_ROOT = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(_ROOT / "src"))

_version_ns = {}
exec(
    (_ROOT / "src" / "edgesyncdaq" / "_version.py").read_text(encoding="utf-8"),
    _version_ns,
)

project = "EdgeSyncDAQ"
copyright = "2026, EdgeSyncDAQ contributors"
author = "EdgeSyncDAQ contributors"
release = _version_ns["__version__"]
version = ".".join(release.split(".")[:2])

extensions = [
    "sphinx.ext.autodoc",
    "sphinx.ext.napoleon",
    "sphinx.ext.viewcode",
]

autodoc_member_order = "bysource"
autodoc_typehints = "description"

# Hardware and OS-specific modules are not available on a documentation
# build machine. Sphinx replaces them with stand-in modules.
autodoc_mock_imports = [
    "cv2",
    "fcntl",
    "linuxpy",
    "psutil",
    "pynmea2",
    "pypylon",
    "serial",
    "spidev",
]

# Docstrings use the PyTorch Google style, parsed by Napoleon.
napoleon_google_docstring = True
napoleon_numpy_docstring = False
napoleon_include_init_with_doc = True
napoleon_include_special_with_doc = True
napoleon_use_param = True
napoleon_use_rtype = True
napoleon_preprocess_types = True

exclude_patterns = ["_build", "Thumbs.db", ".DS_Store"]

html_theme = "alabaster"
html_static_path = []
