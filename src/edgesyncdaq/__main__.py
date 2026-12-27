r"""Run the ``python -m edgesyncdaq`` command-line entry point."""
from __future__ import annotations

from .verify import main

if __name__ == "__main__":
    raise SystemExit(main())
