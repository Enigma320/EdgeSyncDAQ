r"""Shared protocol for hardware handlers."""
from __future__ import annotations

from typing import Protocol, runtime_checkable


@runtime_checkable
class HardwareHandler(Protocol):
    r"""Common interface for camera, sensor, GPS, and board handlers.

    Handlers expose :meth:`close` and can be used as context managers.
    """

    def close(self) -> None:
        r"""Release the hardware handle; calls must be safe to repeat.

        Returns:
            None: This method returns no value.
        """
        ...

    def __enter__(self) -> "HardwareHandler":
        ...

    def __exit__(self, exc_type, exc, tb) -> bool | None:
        ...
