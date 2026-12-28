r"""Structured JSON logging helpers for session diagnostics.

The module provides a JSON formatter, a global session identifier, and a
small helper to attach an event type and extra fields to log records.
Existing ``logger.info()`` and ``logger.warning()`` calls keep working and
use the default event type ``"log"``.

The session identifier is process-wide because worker threads emit the
same recording logs. Set it with :func:`set_log_session_id` when a session
starts. Clear it with ``set_log_session_id(None)`` when no session is active.
"""
from __future__ import annotations

import datetime
import json
import logging
import sys
import threading
from typing import Any, Dict, Iterable, Optional

__all__ = [
    "JsonLogFormatter",
    "configure_json_logging",
    "get_log_session_id",
    "log_event",
    "set_log_session_id",
]

_SESSION_LOCK = threading.Lock()
_SESSION_ID: Optional[str] = None


def set_log_session_id(session_id: Optional[Any]) -> Optional[str]:
    r"""Set the session identifier written into JSON log lines.

    Args:
        session_id (Any | None): Session identifier. ``None`` clears it.

    Returns:
        str | None: The previous session identifier.

    Side effects:
        Changes the process-wide value read by :class:`JsonLogFormatter`.
    """
    global _SESSION_ID
    with _SESSION_LOCK:
        previous = _SESSION_ID
        _SESSION_ID = None if session_id is None else str(session_id)
        return previous


def get_log_session_id() -> Optional[str]:
    r"""Return the current process-wide session identifier, or ``None``.

    Returns:
        str | None: Active session identifier.
    """
    with _SESSION_LOCK:
        return _SESSION_ID


def log_event(
    logger: logging.Logger,
    level: int,
    event_type: str,
    message: str,
    **fields: Any,
) -> None:
    r"""Log one message with a structured event type and optional fields.

    Args:
        logger (logging.Logger): Logger that receives the record.
        level (int): Standard logging level, for example ``logging.INFO``.
        event_type (str): Short event name, for example ``"session_start"``.
        message (str): Human-readable message text.
        **fields: Extra event values. They are serialized in a ``fields``
            object in the JSON line. Values are converted to text when they
            are not JSON serializable.

    Side effects:
        Emits one log record with ``event_type`` and ``event_fields`` set.

    Returns:
        None: This function returns no value.
    """
    extra: Dict[str, Any] = {"event_type": str(event_type)}
    if fields:
        extra["event_fields"] = fields
    logger.log(level, message, extra=extra)


class JsonLogFormatter(logging.Formatter):
    r"""Format each log record as one JSON object on one line.

    The output has ``timestamp``, ``level``, ``session_id``, ``thread``,
    ``event_type``, ``logger``, and ``message`` keys. Extra event fields
    appear under ``fields``. Exception tracebacks appear under ``exception``.
    """

    def format(self, record: logging.LogRecord) -> str:
        r"""Return one JSON line for ``record``.

        Args:
            record (logging.LogRecord): Record to format.

        Returns:
            str: JSON object with the structured log fields. Timestamps use
            UTC ISO-8601 text.
        """
        created = datetime.datetime.fromtimestamp(
            record.created, tz=datetime.timezone.utc
        )
        session_id = getattr(record, "session_id", None)
        if session_id is None:
            session_id = get_log_session_id()
        payload: Dict[str, Any] = {
            "timestamp": created.isoformat(timespec="milliseconds").replace(
                "+00:00", "Z"
            ),
            "level": record.levelname,
            "session_id": session_id,
            "thread": record.threadName,
            "event_type": str(getattr(record, "event_type", None) or "log"),
            "logger": record.name,
            "message": record.getMessage(),
        }
        fields = getattr(record, "event_fields", None)
        if fields:
            payload["fields"] = fields
        if record.exc_info:
            payload["exception"] = self.formatException(record.exc_info)
        return json.dumps(payload, default=str, ensure_ascii=False)


def configure_json_logging(
    level: int = logging.INFO,
    handlers: Optional[Iterable[logging.Handler]] = None,
    replace: bool = False,
) -> logging.Logger:
    r"""Install :class:`JsonLogFormatter` on log handlers.

    Args:
        level (int, optional): Root logger level. Default: ``logging.INFO``.
        handlers (Iterable[logging.Handler] | None, optional): Handlers to
            format and add. ``None`` adds one handler on ``sys.stdout``.
        replace (bool, optional): Remove existing root handlers first.
            Default: ``False``.

    Returns:
        logging.Logger: The configured root logger.

    Side effects:
        Changes root logging handlers and their formatters.
    """
    root = logging.getLogger()
    root.setLevel(level)
    formatter = JsonLogFormatter()
    if handlers is None:
        handlers = [logging.StreamHandler(sys.stdout)]
    if replace:
        for old_handler in list(root.handlers):
            root.removeHandler(old_handler)
    for handler in handlers:
        handler.setFormatter(formatter)
        root.addHandler(handler)
    return root
