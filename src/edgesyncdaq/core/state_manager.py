r"""File-based IPC state store shared by the daemon and the Streamlit UI."""
from __future__ import annotations

# state_manager.py
import logging
import os
import time
import uuid
from pathlib import Path

from ..utils.file_lock import file_lock, read_json_file, write_json_file

logger = logging.getLogger(__name__)

__all__ = ["StateManager"]

_PROJECT_ROOT = Path(__file__).resolve().parents[3]
_DEFAULT_STATE_DIR = Path(
    os.environ.get("EDGESYNCDAQ_HOME", _PROJECT_ROOT)
).expanduser() / "state"


class StateManager:
    r"""Read and write daemon state, PID, config, history, and commands.

    All files live under ``state_dir``. State, PID, and config files use
    atomic JSON writes. Commands are queued as separate files in the
    ``commands`` subfolder.

    Args:
        state_dir (str | os.PathLike, optional): Folder for the IPC files.
            Default: ``$EDGESYNCDAQ_HOME/state``, or ``<project>/state``
            when the variable is unset.

    Attributes:
        state_file (pathlib.Path): ``collector_state.json`` path.
        pid_file (pathlib.Path): ``collector_pid.txt`` path.
        config_file (pathlib.Path): ``collector_settings.json`` path.
        history_file (pathlib.Path): ``run_history.json`` path.
        commands_dir (pathlib.Path): Folder for queued command files.

    Example:
        >>> sm = StateManager("state")
        >>> sm.save_state({"status": "idle"})
        True
    """
    def __init__(self, state_dir=None):
        r"""Initialize state, PID, config, history, and command paths."""
        self.state_dir = Path(
            _DEFAULT_STATE_DIR if state_dir is None else state_dir
        )
        self.state_dir.mkdir(parents=True, exist_ok=True)

        self.state_file = self.state_dir / "collector_state.json"
        self.pid_file = self.state_dir / "collector_pid.txt"
        self.config_file = self.state_dir / "collector_settings.json"
        self.history_file = self.state_dir / "run_history.json"
        self.commands_dir = self.state_dir / "commands"

        self.commands_dir.mkdir(parents=True, exist_ok=True)
        # Create files if they don't exist (empty for txt/json)
        for f in (self.state_file, self.pid_file, self.config_file, self.history_file):
            if f.exists() and f.is_dir():
                raise RuntimeError(
                    f"Expected file but found directory: {f} — delete it and retry"
                )
            if not f.exists():
                f.touch()

    # ============ STATE ============
    def save_state(self, state_data):
        r"""Add an update time and write the daemon state atomically.

        Args:
            state_data (dict): State dictionary to save.

        Returns:
            bool: ``True`` if the file was written.
        """
        # Do not mutate the caller-owned dict.
        state_copy = dict(state_data)
        state_copy['last_update'] = time.time()

        # The state file is written at 1 Hz; fsync on every write causes
        # periodic ext4 journal commits during recording.
        return write_json_file(self.state_file, state_copy, fsync=False)

    def load_state(self):
        r"""Load the daemon state.

        Returns:
            dict: Saved state, or the default idle state when no valid state
            file exists.
        """
        default = self._get_default_state()
        data = read_json_file(self.state_file, default)
        return data if isinstance(data, dict) else default

    # ============ PID ============
    def save_pid(self, pid):
        r"""Save the daemon process ID.

        Args:
            pid (int): Active daemon process ID.
        """
        write_json_file(self.pid_file, {"pid": pid})

    def load_pid(self):
        r"""Load the daemon process ID.

        Returns:
            int | None: Saved process ID, or ``None``.
        """
        data = read_json_file(self.pid_file)
        if not isinstance(data, dict):
            return None
        pid = data.get("pid")
        return pid if isinstance(pid, int) and not isinstance(pid, bool) else None

    def clear_pid(self):
        r"""Delete the PID file when it exists."""
        if self.pid_file.exists():
            try:
                self.pid_file.unlink()
            except Exception as e:
                logger.warning("Could not delete PID file: %s", e)

    # ============ CONFIG ============
    def save_config(self, config):
        r"""Save the collector configuration.

        Args:
            config (dict): Collector settings.
        """
        write_json_file(self.config_file, config)

    def load_config(self):
        r"""Load the collector configuration.

        Returns:
            dict | None: Saved settings, or ``None``.
        """
        data = read_json_file(self.config_file)
        return data if isinstance(data, dict) else None

    # ============ HISTORY ============
    def add_to_history(self, run_record):
        r"""Append a run record and keep only the last 50 records.

        Args:
            run_record (dict): Metadata of a completed run.
        """
        # Hold the lock across read-modify-write so two updates do not race.
        with file_lock(self.history_file):
            history = self.load_history()
            history.append(run_record)
            history = history[-50:]  # Keep last 50
            write_json_file(self.history_file, history)

    def load_history(self):
        r"""Load the saved run history.

        Returns:
            list[dict]: Saved run records, or an empty list.
        """
        data = read_json_file(self.history_file, [])
        return data if isinstance(data, list) else []

    # ============ COMMANDS ============
    def save_command(self, command_type, params=None):
        r"""Write a command file for the daemon to process.

        Args:
            command_type (str): Command name, for example ``"start"`` or
                ``"stop"``.
            params (dict, optional): Command arguments. Default: ``None``.
        """
        command_id = uuid.uuid4().hex[:8]
        cmd_file = (
            self.commands_dir
            / f"cmd_{time.time_ns()}_{command_id}.json"
        )
        cmd_data = {
            'id': command_id,
            'type': command_type,
            'params': params or {},
            'timestamp': time.time()
        }
        write_json_file(cmd_file, cmd_data)
        return cmd_data

    def get_pending_commands(self, limit=None):
        r"""Return queued commands and delete their files.

        Commands are read in the nanosecond timestamp order stored in their
        file names, so the daemon handles them in the order the UI saved
        them even when the filesystem has coarse modification times.

        Args:
            limit (int | None, optional): Maximum number of commands to
                return and remove. ``None`` returns all commands.

        Returns:
            list[dict]: Pending command dictionaries.
        """
        commands = []

        def _order(path):
            parts = path.name.split("_")
            if len(parts) >= 3:
                try:
                    return (0, int(parts[1]), path.name)
                except ValueError:
                    pass
            try:
                return (1, path.stat().st_mtime_ns, path.name)
            except OSError:
                return (2, 0, path.name)

        processed_dir = self.commands_dir / "processed"
        try:
            processed_dir.mkdir(exist_ok=True)
        except OSError:
            processed_dir = None

        def _archive_command_file(path):
            # Keep a copy of each processed command for crash auditing.
            archived = False
            if processed_dir is not None:
                try:
                    os.replace(path, processed_dir / path.name)
                    archived = True
                except OSError as e:
                    logger.warning("Could not archive %s: %s", path, e)
            if not archived:
                try:
                    path.unlink()
                except FileNotFoundError:
                    pass
                except OSError as e:
                    logger.warning("Error removing %s: %s", path, e)
            # Keep the sidecar lock file. Deleting it while another process
            # holds the lock lets a new writer create a second lock file for
            # the same path.

        cmd_files = sorted(
            self.commands_dir.glob("cmd_*.json"), key=_order
        )

        if limit is not None:
            cmd_files = cmd_files[:max(0, int(limit))]

        for cmd_file in cmd_files:
            try:
                # Hold the command lock across read and archive, so a UI
                # writer cannot race the archive step.
                with file_lock(cmd_file):
                    data = read_json_file(cmd_file)
                    if data:
                        commands.append(data)
                    _archive_command_file(cmd_file)
            except Exception as e:
                # Keep the command file when locking or archiving fails so
                # the next poll can retry it instead of losing the command.
                logger.warning("Error processing %s: %s", cmd_file, e)

        # Bound the processed folder so command history cannot grow forever.
        if processed_dir is not None:
            try:
                archived = sorted(
                    processed_dir.glob("cmd_*.json"),
                    key=lambda p: p.stat().st_mtime_ns,
                )
                for old in archived[:-200]:
                    old.unlink(missing_ok=True)
            except OSError:
                logger.debug("Could not prune processed commands", exc_info=True)
        return commands

    def _get_default_state(self):
        r"""Return the default state of an idle daemon.

        Returns:
            dict: Dictionary with zero counters and empty histories.
        """
        return {
            "status": "idle",

            # Runtime/persistence state
            "start_time": None,
            "elapsed_time": 0.0,
            "duration": 0.0,
            "progress": 0.0,

            # Frame statistics
            "frame_m_count": 0,
            "frame_t_count": 0,
            "frames_dropped": 0,
            "frames_queue_dropped": 0,
            "data_dir": None,

            # Sensor statistics
            "sensors_dropped": 0,
            "imu_count": 0,
            "mag_count": 0,
            "bmp_count": 0,
            "gps_count": 0,
            "board_count": 0,

            # Write statistics
            "write_count": 0,

            # Rates
            "camera1_enqueue_fps": 0.0,
            "camera2_enqueue_fps": 0.0,
            "overall_enqueue_fps": 0.0,
            "frame_write_fps": 0.0,
            "imu_rate": 0.0,
            "mag_rate": 0.0,
            "bmp_rate": 0.0,

            # Queue monitoring
            "sensor_queue_size": 0,
            "frame_queue_size": 0,
            # Histories
            "board_temperature_history": [],
            "cpu_history": [],
            "frame_write_fps_history": [],
            "overall_enqueue_fps_history": [],

            # Other diagnostics
            'start_board_temperature_c': 0,
            "errors": [],
            "thread_status": {},
            "delta_m_outliers_count": 0,
            "delta_t_outliers_count": 0,

            "last_update": time.time()
        }
