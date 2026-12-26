r"""File-based IPC state store shared by the daemon and the Streamlit UI."""

# state_manager.py
import json
import os
import time
from pathlib import Path
from ..utils.file_lock import write_json_file, read_json_file

__all__ = ["StateManager"]


class StateManager:
    r"""Read and write daemon state, PID, config, history, and commands.

    All files live under ``state_dir``. State, PID, and config files use
    atomic JSON writes. Commands are queued as separate files in the
    ``commands`` subfolder.

    Args:
        state_dir (str | os.PathLike, optional): Folder for the IPC files.
            Default: ``"state"``.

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
    def __init__(self, state_dir="state"):
        self.state_dir = Path(state_dir)
        self.state_dir.mkdir(exist_ok=True)

        self.state_file = self.state_dir / "collector_state.json"
        self.pid_file = self.state_dir / "collector_pid.txt"
        self.config_file = self.state_dir / "collector_settings.json"
        self.history_file = self.state_dir / "run_history.json"
        self.commands_dir = self.state_dir / "commands"

        self.commands_dir.mkdir(exist_ok=True)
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
        state_data['last_update'] = time.time()

        return write_json_file(self.state_file, state_data)

    def load_state(self):
        r"""Load the daemon state.

        Returns:
            dict: Saved state, or the default idle state when no valid state
            file exists.
        """
        default = self._get_default_state()
        return read_json_file(self.state_file, default)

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
        return data.get("pid") if data else None

    def clear_pid(self):
        r"""Delete the PID file when it exists."""
        if self.pid_file.exists():
            try:
                self.pid_file.unlink()
            except Exception as e:
                print(f"⚠️ Could not delete PID file: {e}")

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
        return read_json_file(self.config_file)

    # ============ HISTORY ============
    def add_to_history(self, run_record):
        r"""Append a run record and keep only the last 50 records.

        Args:
            run_record (dict): Metadata of a completed run.
        """
        history = self.load_history()
        history.append(run_record)
        history = history[-50:]  # Keep last 50
        write_json_file(self.history_file, history)

    def load_history(self):
        r"""Load the saved run history.

        Returns:
            list[dict]: Saved run records, or an empty list.
        """
        return read_json_file(self.history_file, [])

    # ============ COMMANDS ============
    def save_command(self, command_type, params=None):
        r"""Write a command file for the daemon to process.

        Args:
            command_type (str): Command name, for example ``"start"`` or
                ``"stop"``.
            params (dict, optional): Command arguments. Default: ``None``.
        """
        cmd_file = self.commands_dir / f"cmd_{int(time.time()*1000)}.json"
        cmd_data = {
            'type': command_type,
            'params': params or {},
            'timestamp': time.time()
        }
        write_json_file(cmd_file, cmd_data)

    def get_pending_commands(self):
        r"""Return all queued commands and delete their files.

        Commands are read in file modification-time order, so the daemon
        handles them in the order the UI saved them.

        Returns:
            list[dict]: Pending command dictionaries.
        """
        commands = []
        cmd_files = sorted(self.commands_dir.glob("cmd_*.json"), key=lambda x: x.stat().st_mtime)

        for cmd_file in cmd_files:
            try:
                data = read_json_file(cmd_file)
                if data:
                    commands.append(data)
                cmd_file.unlink()
            except Exception as e:
                print(f"Error processing {cmd_file}: {e}")
                try:
                    cmd_file.unlink()
                except:
                    pass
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
