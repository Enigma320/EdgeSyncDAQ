# state_manager.py
import json
import os
import time
from pathlib import Path
from ..utils.file_lock import write_json_file, read_json_file

__all__ = ["StateManager"]


class StateManager:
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
    # def save_state(self, state_data):
    #     state_data['last_update'] = time.time()
    #     write_json_file(self.state_file, state_data)
    def save_state(self, state_data):
        state_data['last_update'] = time.time()

        return write_json_file(self.state_file, state_data)
    def load_state(self):
        default = self._get_default_state()
        return read_json_file(self.state_file, default)

    # ============ PID ============
    def save_pid(self, pid):
        write_json_file(self.pid_file, {"pid": pid})

    def load_pid(self):
        data = read_json_file(self.pid_file)
        return data.get("pid") if data else None

    def clear_pid(self):
        if self.pid_file.exists():
            try:
                self.pid_file.unlink()
            except Exception as e:
                print(f"⚠️ Could not delete PID file: {e}")

    # ============ CONFIG ============
    def save_config(self, config):
        write_json_file(self.config_file, config)

    def load_config(self):
        return read_json_file(self.config_file)

    # ============ HISTORY ============
    def add_to_history(self, run_record):
        history = self.load_history()
        history.append(run_record)
        history = history[-50:]  # Keep last 50
        write_json_file(self.history_file, history)

    def load_history(self):
        return read_json_file(self.history_file, [])

    # ============ COMMANDS ============
    def save_command(self, command_type, params=None):
        cmd_file = self.commands_dir / f"cmd_{int(time.time()*1000)}.json"
        cmd_data = {
            'type': command_type,
            'params': params or {},
            'timestamp': time.time()
        }
        write_json_file(cmd_file, cmd_data)

    def get_pending_commands(self):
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