r"""Streamlit control center for EdgeSyncDAQ.

The UI reads ``state/collector_settings.json`` for default values and sends
start/stop commands through state files. It never opens hardware directly;
the collector daemon owns all hardware. The Control Panel selects the
runtime backend (python, cpp, or rust), the 12-handler CPU scheduling
preset, and the deterministic HIL simulation settings.
"""
import json
import logging
import os
import subprocess
import time
from collections import deque
from pathlib import Path

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from edgesyncdaq import StateManager
from edgesyncdaq.utils.common import read_last_line_from
from edgesyncdaq.utils.connectivity_check import CheckStatus, run_connectivity_checks
from edgesyncdaq.utils.file_lock import read_json_file, write_json_file
from edgesyncdaq.utils.process_check import pid_looks_like_daemon

HOME_DIR = Path(
    os.environ.get("EDGESYNCDAQ_HOME", Path(__file__).resolve().parent)
).expanduser()
STATE_DIR = HOME_DIR / "state"
DATA_DIR = str(HOME_DIR / "data")
STARTUP_SETTINGS_FILE = STATE_DIR / "startup_settings.json"


logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

tmp = STATE_DIR
path = tmp / "collector_settings.json"

# Complete configuration schema matching DataCollector.__init__.
from edgesyncdaq import CollectorConfig

CONFIG_DEFAULTS = CollectorConfig().to_dict()
CONFIG_DEFAULTS["acquisition_cores"] = list(
    CONFIG_DEFAULTS["acquisition_cores"]
)
CONFIG_DEFAULTS["frame_saver_cores"] = list(
    CONFIG_DEFAULTS["frame_saver_cores"]
)

cfg_loaded = read_json_file(path) or {}
cfg_default = {**CONFIG_DEFAULTS, **cfg_loaded}


st.set_page_config(
    page_title="RPL Recorder Control Panel",
    page_icon="🎥",
    layout="wide",
    initial_sidebar_state="expanded"
)
# Initialize session state
if 'state_manager' not in st.session_state:
    st.session_state.state_manager = StateManager()

if 'auto_refresh' not in st.session_state:
    st.session_state.auto_refresh = True

if 'queue_history' not in st.session_state:
    st.session_state.queue_history = {'sensor': deque(maxlen=60), 'frame': deque(maxlen=60)}

if 'sensor_data_history' not in st.session_state:
    st.session_state.sensor_data_history = {
        'imu': deque(maxlen=100),      # Store last 100 IMU readings
        'bmp': deque(maxlen=100),      # Store last 100 barometer readings
        'gps': deque(maxlen=100),      # Store last 100 GPS readings
        'mag': deque(maxlen=100)       # Store last 100 magnetometer readings
    }

if 'sensor_last_stamps' not in st.session_state:
    st.session_state.sensor_last_stamps = {}

# Custom CSS
st.markdown("""
<style>
    .status-badge { padding: 8px 16px; border-radius: 20px; font-weight: bold; text-align: center; margin: 10px 0; }
    .status-running { background-color: #e8f5e8; color: #2e7d32; border: 2px solid #4caf50; }
    .status-idle { background-color: #ffebee; color: #c62828; border: 2px solid #f44336; }
    .status-completed { background-color: #e3f2fd; color: #1565c0; border: 2px solid #2196f3; }
    .status-error { background-color: #fff3e0; color: #ef6c00; border: 2px solid #ff9800; }
    .metric-card { border: 1px solid #e0e0e0; border-radius: 8px; padding: 16px; background-color: white; box-shadow: 0 2px 4px rgba(0,0,0,0.1); }
</style>
""", unsafe_allow_html=True)

###

# = 
###
st.title("🎥 RPL Recorder Control Center")
# ============ HELPER FUNCTIONS ============
def _reset_stale_collector_state():
    """Reset ``starting``/``running`` state to ``idle`` after a dead daemon."""
    try:
        state = st.session_state.state_manager.load_state()
        if isinstance(state, dict) and state.get("status") in (
            "starting", "running"
        ):
            state["status"] = "idle"
            st.session_state.state_manager.save_state(state)
    except Exception:
        logger.debug("Could not reset stale collector state", exc_info=True)


def is_collector_running():
    r"""Return ``True`` when the stored PID is a live collector daemon.

    Clears a stale PID and resets stale ``starting``/``running`` state when
    the PID was reused or the daemon has crashed.
    """
    try:
        pid = st.session_state.state_manager.load_pid()
        if not pid:
            return False
        try:
            os.kill(pid, 0)  # Check if process exists
            if not pid_looks_like_daemon(pid):
                # PID reuse: the stored PID now belongs to another process.
                st.session_state.state_manager.clear_pid()
                _reset_stale_collector_state()
                return False
            return True
        except ProcessLookupError:
            # Process doesn't exist
            st.session_state.state_manager.clear_pid()
            _reset_stale_collector_state()
            return False
        except PermissionError:
            # Process exists but belongs to another user (for example root).
            return True
        except OSError:
            return False
    except Exception as e:
        logger.error(f"Error checking if collector is running: {e}")
        return False

def _to_float(value):
    """Return value as a finite float, or None when it is not numeric."""
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    return number if number == number and abs(number) != float("inf") else None


def _as_float(value, default=0.0):
    """Return a finite float, or ``default`` for missing or bad values."""
    number = _to_float(value)
    return default if number is None else number


def _as_int(value, default=0):
    """Return an int, or ``default`` for missing or bad values."""
    number = _to_float(value)
    return int(number) if number is not None else default


def _fmt_count(value):
    """Format a count with thousands separators, or return ``N/A``."""
    number = _to_float(value)
    return f"{int(number):,}" if number is not None else "N/A"


def _record_live_sample(key, stamp, record):
    """Store one new live sample and skip repeated rows from the CSV tail."""
    history = st.session_state.sensor_data_history.get(key)
    if history is None:
        return False
    stamps = st.session_state.setdefault('sensor_last_stamps', {})
    if stamp is not None and stamps.get(key) == stamp:
        return False
    if stamp is not None:
        stamps[key] = stamp
    history.append(record)
    return True


def get_current_state():
    r"""Return the collector state dict, or the default state on error."""
    try:
        state = st.session_state.state_manager.load_state()
        if not isinstance(state, dict):
            logger.warning("State is not a dict, returning default")
            return StateManager()._get_default_state()
        return state
    except Exception as e:
        logger.error(f"Error loading state: {e}")
        return StateManager()._get_default_state()

def get_run_history():
    r"""Return the run history list, or an empty list on error."""
    try:
        history = st.session_state.state_manager.load_history()
        if not isinstance(history, list):
            logger.warning("History is not a list, resetting to empty")
            return []
        return history
    except Exception as e:
        logger.error(f"Error loading run history: {e}")
        return []

def _active_session_dir(data_dir=DATA_DIR, state=None):
    """Return the active session folder, or the newest session folder."""
    base_path = Path(data_dir)
    if not base_path.exists():
        return None
    if state is None:
        state = get_current_state()
    active = state.get('data_dir')
    if active and Path(active).is_dir():
        return Path(active)
    subdirs = [d for d in base_path.iterdir() if d.is_dir()]
    if not subdirs:
        return None
    return max(subdirs, key=lambda d: (d.stat().st_mtime, d.name))


def _wait_for_command_result(command_id, timeout_s=5.0):
    """Poll collector_state.json until the daemon acknowledges a command."""
    if not command_id:
        return None
    deadline = time.monotonic() + timeout_s
    manager = st.session_state.state_manager
    while time.monotonic() < deadline:
        state = manager.load_state()
        if isinstance(state, dict) and state.get('command_id') == command_id:
            result = state.get('command_result')
            if result:
                return result
        time.sleep(0.1)
    return None

def _set_command_feedback(level, message):
    """Persist banner feedback across the following st.rerun()."""
    st.session_state.command_feedback = {
        "level": level,
        "message": message,
    }

def send_start_command(config):
    r"""Send a start command with ``config`` and show the result banner.

    Side effects: writes a command file, polls for the daemon reply, and
    calls ``st.rerun()``.
    """
    if not is_collector_running():
        _set_command_feedback(
            "error",
            "❌ Collector daemon is not running. Start it first.",
        )
        st.rerun()
    try:
        command = st.session_state.state_manager.save_command('start', config)
        command_id = command.get('id') if command else None
        result = _wait_for_command_result(command_id)
        if result in (None, 'accepted'):
            _set_command_feedback("success", "✅ Start command sent!")
        elif result in ('started', 'running'):
            _set_command_feedback("success", "✅ Recording started!")
        elif result in ('failed', 'cancelled'):
            _set_command_feedback(
                "error", f"❌ Daemon reported: {result}"
            )
        else:
            _set_command_feedback(
                "info", f"Command status: {result}"
            )
        st.rerun()
    except Exception as e:
        _set_command_feedback("error", f"❌ Failed to send start: {e}")
        st.rerun()

def send_stop_command():
    r"""Send a stop command and show the result banner.

    Side effects: writes a command file, polls for the daemon reply, and
    calls ``st.rerun()``.
    """
    try:
        command = st.session_state.state_manager.save_command('stop')
        command_id = command.get('id') if command else None
        result = _wait_for_command_result(command_id, timeout_s=3.0)
        if result == 'stopped':
            _set_command_feedback("success", "✅ Recording stopped!")
        else:
            _set_command_feedback("success", "✅ Stop command sent!")
        st.rerun()
    except Exception as e:
        _set_command_feedback("error", f"❌ Failed to send stop: {e}")
        st.rerun()

def get_latest_imu_data(data_dir=DATA_DIR, state=None):
    r"""Read the latest IMU row from the active session ``imu.csv``.

    Args:
        data_dir (str, optional): Root data folder. Default: ``DATA_DIR``.
        state (dict | None, optional): Collector state, or ``None`` to load it.

    Returns:
        dict | None: Timestamp (epoch ns) and accel/gyro values, or ``None``.
    """
    latest_dir = _active_session_dir(data_dir, state=state)
    if latest_dir is None: return None
    imu_file = latest_dir / "imu.csv"    
    if not imu_file.exists():
        return None
    try:
        with open(imu_file, 'rb') as f:
            try:
                # Read only the tail of the file, not the whole file
                last_line = read_last_line_from(f)
            except IndexError:
                return None # File is empty or only has header
            
            parts = last_line.strip().split(',')
            if len(parts) >= 7 and parts[0] != 'ts_ns':
                return {
                    'timestamp': float(parts[0]),
                    'accel': {'x': float(parts[1]), 'y': float(parts[2]), 'z': float(parts[3])},
                    'gyro': {'x': float(parts[4]), 'y': float(parts[5]), 'z': float(parts[6])}
                }
    except Exception as e:
        logger.error(f"Error reading imu.csv: {e}")
    return None

def get_latest_bmp_data(data_dir=DATA_DIR, state=None):
    r"""Return temperature (C) and pressure (hPa) from the latest ``bmp.csv`` row.

    Args:
        data_dir (str, optional): Root data folder. Default: ``DATA_DIR``.
        state (dict | None, optional): Collector state, or ``None`` to load it.
    """
    latest_dir = _active_session_dir(data_dir, state=state)
    if latest_dir is None: return None
    bmp_file = latest_dir / "bmp.csv"
    
    if not bmp_file.exists(): return None
        
    try:
        with open(bmp_file, 'rb') as f:
            # Read only the tail of the file, not the whole file
            try:
                last_line = read_last_line_from(f)
            except IndexError:
                return None # File is empty
            
            parts = last_line.strip().split(',')
            # Ensure it's valid data and not the header row
            if len(parts) >= 3 and parts[0] != 'ts_ns': 
                return {
                    'timestamp': parts[0],
                    'temp': float(parts[1]),
                    'pressure': float(parts[2])
                }
    except Exception as e:
        logger.error(f"Error reading bmp.csv: {e}")
        
    return None

def get_latest_gps_data(data_dir=DATA_DIR, state=None):
    r"""Read the latest GPS row from the active session ``gps.csv``.

    Args:
        data_dir (str, optional): Root data folder. Default: ``DATA_DIR``.
        state (dict | None, optional): Collector state, or ``None`` to load it.
    """
    latest_dir = _active_session_dir(data_dir, state=state)
    if latest_dir is None: return None
    gps_file = latest_dir / "gps.csv"
    
    if not gps_file.exists(): return None
        
    try:
        with open(gps_file, 'rb') as f:
            try:
                last_line = read_last_line_from(f)
            except IndexError:
                return None
            
            last_line = last_line.strip().split(',')
            if len(last_line) >= 8 and last_line[0] != 'ts_ns':
                return {
                    'timestamp': last_line[0],
                    'latitude': last_line[1],
                    'longitude': last_line[2],
                    'altitude': last_line[3],
                    'units': last_line[4],
                    'num_sats': last_line[5],
                    'gps_qual': last_line[6],
                    # Non-empty t_acc_ns marks a UBX fix row.
                    't_acc_ns': (
                        last_line[10] if len(last_line) > 10 else ''
                    ),
                }
    except Exception as e:
        logger.error(f"Error reading gps.csv: {e}")
    return None

def get_latest_mag_data(data_dir=DATA_DIR, state=None):
    r"""Read the latest magnetometer row (uT) from the active ``mag.csv``.

    Args:
        data_dir (str, optional): Root data folder. Default: ``DATA_DIR``.
        state (dict | None, optional): Collector state, or ``None`` to load it.
    """
    latest_dir = _active_session_dir(data_dir, state=state)
    if latest_dir is None: return None
    mag_file = latest_dir / "mag.csv"
    
    if not mag_file.exists(): return None
        
    try:
        with open(mag_file, 'rb') as f:
            try:
                last_line = read_last_line_from(f)
            except IndexError:
                return None
            
            parts = last_line.strip().split(',')
            if len(parts) >= 4 and parts[0] != 'ts_ns':
                return {
                    'timestamp': parts[0],
                    'x': parts[1], 'y': parts[2], 'z': parts[3],
                }
    except Exception as e:
        logger.error(f"Error reading mag.csv: {e}")
    return None


@st.cache_data(ttl=30)
def get_storage_usage(data_dir_path):
    r"""Return ``(file_count, total_size_bytes)`` for a folder, cached 30 s.

    Args:
        data_dir_path (str | os.PathLike): Folder to scan.
    """
    data_dir = Path(data_dir_path)
    total_size = 0
    file_count = 0
    for filepath in data_dir.rglob("*"):
        try:
            if filepath.is_file():
                total_size += filepath.stat().st_size
                file_count += 1
        except FileNotFoundError:
            # A file disappeared during the scan.
            continue
    return file_count, total_size


AUTOSTART_HELPER = Path("/usr/local/bin/edgesyncdaq-autostart")


def _autostart_command(action):
    """Return the command for the systemd autostart action.

    A privileged helper script, when installed by the administrator, is used
    instead of giving the web UI direct sudo rights. Without the helper the
    plain systemctl command is tried and may require a polkit rule.
    """
    if AUTOSTART_HELPER.is_file():
        return [str(AUTOSTART_HELPER), action, "recorder.service"]
    return ["/usr/bin/systemctl", action, "recorder.service"]


def get_autostart_status():
    r"""Return ``True`` when the recorder systemd unit is enabled."""
    try:
        result = subprocess.run(
            _autostart_command("is-enabled"),
            capture_output=True,
            text=True,
            timeout=5.0,
        )

        return result.stdout.strip() == "enabled"

    except (subprocess.TimeoutExpired, OSError):
        return False
    except Exception:
        return False
    
def update_autostart():
    """Toggle the recorder systemd unit through the helper or polkit.

    Security note: run the UI only on a trusted LAN or bind it to localhost
    behind an SSH tunnel.
    """
    enabled = st.session_state.autostart_toggle

    action = "enable" if enabled else "disable"

    try:
        result = subprocess.run(
            _autostart_command(action),
            capture_output=True,
            text=True,
            timeout=5.0,
        )
        if result.returncode != 0:
            st.session_state.autostart_message = (
                "Autostart change failed: "
                f"{result.stderr.strip() or result.stdout.strip()}"
            )
            # Revert the toggle so the UI matches systemd.
            st.session_state.autostart_toggle = st.session_state.autostart_status
            return

        st.session_state.autostart_status = enabled
        st.session_state.autostart_message = (
            "Auto-start enabled successfully."
            if enabled
            else "Auto-start disabled successfully."
        )
        save_startup_delay()

    except (subprocess.TimeoutExpired, OSError) as e:
        st.session_state.autostart_message = (
            f"Failed to update auto-start: {e}"
        )
        # Revert the toggle so the UI matches systemd.
        st.session_state.autostart_toggle = st.session_state.autostart_status



def load_startup_delay():
    r"""Return the saved startup delay in seconds, or ``30`` on error."""
    try:
        with open(STARTUP_SETTINGS_FILE, "r") as f:
            settings = json.load(f)
        if not isinstance(settings, dict):
            return 30
        return max(0, int(settings.get("delay_seconds", 30)))
    except (OSError, json.JSONDecodeError, ValueError, TypeError):
        return 30

def save_startup_settings(auto_start, delay):
    r"""Persist auto-start and delay settings; log and ignore write errors.

    Args:
        auto_start (bool): Auto-start recording flag.
        delay (int): Startup delay in seconds.
    """
    settings = {
        "auto_start_recording": bool(auto_start),
        "delay_seconds": int(delay)
    }
    try:
        STARTUP_SETTINGS_FILE.parent.mkdir(parents=True, exist_ok=True)
        if not write_json_file(STARTUP_SETTINGS_FILE, settings):
            logger.error("Failed to save startup settings")
    except OSError as e:
        logger.error(f"Failed to save startup settings: {e}")

def save_startup_delay():
    """Save the current widgets to startup_settings.json."""
    save_startup_settings(
        st.session_state.get("autostart_toggle", False),
        st.session_state.get("startup_delay_input", 30),
    )

# ============ TABS ============
tab1, tab2, tab3, tab4= st.tabs(["🎛️ Control Panel", "📊 Live Dashboard", "📜 Run History", "⚙️ System Info"])



# ============ TAB 1: CONTROL PANEL ============
with tab1:
    command_feedback = st.session_state.pop("command_feedback", None)
    if isinstance(command_feedback, dict):
        level = command_feedback.get("level", "info")
        message = command_feedback.get("message")
        if message:
            render_feedback = {
                "success": st.success,
                "error": st.error,
                "warning": st.warning,
                "info": st.info,
            }.get(level, st.info)
            render_feedback(message)

    st.subheader("System Settings")

    if "autostart_status" not in st.session_state:
        st.session_state.autostart_status = get_autostart_status()
    current_status = st.session_state.autostart_status

    if "autostart_toggle" not in st.session_state:
        st.session_state.autostart_toggle = current_status

    auto_start_recording = st.toggle(
        "Auto-start on Raspberry Pi boot",
        key="autostart_toggle",
        on_change=update_autostart,
        help="Automatically launch the recorder application when Raspberry Pi starts."
    )

    if "autostart_message" in st.session_state:
        st.info(st.session_state.autostart_message)

    if "startup_delay_input" not in st.session_state:
        st.session_state.startup_delay_input = load_startup_delay()

    delay = st.number_input(
        "Startup Delay (seconds)",
        min_value=0,
        max_value=3600,
        step=5,
        key="startup_delay_input",
        on_change=save_startup_delay,
        help="Time to wait before starting data collection after boot."
    )
    st.header("Control Panel")
    current_state = get_current_state()
    current_status = current_state.get('status', 'idle')
    running = is_collector_running()

    status_display = {
        'starting': ('🟡 Starting Recording...', 'status-idle'),
        'running': ('🟢 Recording in Progress', 'status-running'),
        'idle': ('🔴 Ready to Record', 'status-idle'),
        'completed': ('✅ Last Recording Completed', 'status-completed'),
        'error': ('⚠️ Error Occurred', 'status-error'),
    }.get(current_status, ('❓ Unknown Status', 'status-idle'))

    st.markdown(f"<div class='status-badge {status_display[1]}'>{status_display[0]}</div>", unsafe_allow_html=True)

    st.subheader("Recording Configuration")
    
    # ---------------------------------------------------------
    # NEW UI: Camera Selection & Settings
    # ---------------------------------------------------------
    
    st.markdown("#### Sensor Configuration")
    col_c1, col_c2, col_c3 = st.columns(3)
    with col_c1:
        enable_basler_cam = st.checkbox("Enable Basler (Mono)", value=bool(cfg_default["enable_basler_cam"]))
        enable_thermal_cam = st.checkbox("Enable LWIR (Thermal)", value=bool(cfg_default["enable_thermal_cam"]))
    with col_c2:
        enable_imu = st.checkbox("Enable IMU", value=bool(cfg_default["enable_imu"]))
        enable_mag = st.checkbox("Enable Magnetometer", value=bool(cfg_default["enable_mag"]))
        enable_bmp = st.checkbox("Enable Barometer", value=bool(cfg_default["enable_bmp"]))
    with col_c3:
        enable_board_temperature = st.checkbox("Enable Board temp", value=bool(cfg_default["enable_board_temperature"]))
        enable_cpu_monitor = st.checkbox("Enable CPU monitor", value=bool(cfg_default["enable_cpu_monitor"]))
        enable_gps = st.checkbox("Enable GPS", value=bool(cfg_default["enable_gps"]))

    # Camera acquisition settings (always defined, independent of camera enable)
    with st.expander("📷 Camera Acquisition", expanded=True):
        c1, c2 = st.columns(2)
        with c1:
            cam1_unlimited = st.checkbox(
                "Basler: no FPS limit",
                value=cfg_default["cam1_fps_limit"] is None
            )
            cam1_default_fps = int(cfg_default["cam1_fps_limit"] or 30)
            cam1_fps_value = st.number_input(
                "Basler recording FPS", min_value=1, max_value=800,
                value=cam1_default_fps, step=1, disabled=cam1_unlimited
            )
        with c2:
            cam2_unlimited = st.checkbox(
                "LWIR: no FPS limit",
                value=cfg_default["cam2_fps_limit"] is None
            )
            cam2_default_fps = int(cfg_default["cam2_fps_limit"] or 30)
            cam2_fps_value = st.number_input(
                "LWIR recording FPS", min_value=1, max_value=120,
                value=cam2_default_fps, step=1, disabled=cam2_unlimited
            )

        cam1_fps_limit = None if cam1_unlimited else cam1_fps_value
        cam2_fps_limit = None if cam2_unlimited else cam2_fps_value

    # Defaults so these names are always bound, even if the Basler block is skipped.
    cam1_exposure = cfg_default["cam1_exposure"]
    cam1_gain = cfg_default["cam1_gain"]

    lwir_backend_default = str(cfg_default.get("lwir_backend", "opencv")).lower()
    if lwir_backend_default not in ("opencv", "v4l2"):
        lwir_backend_default = "opencv"
    lwir_backend = st.selectbox(
        "LWIR backend",
        options=["opencv", "v4l2"],
        index=("opencv", "v4l2").index(lwir_backend_default),
        disabled=not enable_thermal_cam,
        help="opencv: OpenCV V4L2 capture. v4l2: linuxpy native V4L2 buffer timestamps."
    )

    if enable_basler_cam:
        settings_col1, settings_col2 = st.columns(2)

        with settings_col1:
            cam1_exp_disabled = st.checkbox(
                "Disable Basler exposure control",
                value=cfg_default.get("cam1_exposure") is None,
                key="cam1_exp_disabled"
            )

            exposure_default = cfg_default.get("cam1_exposure")
            if exposure_default is None:
                exposure_default = CONFIG_DEFAULTS["cam1_exposure"]

            cam1_exposure = st.slider(
                "Basler Exposure (µs)",
                min_value=1,
                max_value=100000,
                value=int(exposure_default),
                step=100,
                disabled=cam1_exp_disabled
            )

        with settings_col2:
            cam1_gain_disabled = st.checkbox(
                "Disable Basler gain control",
                value=cfg_default.get("cam1_gain") is None,
                key="cam1_gain_disabled"
            )

            gain_default = cfg_default.get("cam1_gain")
            if gain_default is None:
                gain_default = CONFIG_DEFAULTS["cam1_gain"]

            cam1_gain = st.slider(
                "Basler Gain (dB)",
                min_value=0.0,
                max_value=24.0,
                value=float(gain_default),
                step=0.1,
                disabled=cam1_gain_disabled
            )

        # None means do not set the corresponding camera parameter
        cam1_exposure = (
            None if cam1_exp_disabled else cam1_exposure
        )
        cam1_gain = (
            None if cam1_gain_disabled else cam1_gain
        )
    else:
        cam1_exposure = cfg_default["cam1_exposure"]
        cam1_gain = cfg_default["cam1_gain"]

    enable_auto_exposure = st.checkbox(
        "Enable Basler auto-exposure (hardware first, software fallback)",
        value=bool(cfg_default.get("enable_auto_exposure", False))
    )
    enable_software_auto_exposure = st.checkbox(
        "Allow software auto-exposure computation (ROI fallback)",
        value=bool(cfg_default.get("enable_software_auto_exposure", True)),
        disabled=not enable_auto_exposure,
        help="Uncheck to disable the software ROI auto-exposure computation."
    )

    # Sensor sampling
    with st.expander("📡 Sampling & GPS", expanded=True):
        r1, r2, r3 = st.columns(3)
        with r1:
            target_imu_rate = st.number_input(
                "IMU Rate (Hz)", min_value=100, max_value=1000,
                value=int(cfg_default["target_imu_rate"]), step=10
            )
        with r2:
            target_mag_rate = st.number_input(
                "Magnetometer Rate (Hz)", min_value=10, max_value=100,
                value=int(cfg_default["target_mag_rate"]), step=10
            )
        with r3:
            target_bmp_rate = st.number_input(
                "Barometer Rate (Hz)", min_value=1, max_value=20,
                value=int(cfg_default["target_bmp_rate"]), step=1
            )

        g1, g2, g3, g4 = st.columns(4)
        with g1:
            gps_rate_options = [1, 2, 5, 10]
            gps_rate_default = int(
                cfg_default.get("gps_rate_hz")
                or cfg_default.get("target_gps_rate")
                or 1
            )
            if gps_rate_default not in gps_rate_options:
                gps_rate_default = 1
            gps_rate = st.selectbox(
                "GPS Rate (Hz)",
                options=gps_rate_options,
                index=gps_rate_options.index(gps_rate_default),
                help="UBX receiver measurement rate; 10 Hz needs the GPS+GLONASS profile.",
            )
            target_gps_rate = gps_rate
        with g2:
            ensure_gps = st.checkbox(
                "Wait for GPS Lock", value=bool(cfg_default["ensure_gps_lock"])
            )
        with g3:
            gps_protocol_options = ["nmea", "ubx"]
            gps_protocol_default = str(
                cfg_default.get("gps_protocol", "nmea")
            ).lower()
            if gps_protocol_default not in gps_protocol_options:
                gps_protocol_default = "nmea"
            gps_protocol = st.selectbox(
                "GPS Protocol",
                options=gps_protocol_options,
                index=gps_protocol_options.index(gps_protocol_default),
                help="UBX enables higher receiver rates and binary fixes.",
            )
        with g4:
            gps_baudrate_options = [9600, 38400, 115200]
            gps_baudrate_default = int(cfg_default.get("gps_baudrate", 9600))
            if gps_baudrate_default not in gps_baudrate_options:
                gps_baudrate_default = 9600
            gps_baudrate = st.selectbox(
                "GPS Baud Rate",
                options=gps_baudrate_options,
                index=gps_baudrate_options.index(gps_baudrate_default),
            )

    # Timestamp synchronization
    with st.expander("⏱️ Camera Timestamp Synchronization", expanded=False):
        t1, t2 = st.columns(2)
        with t1:
            use_cam1_moving_average = st.checkbox(
                "Basler moving average",
                value=bool(cfg_default["use_cam1_moving_average"])
            )
            use_cam1_lower_envelope = st.checkbox(
                "Basler lower-envelope linear skew",
                value=bool(cfg_default.get("use_cam1_lower_envelope", False)),
                help="Fit the minimum-delay lower envelope and estimate clock skew in ppm."
            )
            cam1_offset_avg_size = st.number_input(
                "Basler offset history size", min_value=1, max_value=5000,
                value=int(cfg_default["cam1_offset_avg_size"]), step=10
            )
            cam1_calibration_frames = st.number_input(
                "Basler calibration frames", min_value=1, max_value=1000,
                value=int(cfg_default["cam1_calibration_frames"]), step=1
            )
        with t2:
            use_cam2_moving_average = st.checkbox(
                "LWIR moving average",
                value=bool(cfg_default["use_cam2_moving_average"])
            )
            use_cam2_lower_envelope = st.checkbox(
                "LWIR lower-envelope linear skew",
                value=bool(cfg_default.get("use_cam2_lower_envelope", False)),
                help="Fit the minimum-delay lower envelope and estimate clock skew in ppm."
            )
            cam2_offset_avg_size = st.number_input(
                "LWIR offset history size", min_value=1, max_value=5000,
                value=int(cfg_default["cam2_offset_avg_size"]), step=10
            )
            cam2_calibration_frames = st.number_input(
                "LWIR calibration frames", min_value=1, max_value=1000,
                value=int(cfg_default["cam2_calibration_frames"]), step=1
            )

        o1, o2 = st.columns(2)
        with o1:
            use_cam1_outlier_rejection = st.checkbox(
                "Basler timestamp outlier rejection",
                value=bool(cfg_default["use_cam1_outlier_rejection"])
            )
        with o2:
            use_cam2_outlier_rejection = st.checkbox(
                "LWIR timestamp outlier rejection",
                value=bool(cfg_default["use_cam2_outlier_rejection"])
            )

    # Acquisition pipeline
    with st.expander("⚙️ Acquisition Pipeline", expanded=False):
        q1, q2 = st.columns(2)
        with q1:
            enable_sensor_queue = st.checkbox(
                "Enable sensor queue", value=bool(cfg_default["enable_sensor_queue"])
            )
            sensor_queue_maxsize = st.number_input(
                "Sensor queue max size", min_value=1, max_value=1000000,
                value=int(cfg_default["sensor_queue_maxsize"]), step=1000
            )
            use_imu_FIFO = st.checkbox(
                "Use IMU hardware FIFO", value=bool(cfg_default["use_imu_FIFO"])
            )
            # The MPU-9250 FIFO holds 512 bytes = 42 accel+gyro samples.
            fifo_max_samples = st.number_input(
                "FIFO max samples", min_value=1, max_value=42,
                value=min(int(cfg_default["fifo_max_samples"]), 42), step=1
            )
        with q2:
            frame_queue_maxsize = st.number_input(
                "Frame queue max size", min_value=1, max_value=10000,
                value=int(cfg_default["frame_queue_maxsize"]), step=10
            )
            frame_writer_batch_size = st.number_input(
                "Frame writer batch size", min_value=1, max_value=100,
                value=int(cfg_default["frame_writer_batch_size"]), step=1
            )
            background_save_mode = st.selectbox(
                "Background save mode",
                ["enabled", "disabled", "none"],
                index=["enabled", "disabled", "none"].index(
                    cfg_default["background_save_mode"]
                    if cfg_default["background_save_mode"] in {"enabled", "disabled", "none"}
                    else "enabled"
                )
            )

    # Persistence
    with st.expander("💾 Persistence & Compression", expanded=False):
        p1, p2, p3 = st.columns(3)
        with p1:
            duration = st.number_input(
                "Duration (seconds)", min_value=0.0,
                value=max(0.0, float(cfg_default["duration"])), step=1.0,
                help="0 means run until you press Stop Recording."
            )
            sensor_buffer_size = st.number_input(
                "Sensor write buffer size", min_value=1, max_value=1000000,
                value=int(cfg_default["sensor_write_buffer_size"]), step=100
            )
        with p2:
            compress_frames = st.checkbox(
                "Compress frames", value=bool(cfg_default["compress_frames"])
            )
            compression_quality = st.number_input(
                "JPEG Quality (1-100)", min_value=1, max_value=100,
                value=int(cfg_default["compression_quality"]), step=1
            )
        with p3:
            num_frame_saver_threads = st.number_input(
                "Frame saver threads", min_value=1, max_value=6,
                value=int(cfg_default["num_frame_saver_threads"]), step=1
            )

    with st.expander("🧩 CPU Affinity & Thread Priority", expanded=False):
        unified_scheduling_active = (
            cfg_default.get("cpu_scheduling") is not None
        )
        if unified_scheduling_active:
            st.info(
                "Unified cpu_scheduling is active. It overrides these legacy "
                "pinning fields. Change them on the Native Backend & CPU "
                "Scheduling panel."
            )
        pin_threads = st.checkbox(
            "Enable core-isolated acquisition (pin threads)",
            value=bool(cfg_default.get("pin_threads", True)),
            disabled=unified_scheduling_active,
            help="Uncheck to use the default Linux CFS scheduler without pinning."
        )
        acq_cfg = cfg_default.get("acquisition_cores", [0, 1])
        saver_cfg = cfg_default.get("frame_saver_cores", [2, 3])
        if not isinstance(acq_cfg, (list, tuple)):
            acq_cfg = [acq_cfg]
        if not isinstance(saver_cfg, (list, tuple)):
            saver_cfg = [saver_cfg]
        acq_cores_str = st.text_input(
            "Acquisition thread cores (comma-separated)",
            value=",".join(str(c) for c in acq_cfg),
            disabled=unified_scheduling_active or not pin_threads,
            help="Low-latency threads: imu_fifo, basler_loop, lwir_loop."
        )
        saver_cores_str = st.text_input(
            "Frame/sensor saver cores (comma-separated)",
            value=",".join(str(c) for c in saver_cfg),
            disabled=unified_scheduling_active or not pin_threads,
            help="Heavy JPEG/PNG workers and sensor saver."
        )
        elevate_imu_priority = st.checkbox(
            "Elevate low-latency thread priority when permitted",
            value=bool(cfg_default.get("elevate_imu_priority", True)),
            disabled=unified_scheduling_active or not pin_threads
        )

    with st.expander("🧠 Native Backend & CPU Scheduling", expanded=False):
        backend_options = ["python", "cpp", "rust"]
        backend_default = str(cfg_default.get("backend", "python")).lower()
        if backend_default not in backend_options:
            backend_default = "python"
        backend = st.selectbox(
            "Collector backend",
            options=backend_options,
            index=backend_options.index(backend_default),
            help="python: reference daemon. cpp/rust: native daemon with 12 CPU handlers."
        )
        native_binary_path_text = st.text_input(
            "Native binary path (optional)",
            value=str(cfg_default.get("native_binary_path") or ""),
            disabled=backend == "python",
            help="Leave empty to use the default build path for the selected backend."
        )
        native_binary_path = native_binary_path_text.strip() or None

        sched_cfg = cfg_default.get("cpu_scheduling") or {}
        if not isinstance(sched_cfg, dict):
            sched_cfg = {}
        existing_handlers = sched_cfg.get("handlers")
        if not isinstance(existing_handlers, dict):
            existing_handlers = {}
        sched_presets = [
            "unpinned", "subsystem", "hybrid_recommended", "pipeline", "custom"
        ]
        sched_preset_default = str(
            sched_cfg.get("preset", "hybrid_recommended")
        ).lower()
        if sched_preset_default not in sched_presets:
            sched_preset_default = "hybrid_recommended"
        cpu_preset = st.selectbox(
            "CPU scheduling preset",
            options=sched_presets,
            index=sched_presets.index(sched_preset_default),
            disabled=backend == "python",
            help="Maps the 12 native handlers to CPU cores and scheduler policies."
        )
        mlock_ram = st.checkbox(
            "Lock native memory in RAM (mlockall)",
            value=bool(sched_cfg.get("mlock_ram", True)),
            disabled=backend == "python",
            help="Call mlockall after native buffers are allocated to avoid page faults."
        )
        spi0_shared_thread = st.checkbox(
            "Keep shared-SPI0 compatibility flag (metadata only)",
            value=bool(sched_cfg.get("spi0_shared_thread", True)),
            disabled=backend == "python",
            help=(
                "Schema compatibility flag. Native daemons always run "
                "separate IMU, magnetometer, and barometer threads that "
                "share one SPI0 bus behind a mutex."
            )
        )

    with st.expander("🧪 HIL Simulation", expanded=False):
        hil_simulate = st.checkbox(
            "Use deterministic HIL simulation (no hardware)",
            value=bool(cfg_default.get("hil_simulate", False)),
            help="Run the collector with simulated sensors and cameras."
        )
        hil_seed = st.number_input(
            "HIL seed", min_value=0, max_value=2147483647,
            value=int(cfg_default.get("hil_seed", 12345)), step=1,
            disabled=not hil_simulate
        )
        hil_jitter_ns = st.number_input(
            "HIL jitter (ns)", min_value=0, max_value=1000000000,
            value=int(cfg_default.get("hil_jitter_ns", 50000)), step=1000,
            disabled=not hil_simulate
        )
        hil_clock_drift_ppm = st.number_input(
            "HIL clock drift (ppm)", min_value=0.0, max_value=1000.0,
            value=float(cfg_default.get("hil_clock_drift_ppm", 5.0)),
            step=0.1, disabled=not hil_simulate
        )
        hil_usb_stall_prob = st.number_input(
            "HIL USB stall probability", min_value=0.0, max_value=1.0,
            value=float(cfg_default.get("hil_usb_stall_prob", 0.0)),
            step=0.01, disabled=not hil_simulate
        )
        hil_usb_stall_ms = st.number_input(
            "HIL USB stall duration (ms)", min_value=0.0, max_value=60000.0,
            value=float(cfg_default.get("hil_usb_stall_ms", 120.0)),
            step=10.0, disabled=not hil_simulate
        )
        hil_disk_latency_ms = st.number_input(
            "HIL disk latency (ms)", min_value=0.0, max_value=60000.0,
            value=float(cfg_default.get("hil_disk_latency_ms", 0.5)),
            step=0.5, disabled=not hil_simulate
        )

    def _parse_cores(text, default):
        try:
            values = tuple(
                int(part.strip()) for part in str(text).split(",")
                if part.strip()
            )
        except ValueError:
            return tuple(default)
        values = tuple(c for c in values if c >= 0)
        return values if values else tuple(default)

    acquisition_cores = _parse_cores(
        acq_cores_str, cfg_default.get("acquisition_cores", (0, 1))
    )
    frame_saver_cores = _parse_cores(
        saver_cores_str, cfg_default.get("frame_saver_cores", (2, 3))
    )

    starting_delay = st.number_input(
        "Start Delay (seconds)",
        min_value=0,
        max_value=3600,
        step=1,
        value=min(3600, max(0, int(cfg_default.get("starting_delay", 0)))),
        key="manual_starting_delay",
        help="Wait this many seconds before this recording starts."
    )

    st.markdown("#### Safety and Capacity")
    s1, s2 = st.columns(2)
    with s1:
        safe_mode = st.checkbox(
            "Safe mode (preflight hardware check before recording)",
            value=bool(cfg_default.get("safe_mode", True)),
            help=(
                "Runs the connectivity check before opening hardware. "
                "A failed check stops the start and is saved in the manifest."
            ),
        )
    with s2:
        dry_run = st.checkbox(
            "Dry run (count frames only, no payload disk writes)",
            value=bool(cfg_default.get("dry_run", False)),
            help=(
                "Counts frames and sensor samples without writing image or "
                "CSV files. Saves only a summary for capacity planning."
            ),
        )

    st.subheader("Actions")
    if not running:
        st.warning(
            "Collector daemon is not running. Start the daemon before "
            "sending a Start command."
        )
    if enable_sensor_queue and sensor_buffer_size > sensor_queue_maxsize:
        st.error(
            "Sensor write buffer size must not exceed the sensor queue "
            "max size."
        )
    start_invalid = (
        not running
        or (enable_sensor_queue and sensor_buffer_size > sensor_queue_maxsize)
    )
    btn_col1, btn_col2, btn_col3 = st.columns(3)
    with btn_col1:
        if st.button("▶️ Start Recording", type="primary", disabled=(start_invalid or current_status in ('starting', 'running'))):
            config = {
                **cfg_default,
                # Session
                'duration': duration,

                # Sensor availability
                'enable_basler_cam': enable_basler_cam,
                'enable_thermal_cam': enable_thermal_cam,
                'enable_imu': enable_imu,
                'enable_mag': enable_mag,
                'enable_bmp': enable_bmp,
                'enable_gps': enable_gps,
                'enable_board_temperature': enable_board_temperature,
                'enable_cpu_monitor': enable_cpu_monitor,

                # Sampling / GPS
                'target_imu_rate': target_imu_rate,
                'target_mag_rate': target_mag_rate,
                'target_bmp_rate': target_bmp_rate,
                'target_gps_rate': target_gps_rate,
                'gps_rate_hz': gps_rate,
                'ensure_gps_lock': ensure_gps,

                # Camera acquisition
                'cam1_fps_limit': cam1_fps_limit,
                'cam2_fps_limit': cam2_fps_limit,
                'cam1_exposure': cam1_exposure,
                'cam1_gain': cam1_gain,
                'enable_auto_exposure': enable_auto_exposure,
                'enable_software_auto_exposure': (
                    enable_software_auto_exposure
                ),
                'gps_protocol': gps_protocol,
                'gps_baudrate': gps_baudrate,
                'frame_storage': cfg_default.get('frame_storage', 'directory'),
                'gc_mode': cfg_default.get('gc_mode', 'default'),
                'frame_worker_backend': cfg_default.get('frame_worker_backend', 'thread'),
                'jpeg_encoder': cfg_default.get('jpeg_encoder', 'opencv'),
                'offline_refine_method': cfg_default.get('offline_refine_method', 'none'),
                'imu_calibration': cfg_default.get('imu_calibration', False),
                'lwir_backend': lwir_backend,

                # IMU / FIFO
                'use_imu_FIFO': use_imu_FIFO,
                'fifo_max_samples': fifo_max_samples,

                # Queues / pipeline
                'enable_sensor_queue': enable_sensor_queue,
                'sensor_queue_maxsize': sensor_queue_maxsize,
                'frame_queue_maxsize': frame_queue_maxsize,
                'frame_writer_batch_size': frame_writer_batch_size,
                'background_save_mode': background_save_mode,
                'enable_frame_queue': background_save_mode == 'enabled',

                # Persistence
                'sensor_write_buffer_size': sensor_buffer_size,
                'compression_quality': compression_quality,
                'num_frame_saver_threads': num_frame_saver_threads,
                'compress_frames': compress_frames,

                # Camera timestamp correction
                'use_cam1_moving_average': use_cam1_moving_average,
                'use_cam2_moving_average': use_cam2_moving_average,
                'cam1_offset_avg_size': cam1_offset_avg_size,
                'cam1_calibration_frames': cam1_calibration_frames,
                'cam2_offset_avg_size': cam2_offset_avg_size,
                'cam2_calibration_frames': cam2_calibration_frames,
                'use_cam1_outlier_rejection': use_cam1_outlier_rejection,
                'use_cam2_outlier_rejection': use_cam2_outlier_rejection,
                'use_cam1_lower_envelope': use_cam1_lower_envelope,
                'use_cam2_lower_envelope': use_cam2_lower_envelope,
                'starting_delay': starting_delay,
                'exposure_interval': cfg_default.get('exposure_interval', 10),
                'max_flush_interval': cfg_default.get('max_flush_interval', None),
                'lwir_camera_index': cfg_default.get('lwir_camera_index', 0),
                'pin_threads': pin_threads,
                'acquisition_cores': acquisition_cores,
                'frame_saver_cores': frame_saver_cores,
                'elevate_imu_priority': elevate_imu_priority,
                'backend': backend,
                'native_binary_path': native_binary_path,
                'cpu_scheduling': {
                    'preset': cpu_preset,
                    'mlock_ram': mlock_ram,
                    'spi0_shared_thread': spi0_shared_thread,
                    **(
                        {'handlers': existing_handlers}
                        if cpu_preset == 'custom' and existing_handlers
                        else {}
                    ),
                },
                'hil_simulate': hil_simulate,
                'hil_seed': int(hil_seed),
                'hil_jitter_ns': int(hil_jitter_ns),
                'hil_clock_drift_ppm': float(hil_clock_drift_ppm),
                'hil_usb_stall_prob': float(hil_usb_stall_prob),
                'hil_usb_stall_ms': float(hil_usb_stall_ms),
                'hil_disk_latency_ms': float(hil_disk_latency_ms),
                'safe_mode': safe_mode,
                'dry_run': dry_run,
            }
            send_start_command(config)

    with btn_col2:
        if st.button(
            "⏹️ Stop Recording",
            disabled=(current_status not in ('starting', 'running') or not running)
        ):
            send_stop_command()

    with btn_col3:
        hardware_check_disabled = current_status in ('starting', 'running')
        if st.button(
            "Check Hardware Connections",
            disabled=hardware_check_disabled,
        ):
            live_config = {
                'enable_basler_cam': enable_basler_cam,
                'enable_thermal_cam': enable_thermal_cam,
                'enable_imu': enable_imu,
                'enable_mag': enable_mag,
                'enable_bmp': enable_bmp,
                'enable_gps': enable_gps,
                'enable_board_temperature': enable_board_temperature,
                'enable_cpu_monitor': enable_cpu_monitor,
                'lwir_backend': lwir_backend,
                'lwir_camera_index': cfg_default.get(
                    'lwir_camera_index', 0
                ),
                'gps_protocol': gps_protocol,
                'gps_baudrate': gps_baudrate,
            }
            with st.spinner("Probing sensors and cameras sequentially..."):
                report = run_connectivity_checks(
                    config=live_config,
                    respect_enabled_flags=True,
                )

            for item in report.results:
                msg = f"**{item.label}** ({item.elapsed_ms:.0f} ms) — {item.summary}"
                if item.status == CheckStatus.PASS:
                    st.success(msg)
                elif item.status == CheckStatus.WARN:
                    st.warning(msg)
                elif item.status == CheckStatus.SKIP:
                    st.info(msg)
                else:
                    st.error(msg)



# ============ TAB 2: LIVE DASHBOARD ============
with tab2:
    st.header("Live Dashboard")
    st.session_state.auto_refresh = st.checkbox("Auto-refresh dashboard", value=st.session_state.auto_refresh)

    @st.fragment(run_every="1s" if st.session_state.auto_refresh else None)
    def render_live_dashboard():
        r"""Render live queue and sensor charts from current session files."""
        current_state = get_current_state()
        current_status = current_state.get('status', 'idle')

        # Clear live plot history when a new recording starts. Native states
        # have no start_time, so the session data_dir also marks a new run.
        active_start = (
            current_state.get('start_time'),
            current_state.get('data_dir'),
        )
        if active_start != st.session_state.get('active_start_time'):
            st.session_state.active_start_time = active_start
            st.session_state.queue_history = {
                'sensor': deque(maxlen=60), 'frame': deque(maxlen=60)
            }
            st.session_state.sensor_data_history = {
                'imu': deque(maxlen=100),
                'bmp': deque(maxlen=100),
                'gps': deque(maxlen=100),
                'mag': deque(maxlen=100),
            }
            st.session_state.sensor_last_stamps = {}

        if current_status == 'running':
            st.session_state.queue_history['sensor'].append(
                _as_float(current_state.get('sensor_queue_size', 0))
            )
            st.session_state.queue_history['frame'].append(
                _as_float(current_state.get('frame_queue_size', 0))
            )
      
            st.subheader("Recording Progress")
            backend_name = str(current_state.get('backend') or 'python')
            st.caption(f"Backend: {backend_name}")
            elapsed = _as_float(current_state.get('elapsed_time', 0))
            duration_val = _as_float(current_state.get('duration', 0))
            progress = min(elapsed / duration_val, 1.0) if duration_val > 0 else 0

            pcol1, pcol2 = st.columns([4, 1])
            with pcol1:
                st.progress(progress)
            with pcol2:
                st.metric("Elapsed", f"{elapsed:.1f}s")

            # --- NEW: LIVE FILE READING SECTION ---
            st.markdown("---")
            st.subheader("🔴 Live IMU Telemetry (from CSV)")
        
                    # Read the latest line from the file right now
            latest_imu = get_latest_imu_data(state=current_state)
            latest_gps = get_latest_gps_data(state=current_state)
            latest_bmp = get_latest_bmp_data(state=current_state)
            latest_mag = get_latest_mag_data(state=current_state)

        
            # ==========================
            # Store live sensor history
            # ==========================

            now = time.time()


            if latest_imu:
                accel = latest_imu["accel"]
                gyro = latest_imu["gyro"]

                _record_live_sample('imu', latest_imu.get('timestamp'), {
                    "time": now,
                    "ax": accel["x"],
                    "ay": accel["y"],
                    "az": accel["z"],
                    "gx": gyro["x"],
                    "gy": gyro["y"],
                    "gz": gyro["z"],
                })


            if latest_mag:
                mx = _to_float(latest_mag.get("x"))
                my = _to_float(latest_mag.get("y"))
                mz = _to_float(latest_mag.get("z"))
                if mx is not None and my is not None and mz is not None:
                    _record_live_sample('mag', latest_mag.get('timestamp'), {
                        "time": now,
                        "mx": mx,
                        "my": my,
                        "mz": mz,
                    })


            if latest_bmp:
                _record_live_sample('bmp', latest_bmp.get('timestamp'), {
                    "time": now,
                    "temp": latest_bmp["temp"],
                    "pressure": latest_bmp["pressure"]
                })

            if latest_gps:
                gps_lat = _to_float(latest_gps.get('latitude'))
                gps_lon = _to_float(latest_gps.get('longitude'))
                if gps_lat is not None and gps_lon is not None:
                    _record_live_sample('gps', latest_gps.get('timestamp'), {
                        "time": now,
                        "lat": gps_lat,
                        "lon": gps_lon,
                        "alt": _to_float(latest_gps.get('altitude')),
                        "sats": _to_float(latest_gps.get('num_sats')),
                    })
            if latest_imu:
                accel = latest_imu['accel']
                gyro = latest_imu['gyro']
            
                # Display Accel and Gyro in neat columns
                imu_c1, imu_c2, imu_c3, imu_c4, imu_c5, imu_c6 = st.columns(6)
                with imu_c1: st.metric("Accel X", f"{accel['x']:.3f}")
                with imu_c2: st.metric("Accel Y", f"{accel['y']:.3f}")
                with imu_c3: st.metric("Accel Z", f"{accel['z']:.3f}")
                with imu_c4: st.metric("Gyro X", f"{gyro['x']:.3f}")
                with imu_c5: st.metric("Gyro Y", f"{gyro['y']:.3f}")
                with imu_c6: st.metric("Gyro Z", f"{gyro['z']:.3f}")
            else:
                st.warning("Waiting for IMU data to be written to disk...")
            

            if latest_bmp:
                bmp_temp_val = latest_bmp['temp']
                bmp_press_val = latest_bmp['pressure']
            
                # Use different variable names for the columns!
                col_temp, col_press = st.columns(2)
                with col_temp: 
                    st.metric("Temperature", f"{bmp_temp_val:.3f}")
                with col_press:
                    st.metric("Pressure", f"{bmp_press_val:.3f}")
            else:
                st.warning("Waiting for BMP data to be written to disk...")

            if latest_gps:
                            # Read values from dictionary
                lat = latest_gps.get('latitude', '')
                lon = latest_gps.get('longitude', '')
                alt = latest_gps.get('altitude', '')
                sats = latest_gps.get('num_sats', '0')
                qual = latest_gps.get('gps_qual', 0)
                lat_val = _to_float(lat)
                lon_val = _to_float(lon)

                # Create five columns for the GPS display.
                gps_c1, gps_c2, gps_c3, gps_c4, gps_c5 = st.columns(5)
            
                with gps_c1: 
                    st.metric("Latitude", f"{lat_val:.5f}" if lat_val is not None else str(lat))
            
                with gps_c2: 
                    st.metric("Longitude", f"{lon_val:.5f}" if lon_val is not None else str(lon))
            
                with gps_c3: 
                    st.metric("Altitude", f"{alt} m" if alt != '' else "N/A")
            
                with gps_c4: 
                    st.metric("Satellites", str(sats))
            
                with gps_c5:
                                    # NMEA quality and UBX fixType use different codes.
                    if str(latest_gps.get('t_acc_ns', '')).strip():
                        fix_status = {
                            '0': 'No Fix',
                            '1': 'Dead Reckoning',
                            '2': '2D Fix',
                            '3': '3D Fix',
                            '4': 'GNSS + DR',
                            '5': 'Time Only',
                        }.get(str(qual).strip(), 'Unknown')
                    else:
                        fix_status = {
                            '0': 'No Fix',
                            '1': 'GPS Fix',
                            '2': 'DGPS Fix',
                            '3': 'PPS Fix',
                        }.get(str(qual).strip(), 'Searching...')
                
                    st.metric("Fix Quality", fix_status)
            else:
                st.warning("Waiting for GPS data to be written to disk...")
        
            if latest_mag:
                            # Read magnetic field values
                mag_x = latest_mag.get('x', 0)
                mag_y = latest_mag.get('y', 0)
                mag_z = latest_mag.get('z', 0)

                # Create three columns for the axis display.
                mag_c1, mag_c2, mag_c3 = st.columns(3)
            
                mag_x_val = _to_float(mag_x)
                mag_y_val = _to_float(mag_y)
                mag_z_val = _to_float(mag_z)

                with mag_c1: 
                    st.metric("Mag X", f"{mag_x_val:.3f}" if mag_x_val is not None else str(mag_x))
            
                with mag_c2: 
                    st.metric("Mag Y", f"{mag_y_val:.3f}" if mag_y_val is not None else str(mag_y))
            
                with mag_c3: 
                    st.metric("Mag Z", f"{mag_z_val:.3f}" if mag_z_val is not None else str(mag_z))
            else:
                st.warning("Waiting for Magnetometer (MAG) data to be written to disk...")
            st.markdown("---")

            # --- SYSTEM METRICS (From State Manager) ---
            st.subheader("System Performance")
            p1, p2, p3, p4, p5 = st.columns(5)

            with p1:
                st.metric(
                    "📷 Camera 1",
                    f"{_as_int(current_state.get('frame_m_count', 0)):,}",
                    f"{_as_float(current_state.get('camera1_enqueue_fps', 0)):.1f} FPS"
                )

            with p2:
                st.metric(
                    "🌡️ Camera 2",
                    f"{_as_int(current_state.get('frame_t_count', 0)):,}",
                    f"{_as_float(current_state.get('camera2_enqueue_fps', 0)):.1f} FPS"
                )

            with p3:
                st.metric(
                    "📥 Overall Enqueue",
                    f"{_as_float(current_state.get('overall_enqueue_fps', 0)):.1f} FPS"
                )

            with p4:
                st.metric(
                    "💾 Frame Write",
                    f"{_as_float(current_state.get('frame_write_fps', 0)):.1f} FPS"
                )

            with p5:
                queue_drops = _as_int(current_state.get('frames_queue_dropped', 0))
                other_drops = _as_int(current_state.get('frames_dropped', 0))
                st.metric(
                    "⚠️ Frames Dropped",
                    f"{queue_drops + other_drops:,}",
                    f"queue {queue_drops:,}, write {other_drops:,}",
                    delta_color="off"
                )
            s1, s2, s3, s4, s5 = st.columns(5)

            with s1:
                st.metric(
                    "📱 IMU",
                    f"{_as_int(current_state.get('imu_count', 0)):,}",
                    f"{_as_float(current_state.get('imu_rate', 0)):.0f} Hz"
                )

            with s2:
                st.metric(
                    "🧭 Magnetometer",
                    f"{_as_int(current_state.get('mag_count', 0)):,}",
                    f"{_as_float(current_state.get('mag_rate', 0)):.0f} Hz"
                )

            with s3:
                st.metric(
                    "🌡️ Barometer",
                    f"{_as_int(current_state.get('bmp_count', 0)):,}",
                    f"{_as_float(current_state.get('bmp_rate', 0)):.0f} Hz"
                )

            with s4:
                st.metric(
                    "📍 GPS",
                    f"{_as_int(current_state.get('gps_count', 0)):,}"
                )

            with s5:
                st.metric(
                    "⚠️ Sensors Dropped",
                    f"{_as_int(current_state.get('sensors_dropped', 0)):,}"
                )
            
            
            #############################################################################
            st.markdown("---")
            st.subheader("📈 Camera Pipeline Performance")

            enqueue_history = [
                item for item in (
                    current_state.get('overall_enqueue_fps_history') or []
                )
                if isinstance(item, dict)
                and 'timestamp' in item and 'value' in item
            ]

            write_history = [
                item for item in (
                    current_state.get('frame_write_fps_history') or []
                )
                if isinstance(item, dict)
                and 'timestamp' in item and 'value' in item
            ]

            if enqueue_history or write_history:

                fig = go.Figure()

                if enqueue_history:
                    enqueue_df = pd.DataFrame(enqueue_history)

                    if not enqueue_df.empty:
                        fig.add_trace(go.Scatter(
                            x=enqueue_df["timestamp"],
                            y=enqueue_df["value"],
                            mode="lines",
                            name="Overall Enqueue FPS"
                        ))

                if write_history:
                    write_df = pd.DataFrame(write_history)

                    if not write_df.empty:
                        fig.add_trace(go.Scatter(
                            x=write_df["timestamp"],
                            y=write_df["value"],
                            mode="lines",
                            name="Frame Write FPS"
                        ))

                fig.update_layout(
                    title="Camera Enqueue vs Frame Write Performance",
                    height=350,
                    xaxis_title="Time",
                    yaxis_title="FPS",
                    hovermode="x unified"
                )

                st.plotly_chart(
                    fig,
                    use_container_width=True,
                    key="chart_camera_fps",
                )

            else:
                st.info("Collecting camera performance data...")
    
            st.markdown("---")
            st.subheader("📈 Live Sensor Plots")
            if len(st.session_state.sensor_data_history['imu']) > 2:

                imu_df = pd.DataFrame(
                    list(st.session_state.sensor_data_history['imu'])
                )

                fig = go.Figure()

                fig.add_trace(go.Scatter(
                    x=imu_df["time"],
                    y=imu_df["ax"],
                    name="Accel X"
                ))

                fig.add_trace(go.Scatter(
                    x=imu_df["time"],
                    y=imu_df["ay"],
                    name="Accel Y"
                ))

                fig.add_trace(go.Scatter(
                    x=imu_df["time"],
                    y=imu_df["az"],
                    name="Accel Z"
                ))

                fig.update_layout(
                    title="IMU Acceleration",
                    height=350,
                    xaxis_title="Time",
                    yaxis_title="g"
                )

                st.plotly_chart(
                    fig,
                    use_container_width=True,
                    key="chart_imu_accel",
                )


            if len(st.session_state.sensor_data_history['imu']) > 2:

                fig = go.Figure()

                fig.add_trace(go.Scatter(
                    x=imu_df["time"],
                    y=imu_df["gx"],
                    name="Gyro X"
                ))

                fig.add_trace(go.Scatter(
                    x=imu_df["time"],
                    y=imu_df["gy"],
                    name="Gyro Y"
                ))

                fig.add_trace(go.Scatter(
                    x=imu_df["time"],
                    y=imu_df["gz"],
                    name="Gyro Z"
                ))

                fig.update_layout(
                    title="Gyroscope",
                    height=350,
                    yaxis_title="dps"
                )

                st.plotly_chart(
                    fig,
                    use_container_width=True,
                    key="chart_imu_gyro",
                )

            if len(st.session_state.sensor_data_history['mag']) > 2:

                mag_df = pd.DataFrame(
                    list(st.session_state.sensor_data_history['mag'])
                )

                fig = go.Figure()

                for axis in ["mx","my","mz"]:
                    fig.add_trace(go.Scatter(
                        x=mag_df["time"],
                        y=mag_df[axis],
                        name=axis
                    ))

                fig.update_layout(
                    title="Magnetometer",
                    height=300
                )

                st.plotly_chart(
                    fig,
                    use_container_width=True,
                    key="chart_magnetometer",
                )

            if len(st.session_state.sensor_data_history['bmp']) > 2:
                bmp_df = pd.DataFrame(
                    list(st.session_state.sensor_data_history['bmp'])
                )
                fig = go.Figure()
                fig.add_trace(go.Scatter(
                    x=bmp_df["time"], y=bmp_df["temp"],
                    name="Temperature (°C)"
                ))
                fig.add_trace(go.Scatter(
                    x=bmp_df["time"], y=bmp_df["pressure"],
                    name="Pressure (hPa)", yaxis="y2"
                ))
                fig.update_layout(
                    title="Barometer",
                    height=320,
                    xaxis_title="Time",
                    yaxis_title="Temperature (°C)",
                    yaxis2=dict(
                        title="Pressure (hPa)", overlaying="y", side="right"
                    ),
                )
                st.plotly_chart(
                    fig,
                    use_container_width=True,
                    key="chart_barometer",
                )

            if len(st.session_state.sensor_data_history['gps']) > 1:
                gps_df = pd.DataFrame(
                    list(st.session_state.sensor_data_history['gps'])
                )
                fig = go.Figure()
                fig.add_trace(go.Scatter(
                    x=gps_df["lon"], y=gps_df["lat"],
                    mode="lines+markers", name="GPS track"
                ))
                fig.update_layout(
                    title="GPS Track",
                    height=320,
                    xaxis_title="Longitude",
                    yaxis_title="Latitude",
                )
                fig.update_xaxes(tickformat=".6f")
                fig.update_yaxes(tickformat=".6f")
                st.plotly_chart(
                    fig,
                    use_container_width=True,
                    key="chart_gps",
                )

            st.subheader("🖥️ Raspberry Pi CPU Usage")

            cpu_history = [
                item for item in (current_state.get('cpu_history') or [])
                if isinstance(item, dict)
                and 'timestamp' in item and 'cpu' in item
            ]

            if len(cpu_history) > 1:
                cpu_df = pd.DataFrame(cpu_history)

                fig = go.Figure()

                fig.add_trace(go.Scatter(
                    x=cpu_df["timestamp"],
                    y=cpu_df["cpu"],
                    mode="lines",
                    name="CPU Usage"
                ))

                fig.update_layout(
                    title="CPU Utilization",
                    height=300,
                    xaxis_title="Time",
                    yaxis_title="CPU Usage (%)",
                    yaxis=dict(range=[0, 100])
                )

                st.plotly_chart(
                    fig,
                    use_container_width=True,
                    key="chart_cpu",
                )

            else:
                st.info("Collecting CPU usage data...")
                # MODIFICATION: Plot Board Temperature from StateManager
            
            #board temperature plotting
            board_temp_history = [
                item for item in (
                    current_state.get('board_temperature_history') or []
                )
                if isinstance(item, dict)
                and 'timestamp' in item and 'temp' in item
            ]
            if len(board_temp_history) > 1:
                temp_df = pd.DataFrame(board_temp_history)
            
                fig = go.Figure()
                fig.add_trace(go.Scatter(
                    x=temp_df["timestamp"],
                    y=temp_df["temp"],
                    name="Board Temp (°C)",
                    line=dict(color='#FF6347') # Tomato red color
                ))
            
                fig.update_layout(
                    title="Raspberry Pi Board Temperature",
                    height=300,
                    xaxis_title="Time",
                    yaxis_title="Temperature (°C)"
                )
            
                # Streamlit 1.41.1 has no width argument, so use use_container_width.
                st.plotly_chart(
                    fig,
                    use_container_width=True,
                    key="chart_board_temp",
                )
            else:
                st.info("Collecting board temperature data...")
            
            st.subheader("Queue Size Over Time")
            if len(st.session_state.queue_history['sensor']) > 1 or len(st.session_state.queue_history['frame']) > 1:
                fig = go.Figure()
                if len(st.session_state.queue_history['sensor']) > 1:
                    fig.add_trace(go.Scatter(
                        x=list(range(len(st.session_state.queue_history['sensor']))),
                        y=list(st.session_state.queue_history['sensor']),
                        mode='lines+markers',
                        line=dict(color='#4CAF50'),
                        marker=dict(size=4),
                        name="Sensor Queue"
                    ))
                if len(st.session_state.queue_history['frame']) > 1:
                    fig.add_trace(go.Scatter(
                        x=list(range(len(st.session_state.queue_history['frame']))),
                        y=list(st.session_state.queue_history['frame']),
                        mode='lines+markers',
                        line=dict(color='#FF5733'),
                        marker=dict(size=4),
                        name="Frame Queue"
                    ))
                fig.update_layout(
                    title="Queue Size (Last 60 updates)",
                    xaxis_title="Updates (~1 s intervals)",
                    yaxis_title="Queue Size",
                    height=300,
                    margin=dict(l=40, r=20, t=40, b=40),
                    plot_bgcolor='rgba(0,0,0,0)',
                    paper_bgcolor='rgba(0,0,0,0)'
                )
                st.plotly_chart(
                    fig,
                    use_container_width=True,
                    key="chart_queue",
                )
            else:
                st.info("Collecting queue data...")

            thread_status = current_state.get('thread_status', {})
            if thread_status:
                st.subheader("Thread Status")
                cols = st.columns(min(3, len(thread_status)))
                for i, (name, status) in enumerate(thread_status.items()):
                    emoji = "🟢" if status.get('is_alive', False) else "🔴"
                    col_idx = i % len(cols) if len(cols) > 0 else 0
                    with cols[col_idx] if len(cols) > 0 else st:
                        st.markdown(f"**{name}**: {emoji}")

            errors = current_state.get('errors', [])
            if errors:
                st.subheader("⚠️ Recent Errors")
                seen = set()
                for err in reversed(errors):
                    if err not in seen:
                        seen.add(err)
                        st.error(err)
                    if len(seen) >= 5:
                        break

        elif current_status == 'starting':
            st.info(
                "🟡 Starting recording. Waiting for GPS lock, start delay, "
                "or camera calibration..."
            )

        elif current_status == 'completed':
            st.success("✅ Recording completed successfully!")
            st.subheader("Final Results")
            frame_m = _as_int(current_state.get('frame_m_count', 0))
            frame_t = _as_int(current_state.get('frame_t_count', 0))
            total_frames = frame_m + frame_t
            backend_name = str(current_state.get('backend') or 'python')
            st.caption(f"Backend: {backend_name}")

            fc1, fc2, fc3, fc4, fc = st.columns(5)

            with fc1:
                st.metric(
                    "📷 Camera 1 Frames",
                    f"{frame_m:,}"
                )

            with fc2:
                st.metric(
                    "🌡️ Camera 2 Frames",
                    f"{frame_t:,}"
                )

            with fc3:
                st.metric(
                    "📸 Total Frames",
                    f"{total_frames:,}"
                )
        
            with fc:
                queue_drops = _as_int(current_state.get('frames_queue_dropped', 0))
                other_drops = _as_int(current_state.get('frames_dropped', 0))
                st.metric(
                    "📸 dropped Frames",
                    f"{queue_drops + other_drops:,}",
                    f"queue {queue_drops:,}, write {other_drops:,}",
                    delta_color="off"
                )

            with fc4:
                st.metric(
                    "⏱️ Duration",
                    f"{_as_float(current_state.get('elapsed_time', 0)):.1f}s"
                )
        

        elif current_status == 'error':
            st.error("⚠️ Error occurred during recording.")
            errors = current_state.get('errors', [])
            if errors:
                st.subheader("Error Details")
                for err in list(dict.fromkeys(reversed(errors)))[:5]:
                    st.error(err)
        else:
            st.info("🔴 No active recording. Start a new session from the Control Panel.")
            history = get_run_history()

            last = next(
                (item for item in reversed(history) if isinstance(item, dict)),
                None,
            )
            if last is not None:
                st.subheader("Last Completed Run")
                lc1, lc2, lc3, lc4 = st.columns(4)
                with lc1: st.metric("Duration", str(last.get('Duration', 'N/A')))
                with lc2: st.metric("Frames", _fmt_count(last.get('Frames')))
                with lc3: st.metric("IMU Samples", _fmt_count(last.get('IMU Samples')))
                with lc4: st.metric("Backend", str(last.get('Backend', 'N/A')))

    render_live_dashboard()

# ============ TAB 3: RUN HISTORY ============
with tab3:
    st.header("Run History")
    if st.button("🔄 Refresh History"):
        st.cache_data.clear()
        st.rerun()

    history = get_run_history()
    if history and len(history) > 0:
        st.subheader(f"Total Runs: {len(history)}")

        # Validate each record is dict
        valid_history = [h for h in history if isinstance(h, dict)]
        if not valid_history:
            st.warning("History data is corrupted. No valid records found.")
        else:
            df = pd.DataFrame(valid_history)
            # Reorder columns if they exist
            col_order = [
                'Timestamp', 'Duration', 'Frames', 'IMU Samples',
                'GPS Points', 'Frames Dropped', 'Sensors Dropped',
                'Backend', 'Data Dir',
            ]
            existing_cols = [col for col in col_order if col in df.columns]
            df = df[existing_cols]

            st.dataframe(df, use_container_width=True, height=400)

            csv = df.to_csv(index=False).encode('utf-8')
            st.download_button(
                label="📥 Download History as CSV",
                data=csv,
                file_name="edgesyncdaq_history.csv",
                mime="text/csv",
                use_container_width=True
            )
    else:
        st.info("📭 No recording history available yet. Complete a recording to see it here.")

# ============ TAB 4: SYSTEM INFO ============
with tab4:
    st.header("System Information")

    if st.button("🔄 Refresh System Info"):
        get_storage_usage.clear()
        st.rerun()

    st.subheader("Daemon Status")
    running = is_collector_running()
    pid = st.session_state.state_manager.load_pid()
    collector_state = get_current_state()
    configured_backend = str(
        collector_state.get('backend')
        or cfg_default.get('backend', 'python')
    ).lower()
    sched_cfg_display = cfg_default.get('cpu_scheduling') or {}
    if isinstance(sched_cfg_display, dict):
        cpu_preset_display = str(
            sched_cfg_display.get('preset', 'hybrid_recommended')
        )
    else:
        cpu_preset_display = 'hybrid_recommended'
    if configured_backend == 'python':
        cpu_preset_display = 'n/a (Python)'

    sys_col1, sys_col2, sys_col3, sys_col4 = st.columns(4)
    with sys_col1:
        status_text = "🟢 Running" if running else "🔴 Stopped"
        st.metric("Status", status_text)
    with sys_col2:
        st.metric("Process ID", str(pid) if pid else "—")
    with sys_col3:
        st.metric("Backend", configured_backend)
    with sys_col4:
        st.metric("CPU preset", cpu_preset_display)

    st.subheader("Storage Usage")
    data_dir = Path(DATA_DIR)
    if data_dir.exists():
        try:
            file_count, total_size = get_storage_usage(str(data_dir))

            storage_col1, storage_col2 = st.columns(2)
            with storage_col1:
                st.metric("📁 Total Files", file_count)
            with storage_col2:
                st.metric("💽 Total Size", f"{total_size / (1024**2):.1f} MB")

            # Try to show disk space (optional)
            try:
                statvfs = os.statvfs(data_dir)
                free_gb = (statvfs.f_frsize * statvfs.f_bavail) / (1024**3)
                st.metric("🆓 Free Space", f"{free_gb:.1f} GB")
            except Exception:
                st.metric("🆓 Free Space", "N/A")
        except Exception as e:
            st.error(f"Could not calculate storage: {e}")
    else:
        st.warning("📁 Data directory not found. Recordings will create it automatically.")

    st.subheader("Hardware Status")
    if configured_backend in ('cpp', 'rust'):
        st.caption(
            "Native backends do not publish Python thread names; "
            "use the live counters on the Live Dashboard tab."
        )
    threads = collector_state.get("thread_status", {}) or {}
    collector_errors = collector_state.get("errors", []) or []

    def _thread_label(*names):
        alive = any(
            threads.get(name, {}).get("is_alive", False)
            for name in names
        )
        if alive:
            return "🟢 Active"
        if collector_errors:
            return "🔴 Error"
        return "⚪ Idle"

    hw_col1, hw_col2 = st.columns(2)

    with hw_col1:
        st.markdown("### Sensors")
        st.markdown(
            "\n".join([
                f"- 📸 **Camera**: {_thread_label('basler_loop', 'lwir_loop')}",
                f"- 📱 **IMU**: {_thread_label('imu_fifo')}",
                f"- 🧭 **Magnetometer**: {_thread_label('mag_loop')}",
                f"- 🌡️ **Barometer**: {_thread_label('bmp_loop')}",
            ])
        )

    with hw_col2:
        st.markdown("### GPS")
        gps_count = collector_state.get("gps_count", 0) or 0
        st.markdown(
            "\n".join([
                f"- 📍 **Module**: {_thread_label('gps_loop')}",
                f"- 📶 **Fixes**: {gps_count:,}",
                f"- ⚠️ **Errors**: {len(collector_errors)}",
            ])
        )
        if collector_errors:
            st.caption(str(collector_errors[-1]))

# ============ FOOTER ============
st.markdown("---")
footer_col1, footer_col2 = st.columns([1, 3])
with footer_col1:
    if st.session_state.auto_refresh:
        st.caption("🔄 Auto-refresh: ON")
    else:
        st.caption("⏸️ Auto-refresh: OFF")
with footer_col2:
    st.caption(f"Last updated: {time.strftime('%Y-%m-%d %H:%M:%S')}")
