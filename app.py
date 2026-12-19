import streamlit as st
import time
import pandas as pd
import plotly.graph_objects as go
import os
#from state_manager import StateManager
from EdgeSyncDAQ import StateManager
from EdgeSyncDAQ.utils.file_lock import read_json_file
from collections import deque
from pathlib import Path
import logging
import json

STARTUP_SETTINGS_FILE = Path("state/startup_settings.json")


logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

tmp = Path("state")
path = tmp / "collector_settings.json"

# Complete configuration schema matching DataCollector.__init__.
CONFIG_DEFAULTS = {
    "duration": 60.0,
    "enable_basler_cam": True,
    "enable_thermal_cam": True,
    "enable_imu": True,
    "enable_mag": True,
    "enable_bmp": True,
    "enable_gps": True,
    "enable_board_temperature": True,
    "enable_cpu_monitor": True,
    "target_imu_rate": 1000,
    "target_mag_rate": 100,
    "target_bmp_rate": 10,
    "target_gps_rate": 1,
    "ensure_gps_lock": True,
    "sensor_write_buffer_size": 1000,
    "compression_quality": 70,
    "num_frame_saver_threads": 2,
    "compress_frames": True,
    "cam1_fps_limit": None,
    "cam2_fps_limit": None,
    "cam1_exposure": 5000,
    "cam1_gain": 10,
    "enable_auto_exposure": False,
    "use_imu_FIFO": True,
    "fifo_max_samples": 200,
    "enable_sensor_queue": True,
    "enable_frame_queue": True,
    "sensor_queue_maxsize": 10000,
    "frame_queue_maxsize": 100,
    "frame_writer_batch_size": 1,
    "background_save_mode": "enabled",
    "use_cam1_moving_average": True,
    "use_cam2_moving_average": True,
    "cam1_offset_avg_size": 200,
    "cam1_calibration_frames": 10,
    "cam2_offset_avg_size": 200,
    "cam2_calibration_frames": 10,
    "use_cam1_outlier_rejection": True,
    "use_cam2_outlier_rejection": True,
    "starting_delay": 0,
    "exposure_interval": 10,
}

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

if 'error_messages' not in st.session_state:
    st.session_state.error_messages = deque(maxlen=10)

if 'queue_history' not in st.session_state:
    st.session_state.queue_history = {'sensor': deque(maxlen=60), 'frame': deque(maxlen=60)}

if 'sensor_data_history' not in st.session_state:
    st.session_state.sensor_data_history = {
        'imu': deque(maxlen=100),      # Store last 100 IMU readings
        'bmp': deque(maxlen=100),      # Store last 100 barometer readings
        'gps': deque(maxlen=100),      # Store last 100 GPS readings
        'mag': deque(maxlen=100)       # Store last 100 magnetometer readings
    }

if 'last_sensor_update' not in st.session_state:
    st.session_state.last_sensor_update = time.time()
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
def is_collector_running():
    try:
        pid = st.session_state.state_manager.load_pid()
        if not pid:
            return False
        os.kill(pid, 0)  # Check if process exists
        return True
    except OSError:
        # Process doesn't exist
        st.session_state.state_manager.clear_pid()
        return False
    except Exception as e:
        logger.error(f"Error checking if collector is running: {e}")
        return False

def get_current_state():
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
    try:
        history = st.session_state.state_manager.load_history()
        if not isinstance(history, list):
            logger.warning("History is not a list, resetting to empty")
            return []
        return history
    except Exception as e:
        logger.error(f"Error loading run history: {e}")
        return []

def send_start_command(config):
    try:
        st.session_state.state_manager.save_command('start', config)
        st.success("✅ Start command sent!")
        time.sleep(3)
        st.rerun()
    except Exception as e:
        st.error(f"❌ Failed to send start: {e}")

def send_stop_command():
    try:
        st.session_state.state_manager.save_command('stop')
        st.success("✅ Stop command sent!")
        time.sleep(3)
        st.rerun()
    except Exception as e:
        st.error(f"❌ Failed to send stop: {e}")

def get_latest_sensor_data():
    """Get the latest sensor readings from the system"""
    current_state = get_current_state()
    
    sensor_data = {
        'imu': {
            'accel': current_state.get('latest_accel', {'x': 0, 'y': 0, 'z': 0}),
            'gyro': current_state.get('latest_gyro', {'x': 0, 'y': 0, 'z': 0}),
            'temperature': current_state.get('imu_temperature', 0)
        }
    }
    return sensor_data


def get_latest_imu_data(data_dir="data"):
    """Read the latest IMU data from the most recent session's imu.csv"""
    base_path = Path(data_dir)
    if not base_path.exists(): return None
    subdirs = [d for d in base_path.iterdir() if d.is_dir()]
    if not subdirs: return None
        
    latest_dir = max(subdirs, key=lambda d: d.name)
    imu_file = latest_dir / "imu.csv"    
    try:
        with open(imu_file, 'r') as f:
            try:
                # Efficiently grab ONLY the last line without loading the whole file
                last_line = deque(f, maxlen=1)[0]
            except IndexError:
                return None # File is empty or only has header
            
            parts = last_line.strip().split(',')
            if len(parts) >= 7 and parts[0] != 'ts':
                return {
                    'timestamp': float(parts[0]),
                    'accel': {'x': float(parts[1]), 'y': float(parts[2]), 'z': float(parts[3])},
                    'gyro': {'x': float(parts[4]), 'y': float(parts[5]), 'z': float(parts[6])}
                }
    except Exception as e:
        logger.error(f"Error reading imu.csv: {e}")
    return None

def get_latest_bmp_data(data_dir="data"):
    """Efficiently grabs the last line of the most recent bmp.csv for Streamlit UI"""
    base_path = Path(data_dir)
    if not base_path.exists(): return None
    
    subdirs = [d for d in base_path.iterdir() if d.is_dir()]
    if not subdirs: return None
        
    latest_dir = max(subdirs, key=lambda d: d.name)
    bmp_file = latest_dir / "bmp.csv"
    
    if not bmp_file.exists(): return None
        
    try:
        with open(bmp_file, 'r') as f:
            # deque with maxlen=1 efficiently grabs ONLY the last line without loading the whole file
            try:
                last_line = deque(f, maxlen=1)[0]
            except IndexError:
                return None # File is empty
            
            parts = last_line.strip().split(',')
            # Ensure it's valid data and not the header row
            if len(parts) >= 3 and parts[0] != 'ts': 
                return {
                    'temp': float(parts[1]),
                    'pressure': float(parts[2])
                }
    except Exception as e:
        logger.error(f"Error reading bmp.csv: {e}")
        
    return None

def get_latest_gps_data(data_dir="data"):
    """Read the latest GPS data from the most recent session's gps.csv"""
    base_path = Path(data_dir)
    if not base_path.exists(): return None
    subdirs = [d for d in base_path.iterdir() if d.is_dir()]
    if not subdirs: return None
        
    latest_dir = max(subdirs, key=lambda d: d.name)
    gps_file = latest_dir / "gps.csv"
    
    if not gps_file.exists(): return None
        
    try:
        with open(gps_file, 'r') as f:
            try:
                last_line = deque(f, maxlen=1)[0]
            except IndexError:
                return None
            
            last_line = last_line.strip().split(',')
            if len(last_line) >= 8 and last_line[0] != 'ts':
                return {
                    'latitude': last_line[1],
                    'longitude': last_line[2],
                    'altitude': last_line[3],
                    'units': last_line[4],
                    'num_sats': last_line[5],
                    'gps_qual': last_line[6]
                }
    except Exception as e:
        logger.error(f"Error reading gps.csv: {e}")
    return None

def get_latest_mag_data(data_dir="data"):
    """Read the latest Magnetometer data from the most recent session's mag.csv"""
    base_path = Path(data_dir)
    if not base_path.exists(): return None
    subdirs = [d for d in base_path.iterdir() if d.is_dir()]
    if not subdirs: return None
        
    latest_dir = max(subdirs, key=lambda d: d.name)
    mag_file = latest_dir / "mag.csv"
    
    if not mag_file.exists(): return None
        
    try:
        with open(mag_file, 'r') as f:
            try:
                last_line = deque(f, maxlen=1)[0]
            except IndexError:
                return None
            
            parts = last_line.strip().split(',')
            if len(parts) >= 4 and parts[0] != 'ts':
                return {'x': parts[1], 'y': parts[2], 'z': parts[3]}
    except Exception as e:
        logger.error(f"Error reading mag.csv: {e}")
    return None

import cv2
from pathlib import Path
def get_latest_frame_m(data_dir="data"):
    """
    Read the latest camera frame from the 'frame_m' directory 
    inside the most recent session folder.
    """
    base_path = Path(data_dir)
    if not base_path.exists():
        return None
    
    # find the last saving directory folder (like 2026-06-02_13-32-17)
    subdirs = [d for d in base_path.iterdir() if d.is_dir()]
    if not subdirs:
        return None
        
    latest_dir = max(subdirs, key=lambda d: d.name)
    
        # Main camera folder (frame_m)
    frame_m_dir = latest_dir / "frame_m"
    
    if not frame_m_dir.exists() or not frame_m_dir.is_dir():
        return None
        
        # Find image files in folder (jpg or png)
    image_files = [f for f in frame_m_dir.iterdir() if f.is_file() and f.suffix.lower() in ['.jpg', '.jpeg', '.png']]
    
    if not image_files:
        return None
        
        # Find newest file by name (filenames are timestamps or frame numbers)
    latest_image_file = max(image_files, key=lambda f: f.name)
    
    try:
        # خواندن تصویر با OpenCV
        frame = cv2.imread(str(latest_image_file))
        
        if frame is not None:
            # تبدیل فرمت رنگی از BGR (استاندارد OpenCV) به RGB (استاندارد Streamlit)
            frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            return frame_rgb
            
    except Exception as e:
        logger.error(f"Error reading image {latest_image_file}: {e}")
        
    return None


import subprocess

def get_autostart_status():
    try:
        result = subprocess.run(
            [
                "sudo",
                "/usr/bin/systemctl",
                "is-enabled",
                "recorder.service"
            ],
            capture_output=True,
            text=True
        )

        return result.stdout.strip() == "enabled"

    except Exception:
        return False
    
def update_autostart():
    enabled = st.session_state.autostart_toggle

    action = "enable" if enabled else "disable"

    try:
        subprocess.run(
            [
                "sudo",
                "/usr/bin/systemctl",
                action,
                "recorder.service"
            ],
            check=True,
            capture_output=True,
            text=True
        )

        st.session_state.autostart_message = (
            "Auto-start enabled successfully."
            if enabled
            else "Auto-start disabled successfully."
        )

    except subprocess.CalledProcessError as e:
        st.session_state.autostart_message = (
            f"Failed to update auto-start: {e.stderr}"
        )



def load_startup_delay():
    try:
        with open(STARTUP_SETTINGS_FILE, "r") as f:
            settings = json.load(f)
        return int(settings.get("delay_seconds", 30))
    except (FileNotFoundError, json.JSONDecodeError, ValueError):
        return 30

def save_startup_settings(auto_start, delay):
    settings = {
        "auto_start_recording": auto_start,
        "delay_seconds": int(delay)
    }

    with open(STARTUP_SETTINGS_FILE, "w") as f:
        json.dump(settings, f, indent=4)

# ============ TABS ============
tab1, tab2, tab3, tab4= st.tabs(["🎛️ Control Panel", "📊 Live Dashboard", "📜 Run History", "⚙️ System Info"])



# ============ TAB 1: CONTROL PANEL ============
with tab1:
    st.subheader("System Settings")

    current_status = get_autostart_status()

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

    delay = st.number_input(
        "Startup Delay (seconds)",
        min_value=0,
        max_value=3600,
        value=load_startup_delay(),
        step=5,
        help="Time to wait before starting data collection after boot."
    )

    # if st.button("Save Startup Settings"):
    #     save_startup_settings(
    #         auto_start=auto_start_recording,
    #         delay=delay
    #     )
    #     st.success("Startup settings saved!")
    st.header("Control Panel")
    current_state = get_current_state()
    current_status = current_state.get('status', 'idle')
    running = is_collector_running()

    status_display = {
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
        "Enable Basler auto-exposure (changes exposure during recording)",
        value=bool(cfg_default.get("enable_auto_exposure", False))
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
                "Barometer Rate (Hz)", min_value=1, max_value=50,
                value=int(cfg_default["target_bmp_rate"]), step=1
            )

        g1, g2 = st.columns(2)
        with g1:
            target_gps_rate = st.number_input(
                "GPS Rate (Hz)", min_value=1, max_value=100,
                value=int(cfg_default["target_gps_rate"]), step=1
            )
        with g2:
            ensure_gps = st.checkbox(
                "Wait for GPS Lock", value=bool(cfg_default["ensure_gps_lock"])
            )

    # Timestamp synchronization
    with st.expander("⏱️ Camera Timestamp Synchronization", expanded=False):
        t1, t2 = st.columns(2)
        with t1:
            use_cam1_moving_average = st.checkbox(
                "Basler moving average",
                value=bool(cfg_default["use_cam1_moving_average"])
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
            fifo_max_samples = st.number_input(
                "FIFO max samples", min_value=1, max_value=1000,
                value=int(cfg_default["fifo_max_samples"]), step=1
            )
        with q2:
            enable_frame_queue = st.checkbox(
                "Enable frame queue", value=bool(cfg_default["enable_frame_queue"])
            )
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
                "Duration (seconds)", min_value=1.0,
                value=float(cfg_default["duration"]), step=1.0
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

    st.subheader("Actions")
    btn_col1, btn_col2, btn_col3 = st.columns(3)
    with btn_col1:
        if st.button("▶️ Start Recording", type="primary", disabled=(current_status == 'running')):
            config = {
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
                'ensure_gps_lock': ensure_gps,

                # Camera acquisition
                'cam1_fps_limit': cam1_fps_limit,
                'cam2_fps_limit': cam2_fps_limit,
                'cam1_exposure': cam1_exposure,
                'cam1_gain': cam1_gain,
                'enable_auto_exposure': enable_auto_exposure,

                # IMU / FIFO
                'use_imu_FIFO': use_imu_FIFO,
                'fifo_max_samples': fifo_max_samples,

                # Queues / pipeline
                'enable_sensor_queue': enable_sensor_queue,
                'enable_frame_queue': enable_frame_queue,
                'sensor_queue_maxsize': sensor_queue_maxsize,
                'frame_queue_maxsize': frame_queue_maxsize,
                'frame_writer_batch_size': frame_writer_batch_size,
                'background_save_mode': background_save_mode,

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
                'starting_delay': delay
            }
            send_start_command(config)

    with btn_col2:
        if st.button(
            "⏹️ Stop Recording",
            disabled=(current_status != 'running' or not running)
        ):
            send_stop_command()



# ============ TAB 2: LIVE DASHBOARD ============
with tab2:
    st.header("Live Dashboard")
    st.session_state.auto_refresh = st.checkbox("Auto-refresh dashboard", value=st.session_state.auto_refresh)

    current_state = get_current_state()
    current_status = current_state.get('status', 'idle')

    if current_status == 'running':
        st.session_state.queue_history['sensor'].append(current_state.get('sensor_queue_size', 0))
        st.session_state.queue_history['frame'].append(current_state.get('frame_queue_size', 0))
      
        st.subheader("Recording Progress")
        elapsed = current_state.get('elapsed_time', 0)
        duration_val = current_state.get('duration', 0)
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
        latest_imu = get_latest_imu_data()
        latest_gps = get_latest_gps_data()
        latest_bmp = get_latest_bmp_data()
        latest_mag = get_latest_mag_data()

        
        # ==========================
        # Store live sensor history
        # ==========================

        now = time.time()


        if latest_imu:
            accel = latest_imu["accel"]
            gyro = latest_imu["gyro"]

            st.session_state.sensor_data_history['imu'].append({
                "time": now,
                "ax": accel["x"],
                "ay": accel["y"],
                "az": accel["z"],
                "gx": gyro["x"],
                "gy": gyro["y"],
                "gz": gyro["z"],
            })


        if latest_mag:
            st.session_state.sensor_data_history['mag'].append({
                "time": now,
                "mx": float(latest_mag["x"]),
                "my": float(latest_mag["y"]),
                "mz": float(latest_mag["z"]),
            })


        if latest_bmp:
            st.session_state.sensor_data_history['bmp'].append({
                "time": now,
                "temp": latest_bmp["temp"],
                "pressure": latest_bmp["pressure"]
            })
                # Update loop
        # latest_m = get_latest_frame_m()
        
        # camera_m_placeholder = st.empty()
        
        # if latest_m is not None:
        #     camera_m_placeholder.image(latest_m, width='stretch')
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

            # ایجاد ۵ ستون برای نمایش دیتای GPS
            gps_c1, gps_c2, gps_c3, gps_c4, gps_c5 = st.columns(5)
            
            with gps_c1: 
                st.metric("Latitude", f"{lat:.5f}" if isinstance(lat, float) else str(lat))
            
            with gps_c2: 
                st.metric("Longitude", f"{lon:.5f}" if isinstance(lon, float) else str(lon))
            
            with gps_c3: 
                st.metric("Altitude", f"{alt} m" if alt != '' else "N/A")
            
            with gps_c4: 
                st.metric("Satellites", str(sats))
            
            with gps_c5:
                                # Convert quality code to text
                fix_status = "Searching..."
                if str(qual) == '1': fix_status = "3D Fix"
                elif str(qual) == '2': fix_status = "DGPS Fix"
                
                st.metric("Fix Quality", fix_status)
        else:
            st.warning("Waiting for GPS data to be written to disk...")
        
        if latest_mag:
                        # Read magnetic field values
            mag_x = latest_mag.get('x', 0)
            mag_y = latest_mag.get('y', 0)
            mag_z = latest_mag.get('z', 0)

            # ایجاد ۳ ستون برای نمایش محورها
            mag_c1, mag_c2, mag_c3 = st.columns(3)
            
            with mag_c1: 
                st.metric("Mag X", f"{float(mag_x):.3f}")
            
            with mag_c2: 
                st.metric("Mag Y", f"{float(mag_y):.3f}")
            
            with mag_c3: 
                st.metric("Mag Z", f"{float(mag_z):.3f}")
        else:
            st.warning("Waiting for Magnetometer (MAG) data to be written to disk...")
        st.markdown("---")

        # --- SYSTEM METRICS (From State Manager) ---
        st.subheader("System Performance")
        m1, m2, m3, m4, m5 = st.columns(5)
        #with m1: st.metric("📸 Frames", f"{current_state.get('frame_count', 0):,}", f"{current_state.get('camera_fps', 0):.1f} FPS")
        # with m2: st.metric("📱 IMU", f"{current_state.get('imu_count', 0):,}", f"{current_state.get('imu_rate', 0):.0f} Hz")
        # with m3: st.metric("🧭 Mag", f"{current_state.get('mag_count', 0):,}", f"{current_state.get('mag_rate', 0):.0f} Hz")
        # with m4: st.metric("🌡️ BMP", f"{current_state.get('bmp_count', 0):,}", f"{current_state.get('bmp_rate', 0):.0f} Hz")
        # with m5: st.metric("📍 GPS", f"{current_state.get('gps_count', 0):,}", f"{current_state.get('gps_rate', 0):.0f} Hz")
        # st.subheader("System Performance")

        p1, p2, p3, p4, p5 = st.columns(5)

        with p1:
            st.metric(
                "📷 Camera 1",
                f"{current_state.get('frame_m_count', 0):,}",
                f"{current_state.get('camera1_enqueue_fps', 0):.1f} FPS"
            )

        with p2:
            st.metric(
                "🌡️ Camera 2",
                f"{current_state.get('frame_t_count', 0):,}",
                f"{current_state.get('camera2_enqueue_fps', 0):.1f} FPS"
            )

        with p3:
            st.metric(
                "📥 Overall Enqueue",
                f"{current_state.get('overall_enqueue_fps', 0):.1f} FPS"
            )

        with p4:
            st.metric(
                "💾 Frame Write",
                f"{current_state.get('frame_write_fps', 0):.1f} FPS"
            )

        with p5:
            st.metric(
                "⚠️ Frames Dropped",
                f"{current_state.get('frames_dropped', 0):,}"
            )
        s1, s2, s3, s4, s5 = st.columns(5)

        with s1:
            st.metric(
                "📱 IMU",
                f"{current_state.get('imu_count', 0):,}",
                f"{current_state.get('imu_rate', 0):.0f} Hz"
            )

        with s2:
            st.metric(
                "🧭 Magnetometer",
                f"{current_state.get('mag_count', 0):,}",
                f"{current_state.get('mag_rate', 0):.0f} Hz"
            )

        with s3:
            st.metric(
                "🌡️ Barometer",
                f"{current_state.get('bmp_count', 0):,}",
                f"{current_state.get('bmp_rate', 0):.0f} Hz"
            )

        with s4:
            st.metric(
                "📍 GPS",
                f"{current_state.get('gps_count', 0):,}"
            )

        with s5:
            st.metric(
                "⚠️ Sensors Dropped",
                f"{current_state.get('sensors_dropped', 0):,}"
            )
            
            
        #############################################################################
        st.markdown("---")
        st.subheader("📈 Camera Pipeline Performance")

        enqueue_history = current_state.get(
            'overall_enqueue_fps_history', []
        )

        write_history = current_state.get(
            'frame_write_fps_history', []
        )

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

            st.plotly_chart(fig, width="stretch")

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
                width='stretch'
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
                width='stretch'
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
                width='stretch'
            )

        st.subheader("🖥️ Raspberry Pi CPU Usage")

        cpu_history = current_state.get('cpu_history', [])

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

            st.plotly_chart(fig, width="stretch")

        else:
            st.info("Collecting CPU usage data...")
            # MODIFICATION: Plot Board Temperature from StateManager
            
        #board temperature plotting
        board_temp_history = current_state.get('board_temperature_history', [])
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
            
            # Note: Replaced invalid width='stretch' with use_container_width=True
            st.plotly_chart(fig, use_container_width=True)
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
            st.plotly_chart(fig, width='stretch')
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

    elif current_status == 'completed':
        st.success("✅ Recording completed successfully!")
        st.subheader("Final Results")
        total_frames = (
            current_state.get('frame_m_count', 0)
            + current_state.get('frame_t_count', 0)
        )

        fc1, fc2, fc3, fc4, fc = st.columns(5)

        with fc1:
            st.metric(
                "📷 Camera 1 Frames",
                f"{current_state.get('frame_m_count', 0):,}"
            )

        with fc2:
            st.metric(
                "🌡️ Camera 2 Frames",
                f"{current_state.get('frame_t_count', 0):,}"
            )

        with fc3:
            st.metric(
                "📸 Total Frames",
                f"{total_frames:,}"
            )
        
        with fc:
            st.metric(
                "📸 dropped Frames",
                f"{current_state.get('frames_dropped', 0):,}"
            )

        with fc4:
            st.metric(
                "⏱️ Duration",
                f"{current_state.get('elapsed_time', 0):.1f}s"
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

        if history:
            st.subheader("Last Completed Run")
            last = history[-1]
            lc1, lc2, lc3 = st.columns(3)
            with lc1: st.metric("Duration", last.get('Duration', 'N/A'))
            with lc2: st.metric("Frames", f"{last.get('Frames', 0):,}")
            with lc3: st.metric("IMU Samples", f"{last.get('IMU Samples', 0):,}")

    # THE ENGINE: This makes the dashboard "Live"
    if st.session_state.auto_refresh and current_status == 'running':
        time.sleep(1.0) # Reduced from 2.0s to 1.0s for a snappier live data feel
        st.rerun()
# with tab2:
#     st.header("Live Dashboard")
#     st.session_state.auto_refresh = st.checkbox("Auto-refresh dashboard", value=st.session_state.auto_refresh)

#     current_state = get_current_state()
#     current_status = current_state.get('status', 'idle')

#     if current_status == 'running':
#         st.session_state.queue_history['sensor'].append(current_state.get('sensor_queue_size', 0))
#         st.session_state.queue_history['frame'].append(current_state.get('frame_queue_size', 0))

#         st.subheader("Recording Progress")
#         elapsed = current_state.get('elapsed_time', 0)
#         duration_val = current_state.get('duration', 0)
#         progress = min(elapsed / duration_val, 1.0) if duration_val > 0 else 0

#         pcol1, pcol2 = st.columns([4, 1])  # Removed third column
#         with pcol1:
#             st.progress(progress)
#         with pcol2:
#             st.metric("Elapsed", f"{elapsed:.1f}s")

#         st.subheader("Real-time Metrics")
#         m1, m2, m3, m4, m5 = st.columns(5)
#         with m1: st.metric("📸 Frames", f"{current_state.get('frame_count', 0):,}", f"{current_state.get('camera_fps', 0):.1f} FPS")
#         with m2: st.metric("📱 IMU", f"{current_state.get('imu_count', 0):,}", f"{current_state.get('imu_rate', 0):.0f} Hz")
#         with m3: st.metric("🧭 Mag", f"{current_state.get('mag_count', 0):,}", f"{current_state.get('mag_rate', 0):.0f} Hz")
#         with m4: st.metric("🌡️ BMP", f"{current_state.get('bmp_count', 0):,}", f"{current_state.get('bmp_rate', 0):.0f} Hz")
#         with m5: st.metric("📍 GPS", f"{current_state.get('gps_count', 0):,}", f"{current_state.get('gps_rate', 0):.0f} Hz")

#         st.subheader("Queue Size Over Time")
#         if len(st.session_state.queue_history['sensor']) > 1 or len(st.session_state.queue_history['frame']) > 1:
#             fig = go.Figure()
#             if len(st.session_state.queue_history['sensor']) > 1:
#                 fig.add_trace(go.Scatter(
#                     x=list(range(len(st.session_state.queue_history['sensor']))),
#                     y=list(st.session_state.queue_history['sensor']),
#                     mode='lines+markers',
#                     line=dict(color='#4CAF50'),
#                     marker=dict(size=4),
#                     name="Sensor Queue"
#                 ))
#             if len(st.session_state.queue_history['frame']) > 1:
#                 fig.add_trace(go.Scatter(
#                     x=list(range(len(st.session_state.queue_history['frame']))),
#                     y=list(st.session_state.queue_history['frame']),
#                     mode='lines+markers',
#                     line=dict(color='#FF5733'),
#                     marker=dict(size=4),
#                     name="Frame Queue"
#                 ))
#             fig.update_layout(
#                 title="Queue Size (Last 60 updates)",
#                 xaxis_title="Updates (2s intervals)",
#                 yaxis_title="Queue Size",
#                 height=300,
#                 margin=dict(l=40, r=20, t=40, b=40),
#                 plot_bgcolor='rgba(0,0,0,0)',
#                 paper_bgcolor='rgba(0,0,0,0)'
#             )
#             st.plotly_chart(fig, width='stretch')
#         else:
#             st.info("Collecting queue data...")

#         thread_status = current_state.get('thread_status', {})
#         if thread_status:
#             st.subheader("Thread Status")
#             cols = st.columns(min(3, len(thread_status)))
#             for i, (name, status) in enumerate(thread_status.items()):
#                 emoji = "🟢" if status.get('is_alive', False) else "🔴"
#                 col_idx = i % len(cols) if len(cols) > 0 else 0
#                 with cols[col_idx] if len(cols) > 0 else st:
#                     st.markdown(f"**{name}**: {emoji}")

#         errors = current_state.get('errors', [])
#         if errors:
#             st.subheader("⚠️ Recent Errors")
#             seen = set()
#             for err in reversed(errors):
#                 if err not in seen:
#                     seen.add(err)
#                     st.error(err)
#                 if len(seen) >= 5:
#                     break

#     elif current_status == 'completed':
#         st.success("✅ Recording completed successfully!")
#         st.subheader("Final Results")
#         # ONLY show Frames, IMU, Elapsed — NO GPS/BMP here (as requested)
#         fc1, fc2, fc3 = st.columns(3)
#         with fc1: st.metric("📸 Total Frames", f"{current_state.get('frame_count', 0):,}")
#         with fc2: st.metric("📱 IMU Samples", f"{current_state.get('imu_count', 0):,}")
#         with fc3: st.metric("⏱️ Duration", f"{current_state.get('elapsed_time', 0):.1f}s")

#     elif current_status == 'error':
#         st.error("⚠️ Error occurred during recording.")
#         errors = current_state.get('errors', [])
#         if errors:
#             st.subheader("Error Details")
#             for err in list(dict.fromkeys(reversed(errors)))[:5]:
#                 st.error(err)
#     else:
#         st.info("🔴 No active recording. Start a new session from the Control Panel.")
#         history = get_run_history()
#         if history:
#             st.subheader("Last Completed Run")
#             last = history[-1]
#             lc1, lc2, lc3 = st.columns(3)
#             with lc1: st.metric("Duration", last.get('Duration', 'N/A'))
#             with lc2: st.metric("Frames", f"{last.get('Frames', 0):,}")
#             with lc3: st.metric("IMU Samples", f"{last.get('IMU Samples', 0):,}")

#     if st.session_state.auto_refresh and current_status == 'running':
#         time.sleep(2)
#         st.rerun()

# ============ TAB 3: RUN HISTORY ============
with tab3:
    st.header("Run History")
    if st.button("🔄 Refresh History"):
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
            col_order = ['Timestamp', 'Duration', 'Frames', 'IMU Samples', 'GPS Points']
            existing_cols = [col for col in col_order if col in df.columns]
            df = df[existing_cols]

            st.dataframe(df, width='stretch', height=400)

            csv = df.to_csv(index=False).encode('utf-8')
            st.download_button(
                label="📥 Download History as CSV",
                data=csv,
                file_name="vio_recorder_history.csv",
                mime="text/csv",
                width='stretch'
            )
    else:
        st.info("📭 No recording history available yet. Complete a recording to see it here.")

# ============ TAB 4: SYSTEM INFO ============
with tab4:
    st.header("System Information")

    if st.button("🔄 Refresh System Info"):
        st.rerun()

    st.subheader("Daemon Status")
    running = is_collector_running()
    pid = st.session_state.state_manager.load_pid()

    sys_col1, sys_col2 = st.columns(2)
    with sys_col1:
        status_text = "🟢 Running" if running else "🔴 Stopped"
        st.metric("Status", status_text)
    with sys_col2:
        st.metric("Process ID", str(pid) if pid else "—")

    st.subheader("Storage Usage")
    data_dir = Path("data")
    if data_dir.exists():
        try:
            total_size = 0
            file_count = 0
            for filepath in data_dir.rglob("*"):
                if filepath.is_file():
                    total_size += filepath.stat().st_size
                    file_count += 1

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
    hw_col1, hw_col2 = st.columns(2)

    with hw_col1:
        st.markdown("### Sensors")
        st.markdown("""
        - 📸 **Camera**: Ready
        - 📱 **IMU**: Ready
        - 🧭 **Magnetometer**: Ready
        - 🌡️ **Barometer**: Ready
        """)

    with hw_col2:
        st.markdown("### GPS")
        st.markdown("""
        - 📍 **Module**: Ready
        - 🔌 **Serial**: Active
        - 📶 **Fix**: Checking...
        """)
        # In future: add real GPS fix status from state

    # Display recent app-level errors
    if len(st.session_state.error_messages) > 0:
        st.subheader("Application Logs")
        for msg in reversed(st.session_state.error_messages):
            st.caption(msg)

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
