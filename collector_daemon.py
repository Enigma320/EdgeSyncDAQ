# collector_daemon.py
import time
import os
import signal
import sys
import json
import logging
import logging.handlers
import threading
from edgesyncdaq import DataCollector
from edgesyncdaq import StateManager
from edgesyncdaq.utils.file_lock import file_lock



logger = logging.getLogger(__name__)


def configure_logging():
    """Set up rotating file logging next to this script and console logging."""
    log_path = os.path.join(
        os.path.dirname(os.path.abspath(__file__)), "collector_daemon.log"
    )
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(message)s",
        handlers=[
            logging.handlers.RotatingFileHandler(
                log_path, maxBytes=5 * 1024 * 1024, backupCount=2
            ),
            logging.StreamHandler(sys.stdout),
        ],
    )

# Set by the top-level signal handler; the main loop does the cleanup.
_shutdown_event = threading.Event()


def _request_shutdown(signum, frame):
    """Signal handler: only set the shutdown event, no locks or logging."""
    _shutdown_event.set()


class PersistentCollector:
    def __init__(self, shutdown_event=None):
        self.state_manager = StateManager()
        self.collector = None
        self.running = False
        self.pid = os.getpid()
        self.config = None
        self.shutdown_event = (
            shutdown_event if shutdown_event is not None else _shutdown_event
        )
        
        logger.info(f"PersistentCollector initialized with PID {self.pid}")
    
    def _signal_handler(self, signum, frame):
        """Request shutdown without taking locks or logging."""
        self.shutdown_event.set()
    
    def start_with_config(self, config):
        """Start data collection with given config"""
        logger.info("Starting collector with config")
        
        # Save the PID, but save the config only after validation succeeds.
        self.state_manager.save_pid(self.pid)
        self.config = config
        
        try:
            # Create collector from the current configuration.
            self.collector = DataCollector(**config)
            self.state_manager.save_config(config)

            # Publish the starting state so the UI can show it and enable Stop.
            self._update_state({"status": "starting"})

            # Run start_async() in a worker thread, so the daemon keeps
            # polling stop commands and the shutdown event while start_async
            # waits for a GPS lock or the starting delay.
            start_result = {}

            def _start_worker():
                try:
                    start_result["ok"] = self.collector.start_async()
                except Exception as exc:
                    start_result["error"] = exc

            start_thread = threading.Thread(
                target=_start_worker,
                name="daemon_start",
                daemon=True,
            )
            start_thread.start()

            cancel_requested = False
            while start_thread.is_alive():
                if self.shutdown_event.is_set():
                    cancel_requested = True
                if cancel_requested:
                    self.collector.stop_event.set()
                # Poll commands without calling stop() here, so startup and
                # teardown never run at the same time in two threads.
                for cmd in self.state_manager.get_pending_commands():
                    cmd_type = cmd.get("type")
                    if cmd_type == "stop":
                        logger.info("Stop command received during startup")
                        cancel_requested = True
                        self.collector.stop_event.set()
                    elif cmd_type == "start":
                        logger.warning(
                            "Start command received while already starting"
                        )
                start_thread.join(timeout=0.1)

            if cancel_requested or self.shutdown_event.is_set():
                if "error" not in start_result and bool(start_result.get("ok")):
                    self.stop()
                else:
                    if "error" in start_result:
                        logger.warning(
                            "Startup raised during cancellation: %s",
                            start_result["error"],
                        )
                    if self.collector is not None:
                        self.collector.stop_event.set()
                    self._update_state({"status": "idle"})
                logger.info("Collector start cancelled")
                return False

            if "error" in start_result:
                raise start_result["error"]

            success = bool(start_result.get("ok"))
            if success:
                self.running = True
                logger.info("Collector started successfully")
                self._update_state_loop()
                return True
            else:
                if self.collector.stop_event.is_set():
                    logger.info("Collector start cancelled")
                    self._update_state({"status": "idle"})
                else:
                    error_msg = "Failed to start collector "
                    logger.error(error_msg)
                    self._update_state(
                        {"status": "error", "errors": [error_msg]}
                    )
                return False

        except Exception as e:
            error_msg = f"Exception starting collector: {str(e)}"
            logger.exception(error_msg)
            self._update_state({"status": "error", "errors": [error_msg]})
            return False
    
    def _history_record(self, diagnostics):
        """Build one run_history.json record from diagnostics."""
        if not isinstance(diagnostics, dict):
            diagnostics = {}
        return {
            'Timestamp': time.strftime('%Y-%m-%d %H:%M:%S'),
            'Duration': f"{diagnostics.get('elapsed_time', 0):.1f}s",
            'Frames': (
                diagnostics.get('frame_m_count', 0)
                + diagnostics.get('frame_t_count', 0)
            ),
            'IMU Samples': diagnostics.get('imu_count', 0),
            'GPS Points': diagnostics.get('gps_count', 0),
        }

    def stop(self):
        """Stop data collection and record the run in history."""
        logger.info("Stopping collector")
        diagnostics = None
        try:
            if self.collector:
                try:
                    self.collector.stop_async()
                    diagnostics = self.collector.get_diagnostics()
                    logger.info("Collector stopped successfully")
                except Exception as e:
                    logger.exception(f"Error stopping collector: {e}")
        finally:
            if diagnostics is not None:
                self.state_manager.add_to_history(
                    self._history_record(diagnostics)
                )
            self.running = False
            self.collector = None
        
        # Update state only. The daemon process may stay alive for the next
        # recording, so the PID file is not removed here. It is removed when
        # the process exits.
        self._update_state({"status": "idle"})
    
    def _diagnostic_state_fields(self, diagnostics):
        r"""Build the shared diagnostics fields for state snapshots.

        Histories are copied to plain lists so JSON serialization is safe
        while background threads append to the original deques.
        """
        return {
            # Frame statistics
            "frame_m_count": diagnostics.get('frame_m_count', 0),
            "frame_t_count": diagnostics.get('frame_t_count', 0),
            "frames_dropped": diagnostics.get('frames_dropped', 0),
            "frames_queue_dropped": diagnostics.get('frames_queue_dropped', 0),
            "data_dir": str(self.collector.data_dir),

            # Sensor statistics
            "sensors_dropped": diagnostics.get('sensors_dropped', 0),
            "imu_count": diagnostics.get('imu_count', 0),
            "mag_count": diagnostics.get('mag_count', 0),
            "bmp_count": diagnostics.get('bmp_count', 0),
            "gps_count": diagnostics.get('gps_count', 0),
            "board_count": diagnostics.get('board_count', 0),

            # Write statistics
            "write_count": diagnostics.get('write_count', 0),

            # Rates
            "camera1_enqueue_fps": diagnostics.get('camera1_enqueue_fps', 0.0),
            "camera2_enqueue_fps": diagnostics.get('camera2_enqueue_fps', 0.0),
            "overall_enqueue_fps": diagnostics.get('overall_enqueue_fps', 0.0),
            "frame_write_fps": diagnostics.get('frame_write_fps', 0.0),
            "imu_rate": diagnostics.get('imu_rate', 0.0),
            "mag_rate": diagnostics.get('mag_rate', 0.0),
            "bmp_rate": diagnostics.get('bmp_rate', 0.0),

            # Histories
            "board_temperature_history": list(
                diagnostics.get('board_temperature_history', [])
            ),
            "cpu_history": list(
                diagnostics.get('cpu_history', [])
            ),
            "frame_write_fps_history": list(
                diagnostics.get('frame_write_fps_history', [])
            ),
            "overall_enqueue_fps_history": list(
                diagnostics.get('overall_enqueue_fps_history', [])
            ),

            # Other diagnostics
            "start_board_temperature_c": diagnostics.get(
                'start_board_temperature_c', 0.0
            ),
            "errors": (
                list(diagnostics.get('errors', []))[-10:]
                if diagnostics.get('errors') else []
            ),
            "thread_status": diagnostics.get('thread_status', {}),
            "delta_m_outliers_count": diagnostics.get(
                'delta_m_outliers_count', 0
            ),
            "delta_t_outliers_count": diagnostics.get(
                'delta_t_outliers_count', 0
            ),
        }

    def _update_state_loop(self):
        """Continuously update state while running"""
        logger.info("Starting state update loop")
        
        while (
            self.running
            and self.collector
            and not self.shutdown_event.is_set()
        ):
            try:
                # Process commands
                self._process_commands()

                # A manual stop sets self.running = False; do not fall through
                # into completion handling.
                if not self.running:
                    break

                # Check if collector is completed
                if hasattr(self.collector, 'is_completed') and self.collector.is_completed():
                    self._handle_completion()
                    break
                
                # Get diagnostics
                diagnostics = self.collector.get_diagnostics()
                                        
                duration = self.collector.duration if hasattr(self.collector, 'duration') else self.config.get('duration', 0)
                elapsed_time = diagnostics.get('elapsed_time', 0)
            
                state_data = {
                    "status": "running",
                    "start_time": diagnostics.get('start_timestamp'),
                    "elapsed_time": elapsed_time,
                    "duration": duration,
                    "progress": min(elapsed_time / duration, 1.0) if duration > 0 else 0,
                    "sensor_queue_size": self.collector.sensor_q_size,
                    "frame_queue_size": self.collector.frame_q_size,
                    **self._diagnostic_state_fields(diagnostics),
                }
                self.state_manager.save_state(state_data)
                if self.shutdown_event.wait(1):
                    break
                
            except Exception as e:
                error_msg = f"Error in state update loop: {str(e)}"
                logger.exception(error_msg)
                # Keep status "running" so the Stop button stays enabled;
                # append the error to the displayed list.
                try:
                    errors = list(
                        self.state_manager.load_state().get('errors', [])
                    )[-9:]
                    errors.append(error_msg)
                    self._update_state(
                        {"status": "running", "errors": errors}
                    )
                except Exception:
                    logger.exception("Could not save loop error")
                if self.shutdown_event.wait(1):
                    break
    
    def _handle_completion(self):
        """Handle completion of data collection"""
        logger.info("Data collection completed")
        
        if self.collector:
            diagnostics = self.collector.get_diagnostics()
            
            final_state = {
                "status": "completed",
                "start_time": diagnostics.get('start_timestamp'),
                "elapsed_time": diagnostics.get('elapsed_time', 0),
                "duration": self.collector.duration if hasattr(self.collector, 'duration') else self.config.get('duration', 0),
                "progress": 1.0,
                "sensor_queue_size": 0,
                "frame_queue_size": 0,
                **self._diagnostic_state_fields(diagnostics),
                "last_update": time.time()
            }

            
            self.state_manager.save_state(final_state)
            
            # Add to history
            self.state_manager.add_to_history(
                self._history_record(diagnostics)
            )
        
        self.running = False
        self.collector = None
        # Keep the PID file: the daemon process is still alive and waits for
        # the next start command. Recording state is in collector_state.json.
        logger.info("Completion handling finished")
    
    def _process_commands(self):
        """Process pending commands"""
        commands = self.state_manager.get_pending_commands()
        for cmd in commands:
            logger.info(f"Processing command: {cmd['type']}")
            if cmd['type'] == 'stop':
                self.stop()
                break
            elif cmd['type'] == 'start':
                # This shouldn't happen in normal operation, but handle it
                logger.warning("Start command received while already running")
    
    def _update_state(self, updates):
        """Update state with given data"""
        state_file = getattr(self.state_manager, "state_file", None)
        if state_file is not None:
            with file_lock(state_file):
                current_state = self.state_manager.load_state()
                current_state.update(updates)
                self.state_manager.save_state(current_state)
        else:
            current_state = self.state_manager.load_state()
            current_state.update(updates)
            self.state_manager.save_state(current_state)

def check_existing_instance(state_manager):
    """Check if collector is already running"""
    existing_pid = state_manager.load_pid()
    if existing_pid:
        try:
            os.kill(existing_pid, 0)  # Check if process exists
            logger.info(f"Collector already running with PID {existing_pid}")
            return True
        except ProcessLookupError:
            # Process doesn't exist, clean up PID and stale state.
            state_manager.clear_pid()
            try:
                state = state_manager.load_state()
                state["status"] = "idle"
                state_manager.save_state(state)
            except Exception:
                logger.exception("Could not reset stale collector state")
            logger.info("Cleaning up stale PID file")
        except PermissionError:
            # Process exists but belongs to another user (for example root).
            logger.info(f"Collector already running with PID {existing_pid}")
            return True
        except OSError:
            logger.warning(f"Could not check PID {existing_pid}")
            return True
    return False

def _read_startup_settings(state_manager):
    """Read state/startup_settings.json, or return an empty dict."""
    path = state_manager.state_dir / "startup_settings.json"
    try:
        with open(path, "r", encoding="utf-8") as f:
            data = json.load(f)
        return data if isinstance(data, dict) else {}
    except (OSError, ValueError):
        return {}


def main():
    import argparse
    configure_logging()
    
    parser = argparse.ArgumentParser(description='RPL Recorder Background Daemon')
    parser.add_argument('--config', help='Path to config file for starting collection')
    parser.add_argument('--stop', action='store_true', help='Stop running collector')
    args = parser.parse_args()

    # Top-level signal handling: the handler only sets the event.
    _shutdown_event.clear()
    signal.signal(signal.SIGTERM, _request_shutdown)
    signal.signal(signal.SIGINT, _request_shutdown)
    
    state_manager = StateManager()
    
    if args.stop:
        # Send stop command
        state_manager.save_command('stop')
        logger.info("Stop command sent")
        return 0
    
    if args.config:
        # Read the config before claiming the PID. collect.py may unlink
        # the temp file once it sees this process's PID.
        try:
            with open(args.config, 'r', encoding='utf-8') as f:
                config = json.load(f)
        except Exception as e:
            logger.info(f"Error reading config: {e}")
            return 1

        # Start with config file. Check and claim the PID under one lock.
        with file_lock(state_manager.pid_file):
            if check_existing_instance(state_manager):
                logger.info("Collector already running")
                return 1
            state_manager.save_pid(os.getpid())

        collector = None
        exit_code = 0
        try:
            collector = PersistentCollector(shutdown_event=_shutdown_event)
            success = collector.start_with_config(config)
            if success:
                logger.info(f"Collector started with PID {collector.pid}")
            else:
                logger.info("Failed to start collector")
                exit_code = 1
        except Exception as e:
            logger.info(f"Error starting collector: {e}")
            exit_code = 1
        finally:
            if collector is not None and collector.running:
                collector.stop()
            # One-shot mode: this process exits after the session. Clear
            # the PID only when it still belongs to this process.
            with file_lock(state_manager.pid_file):
                if state_manager.load_pid() == os.getpid():
                    state_manager.clear_pid()
        return exit_code
    
    # Check if already running and claim the PID under one lock, so two
    # simultaneous daemon launches cannot both start.
    with file_lock(state_manager.pid_file):
        if check_existing_instance(state_manager):
            logger.info("Collector daemon is already running")
            return 0
        state_manager.save_pid(os.getpid())
    logger.info(f"Collector daemon started with PID {os.getpid()}")
    logger.info("Waiting for commands...")

    # Optional boot auto-start from the UI startup settings.
    startup = _read_startup_settings(state_manager)
    if startup.get("auto_start_recording"):
        delay = max(0, int(startup.get("delay_seconds", 0) or 0))
        if _shutdown_event.wait(delay):
            with file_lock(state_manager.pid_file):
                if state_manager.load_pid() == os.getpid():
                    state_manager.clear_pid()
            return 0
        config = state_manager.load_config()
        if isinstance(config, dict) and config:
            state_manager.save_command('start', config)
        else:
            logger.warning(
                "Auto-start is on, but no collector settings are saved"
            )

    # Main daemon loop
    collector = None
    try:
        while not _shutdown_event.is_set():
            try:
                # Pop one command at a time. A trailing stop stays queued
                # and cancels the start instead of being deleted with it.
                commands = state_manager.get_pending_commands(limit=1)
                for cmd in commands:
                    if cmd['type'] == 'start':
                        logger.info("Starting collector from daemon")
                        collector = PersistentCollector(
                            shutdown_event=_shutdown_event
                        )
                        collector.start_with_config(cmd['params'])
                    elif cmd['type'] == 'stop':
                        logger.info("Stop command received but no collector running")
                        
                time.sleep(1)
            except KeyboardInterrupt:
                raise
            except Exception as e:
                logger.info(f"Daemon error: {e}")
                #asyncio.sleep(1)
                time.sleep(1)
    except KeyboardInterrupt:
        logger.info("Daemon shutting down...")
    finally:
        if collector is not None and collector.running:
            collector.stop()
        # Remove the PID file only when it still belongs to this process.
        with file_lock(state_manager.pid_file):
            if state_manager.load_pid() == os.getpid():
                state_manager.clear_pid()
    return 0

if __name__ == "__main__":
    sys.exit(main())
