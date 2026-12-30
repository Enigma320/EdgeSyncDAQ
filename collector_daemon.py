r"""Background daemon that runs EdgeSyncDAQ collection jobs.

Data collection and hardware access stay in this daemon process. The
Streamlit UI and CLI send commands through shared state files. The daemon
runs Python collection in-process. For ``backend`` set to ``cpp`` or ``rust``,
it starts the selected native daemon through ``backend_dispatch.py``, tracks
its state, and records the run in ``run_history.json``. Command-line flags:
``--config``, ``--stop``, ``--backend``, and ``--cpu-preset``.
"""
# collector_daemon.py
import json
import logging
import logging.handlers
import os
import signal
import sys
import threading
import time

from edgesyncdaq import DataCollector, StateManager
from edgesyncdaq.utils.file_lock import file_lock, read_json_file
from edgesyncdaq.utils.process_check import pid_looks_like_daemon
from edgesyncdaq.utils.structured_log import (
    configure_json_logging,
    log_event,
)

logger = logging.getLogger(__name__)

# Diagnostic keys mirrored from the private native state file to the public
# state so the Streamlit UI can show live counts for C++20 and Rust runs.
_NATIVE_STATE_KEYS = (
    "elapsed_time", "duration", "progress", "imu_count", "mag_count",
    "bmp_count", "gps_count", "board_count", "frame_m_count",
    "frame_t_count", "frames_dropped", "frames_queue_dropped",
    "sensors_dropped", "errors", "camera1_enqueue_fps",
    "camera2_enqueue_fps", "overall_enqueue_fps", "frame_write_fps",
    "imu_rate", "mag_rate", "bmp_rate",
)


def _read_native_diagnostics(process):
    """Read public diagnostic fields from one native daemon state file."""
    state_dir = getattr(process, "native_state_dir", None)
    if not isinstance(state_dir, (str, os.PathLike)):
        return {}
    state_path = os.path.join(os.fspath(state_dir), "collector_state.json")
    try:
        if not os.path.isfile(state_path):
            return {}
        data = read_json_file(state_path, {})
    except Exception:
        logger.debug("Could not read native state", exc_info=True)
        return {}
    if not isinstance(data, dict):
        return {}
    return {
        key: data[key] for key in _NATIVE_STATE_KEYS if key in data
    }


def configure_logging():
    """Set up rotating JSON-lines file logging and JSON console logging.

    Each log line is one JSON object with timestamp, level, session_id,
    thread, event_type, logger, and message fields.
    """
    log_path = os.path.join(
        os.path.dirname(os.path.abspath(__file__)), "collector_daemon.log"
    )
    configure_json_logging(
        level=logging.INFO,
        handlers=[
            logging.handlers.RotatingFileHandler(
                log_path, maxBytes=5 * 1024 * 1024, backupCount=2
            ),
            logging.StreamHandler(sys.stdout),
        ],
        replace=True,
    )

# Set by the top-level signal handler; the main loop does the cleanup.
_shutdown_event = threading.Event()


def _request_shutdown(signum, frame):
    """Signal handler: only set the shutdown event, no locks or logging."""
    _shutdown_event.set()


def apply_cli_overrides(config, backend=None, cpu_preset=None):
    r"""Return a copy of config with daemon CLI overrides applied."""
    result = dict(config or {})
    if backend:
        result["backend"] = backend
    if cpu_preset:
        existing = result.get("cpu_scheduling")
        existing = dict(existing) if isinstance(existing, dict) else {}
        updated = {"preset": cpu_preset}
        for key in ("mlock_ram", "spi0_shared_thread"):
            if key in existing:
                updated[key] = existing[key]
        if cpu_preset == "custom" and isinstance(
            existing.get("handlers"), dict
        ):
            updated["handlers"] = existing["handlers"]
        result["cpu_scheduling"] = updated
    return result


class PersistentCollector:
    r"""Manage one collector lifecycle inside the daemon process.

    Args:
        shutdown_event (threading.Event | None, optional): Shared stop event;
            ``None`` uses the module-level daemon event.
    """

    def __init__(self, shutdown_event=None):
        self.state_manager = StateManager()
        self.collector = None
        self.running = False
        self.pid = os.getpid()
        self.config = None
        self.native_process = None
        self._native_stop_event = None
        self._native_cancel = None
        self._native_request_stop = None
        self.shutdown_event = (
            shutdown_event if shutdown_event is not None else _shutdown_event
        )
        
        logger.info(f"PersistentCollector initialized with PID {self.pid}")
    
    def _signal_handler(self, signum, frame):
        """Request shutdown without taking locks or logging."""
        self.shutdown_event.set()
    
    def start_with_config(self, config, command_id=None, persist_config=True):
        """Start data collection with given config"""
        log_event(logger, logging.INFO, "collector_start_request", "Starting collector with config")
        
        # Save the PID, but save the config only after validation succeeds.
        self.state_manager.save_pid(self.pid)
        self.config = config
        self.command_id = command_id
        
        try:
            from edgesyncdaq.core.config import CollectorConfig

            validated = CollectorConfig.from_dict(config)
            if validated.backend in {"cpp", "rust"}:
                return self._start_native_with_config(
                    config, command_id=command_id, persist_config=persist_config
                )
            # Create collector from the current configuration.
            self.collector = DataCollector(**config)
            if persist_config:
                self.state_manager.save_config(config)

            # Publish the starting state so the UI can show it and enable Stop.
            self._update_state(
                {"status": "starting", "command_id": command_id,
                 "command_result": "accepted"}
            )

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
            cancel_command_id = None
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
                        cancel_command_id = (
                            cmd.get("id") or cmd.get("command_id")
                        )
                        self.collector.stop_event.set()
                    elif cmd_type == "start":
                        logger.warning(
                            "Start command received while already starting"
                        )
                start_thread.join(timeout=0.1)

            if cancel_requested or self.shutdown_event.is_set():
                if "error" not in start_result and bool(start_result.get("ok")):
                    self.stop()
                    if cancel_command_id:
                        self._update_state({
                            "command_id": cancel_command_id,
                            "command_result": "stopped",
                        })
                else:
                    if "error" in start_result:
                        logger.warning(
                            "Startup raised during cancellation: %s",
                            start_result["error"],
                        )
                    self._release_collector()
                    self._update_state(
                        {
                            "status": "idle",
                            "command_id": cancel_command_id or command_id,
                            "command_result": (
                                "stopped" if cancel_command_id
                                else "cancelled"
                            ),
                        }
                    )
                logger.info("Collector start cancelled")
                return False

            if "error" in start_result:
                raise start_result["error"]

            success = bool(start_result.get("ok"))
            if success:
                self.running = True
                log_event(
                    logger, logging.INFO, "collector_started",
                    "Collector started successfully",
                )
                self._update_state({"command_result": "started"})
                self._update_state_loop()
                return True
            else:
                stop_flag = getattr(self.collector, "stop_event", None)
                cancelled = bool(
                    stop_flag is not None and stop_flag.is_set()
                )
                # A failed start must not leave hardware or writer handles
                # open while the daemon keeps running.
                self._release_collector()
                if cancelled:
                    logger.info("Collector start cancelled")
                    self._update_state(
                        {
                            "status": "idle",
                            "command_id": command_id,
                            "command_result": "cancelled",
                        }
                    )
                else:
                    error_msg = "Failed to start collector "
                    logger.error(error_msg)
                    self._update_state(
                        {"status": "error", "errors": [error_msg],
                         "command_result": "failed"}
                    )
                return False

        except Exception as e:
            error_msg = f"Exception starting collector: {str(e)}"
            logger.exception(error_msg)
            self._release_collector()
            self._update_state(
                {"status": "error", "errors": [error_msg],
                 "command_result": "failed"}
            )
            return False

    def _clear_native_tracking(self):
        """Clear references to the active native process."""
        self.native_process = None
        self._native_stop_event = None
        self._native_cancel = None
        self._native_request_stop = None

    def _start_native_with_config(self, config, command_id=None, persist_config=True):
        r"""Run a native backend session and mirror its state through IPC.

        The native daemon uses a private state folder under ``state/native``.
        This daemon owns the public PID, state, history, and command files.

        Args:
            config (dict): Collector settings, including ``backend``.
            command_id (str | None, optional): Pending start command ID.
            persist_config (bool, optional): Save the accepted config.

        Returns:
            bool: ``True`` when the native session exits with code zero.
        """
        from edgesyncdaq.core.backend_dispatch import (
            default_data_dir,
            run_native_oneshot,
        )
        from edgesyncdaq.core.config import CollectorConfig

        validated = CollectorConfig.from_dict(config)
        backend = validated.backend
        if persist_config:
            self.state_manager.save_config(config)
        self.collector = None
        self.running = False
        self._update_state(
            {"status": "starting", "backend": backend,
             "command_id": command_id, "command_result": "accepted"}
        )

        native_stop = threading.Event()
        monitor_stop = threading.Event()
        holder = {}
        cancel = {
            "requested": False,
            "command_id": None,
            "manual_stop": False,
            "native_stop_sent": False,
        }
        data_dir = config.get("data_dir") or default_data_dir()

        def _request_native_stop(command_id=None, manual=False):
            if command_id is not None:
                cancel["command_id"] = command_id
            if manual:
                cancel["manual_stop"] = True
            cancel["requested"] = True
            native_stop.set()
            process = holder.get("process")
            if process is not None and not cancel["native_stop_sent"]:
                cancel["native_stop_sent"] = True
                try:
                    process.request_stop()
                except Exception:
                    logger.debug(
                        "Could not write native stop command", exc_info=True
                    )

        self._native_cancel = cancel
        self._native_stop_event = native_stop
        self._native_request_stop = _request_native_stop

        def _on_process(process):
            holder["process"] = process
            self.native_process = process
            self._update_state(
                {"status": "running", "backend": backend,
                 "command_id": command_id,
                 "command_result": "started", "data_dir": str(process.data_dir)}
            )

        def _monitor():
            started = time.monotonic()
            while not monitor_stop.is_set():
                shutdown = getattr(self, "shutdown_event", None)
                if shutdown is not None and shutdown.is_set():
                    _request_native_stop()
                try:
                    commands = self.state_manager.get_pending_commands()
                except Exception:
                    commands = []
                for cmd in commands:
                    if cmd.get("type") == "stop":
                        _request_native_stop(
                            cmd.get("id") or cmd.get("command_id")
                        )
                process = holder.get("process")
                if process is not None and process.poll() is not None:
                    break
                if process is not None:
                    elapsed = time.monotonic() - started
                    duration = float(config.get("duration", 0) or 0)
                    diagnostics = _read_native_diagnostics(process)
                    self._update_state(
                        {
                            "status": "running",
                            "backend": backend,
                            "command_id": command_id,
                            "command_result": "running",
                            "elapsed_time": elapsed,
                            "duration": duration,
                            "progress": min(1.0, elapsed / duration) if duration > 0 else 0.0,
                            "data_dir": str(process.data_dir),
                            **diagnostics,
                        }
                    )
                monitor_stop.wait(0.2)

        monitor = threading.Thread(
            target=_monitor, name="daemon_native_monitor", daemon=True
        )
        monitor.start()
        try:
            state_dir = getattr(self.state_manager, "state_dir", None)
            rc = run_native_oneshot(
                config,
                backend=backend,
                state_dir=state_dir,
                data_dir=data_dir,
                explicit_path=validated.native_binary_path,
                stop_event=native_stop,
                on_process=_on_process,
            )
        except Exception as exc:
            monitor_stop.set()
            monitor.join(timeout=1.0)
            self._clear_native_tracking()
            error_msg = f"Exception starting native collector: {exc}"
            logger.exception(error_msg)
            self._update_state(
                {"status": "error", "errors": [error_msg],
                 "command_id": command_id, "command_result": "failed"}
            )
            return False
        monitor_stop.set()
        monitor.join(timeout=1.0)
        final_diagnostics = _read_native_diagnostics(
            holder.get("process")
        )
        self._clear_native_tracking()

        if cancel["requested"]:
            stopped = bool(cancel["command_id"] or cancel["manual_stop"])
            self._update_state(
                {
                    "status": "idle",
                    "backend": backend,
                    "command_id": cancel["command_id"] or command_id,
                    "command_result": "stopped" if stopped else "cancelled",
                    "data_dir": str(data_dir),
                    **final_diagnostics,
                }
            )
            return False
        if rc != 0:
            error_msg = f"Native backend {backend} exited with code {rc}"
            logger.error(error_msg)
            errors = list(final_diagnostics.get("errors") or [])
            if error_msg not in errors:
                errors.append(error_msg)
            self._update_state(
                {"status": "error", "backend": backend,
                 "errors": errors,
                 "command_id": command_id, "command_result": "failed",
                 "data_dir": str(data_dir), **final_diagnostics}
            )
            return False
        self._update_state(
            {"status": "completed", "backend": backend,
             "command_id": command_id, "command_result": "completed",
             "progress": 1.0, "data_dir": str(data_dir),
             **final_diagnostics}
        )
        return True

    def _release_collector(self):
        r"""Close a collector that did not reach the running state."""
        collector = self.collector
        self.collector = None
        if collector is None:
            return
        stop_flag = getattr(collector, "stop_event", None)
        if stop_flag is not None:
            try:
                stop_flag.set()
            except Exception:
                pass
        try:
            collector.stop_async()
        except Exception:
            logger.debug("stop_async cleanup failed", exc_info=True)
        writer = getattr(collector, "writer", None)
        if writer is not None:
            try:
                writer.close()
            except Exception:
                logger.debug("writer cleanup failed", exc_info=True)
        close_hw = getattr(collector, "close_hardware", None)
        if callable(close_hw):
            try:
                close_hw()
            except Exception:
                logger.debug("hardware cleanup failed", exc_info=True)

    def _history_record(self, diagnostics):
        """Build one run_history.json record from diagnostics."""
        if not isinstance(diagnostics, dict):
            diagnostics = {}
        data_dir = None
        try:
            candidate = getattr(self.collector, 'data_dir', None)
            if isinstance(candidate, (str, bytes)) or hasattr(
                candidate, '__fspath__'
            ):
                data_dir = str(candidate)
        except Exception:
            data_dir = None
        summary_hash = None
        summary_path = None
        if data_dir:
            summary_path = os.path.join(data_dir, 'record_summary.json')
            try:
                import hashlib
                if os.path.isfile(summary_path):
                    digest = hashlib.sha256()
                    with open(summary_path, 'rb') as handle:
                        for chunk in iter(lambda: handle.read(65536), b''):
                            digest.update(chunk)
                    summary_hash = digest.hexdigest()
            except OSError:
                logger.debug(
                    "Could not hash record_summary.json", exc_info=True
                )
        frames_dropped = (
            int(diagnostics.get('frames_dropped', 0) or 0)
            + int(diagnostics.get('frames_queue_dropped', 0) or 0)
        )
        return {
            'Timestamp': time.strftime('%Y-%m-%d %H:%M:%S'),
            'Duration': f"{diagnostics.get('elapsed_time', 0):.1f}s",
            'Frames': (
                diagnostics.get('frame_m_count', 0)
                + diagnostics.get('frame_t_count', 0)
            ),
            'IMU Samples': diagnostics.get('imu_count', 0),
            'GPS Points': diagnostics.get('gps_count', 0),
            'Sensors Dropped': diagnostics.get('sensors_dropped', 0),
            'Frames Dropped': frames_dropped,
            'Data Dir': data_dir,
            'Summary SHA256': summary_hash,
            'Summary Path': summary_path,
            'Backend': 'python',
        }

    def stop(self):
        """Stop data collection and record the run in history."""
        log_event(logger, logging.INFO, "collector_stop", "Stopping collector")
        diagnostics = None
        native_process = getattr(self, "native_process", None)
        try:
            if self.collector:
                try:
                    self.collector.stop_async()
                    diagnostics = self.collector.get_diagnostics()
                    logger.info("Collector stopped successfully")
                except Exception as e:
                    logger.exception(f"Error stopping collector: {e}")
            elif native_process is not None:
                request_stop = getattr(self, "_native_request_stop", None)
                if callable(request_stop):
                    request_stop(manual=True)
                else:
                    cancel = getattr(self, "_native_cancel", None)
                    if isinstance(cancel, dict):
                        cancel["requested"] = True
                        cancel["manual_stop"] = True
                    stop_event = getattr(self, "_native_stop_event", None)
                    if stop_event is not None:
                        stop_event.set()
                    try:
                        native_process.request_stop()
                    except Exception:
                        logger.debug(
                            "Could not write native stop command",
                            exc_info=True,
                        )
        finally:
            if diagnostics is not None:
                self.state_manager.add_to_history(
                    self._history_record(diagnostics)
                )
            self.running = False
            self.collector = None
            if native_process is not None:
                self._clear_native_tracking()
        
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
                    "backend": "python",
                    "command_id": getattr(self, "command_id", None),
                    "command_result": "running",
                    "start_time": diagnostics.get('start_timestamp'),
                    "elapsed_time": elapsed_time,
                    "duration": duration,
                    "progress": min(elapsed_time / duration, 1.0)                 if (duration or 0) > 0 else 0,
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
                "backend": "python",
                "command_id": getattr(self, "command_id", None),
                "command_result": "completed",
                "start_time": diagnostics.get('start_timestamp'),
                "elapsed_time": diagnostics.get('elapsed_time', 0),
                "duration": (self.collector.duration if hasattr(self.collector, 'duration') else self.config.get('duration', 0)) or 0,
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
                self._update_state(
                    {"command_id": cmd.get('id'),
                     "command_result": "stopped"}
                )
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

def _pid_looks_like_daemon(pid):
    """Backward-compatible alias for the shared daemon PID check."""
    return pid_looks_like_daemon(pid)


def check_existing_instance(state_manager):
    r"""Check if collector is already running.

    Args:
        state_manager (StateManager): IPC state store for PID and state files.

    Returns:
        bool: ``True`` if the caller should exit because a daemon is alive.
    """
    existing_pid = state_manager.load_pid()
    if existing_pid:
        try:
            os.kill(existing_pid, 0)  # Check if process exists
            if not _pid_looks_like_daemon(existing_pid):
                logger.info(
                    f"PID {existing_pid} is not collector_daemon; "
                    "cleaning up stale PID file"
                )
                state_manager.clear_pid()
                try:
                    state = state_manager.load_state()
                    state["status"] = "idle"
                    state_manager.save_state(state)
                except Exception:
                    logger.exception("Could not reset stale collector state")
                return False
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
    r"""Parse daemon options, run command loops, and handle stop requests."""
    import argparse
    configure_logging()
    
    parser = argparse.ArgumentParser(description='RPL Recorder Background Daemon')
    parser.add_argument('--config', help='Path to config file for starting collection')
    parser.add_argument('--stop', action='store_true', help='Stop running collector')
    parser.add_argument(
        '--backend', choices=['python', 'cpp', 'rust'], default=None,
        help='Override the acquisition backend from the config',
    )
    parser.add_argument(
        '--cpu-preset',
        choices=['unpinned', 'subsystem', 'hybrid_recommended', 'pipeline', 'custom'],
        default=None,
        help='Override the native CPU scheduling preset',
    )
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
        if not isinstance(config, dict):
            logger.info("Error reading config: root must be a JSON object")
            return 1
        config = apply_cli_overrides(
            config, args.backend, args.cpu_preset
        )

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
            success = collector.start_with_config(config, persist_config=False)
            if success:
                logger.info(f"Collector started with PID {collector.pid}")
            else:
                logger.info("Failed to start collector")
                exit_code = 1
        except Exception as e:
            logger.info(f"Error starting collector: {e}")
            exit_code = 1
        finally:
            if collector is not None and (
                collector.running
                or getattr(collector, "native_process", None) is not None
            ):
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
        try:
            delay = max(0.0, float(startup.get("delay_seconds", 0) or 0))
        except (TypeError, ValueError):
            logger.warning("Invalid startup delay; using 0 seconds")
            delay = 0.0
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
                        params = apply_cli_overrides(
                            cmd.get('params') or {},
                            args.backend,
                            args.cpu_preset,
                        )
                        collector.start_with_config(
                            params, command_id=cmd.get('id')
                        )
                    elif cmd['type'] == 'stop':
                        logger.info("Stop command received but no collector running")
                        
                _shutdown_event.wait(1)
            except KeyboardInterrupt:
                raise
            except Exception as e:
                logger.info(f"Daemon error: {e}")
                _shutdown_event.wait(1)
    except KeyboardInterrupt:
        logger.info("Daemon shutting down...")
    finally:
        if collector is not None and (
            collector.running
            or getattr(collector, "native_process", None) is not None
        ):
            collector.stop()
        # Remove the PID file only when it still belongs to this process.
        with file_lock(state_manager.pid_file):
            if state_manager.load_pid() == os.getpid():
                state_manager.clear_pid()
    return 0

if __name__ == "__main__":
    sys.exit(main())
