r"""CLI wrapper that starts collection directly or through the daemon.

Use ``--backend {python,cpp,rust}`` to select the runtime and
``--cpu-preset`` to select one of the five CPU scheduling presets. Native
backends run one session with the native executable and return its exit
code. The wrapper also supports ``--daemon`` and ``--stop``."""
import json
import logging
import os
import signal
import subprocess
import sys
import tempfile
import time
from pathlib import Path

from edgesyncdaq import DataCollector, StateManager
from edgesyncdaq.utils.process_check import pid_looks_like_daemon
from edgesyncdaq.utils.structured_log import configure_json_logging

if not logging.getLogger().handlers:
    configure_json_logging()

logger = logging.getLogger(__name__)

def run_standalone(duration=5.0, **kwargs):
    r"""Run collection in blocking mode until ``duration`` seconds pass.

    Args:
        duration (float, optional): Recording length in seconds.
        **kwargs: Extra :class:`DataCollector` settings.

    Returns:
        int | None: Native process exit code for native backends, else
        ``None`` after the Python collector finishes.
    """
    if str(kwargs.get("backend", "python")).lower() in {"cpp", "rust"}:
        from edgesyncdaq.core.backend_dispatch import run_native_oneshot
        from edgesyncdaq.core.config import CollectorConfig

        config = CollectorConfig().to_dict()
        config.update(kwargs)
        config["duration"] = duration
        return run_native_oneshot(config)
    collector = DataCollector(duration=duration, **kwargs)

    def _handle_signal(signum, frame):
        # Only set the event. The main thread does the cleanup in start().
        collector.stop_event.set()

    signal.signal(signal.SIGINT, _handle_signal)
    signal.signal(signal.SIGTERM, _handle_signal)
    collector.start()

def run_daemon(duration=5.0, **kwargs):
    r"""Start collection through the daemon, or queue a command to a live one.

    Args:
        duration (float, optional): Recording length in seconds.
        **kwargs: Configuration fields that override CollectorConfig defaults.
    """

    # Build a complete configuration from CollectorConfig, then apply any
    # explicit overrides supplied by the caller.
    from edgesyncdaq.core.config import CollectorConfig

    config = CollectorConfig().to_dict()

    config.update(kwargs)
    config["duration"] = duration

    state_manager = StateManager()
    daemon_running = False
    started = False
    proc = None
    existing_pid = state_manager.load_pid()
    if existing_pid:
        try:
            os.kill(existing_pid, 0)
            daemon_running = pid_looks_like_daemon(existing_pid)
            if not daemon_running:
                # PID reuse: the stored PID belongs to another process.
                state_manager.clear_pid()
                try:
                    state = state_manager.load_state()
                    if isinstance(state, dict) and state.get("status") in (
                        "starting", "running"
                    ):
                        state["status"] = "idle"
                        state_manager.save_state(state)
                except Exception:
                    logger.debug(
                        "Could not reset stale collector state",
                        exc_info=True,
                    )
        except ProcessLookupError:
            daemon_running = False
            # Remove the stale PID so the startup poll does not match it.
            state_manager.clear_pid()
        except PermissionError:
            daemon_running = True
        except OSError:
            daemon_running = False

    if daemon_running:
        # A daemon is already alive: queue a start command and wait for the
        # daemon acknowledgement in collector_state.json.
        command = state_manager.save_command('start', config)
        command_id = command.get('id') if command else None
        print("Start command sent; waiting for daemon acknowledgement...")
        deadline = time.monotonic() + 15.0
        while time.monotonic() < deadline:
            state = state_manager.load_state()
            if (
                isinstance(state, dict)
                and command_id is not None
                and state.get('command_id') == command_id
            ):
                result = state.get('command_result')
                if result in ('started', 'running'):
                    print("Collector started successfully")
                    return
                if result in ('failed', 'cancelled'):
                    print(
                        "Error starting collector: "
                        f"daemon reported {result}"
                    )
                    return
            time.sleep(0.1)
        print("Error starting collector: no acknowledgement from daemon")
        return

    with tempfile.NamedTemporaryFile(
        mode="w", suffix=".json", delete=False, encoding="utf-8"
    ) as f:
        json.dump(config, f, indent=2)
        config_file = f.name

    try:
        daemon_script = Path(__file__).resolve().with_name("collector_daemon.py")
        proc = subprocess.Popen(
            [sys.executable, str(daemon_script), "--config", config_file],
            stdin=subprocess.DEVNULL,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            start_new_session=True,
        )

        # Wait until the daemon writes its PID or exits. The config file
        # must stay until the daemon has read it.
        started = False
        deadline = time.monotonic() + 10.0
        while time.monotonic() < deadline:
            if state_manager.load_pid() == proc.pid:
                started = True
                break
            if proc.poll() is not None:
                break
            time.sleep(0.1)

        if proc.poll() is not None and proc.returncode != 0:
            print(
                f"Error starting collector: daemon exited with code "
                f"{proc.returncode}"
            )
        elif proc.poll() is not None and not started:
            print("Error starting collector: daemon exited before startup")
        elif not started:
            print(
                "Error starting collector: daemon startup timed out "
                "after 10 s"
            )
        else:
            print("Collector started successfully")
    finally:
        # Keep the config file if the daemon may still be reading it.
        if started or (proc is not None and proc.poll() is not None):
            try:
                os.unlink(config_file)
            except OSError:
                pass

def stop_daemon():
    """Stop running daemon"""
    state_manager = StateManager()
    state_manager.save_command('stop')
    print("Stop command sent to daemon")

if __name__ == "__main__":
    # Parse command line arguments
    import argparse
    
    parser = argparse.ArgumentParser(description='RPL Recorder')
    parser.add_argument('duration', nargs='?', type=float, default=60, help='Recording duration in seconds')
    parser.add_argument('--daemon', action='store_true', help='Run as background daemon')
    parser.add_argument('--stop', action='store_true', help='Stop running daemon')
    parser.add_argument(
        '--backend', choices=['python', 'cpp', 'rust'], default='python',
        help='Acquisition backend (default: python)',
    )
    parser.add_argument(
        '--cpu-preset',
        choices=['unpinned', 'subsystem', 'hybrid_recommended', 'pipeline', 'custom'],
        default=None,
        help=(
            'Unified 12-handler CPU scheduling preset for native backends '
            '(default: hybrid_recommended). Python keeps legacy pinning '
            'unless --python-cpu-scheduling is set.'
        ),
    )
    parser.add_argument(
        '--python-cpu-scheduling',
        action='store_true',
        help='Apply --cpu-preset to the Python backend too',
    )
    
    args = parser.parse_args()
    
    if args.stop:
        stop_daemon()
        sys.exit(0)
    from edgesyncdaq.core.config import build_cpu_scheduling_preset

    extra = {'backend': args.backend}
    if args.backend != 'python' or args.python_cpu_scheduling:
        preset = args.cpu_preset or 'hybrid_recommended'
        extra['cpu_scheduling'] = build_cpu_scheduling_preset(preset).to_dict()
    if args.daemon:
        print(f"Starting collector for {args.duration} seconds in daemon mode...")
        rc = run_daemon(
            duration=args.duration,
            ensure_gps_lock=False,
            target_imu_rate=1000,
            target_mag_rate=100,
            target_bmp_rate=10,
            target_gps_rate=1,
            gps_rate_hz=1,
            **extra,
        )
    else:
        print(f"Starting collector for {args.duration} seconds...")
        rc = run_standalone(
            duration=args.duration,
            ensure_gps_lock=False,
            target_imu_rate=1000,
            target_mag_rate=100,
            target_bmp_rate=10,
            target_gps_rate=1,
            gps_rate_hz=1,
            **extra,
        )
    if isinstance(rc, int) and rc != 0:
        sys.exit(rc)
