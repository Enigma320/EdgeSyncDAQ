from edgesyncdaq import DataCollector, StateManager
import sys
import logging
import inspect
import json
import tempfile
import os
import subprocess
import signal
import time
from pathlib import Path


logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(levelname)s: %(message)s",
    handlers=[logging.StreamHandler(sys.stdout)]
)

logger = logging.getLogger(__name__)

def run_standalone(duration=5.0, **kwargs):
    """Run data collection in blocking mode (legacy compatibility)"""
    collector = DataCollector(duration=duration, **kwargs)

    def _handle_signal(signum, frame):
        # Only set the event. The main thread does the cleanup in start().
        collector.stop_event.set()

    signal.signal(signal.SIGINT, _handle_signal)
    signal.signal(signal.SIGTERM, _handle_signal)
    collector.start()

def run_daemon(duration=5.0, **kwargs):
    """Run data collection using the daemon process."""

    # Build a complete configuration from DataCollector's constructor
    # defaults, then apply any explicit overrides supplied by the caller.
    parameters = inspect.signature(DataCollector.__init__).parameters
    config = {
        name: parameter.default
        for name, parameter in parameters.items()
        if name != "self"
        and parameter.kind in (
            inspect.Parameter.POSITIONAL_OR_KEYWORD,
            inspect.Parameter.KEYWORD_ONLY,
        )
        and parameter.default is not inspect.Parameter.empty
    }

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
            daemon_running = True
        except ProcessLookupError:
            daemon_running = False
            # Remove the stale PID so the startup poll does not match it.
            state_manager.clear_pid()
        except PermissionError:
            daemon_running = True
        except OSError:
            daemon_running = False

    if daemon_running:
        # A daemon is already alive: queue a start command for it.
        state_manager.save_command('start', config)
        print("Collector started successfully")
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
    
    args = parser.parse_args()
    
    if args.stop:
        stop_daemon()
        sys.exit(0)
    
    if args.daemon:
        print(f"Starting collector for {args.duration} seconds in daemon mode...")
        run_daemon(
            duration=args.duration,
            ensure_gps_lock=False,
            target_imu_rate=1000,
            target_mag_rate=100,
            target_bmp_rate=10,
            target_gps_rate=1
        )
    else:
        print(f"Starting collector for {args.duration} seconds...")
        run_standalone(
            duration=args.duration,
            ensure_gps_lock=False,
            target_imu_rate=1000,
            target_mag_rate=100,
            target_bmp_rate=10,
            target_gps_rate=1
        )
