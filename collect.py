from EdgeSyncDAQ import DataCollector, StateManager
import sys
import logging
import inspect
import json
import tempfile
import os
import subprocess
import signal


logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(levelname)s: %(message)s",
    handlers=[logging.StreamHandler(sys.stdout)]
)

logger = logging.getLogger(__name__)
console_handler = logging.StreamHandler()  
console_handler.setLevel(logging.INFO)

logger.addHandler(console_handler)

def run_standalone(duration=5.0, **kwargs):
    """Run data collection in blocking mode (legacy compatibility)"""
    collector = DataCollector(duration=duration, **kwargs)

    def _handle_signal(signum, frame):
        collector.signal_handler(signum, frame)
        sys.exit(0)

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

    with tempfile.NamedTemporaryFile(
        mode="w", suffix=".json", delete=False, encoding="utf-8"
    ) as f:
        json.dump(config, f, indent=2)
        config_file = f.name

    try:
        result = subprocess.run(
            [sys.executable, "collector_daemon.py", "--config", config_file],
            capture_output=True,
            text=True,
        )

        if result.returncode == 0:
            print("Collector started successfully")
        else:
            print(f"Error starting collector: {result.stderr}")
    finally:
        os.unlink(config_file)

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
    parser.add_argument('--async', action='store_true', help='Use async mode with monitoring')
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
