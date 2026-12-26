# collector_daemon.py
import time
import os
import signal
import sys
import json
import logging
from EdgeSyncDAQ import DataCollector
from EdgeSyncDAQ import StateManager



# Set up logging
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    handlers=[
        logging.FileHandler("collector_daemon.log"),
        logging.StreamHandler(sys.stdout)
    ]
)
logger = logging.getLogger(__name__)

class PersistentCollector:
    def __init__(self):
        self.state_manager = StateManager()
        self.collector = None
        self.running = False
        self.pid = os.getpid()
        self.config = None
        
        # Signal handlers
        signal.signal(signal.SIGTERM, self._signal_handler)
        signal.signal(signal.SIGINT, self._signal_handler)
        
        logger.info(f"PersistentCollector initialized with PID {self.pid}")
    
    def _signal_handler(self, signum, frame):
        """Handle shutdown signals"""
        logger.info(f"Received signal {signum}, shutting down...")
        self.stop()
        # The process exits now, so the PID file must go too.
        self.state_manager.clear_pid()
        sys.exit(0)
    
    def start_with_config(self, config):
        """Start data collection with given config"""
        logger.info("Starting collector with config")
        
        # Save PID and config
        self.state_manager.save_pid(self.pid)
        self.state_manager.save_config(config)
        self.config = config
        
        try:
            # Create collector from the current configuration.
            self.collector = DataCollector(**config)

            # Start collection
            success = self.collector.start_async()
            if success:
                self.running = True
                logger.info("Collector started successfully")
                self._update_state_loop()
                return True
            else:
                error_msg = "Failed to start collector "
                logger.error(error_msg)
                self._update_state({"status": "error", "errors": [error_msg]})
                return False

        except Exception as e:
            error_msg = f"Exception starting collector: {str(e)}"
            logger.exception(error_msg)
            self._update_state({"status": "error", "errors": [error_msg]})
            return False
    
    def stop(self):
        """Stop data collection"""
        logger.info("Stopping collector")
        
        if self.collector:
            try:
                self.collector.stop_async()
                self.running = False
                logger.info("Collector stopped successfully")
            except Exception as e:
                logger.exception(f"Error stopping collector: {e}")
        
        # Update state only. The daemon process may stay alive for the next
        # recording, so the PID file is not removed here. It is removed when
        # the process exits.
        self._update_state({"status": "idle"})
    
    def _update_state_loop(self):
        """Continuously update state while running"""
        logger.info("Starting state update loop")
        
        while self.running and self.collector:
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

                    # Frame statistics
                    "frame_m_count": diagnostics.get('frame_m_count', 0),
                    "frame_t_count": diagnostics.get('frame_t_count', 0),
                    "frames_dropped": diagnostics.get('frames_dropped', 0),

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

                    # Queue monitoring
                    "sensor_queue_size": self.collector.sensor_q_size,
                    "frame_queue_size": self.collector.frame_q_size,
                    """
                    NOTES of reason of copying list:
                    
                    1. JSON Serialization (The Hard Requirement)
                     the history fields are not standard Python lists.
                     They are deque objects from the collections module:
                     Python's json.dumps() (which is called inside StateManager.save_state()) does not know how to serialize a deque. If you try to pass a deque directly to json.dumps(), your daemon will crash with:
                        TypeError: Object of type deque is not JSON serializable.
                        Wrapping them with list(...) converts the deque into a standard Python list,
                        which JSON can safely serialize.
                    2. Thread Safety (Preventing Crashes)
                        Notice that DiagnosticsManager.get_snapshot() returns self.data.copy().
                        This is a shallow copy. It creates a new dictionary, but the values inside it (the deques)
                        are still pointing to the exact same deques in memory that your background sensor/camera threads 
                        are actively appending to.
                    If you were to pass the raw deque to json.dumps(),
                    Python would start iterating over it to convert it to a JSON string.
                    If a background thread appended a new temperature reading to the deque at the exact same millisecond,
                    Python would crash with:
                        RuntimeError: deque mutated during iteration.
                    By calling list(diagnostics.get(...)), you create a static, frozen snapshot of the deque at that exact moment. Background threads can keep appending to the original deque safely while json.dumps processes the copied list.
                    
                    """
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
                    "start_board_temperature_c": diagnostics.get('start_board_temperature_c', 0.0),
                    "errors": list(diagnostics.get('errors', []))[-10:] if diagnostics.get('errors') else [],
                    "thread_status": diagnostics.get('thread_status', {}),
                    "delta_m_outliers_count": diagnostics.get('delta_m_outliers_count', 0),
                    "delta_t_outliers_count": diagnostics.get('delta_t_outliers_count', 0)
                }
                self.state_manager.save_state(state_data)
                time.sleep(1)  # Update every second
                
            except Exception as e:
                error_msg = f"Error in state update loop: {str(e)}"
                logger.exception(error_msg)
                self._update_state({"status": "error", "errors": [error_msg]})
                #asyncio.sleep(1)
                time.sleep(1)
    
    def _handle_completion(self):
        """Handle completion of data collection"""
        logger.info("Data collection completed")
        
        if self.collector:
            diagnostics = self.collector.get_diagnostics()
            
            """
            "errors": list(diagnostics.get('errors', []))[-10:] if diagnostics.get('errors') else [],
            
            When you call list(some_list), Python iterates over the list to create a copy. 
            In CPython, this iteration is protected by the Global Interpreter Lock (GIL), 
            meaning background threads cannot append() to the list while the copy is being made.
            Once the copy is made, you safely slice [-10:] from your static copy. This completely
            eliminates the RuntimeError: list mutated during iteration risk without needing extra 
            locks in data_collector.py.
            """
            final_state = {
                "status": "completed",
                "start_time": diagnostics.get('start_timestamp'),
                "elapsed_time": diagnostics.get('elapsed_time', 0),
                "duration": self.collector.duration if hasattr(self.collector, 'duration') else self.config.get('duration', 0),
                "progress": 1.0,

                # Frame statistics
                "frame_m_count": diagnostics.get('frame_m_count', 0),
                "frame_t_count": diagnostics.get('frame_t_count', 0),
                "frames_dropped": diagnostics.get('frames_dropped', 0),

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

                # Queue monitoring
                "sensor_queue_size": 0,
                "frame_queue_size": 0,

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
                "errors": list(diagnostics.get('errors', []))[-10:] if diagnostics.get('errors') else [],
                "thread_status": diagnostics.get('thread_status', {}),
                "delta_m_outliers_count": diagnostics.get('delta_m_outliers_count', 0),
                "delta_t_outliers_count": diagnostics.get('delta_t_outliers_count', 0),
                "last_update": time.time()
            }

            
            self.state_manager.save_state(final_state)
            
            # Add to history
            run_record = {
                'Timestamp': time.strftime('%Y-%m-%d %H:%M:%S'),
                'Duration': f"{final_state['elapsed_time']:.1f}s",
                'Frames': (
                    final_state['frame_m_count']
                    + final_state['frame_t_count']
                ),
                'IMU Samples': final_state['imu_count'],
                'GPS Points': final_state['gps_count']
            }
            self.state_manager.add_to_history(run_record)
        
        self.running = False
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
        except OSError:
            # Process doesn't exist, clean up
            state_manager.clear_pid()
            logger.info("Cleaning up stale PID file")
    return False

def main():
    import argparse
    
    parser = argparse.ArgumentParser(description='RPL Recorder Background Daemon')
    parser.add_argument('--config', help='Path to config file for starting collection')
    parser.add_argument('--stop', action='store_true', help='Stop running collector')
    args = parser.parse_args()
    
    state_manager = StateManager()
    
    if args.stop:
        # Send stop command
        state_manager.save_command('stop')
        print("Stop command sent")
        return
    
    if args.config:
        # Start with config file
        if check_existing_instance(state_manager):
            print("Collector already running")
            return

        collector = None
        try:
            with open(args.config, 'r') as f:
                config = json.load(f)
            
            collector = PersistentCollector()
            success = collector.start_with_config(config)
            if success:
                print(f"Collector started with PID {collector.pid}")
            else:
                print("Failed to start collector")
        except Exception as e:
            print(f"Error starting collector: {e}")
        finally:
            # One-shot mode: this process exits after the session.
            if collector is not None:
                state_manager.clear_pid()
        return
    
    # Check if already running
    if check_existing_instance(state_manager):
        print("Collector daemon is already running")
        return
    
    # Start daemon mode (wait for commands)
    state_manager.save_pid(os.getpid())
    print(f"Collector daemon started with PID {os.getpid()}")
    print("Waiting for commands...")

    # Main daemon loop
    try:
        while True:
            try:
                commands = state_manager.get_pending_commands()
                for cmd in commands:
                    if cmd['type'] == 'start':
                        print("Starting collector from daemon")
                        collector = PersistentCollector()
                        collector.start_with_config(cmd['params'])
                        break
                    elif cmd['type'] == 'stop':
                        print("Stop command received but no collector running")
                        
                time.sleep(1)
            except KeyboardInterrupt:
                raise
            except Exception as e:
                print(f"Daemon error: {e}")
                #asyncio.sleep(1)
                time.sleep(1)
    except KeyboardInterrupt:
        print("Daemon shutting down...")
    finally:
        # Remove the PID file only when the daemon process itself exits.
        state_manager.clear_pid()

if __name__ == "__main__":
    main()
