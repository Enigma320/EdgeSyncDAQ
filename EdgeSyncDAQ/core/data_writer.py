#data_writer.py (The Persistence Layer)
import os
import queue
import threading
import time
import logging
from PIL import Image
import numpy as np
import json
from typing import Any, Dict, Optional, Tuple
#from .diagnostics import DiagnosticsManager
from ..utils.file_lock import write_json_file
from pathlib import Path
#TODO image buffer size

logger = logging.getLogger(__name__)

__all__ = ["DataWriter"]
'''

queue.qsize() is notoriously unreliable and inefficient.
On macOS, it raises NotImplementedError.
On Linux, it works, but it acquires a mutex lock every single time you call it.
If you call qsize() in a while loop, you are constantly locking and unlocking the queue, which causes high CPU overhead and context switching.
It is much faster to simply try to pull items from the queue using

'''


_SENSOR_FILES: Dict[str, Tuple[str, str]] = {
    'imu':     ('imu.csv',     'ts,ax,ay,az,gx,gy,gz\n'),
    'mag':     ('mag.csv',     'ts,mx_uT,my_uT,mz_uT\n'),
    'bmp':     ('bmp.csv',     'ts,temp,pressure\n'),
    'gps':     ('gps.csv',     'ts,latitude,longitude,altitude,altitude_units,num_sats,gps_qual,horizontal_dil,rx_ts\n'),
    'board':   ('board.csv',   'ts,temp,cpu_util\n'),
    'camera':  ('camera.csv',  'cam_id,ts,delta,is_outlier\n'),
    'latency': ('jitter.csv',  'ts,sensor_type,latency\n'),
}

class DataWriter:
    """
    Handles persistence Layer of system (sensor and frame data to disk).

    This class supports two write paths:

    1. **Asynchronous path (queued):** A background thread pops samples/frames
       from queues and writes them to per-sensor CSV files or JPEG/NPY frames.
       This is the default mode used during normal operation.

    2. **Synchronous path (ablation study):** When the queues are disabled,
       the producer threads call ``save_sensor_synchronously`` /
       ``save_frame_synchronously`` directly. This measures the cost of
       writing on the calling (producer) thread.

    Sensor samples are accumulated in memory buffers up to
    ``sensor_write_buffer_size`` before being written, relying on the OS
    page cache to coalesce writes. Frames are written individually (or in
    batches of ``frame_writer_batch_size``).
    """
       
    def __init__(
        self,
        data_dir: str,
        sensor_q: Optional[queue.Queue],
        frame_q: Optional[queue.Queue],
        diagnostics: Dict[str, Any],
        sensor_write_buffer_size: int,
        frame_writer_batch_size: int = 1,
        compress_frames: bool = True,
        compression_quality: int = 95,
        diag_lock: Optional[threading.Lock] = None,
    ) -> None:
        
        self.data_dir = data_dir
        self.sensor_q = sensor_q
        self.frame_q = frame_q
        self.diag = diagnostics # Reference to DiagnosticsManager.data dict
        # Shared with DataCollector so all threads update counters under one lock.
        self._diag_lock = diag_lock if diag_lock is not None else threading.Lock()
        self.sync_write_lock = threading.Lock()
        self.sync_files = {}
        self.compression_quality = compression_quality#config.get('compression_quality', 70)
        self.compress_frames = compress_frames#config.get('compress_frames', True)
        self.sensor_write_buffer_size = sensor_write_buffer_size
        self.frame_writer_batch_size = frame_writer_batch_size
        self.ext = ".jpg" if self.compress_frames else ".npy"

    @staticmethod
    def _gps_ts(data):
        """Use the NMEA UTC fix time when it is valid; else the receive time."""
        utc_ts = data.get('utc_timestamp')
        if utc_ts is not None:
            return utc_ts
        return data['sys_timestamp']

    def open_sync_files(self):# TODO IF WE HAVE IMU and ... 
        """Opens file handles for synchronous writing (used for ablation study)."""
        self.sync_files = {
            'imu': open(os.path.join(self.data_dir, "imu.csv"), 'w'),
            'mag': open(os.path.join(self.data_dir, "mag.csv"), 'w'),
            'bmp': open(os.path.join(self.data_dir, "bmp.csv"), 'w'),
            'gps': open(os.path.join(self.data_dir, "gps.csv"), 'w'),
            'board': open(os.path.join(self.data_dir, "board.csv"), 'w'),
            'camera': open(os.path.join(self.data_dir, "camera.csv"), 'w'),
            'latency': open(os.path.join(self.data_dir, "jitter.csv"), 'w'),
        }
        # Write headers
        self.sync_files['imu'].write('ts,ax,ay,az,gx,gy,gz\n')
        self.sync_files['mag'].write('ts,mx_uT,my_uT,mz_uT\n')
        self.sync_files['bmp'].write('ts,temp,pressure\n')
        self.sync_files['gps'].write('ts,latitude,longitude,altitude,altitude_units,num_sats,gps_qual,horizontal_dil,rx_ts\n')
        self.sync_files['board'].write('ts,temp,cpu_util\n')
        self.sync_files['camera'].write('cam_id,ts,delta,is_outlier\n')
        self.sync_files['latency'].write('ts,sensor_type,latency\n')
        
    def save_sensor_synchronously(self, typ, data): #TODO
        """Directly writes sensor data to CSV without using the queue. For ablation study."""
        try:
            with self.sync_write_lock:
                if typ == 'imu':
                    line = f"{data[0]},{data[1]},{data[2]},{data[3]},{data[4]},{data[5]},{data[6]}\n"
                    self.sync_files['imu'].write(line)
                    self.sync_files['latency'].write(f"{data[0]},imu,{data[7]}\n")
                elif typ == 'mag':
                    line = f"{data[0]},{data[1]},{data[2]},{data[3]}\n"
                    self.sync_files['mag'].write(line)
                    self.sync_files['latency'].write(f"{data[0]},mag,{data[4]}\n")
                elif typ == 'bmp':
                    line = f"{data[0]},{data[1]},{data[2]}\n"
                    self.sync_files['bmp'].write(line)
                    self.sync_files['latency'].write(f"{data[0]},bmp,{data[3]}\n")
                elif typ == 'gps':
                    lat = data.get('latitude', '')
                    lon = data.get('longitude', '')
                    alt = data.get('altitude', '')
                    alt_units = data.get('altitude_units', '')
                    num_sats = data.get('num_sats', '')
                    gps_qual = data.get('gps_qual', '')
                    h_dil = data.get('horizontal_dil', '')
                    line = f"{self._gps_ts(data)},{lat},{lon},{alt},{alt_units},{num_sats},{gps_qual},{h_dil},{data['sys_timestamp']}\n"
                    self.sync_files['gps'].write(line)
                    
                elif typ == 'board':
                    # data is a tuple: (ts, temp_c, cpu_p)
                    temp_val = data[1] if data[1] is not None else ""
                    cpu_val = data[2] if data[2] is not None else ""
                    self.sync_files['board'].write(f"{data[0]},{temp_val},{cpu_val}\n")
                elif typ == 'camera':
                    cam_id, cam_ts, delta, is_outlier = data
                    self.sync_files['camera'].write(
                        f"{cam_id},{cam_ts},{delta},{int(is_outlier)}\n"
                    )
                    
        except Exception as e:
            error_msg = f"[DataWriter] Synchronous sensor save error: {str(e)}"
            logger.warning(error_msg)
            self.diag['errors'].append(error_msg)
            self._inc_diag('sensors_dropped')

    def save_frame_synchronously(self, typ, data, ts):
        """Directly saves frame to disk without using the queue.
        it's Used for benchmarking and ablation study"""
        try:
            self._save_frame(typ, data, ts)
        except Exception as save_err:
            self._log_error(f"[DataWriter] Failed to save frame {ts}: {save_err}",
                            drop_key='frames_dropped')
                

    def sensor_saver_loop(self, stop_event): #TODO
        """Constantly pop from queue and sort into per sensor lists."""
        if self.sensor_q is None:
            return
        # Move your sensor_saver_loop code here. 
        # Replace `self.diag` with `self.diag`
        """
        constantly pop from queue and sort into per sensor lists. every sensor_buffer_size samples, dump every sub-buffer into files
        """

        sensor_buffers = {
            'imu': [],
            'mag': [],
            'bmp': [],
            'gps': [],
            'board' : [],
            'camera': [],
            'latency': []
        }

        try:      
            with open(os.path.join(self.data_dir, "imu.csv"), 'w') as f_imu, \
                open(os.path.join(self.data_dir, "mag.csv"), 'w') as f_mag, \
                open(os.path.join(self.data_dir, "bmp.csv"), 'w') as f_bmp, \
                open(os.path.join(self.data_dir, 'gps.csv'), 'w') as f_gps, \
                open(os.path.join(self.data_dir, 'board.csv'), 'w') as f_board, \
                open(os.path.join(self.data_dir, 'camera.csv'), 'w') as f_camera, \
                open(os.path.join(self.data_dir, 'jitter.csv'), 'w') as f_jitter:

                f_imu.write('ts,ax,ay,az,gx,gy,gz\n')
                f_mag.write('ts,mx_uT,my_uT,mz_uT\n')
                f_bmp.write('ts,temp,pressure\n')
                f_gps.write('ts,latitude,longitude,altitude,altitude_units,num_sats,gps_qual,horizontal_dil,rx_ts\n')
                f_board.write('ts,temp,cpu_util\n')
                f_camera.write('cam_id,ts,delta,is_outlier\n')
                f_jitter.write('ts,sensor_type,latency\n')#TODO

                f_imu.flush(); f_mag.flush(); f_bmp.flush(); f_gps.flush(); f_board.flush(); f_camera.flush(); f_jitter.flush() 

                while not stop_event.is_set() or not self.sensor_q.empty():
                    # if stop_event called, then this loop Stop after getting empty the sensor_q
                    if not stop_event.is_set() and self.sensor_q.qsize() < self.sensor_write_buffer_size:
                        time.sleep(0.1)
                        continue
                    
                    for _ in range(min(self.sensor_write_buffer_size, self.sensor_q.qsize())):
                        try:
                            typ, data = self.sensor_q.get(timeout=0.001)
                        except queue.Empty:
                            continue

                        if typ == 'imu':
                            sensor_buffers['imu'].append(f"{data[0]},{data[1]},{data[2]},{data[3]},{data[4]},{data[5]},{data[6]}\n")
                            sensor_buffers['latency'].append(f"{data[0]},imu,{data[7]}\n")
                        elif typ == 'mag':
                            sensor_buffers['mag'].append(f"{data[0]},{data[1]},{data[2]},{data[3]}\n")
                            sensor_buffers['latency'].append(f"{data[0]},mag,{data[4]}\n")
                        elif typ == 'bmp':
                            sensor_buffers['bmp'].append(f"{data[0]},{data[1]},{data[2]}\n")
                            sensor_buffers['latency'].append(f"{data[0]},bmp,{data[3]}\n")
                        elif typ == 'gps':
                            lat = data.get('latitude', '')
                            lon = data.get('longitude', '')
                            alt = data.get('altitude', '')
                            alt_units = data.get('altitude_units', '')
                            num_sats = data.get('num_sats', '')
                            gps_qual = data.get('gps_qual', '')
                            h_dil = data.get('horizontal_dil', '')
                            sensor_buffers['gps'].append(f"{self._gps_ts(data)},{lat},{lon},{alt},{alt_units},{num_sats},{gps_qual},{h_dil},{data['sys_timestamp']}\n")
                        elif typ == 'board':
                            # data is a tuple: (ts, temp_c, cpu_p)
                            temp_val = data[1] if data[1] is not None else ""
                            cpu_val = data[2] if data[2] is not None else ""
                            sensor_buffers['board'].append(f"{data[0]},{temp_val},{cpu_val}\n")
                        elif typ == 'camera':
                            cam_id, cam_ts, delta, is_outlier = data
                            sensor_buffers['camera'].append(
                                f"{cam_id},{cam_ts},{delta},{int(is_outlier)}\n"
    )
                    
                    #TODO
                    """
                    "To mitigate the I/O bottleneck of the SD card, the persistence layer utilizes a zero-flush batching strategy.
                    High-frequency sensor data is accumulated in memory buffers up to sensor_write_buffer_size samples (default 1,000).
                    By relying on the Linux kernel's Page Cache and removing explicit flush() calls, the system reduces random write
                    amplification, allowing the OS to coalesce small CSV updates into efficient, sequential block writes."
                    """
                    for sensor_type, buffer in sensor_buffers.items():
                        if buffer:
                            try:
                                if sensor_type == 'imu':
                                    f_imu.write(''.join(buffer))
                                    #f_imu.flush()
                                elif sensor_type == 'mag':
                                    f_mag.write(''.join(buffer))
                                    #f_mag.flush()
                                elif sensor_type == 'bmp':
                                    f_bmp.write(''.join(buffer))
                                    #f_bmp.flush()                                    
                                elif sensor_type == 'gps':
                                    f_gps.write(''.join(buffer))
                                    #f_gps.flush()
                                elif sensor_type == 'board':
                                    f_board.write(''.join(buffer))
                                    #f_board.flush()
                                elif sensor_type == 'camera':
                                    f_camera.write(''.join(buffer))
                                elif sensor_type == 'latency':
                                    f_jitter.write(''.join(buffer))
                                    #f_jitter.flush()
                            except Exception as e:
                                error_msg = f"[DataWriter] {sensor_type} save error: {str(e)}"
                                logger.warning(error_msg)
                                self.diag['errors'].append(error_msg)
                    
                    #Clear sensors buffer after write
                    for buffer in sensor_buffers.values():
                        buffer.clear()
                
                #END of while    
                    
        except Exception as e:
            error_msg = f"[DataWriter] Sensor saver loop error: {str(e)}"
            logger.warning(error_msg)
            self.diag['errors'].append(error_msg)
            pass

    def frame_saver_loop(self, stop_event):
        """Saves frames to disk using the exact same batching architecture as sensor_saver_loop."""
        if self.frame_q is None:
            return
        #extension = ".jpg" if self.compress_frames else ".npy"
        
        try:
            while not stop_event.is_set() or not self.frame_q.empty():
                # If stop_event called, this loop stops after emptying the frame_q
                if not stop_event.is_set() and self.frame_q.qsize() < self.frame_writer_batch_size:
                    time.sleep(0.1)
                    continue
                
                # Grab up to frame_writer_batch_size frames. 
                # If batch_size is 1, min(1, qsize()) evaluates to 1, so it grabs 1 frame.
                for _ in range(min(self.frame_writer_batch_size, self.frame_q.qsize())):
                    try:
                        typ, data, ts = self.frame_q.get(timeout=0.001)
                    except queue.Empty:
                        continue
                    try:
                        self._save_frame(typ, data, ts)
                    except Exception as save_err:
                        self._log_error(f"[DataWriter] Failed to save frame {ts}: {save_err}",
                                        drop_key='frames_dropped')
        except Exception as e:
            self._log_error(f"[DataWriter] Frame saver loop error: {e}")

    def _save_frame(self, typ, data, ts):
        
        fname = os.path.join(self.data_dir, typ, f"{ts}{self.ext}")
        if self.compress_frames:
            Image.fromarray(data).save(
                fname,
                quality=self.compression_quality,
            )
        else:
            np.save(fname, data)
        self._inc_diag("write_count") # for write FPS
    
    def _log_error(self, msg: str, drop_key: Optional[str] = None) -> None:
        logger.warning(msg)
        self.diag['errors'].append(msg)
        if drop_key:
            self._inc_diag(drop_key)

    def _inc_diag(self, key: str, amount: int = 1) -> None:
        """Increment a diagnostics counter from several saver threads."""
        with self._diag_lock:
            self.diag[key] = self.diag.get(key, 0) + amount
    
    def close_sync_files(self):
        """Closes file handles used for synchronous writing."""
        for f in self.sync_files.values():
            try:
                f.flush()
                f.close()
            except:
                pass

    def close(self):
        """Closes the file writer"""
        self.close_sync_files()
        return True
    
    def write_record_summary(self, summary):
        """Atomically write the final per-record summary."""
        summary_path = Path(self.data_dir) / "record_summary.json"

        if write_json_file(summary_path, summary):
            logger.info(f"[DataWriter] Record summary saved: {summary_path}")
            return True

        logger.error(f"[DataWriter] Failed to save record summary: {summary_path}")
        return False