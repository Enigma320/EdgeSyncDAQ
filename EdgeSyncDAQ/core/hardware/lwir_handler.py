import time
import logging
import os
import cv2
from ...utils.common import MovingAverageWithOutlierRejection

logger = logging.getLogger(__name__)

class LwirCameraHandler:
    def __init__(self, max_fps_limit=None, offset_avg_size=200, calibration_frames=10, use_outlier_rejection=True):
        
        # Hardcode the known good video node
        camera_index = 0
        self.fps_limit = max_fps_limit
        
        self.camera = cv2.VideoCapture(camera_index, cv2.CAP_V4L2)
        
        if not self.camera.isOpened():
            logger.error(f"Error: Could not open thermal camera at index {camera_index}")
            #import sys
            #sys.exit()
        else:
            logger.info("Thermal camera opened successfully!")
        
        # MODIFICATION: Use the new class
        self.offset_avg = MovingAverageWithOutlierRejection(
            size=offset_avg_size, 
            use_outlier_rejection=use_outlier_rejection
        )
        
        self.calibrate_offset(calibration_frames)
        
    def calibrate_offset(self, n=10):
        logger.info(f"[Camera] Calibrating camera timestamp offset using {n} frames... (will be calibrated actively during data collection)")
        
        sleep_time = 0 # to limit camera fps by using sleep function.
        
        if self.fps_limit:
            sleep_time = 1 / self.fps_limit
            
        counter = 0
        while self.camera.isOpened() and counter <n:

            ret, grab = self.camera.read()
            if ret:
                sys_ns = time.time_ns()
                # WE HAVE SOME ISSUES HERE   :  $$$
                cam_ns = int(self.camera.get(cv2.CAP_PROP_POS_MSEC) * 1e6) # to nanoseconds
                delta = sys_ns - cam_ns
                self.offset_avg.update(delta)
                counter += 1
                
            if self.fps_limit: ## it's simulate FPS for camera in free run mode
                time.sleep(sleep_time)

        # self.camera.release() #$$$
        logger.info(f"[thermalCamera] Initial offset calibration finished; offset_avg={self.offset_avg.mean()}")

    def get_synced_ts(self, cam_ns):
        avg = self.offset_avg.mean()
        return (cam_ns + avg) / 1e9 #converts nanoseconds to seconds time.time()

    def close(self):
        try:
            # pass
            self.camera.release() 
        except Exception:
            pass


if __name__ == "__main__":
    print("thermal camera detecting ...")
    print(time.time_ns())
    print(time.time_ns())
    cam = LwirCameraHandler()
