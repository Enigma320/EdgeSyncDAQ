
from pypylon import pylon

import logging
logger = logging.getLogger(__name__)
def set_exposure(camera, exposure_time):
    """
    Sets exposure time (in microseconds) on the camera.

    Parameters:
        camera: an opened pylon.InstantCamera object
        exposure_time: float or str('auto'), exposure time in microseconds or exposure mode
    """
    if isinstance(exposure_time, str) and exposure_time.lower()=='auto':
        #camera.ExposureAuto.SetValue(mode)
        set_exposure_auto(camera)
    else:
        camera.ExposureTime.SetValue(exposure_time)
        print(f"Exposure set to {camera.ExposureTime.GetValue()} µs")


def set_gain(camera, gain):
    """
    Sets gain (in dB) on the camera.

    Parameters:
        camera: an opened pylon.InstantCamera object
        gain_db: float or str('auto'), gain in dB
    """
    if isinstance(gain, str) and gain.lower()=='auto':
        set_gain_auto(camera)
    else:
        # For many Basler cameras "Gain" directly controls Analog Gain.
        # If your camera has multiple gain selectors, you can set "GainSelector" first.
        camera.Gain.SetValue(gain)
        print(f"Gain set to {camera.Gain.GetValue()} dB")


def set_exposure_and_gain(camera, exposure_time_us, gain_db):
    """
    Sets exposure time (in microseconds) and gain (in dB) on the camera.

    Parameters:
        camera: an opened pylon.InstantCamera object
        exposure_time_us: float, exposure time in microseconds
        gain_db: float, gain in dB
    """
    set_exposure(camera, exposure_time_us)
    set_gain(camera, gain_db)
    
def is_any_basler_camera_connected() -> bool:
    """
    Returns True if at least one Basler camera is detected.
    """
    try:
        tl_factory = pylon.TlFactory.GetInstance()
        devices = tl_factory.EnumerateDevices()
        return len(devices) > 0
    except Exception as e:
        # Could not query the transport layer (runtime missing, etc.)
        print(f"Error accessing pylon: {e}")
        return False

def check_camera_availability():
    """Check if camera is available before starting"""
    try:
        from pypylon import pylon
        
        # Initialize Pylon
        pylon.pylon_initialize()
        
        # Get factory and devices
        tl_factory = pylon.TlFactory.GetInstance()
        devices = tl_factory.EnumerateDevices()
        
        if len(devices) == 0:
            logger.error("No Basler cameras found")
            return False
        
        # Try to open first camera
        camera = pylon.InstantCamera(tl_factory.CreateDevice(devices[0]))
        try:
            camera.Open()
            logger.info("Camera is available")
            camera.Close()
            return True
        except pylon.RuntimeException as e:
            if "exclusively opened" in str(e):
                logger.error("Camera is already in use by another application")
                
                # Try to find which process is using it
                try:
                    import subprocess
                    result = subprocess.run(['lsof', '/dev/video*'], capture_output=True, text=True)
                    logger.info(f"Processes using camera:\n{result.stdout}")
                except:
                    pass
                
                return False
            else:
                raise e
                
    except Exception as e:
        logger.error(f"basler Camera check failed: {e}")
        return False
    finally:
        try:
            pylon.PylonTerminate()
        except:
            pass

    
def set_exposure_auto(camera, mode='Continuous'):
    """
    Set the exposure auto mode.
    mode: 'Off' (manual), 'Once' (auto once then stop), 'Continuous'
    """
    # The "ExposureAuto" node is an enumeration.
    # Valid values are typically "Off", "Once", "Continuous".
    camera.ExposureAuto.SetValue(mode)
    print(f"ExposureAuto set to {camera.ExposureAuto.GetValue()}")

def set_gain_auto(camera, mode='Continuous'):
    """
    Set the gain auto mode.
    mode: 'Off' (manual), 'Once', 'Continuous'
    """
    camera.GainAuto.SetValue(mode)
    print(f"GainAuto set to {camera.GainAuto.GetValue()}")
    
if __name__ == "__main__":
    # Initialize the pylon runtime
    pylon.PylonInitialize()

    try:
        # Get the transport layer factory
        tl_factory = pylon.TlFactory.GetInstance()

        # Find all attached devices (you can filter by name if needed)
        devices = tl_factory.EnumerateDevices()
        if len(devices) == 0:
            raise RuntimeError("No camera found.")

        # Create and open the first camera
        camera = pylon.InstantCamera(tl_factory.CreateDevice(devices[0]))
        camera.Open()

        # For the acA1920‑155um, you may want to set the pixel format, etc.
        # camera.PixelFormat.SetValue("Mono8")  # e.g., Mono8, Mono12, etc.

        # Apply settings: 10000 µs exposure, 0.0 dB gain
        set_exposure_and_gain(camera, exposure_time_us=10000.0, gain_db=0.0)

        # Optionally grab a test image to verify
        # grab_result = camera.GrabOne(1000)  # 1000 ms timeout
        # print("Image grabbed:", grab_result.GetWidth(), "x", grab_result.GetHeight())

        # Close the camera
        camera.Close()

    except Exception as e:
        print(f"[utils] Error: {e}")

    finally:
        # Shut down the pylon runtime
        pylon.PylonTerminate()



    