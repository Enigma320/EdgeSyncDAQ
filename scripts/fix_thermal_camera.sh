#!/bin/bash

echo "=== Fixing Thermal Camera on Pi 5 ==="

# Kill any processes using the camera
sudo fuser -k /dev/video* 2>/dev/null
sudo pkill -9 python3 2>/dev/null

# Unbind all 4 interfaces
for interface in 0 1 2 3; do
    # Unbind from uvcvideo if it's a video interface
    sudo sh -c "echo -n '1-1:1.$interface' > /sys/bus/usb/drivers/uvcvideo/unbind" 2>/dev/null
    # Unbind from cdc_acm if it's a serial interface
    sudo sh -c "echo -n '1-1:1.$interface' > /sys/bus/usb/drivers/cdc_acm/unbind" 2>/dev/null
done

sleep 1

# Remove and reload the module
echo "Reloading uvcvideo driver..."
sudo rmmod uvcvideo
sudo modprobe uvcvideo

sleep 2

# Rebind interfaces (the driver should auto-bind, but just in case)
for interface in 0 1; do
    sudo sh -c "echo -n '1-1:1.$interface' > /sys/bus/usb/drivers/uvcvideo/bind" 2>/dev/null
done

echo "=== Done ==="
v4l2-ctl --list-devices

#              run with 
# chmod +x /home/pi/fix_thermal_camera.sh
# sudo /home/pi/fix_thermal_camera.sh
