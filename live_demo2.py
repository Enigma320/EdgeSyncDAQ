import os
import time
import csv
import cv2
import matplotlib.pyplot as plt
from collections import deque

DATA_DIR = "data"
# IMU_CSV = os.path.join(DATA_DIR, "imu.csv")

POLL_INTERVAL = 0.02
IMU_PLOT_INTERVAL = 0.2
MAX_POINTS = 500

IMAGE_EXTENSIONS = (".jpg", ".jpeg", ".png", ".bmp")

last_file = None
current_folder = None
last_imu_update = 0
IMU_CSV = None

# --------------------------------------------------
# IMU column detection
# --------------------------------------------------

def normalize_column(name):
    return name.strip().lower().replace("_", "").replace(" ", "")


def find_column(headers, candidates):
    normalized = {
        normalize_column(h): h for h in headers
    }

    for candidate in candidates:
        if candidate in normalized:
            return normalized[candidate]

    return None


# Incremental reader state: only new lines are parsed on each call.
_imu_state = {
    "path": None,
    "offset": 0,
    "columns": None,
    "data": None,
}


def _reset_imu_state(path):
    _imu_state["path"] = path
    _imu_state["offset"] = 0
    _imu_state["columns"] = None
    _imu_state["data"] = None


def _parse_imu_columns(headers):
    names = {
        "ax": find_column(headers, ["ax", "accx", "accelerationx"]),
        "ay": find_column(headers, ["ay", "accy", "accelerationy"]),
        "az": find_column(headers, ["az", "accz", "accelerationz"]),
        "gx": find_column(headers, ["gx", "gyrox", "gyroscopex"]),
        "gy": find_column(headers, ["gy", "gyroy", "gyroscopey"]),
        "gz": find_column(headers, ["gz", "gyroz", "gyroscopez"]),
        "time": find_column(
            headers,
            ["time", "timestamp", "ts", "tsns", "timestampns"]
        )
    }

    required = ["ax", "ay", "az", "gx", "gy", "gz"]

    if not all(names[k] for k in required):
        print("IMU CSV columns not recognized:", headers)
        return None

    columns = {
        key: (headers.index(col) if col is not None else None)
        for key, col in names.items()
    }
    return columns


def read_imu_data(IMU_CSV):
    if not os.path.exists(IMU_CSV):
        return None
    try:
        size = os.path.getsize(IMU_CSV)
        if _imu_state["path"] != IMU_CSV or size < _imu_state["offset"]:
            _reset_imu_state(IMU_CSV)

        with open(IMU_CSV, "r", newline="") as file:
            file.seek(_imu_state["offset"])

            if _imu_state["columns"] is None:
                header_line = file.readline()
                if not header_line or not header_line.endswith("\n"):
                    return None
                headers = next(csv.reader([header_line]))
                columns = _parse_imu_columns(headers)
                if columns is None:
                    return None
                _imu_state["columns"] = columns
                _imu_state["data"] = {
                    key: deque(maxlen=MAX_POINTS)
                    for key in ("ax", "ay", "az", "gx", "gy", "gz", "time")
                }
                _imu_state["offset"] = file.tell()

            columns = _imu_state["columns"]
            data = _imu_state["data"]

            while True:
                line_start = file.tell()
                line = file.readline()
                if not line:
                    break
                # Do not parse a line that is still being written.
                if not line.endswith("\n"):
                    file.seek(line_start)
                    break

                if line.strip():
                    row = next(csv.reader([line]))
                    try:
                        for key in ("ax", "ay", "az", "gx", "gy", "gz"):
                            data[key].append(float(row[columns[key]]))
                        if columns["time"] is not None:
                            data["time"].append(float(row[columns["time"]]))
                        else:
                            data["time"].append(len(data["time"]))
                    except (ValueError, TypeError, IndexError):
                        pass

                _imu_state["offset"] = file.tell()

        if not data["time"]:
            return None

        result = {key: list(values) for key, values in data.items()}

        # Convert nanosecond timestamps to relative seconds
        if max(abs(t) for t in result["time"]) > 1e12:
            first_time = result["time"][0]
            result["time"] = [
                (t - first_time) / 1e9
                for t in result["time"]
            ]
        else:
            first_time = result["time"][0]
            result["time"] = [
                t - first_time for t in result["time"]
            ]

        return result

    except (OSError, csv.Error) as e:
        print("IMU read error:", e)
        return None


# --------------------------------------------------
# Real-time IMU plotting
# --------------------------------------------------

plt.ion()

fig, (ax_acc, ax_gyro) = plt.subplots(
    2, 1, figsize=(10, 7), sharex=True
)

fig.suptitle("Real-Time IMU Monitoring")

def update_imu_plot(IMU_CSV):
    data = read_imu_data(IMU_CSV)

    if data is None:
        return

    # Accelerometer
    ax_acc.clear()
    ax_acc.plot(data["time"], data["ax"], label="Acc X")
    ax_acc.plot(data["time"], data["ay"], label="Acc Y")
    ax_acc.plot(data["time"], data["az"], label="Acc Z")
    ax_acc.set_title("Accelerometer")
    ax_acc.set_ylabel("Acceleration")
    ax_acc.legend(loc="upper left")
    ax_acc.grid(True)

    # Gyroscope
    ax_gyro.clear()
    ax_gyro.plot(data["time"], data["gx"], label="Gyro X")
    ax_gyro.plot(data["time"], data["gy"], label="Gyro Y")
    ax_gyro.plot(data["time"], data["gz"], label="Gyro Z")
    ax_gyro.set_title("Gyroscope")
    ax_gyro.set_xlabel("Time (seconds)")
    ax_gyro.set_ylabel("Angular velocity")
    ax_gyro.legend(loc="upper left")
    ax_gyro.grid(True)

    fig.tight_layout()
    fig.canvas.draw_idle()


# --------------------------------------------------
# Original camera viewer
# --------------------------------------------------

last_file = None
current_folder = None
frame_folder = None

cv2.namedWindow("Live Frame Viewer", cv2.WINDOW_NORMAL)


def get_latest_folder(directory):
    folders = [
        os.path.join(directory, name)
        for name in os.listdir(directory)
        if os.path.isdir(os.path.join(directory, name))
    ]

    if not folders:
        return None

    return max(folders, key=os.path.getmtime)


while True:
    try:
        # Detect the latest recording folder
        latest_folder = get_latest_folder(DATA_DIR)

        if latest_folder is None:
            time.sleep(POLL_INTERVAL)
            continue

        # Reset when a new recording folder is detected
        if latest_folder != current_folder:
            current_folder = latest_folder
            frame_folder = os.path.join(current_folder, "frame_m")
            IMU_CSV = os.path.join(latest_folder, "imu.csv")
            last_file = None
            print(f"Reading folder: {frame_folder}")

        # Read image filenames
        files = [
            f for f in os.listdir(frame_folder)
            if f.lower().endswith(IMAGE_EXTENSIONS)
        ]

        if files:
            files.sort(
                key=lambda f: int(os.path.splitext(f)[0])
            )

            latest_file = files[-1]

            if latest_file != last_file:
                image_path = os.path.join(
                    frame_folder, latest_file
                )

                image = cv2.imread(image_path)

                if image is not None:
                    cv2.imshow("Live Frame Viewer", image)
                    last_file = latest_file

        # Update IMU plots periodically
        if IMU_CSV and time.time() - last_imu_update >= IMU_PLOT_INTERVAL:
            update_imu_plot(IMU_CSV)
            last_imu_update = time.time()

    except Exception as e:
        print("Viewer error:", e)

    # Process both GUI event loops
    plt.pause(0.001)

    if cv2.waitKey(1) & 0xFF == ord("q"):
        break

    time.sleep(POLL_INTERVAL)


plt.close("all")
cv2.destroyAllWindows()
