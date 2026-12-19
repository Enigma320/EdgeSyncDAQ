import os
import time
import csv
import cv2
import matplotlib.pyplot as plt

DATA_DIR = "data"
# IMU_CSV = os.path.join(DATA_DIR, "imu.csv")

POLL_INTERVAL = 0.02
IMU_PLOT_INTERVAL = 0.2
MAX_POINTS = 500

IMAGE_EXTENSIONS = (".jpg", ".jpeg", ".png", ".bmp")

last_file = None
current_folder = None
last_imu_update = 0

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


def read_imu_data(IMU_CSV):
    # IMU_CSV = os.path.join(DATA_DIR, "imu.csv")
    if not os.path.exists(IMU_CSV):
        return None
    try:
        with open(IMU_CSV, "r", newline="") as file:
            reader = csv.DictReader(file)

            if not reader.fieldnames:
                return None

            headers = reader.fieldnames

            columns = {
                "ax": find_column(headers, ["ax", "accx", "accelerationx"]),
                "ay": find_column(headers, ["ay", "accy", "accelerationy"]),
                "az": find_column(headers, ["az", "accz", "accelerationz"]),
                "gx": find_column(headers, ["gx", "gyrox", "gyroscopex"]),
                "gy": find_column(headers, ["gy", "gyroy", "gyroscopey"]),
                "gz": find_column(headers, ["gz", "gyroz", "gyroscopez"]),
                "time": find_column(
                    headers,
                    ["time", "timestamp", "ts", "timestampns"]
                )
            }

            required = ["ax", "ay", "az", "gx", "gy", "gz"]

            if not all(columns[k] for k in required):
                print("IMU CSV columns not recognized:", headers)
                return None

            data = {key: [] for key in required}
            data["time"] = []

            for row in reader:
                try:
                    for key in required:
                        data[key].append(
                            float(row[columns[key]])
                        )

                    if columns["time"]:
                        data["time"].append(
                            float(row[columns["time"]])
                        )
                    else:
                        data["time"].append(
                            len(data["time"])
                        )

                except (ValueError, TypeError, KeyError):
                    # Ignore incomplete rows while the CSV is being written
                    continue

            if not data["time"]:
                return None

            # Display only the latest MAX_POINTS samples
            for key in data:
                data[key] = data[key][-MAX_POINTS:]

            # Convert nanosecond timestamps to relative seconds
            if max(abs(t) for t in data["time"]) > 1e12:
                first_time = data["time"][0]
                data["time"] = [
                    (t - first_time) / 1e9
                    for t in data["time"]
                ]
            else:
                first_time = data["time"][0]
                data["time"] = [
                    t - first_time for t in data["time"]
                ]

            return data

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
            current_folder = os.path.join(latest_folder, "frame_m")
            IMU_CSV = os.path.join(latest_folder, "imu.csv") 
            last_file = None
            print(f"Reading folder: {current_folder}")

        # Read image filenames
        files = [
            f for f in os.listdir(current_folder)
            if f.lower().endswith(IMAGE_EXTENSIONS)
        ]

        if files:
            files.sort(
                key=lambda f: int(os.path.splitext(f)[0])
            )

            latest_file = files[-1]

            if latest_file != last_file:
                image_path = os.path.join(
                    current_folder, latest_file
                )

                image = cv2.imread(image_path)

                if image is not None:
                    cv2.imshow("Live Frame Viewer", image)
                    last_file = latest_file

        # Update IMU plots periodically
        if time.time() - last_imu_update >= IMU_PLOT_INTERVAL:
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