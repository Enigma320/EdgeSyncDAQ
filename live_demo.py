"""Merged live viewer for the newest recording session.

Shows the newest monochrome camera frame (``frame_m``) and live IMU plots
from ``imu.csv``. This file combines the old ``live_demo.py`` camera viewer
and the old ``live_demo2.py`` IMU viewer.

Run from the repository root:

    python3 live_demo.py [--data-dir data] [--session PATH]

Press q or Esc to quit.
"""

import argparse
import csv
import os
import time
from collections import deque

import cv2
import matplotlib.pyplot as plt

DATA_DIR = "data"
POLL_INTERVAL = 0.02
IMU_PLOT_INTERVAL = 0.2
MAX_POINTS = 500

IMAGE_EXTENSIONS = (".jpg", ".jpeg", ".png", ".bmp")
IMU_KEYS = ("ax", "ay", "az", "gx", "gy", "gz", "time")


def normalize_column(name):
    """Lowercase a CSV header and remove underscores and spaces."""
    return name.strip().lower().replace("_", "").replace(" ", "")


def find_column(headers, candidates):
    """Return the first header that matches a candidate name."""
    normalized = {normalize_column(h): h for h in headers}
    for candidate in candidates:
        if candidate in normalized:
            return normalized[candidate]
    return None


def parse_imu_columns(headers):
    """Find the IMU column indexes in a CSV header.

    Returns:
        dict | None: Mapping from data key to column index, or ``None`` if
        a required column is missing.
    """
    names = {
        "ax": find_column(headers, ["ax", "accx", "accelerationx"]),
        "ay": find_column(headers, ["ay", "accy", "accelerationy"]),
        "az": find_column(headers, ["az", "accz", "accelerationz"]),
        "gx": find_column(headers, ["gx", "gyrox", "gyroscopex"]),
        "gy": find_column(headers, ["gy", "gyroy", "gyroscopey"]),
        "gz": find_column(headers, ["gz", "gyroz", "gyroscopez"]),
        "time": find_column(
            headers,
            ["time", "timestamp", "ts", "tsns", "timestampns"],
        ),
    }

    required = ("ax", "ay", "az", "gx", "gy", "gz")
    if not all(names[key] for key in required):
        print("IMU CSV columns not recognized:", headers)
        return None

    return {
        key: (headers.index(col) if col is not None else None)
        for key, col in names.items()
    }


class ImuStream:
    """Incremental reader for ``imu.csv``.

    Only lines added since the last call are parsed. The latest
    ``max_points`` samples are kept in memory.
    """

    def __init__(self, max_points=MAX_POINTS):
        self.max_points = max_points
        self.path = None
        self.offset = 0
        self.columns = None
        self.data = None

    def _reset(self, path):
        self.path = path
        self.offset = 0
        self.columns = None
        self.data = None

    def read(self, path):
        """Return the latest IMU samples as lists, or ``None``.

        The ``time`` list is in seconds relative to the first sample.
        """
        if not os.path.exists(path):
            return None

        try:
            size = os.path.getsize(path)
            if self.path != path or size < self.offset:
                self._reset(path)

            with open(path, "r", newline="") as file:
                file.seek(self.offset)

                if self.columns is None:
                    header_line = file.readline()
                    if not header_line or not header_line.endswith("\n"):
                        return None
                    headers = next(csv.reader([header_line]))
                    columns = parse_imu_columns(headers)
                    if columns is None:
                        self.offset = file.tell()
                        return None
                    self.columns = columns
                    self.data = {
                        key: deque(maxlen=self.max_points) for key in IMU_KEYS
                    }
                    self.offset = file.tell()

                columns = self.columns
                data = self.data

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
                            for key in IMU_KEYS[:-1]:
                                data[key].append(float(row[columns[key]]))
                            if columns["time"] is not None:
                                data["time"].append(
                                    float(row[columns["time"]])
                                )
                            else:
                                data["time"].append(len(data["time"]))
                        except (ValueError, TypeError, IndexError):
                            pass

                    self.offset = file.tell()

            if not data["time"]:
                return None

            result = {key: list(values) for key, values in data.items()}

            # Convert nanosecond timestamps to relative seconds.
            first_time = result["time"][0]
            if max(abs(t) for t in result["time"]) > 1e12:
                result["time"] = [
                    (t - first_time) / 1e9 for t in result["time"]
                ]
            else:
                result["time"] = [t - first_time for t in result["time"]]

            return result

        except (OSError, csv.Error) as e:
            print("IMU read error:", e)
            return None


def get_latest_folder(directory):
    """Return the newest recording folder in ``directory``, or ``None``."""
    try:
        folders = [
            os.path.join(directory, name)
            for name in os.listdir(directory)
            if os.path.isdir(os.path.join(directory, name))
        ]
    except OSError:
        return None

    if not folders:
        return None

    return max(folders, key=os.path.getmtime)


def frame_sort_key(filename):
    """Sort timestamp-named frames by number, then other names as text."""
    stem = os.path.splitext(filename)[0]
    try:
        return (0, int(stem), "")
    except ValueError:
        return (1, 0, filename)


def update_imu_plot(ax_acc, ax_gyro, fig, data):
    """Draw accelerometer and gyroscope data on the two plot axes."""
    time_axis = data["time"]

    ax_acc.clear()
    ax_acc.plot(time_axis, data["ax"], label="Acc X")
    ax_acc.plot(time_axis, data["ay"], label="Acc Y")
    ax_acc.plot(time_axis, data["az"], label="Acc Z")
    ax_acc.set_title("Accelerometer")
    ax_acc.set_ylabel("Acceleration")
    ax_acc.legend(loc="upper left")
    ax_acc.grid(True)

    ax_gyro.clear()
    ax_gyro.plot(time_axis, data["gx"], label="Gyro X")
    ax_gyro.plot(time_axis, data["gy"], label="Gyro Y")
    ax_gyro.plot(time_axis, data["gz"], label="Gyro Z")
    ax_gyro.set_title("Gyroscope")
    ax_gyro.set_xlabel("Time (seconds)")
    ax_gyro.set_ylabel("Angular velocity")
    ax_gyro.legend(loc="upper left")
    ax_gyro.grid(True)

    fig.tight_layout()
    fig.canvas.draw_idle()


def parse_args(argv=None):
    """Parse command line arguments."""
    parser = argparse.ArgumentParser(
        description="Live camera frame and IMU viewer for EdgeSyncDAQ."
    )
    parser.add_argument(
        "--data-dir",
        default=DATA_DIR,
        help="Folder with recording sessions (default: data).",
    )
    parser.add_argument(
        "--session",
        default=None,
        help="Recording folder to view. Default: newest folder in --data-dir.",
    )
    return parser.parse_args(argv)


def main(argv=None):
    """Run the merged camera and IMU live viewer."""
    args = parse_args(argv)
    if args.session and not os.path.isdir(args.session):
        raise SystemExit(f"Session folder not found: {args.session}")

    plt.ion()
    fig, (ax_acc, ax_gyro) = plt.subplots(
        2, 1, figsize=(10, 7), sharex=True
    )
    fig.suptitle("Real-Time IMU Monitoring")
    cv2.namedWindow("Live Frame Viewer", cv2.WINDOW_NORMAL)

    reader = ImuStream()
    current_folder = None
    frame_folder = None
    imu_csv = None
    last_file = None
    last_imu_update = 0.0

    try:
        while True:
            latest_folder = args.session or get_latest_folder(args.data_dir)

            try:
                if latest_folder is not None:
                    # Reset when a new recording folder is detected.
                    if latest_folder != current_folder:
                        current_folder = latest_folder
                        frame_folder = os.path.join(
                            current_folder, "frame_m"
                        )
                        imu_csv = os.path.join(current_folder, "imu.csv")
                        last_file = None
                        print(f"Reading folder: {frame_folder}")

                    if frame_folder and os.path.isdir(frame_folder):
                        files = [
                            f
                            for f in os.listdir(frame_folder)
                            if f.lower().endswith(IMAGE_EXTENSIONS)
                        ]

                        if files:
                            files.sort(key=frame_sort_key)
                            latest_file = files[-1]

                            if latest_file != last_file:
                                image_path = os.path.join(
                                    frame_folder, latest_file
                                )
                                image = cv2.imread(image_path)
                                if image is not None:
                                    cv2.imshow(
                                        "Live Frame Viewer", image
                                    )
                                    last_file = latest_file

                    # Update IMU plots periodically.
                    now = time.time()
                    if now - last_imu_update >= IMU_PLOT_INTERVAL:
                        data = reader.read(imu_csv) if imu_csv else None
                        if data is not None:
                            update_imu_plot(ax_acc, ax_gyro, fig, data)
                        last_imu_update = now

            except Exception as e:
                print("Viewer error:", e)

            # Process both GUI event loops.
            plt.pause(0.001)

            key = cv2.waitKey(1) & 0xFF
            if key in (ord("q"), 27):
                break

            time.sleep(POLL_INTERVAL)
    finally:
        plt.close("all")
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
