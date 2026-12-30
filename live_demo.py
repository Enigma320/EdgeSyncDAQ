"""Live viewer for EdgeSyncDAQ recordings.

The viewer follows the newest recording folder in ``data/`` and shows:

- the newest monochrome frame (``frame_m``) and thermal frame (``frame_t``);
- sensor data in tabs: IMU, magnetometer, environment, system, and GPS;
- a status line with the session name and sample counts.

Use ``--minimal`` for the lightweight mode: only the monochrome frame window
and the 2-panel IMU plot. Use ``--session`` to view one recording folder.
Use ``--list`` to print the available sessions. Use ``--no-camera`` to show
only the plots.

Run from the repository root:

    python3 live_demo.py [--data-dir data] [--session PATH] [--minimal]

Keys (in a viewer window):

- ``q`` or ``Esc``: quit
- ``p``: pause or resume updates
- ``r``: read the files again from the start
"""

import argparse
import csv
import os
import time
from collections import deque

import cv2
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.widgets import Button

from edgesyncdaq.utils.common import read_last_line_from

POLL_INTERVAL = 0.02
FRAME_POLL_INTERVAL = 0.08
PLOT_INTERVAL = 0.25
MAX_POINTS = 1500

IMAGE_EXTENSIONS = (
    ".jpg",
    ".jpeg",
    ".png",
    ".bmp",
    ".tif",
    ".tiff",
    ".npy",
)

MONO_FOLDER = "frame_m"
THERMAL_FOLDER = "frame_t"

TIME_COLUMNS = ["time", "timestamp", "ts", "tsns", "timestampns"]

IMU_COLUMNS = {
    "ax": ["ax", "accx", "accelerationx"],
    "ay": ["ay", "accy", "accelerationy"],
    "az": ["az", "accz", "accelerationz"],
    "gx": ["gx", "gyrox", "gyroscopex"],
    "gy": ["gy", "gyroy", "gyroscopey"],
    "gz": ["gz", "gyroz", "gyroscopez"],
    "time": TIME_COLUMNS,
}

MAG_COLUMNS = {
    "mx": ["mx", "mxut", "magx", "magxut"],
    "my": ["my", "myut", "magy", "magyut"],
    "mz": ["mz", "mzut", "magz", "magzut"],
    "time": TIME_COLUMNS,
}

BMP_COLUMNS = {
    "temp": ["temp", "temperature"],
    "pressure": ["pressure", "press"],
    "time": TIME_COLUMNS,
}

BOARD_COLUMNS = {
    "temp": ["temp", "temperature", "soctemp"],
    "cpu": ["cpuutil", "cpu", "cpuusage"],
    "time": TIME_COLUMNS,
}

GPS_COLUMNS = {
    "lat": ["latitude", "lat"],
    "lon": ["longitude", "lon", "lng"],
    "alt": ["altitude", "alt"],
    "sats": ["numsats", "sats", "satellites"],
    "time": TIME_COLUMNS,
}

STREAM_FILES = ("imu", "mag", "bmp", "board", "gps")
STREAM_LABELS = (
    ("imu", "IMU"),
    ("mag", "mag"),
    ("bmp", "bmp"),
    ("board", "board"),
    ("gps", "GPS"),
)

AXIS_SPECS = (
    ("ax_acc", "Accelerometer", "Time (s)", "Acceleration"),
    ("ax_gyro", "Gyroscope", "Time (s)", "Angular velocity"),
    ("ax_mag", "Magnetometer", "Time (s)", "Field (uT)"),
    ("ax_bmp", "Barometer", "Time (s)", "Temperature (C)"),
    ("ax_board", "Board Telemetry", "Time (s)", "SoC temp (C)"),
    ("ax_gps", "GPS Track", "Longitude", "Latitude"),
)

TAB_SPECS = (
    ("IMU", ("ax_acc", "ax_gyro")),
    ("Magnetometer", ("ax_mag",)),
    ("Environment", ("ax_bmp", "ax_bmp_p")),
    ("System", ("ax_board", "ax_board_p")),
    ("GPS", ("ax_gps",)),
)

PLOT_AXIS_KEYS = (
    "ax_acc", "ax_gyro", "ax_mag", "ax_bmp", "ax_bmp_p",
    "ax_board", "ax_board_p", "ax_gps",
)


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


class IncrementalCSV:
    """Read new complete rows from a CSV file that grows during recording.

    Args:
        path (str): CSV file path.
        columns (dict): Mapping from output key to header name candidates.
            A value of ``None`` marks an optional column.
        required (tuple): Output keys that must exist in the header.
        numeric (tuple): Output keys converted with ``float``. Other keys
            are kept as text.
        time_key (str, optional): Output key with the timestamp. The value
            is converted to seconds relative to the first sample.
        max_points (int, optional): Number of latest samples to keep.
    """

    def __init__(
        self,
        path,
        columns,
        required,
        numeric,
        time_key="time",
        max_points=MAX_POINTS,
    ):
        self.path = path
        self.candidates = columns
        self.required = tuple(required)
        self.numeric = set(numeric)
        self.time_key = time_key
        self.max_points = max_points
        self.offset = 0
        self.index = None
        self.data = None
        self.t0 = None
        self.total = 0
        self.bad_header = False

    def reset(self):
        """Forget the read position and read the file from the start."""
        self.offset = 0
        self.index = None
        self.data = None
        self.t0 = None
        self.total = 0
        self.bad_header = False

    def _parse_header(self, headers):
        index = {}
        for key, names in self.candidates.items():
            column = find_column(headers, names) if names else None
            if column is None:
                if key in self.required:
                    return None
                index[key] = None
            else:
                index[key] = headers.index(column)
        return index

    def read(self):
        """Return the latest samples as lists, or ``None`` if no data yet."""
        if self.bad_header or not os.path.exists(self.path):
            return None

        try:
            if os.path.getsize(self.path) < self.offset:
                self.reset()

            with open(self.path, "r", newline="") as file:
                file.seek(self.offset)

                if self.index is None:
                    header_line = file.readline()
                    if not header_line or not header_line.endswith("\n"):
                        return None
                    headers = next(csv.reader([header_line]))
                    index = self._parse_header(headers)
                    if index is None:
                        self.bad_header = True
                        print("CSV columns not recognized:", self.path, headers)
                        return None
                    self.index = index
                    self.data = {
                        key: deque(maxlen=self.max_points) for key in index
                    }
                    self.offset = file.tell()

                index = self.index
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
                            values = {}
                            for key, column in index.items():
                                if column is None:
                                    values[key] = None
                                elif key == self.time_key:
                                    # Keep integer nanosecond timestamps exact.
                                    text = row[column].strip()
                                    try:
                                        values[key] = int(text)
                                    except ValueError:
                                        values[key] = float(text)
                                elif key in self.numeric:
                                    text = row[column].strip()
                                    if text == "":
                                        if key in self.required:
                                            raise ValueError
                                        # Empty optional cell.
                                        values[key] = None
                                    else:
                                        values[key] = float(text)
                                else:
                                    values[key] = row[column]

                            if self.time_key is not None:
                                stamp = values[self.time_key]
                                if stamp is None or stamp != stamp:
                                    raise ValueError
                                if self.t0 is None:
                                    self.t0 = stamp
                                scale = 1e9 if abs(self.t0) > 1e12 else 1.0
                                if isinstance(stamp, int) and isinstance(self.t0, int):
                                    # Subtract while still integers.
                                    values[self.time_key] = (
                                        stamp - self.t0
                                    ) / scale
                                else:
                                    values[self.time_key] = (
                                        float(stamp) - float(self.t0)
                                    ) / scale

                            for key, value in values.items():
                                data[key].append(value)
                            self.total += 1
                        except (ValueError, TypeError, IndexError):
                            pass

                    self.offset = file.tell()

            if not data or len(data[self.time_key]) == 0:
                return None

            return {key: list(values) for key, values in data.items()}

        except (OSError, csv.Error):
            return None


class SessionData:
    """Readers for all CSV files in one recording folder."""

    def __init__(self, folder):
        self.folder = folder
        self.readers = {
            "imu": IncrementalCSV(
                os.path.join(folder, "imu.csv"),
                IMU_COLUMNS,
                ("ax", "ay", "az", "gx", "gy", "gz", "time"),
                ("ax", "ay", "az", "gx", "gy", "gz", "time"),
            ),
            "mag": IncrementalCSV(
                os.path.join(folder, "mag.csv"),
                MAG_COLUMNS,
                ("mx", "my", "mz", "time"),
                ("mx", "my", "mz", "time"),
            ),
            "bmp": IncrementalCSV(
                os.path.join(folder, "bmp.csv"),
                BMP_COLUMNS,
                ("temp", "pressure", "time"),
                ("temp", "pressure", "time"),
            ),
            "board": IncrementalCSV(
                os.path.join(folder, "board.csv"),
                BOARD_COLUMNS,
                ("time",),
                ("temp", "cpu", "time"),
            ),
            "gps": IncrementalCSV(
                os.path.join(folder, "gps.csv"),
                GPS_COLUMNS,
                ("lat", "lon", "time"),
                ("lat", "lon", "alt", "sats", "time"),
            ),
        }

    def read(self, key):
        """Read new rows for one stream and return samples or ``None``."""
        reader = self.readers[key]
        data = reader.read()
        # Streams without CPU or satellite columns get ``None`` values.
        if data is not None:
            for optional in ("cpu", "alt", "sats"):
                if optional in reader.candidates and optional not in data:
                    data[optional] = [None] * len(data["time"])
        return data

    def reset(self):
        """Read every stream again from the start of its file."""
        for reader in self.readers.values():
            reader.reset()


def frame_sort_key(filename):
    """Sort timestamp-named frames by number, then other names as text."""
    stem = os.path.splitext(filename)[0]
    try:
        return (0, int(stem), "")
    except ValueError:
        return (1, 0, filename)


def count_frames(folder):
    """Count image files in a frame folder."""
    try:
        return len(
            [
                name
                for name in os.listdir(folder)
                if name.lower().endswith(IMAGE_EXTENSIONS)
            ]
        )
    except OSError:
        return 0


def prepare_display(image, thermal=False):
    """Convert a frame to an 8-bit image for OpenCV display.

    Args:
        image (numpy.ndarray): Raw frame data.
        thermal (bool, optional): Apply a false-color map to 2D frames.

    Returns:
        numpy.ndarray: Image ready for ``cv2.imshow``.
    """
    image = np.asarray(image)
    if image.dtype != np.uint8:
        image = cv2.normalize(
            image, None, 0, 255, cv2.NORM_MINMAX
        ).astype(np.uint8)
    if thermal and image.ndim == 2:
        image = cv2.applyColorMap(image, cv2.COLORMAP_INFERNO)
    return np.ascontiguousarray(image)


def read_image(path, thermal=False):
    """Load one frame file and prepare it for display."""
    try:
        if path.lower().endswith(".npy"):
            image = np.load(path)
        else:
            image = cv2.imread(path, cv2.IMREAD_UNCHANGED)
    except Exception:
        return None
    if image is None:
        return None
    return prepare_display(image, thermal=thermal)


class FrameStream:
    """Show the newest frame in one frame folder."""

    def __init__(self, folder, name, thermal=False, camera_id=0):
        self.folder = folder
        self.name = name
        self.thermal = thermal
        self.camera_id = camera_id
        self.last_file = None
        self.count = 0
        self.window = None
        self._dataset = None
        self._dataset_checked = False

    def reset(self):
        """Show the newest frame again."""
        self.last_file = None

    def _frame_name_from_row(self, line):
        """Return a frame filename for this camera from one camera.csv row."""
        parts = line.strip().split(',')
        if len(parts) < 2 or parts[0] == "cam_id":
            return None
        try:
            if int(parts[0]) != self.camera_id:
                return None
            ts_ns = int(parts[1])
        except ValueError:
            return None
        for extension in IMAGE_EXTENSIONS:
            name = f"{ts_ns}{extension}"
            if os.path.exists(os.path.join(self.folder, name)):
                return name
        return None

    def _latest_from_camera_csv(self):
        """Read the newest own-camera frame name from camera.csv."""
        csv_path = os.path.join(os.path.dirname(self.folder), "camera.csv")
        if not os.path.exists(csv_path):
            return None
        try:
            with open(csv_path, "rb") as file:
                try:
                    name = self._frame_name_from_row(
                        read_last_line_from(file)
                    )
                    if name is not None:
                        return name
                except IndexError:
                    return None

                # Rows from both cameras interleave. Read the end of the
                # file and scan backward for the newest own-camera row.
                file.seek(0, os.SEEK_END)
                size = file.tell()
                file.seek(max(0, size - 65536))
                lines = file.read().decode(
                    "utf-8", errors="replace"
                ).splitlines()
            for line in reversed(lines):
                name = self._frame_name_from_row(line)
                if name is not None:
                    return name
        except OSError:
            return None
        return None

    def _latest_from_scandir(self):
        """Fallback scan used only when camera.csv is not present."""
        latest = None
        latest_key = None
        count = 0
        try:
            with os.scandir(self.folder) as entries:
                for entry in entries:
                    if not entry.is_file():
                        continue
                    if not entry.name.lower().endswith(IMAGE_EXTENSIONS):
                        continue
                    count += 1
                    key = frame_sort_key(entry.name)
                    if latest_key is None or key > latest_key:
                        latest_key = key
                        latest = entry.name
        except OSError:
            return None
        return latest

    def _container_dataset(self):
        """Return a SessionDataset for blob/tar/mcap sessions, or None."""
        if self._dataset_checked:
            return self._dataset
        self._dataset_checked = True
        try:
            from edgesyncdaq.dataset import SessionDataset

            dataset = SessionDataset(os.path.dirname(self.folder))
            if getattr(dataset, "storage", "directory") != "directory":
                self._dataset = dataset
        except Exception:
            self._dataset = None
        return self._dataset

    def _latest_from_dataset(self, dataset):
        """Return ``(image, filename)`` for the newest frame in a container."""
        rows = dataset.frames(self.camera_id)
        if not rows:
            return None
        row = rows[-1]
        latest = str(row.get("ts_ns"))
        if latest == self.last_file:
            return None
        image = dataset.frame_image(self.camera_id, row)
        if image is None:
            return None
        image = prepare_display(image, thermal=self.thermal)
        self.last_file = latest
        self.count += 1
        return image, latest

    def latest(self):
        """Return ``(image, filename)`` for a new frame, or ``None``."""
        dataset = self._container_dataset()
        if dataset is not None:
            return self._latest_from_dataset(dataset)
        csv_path = os.path.join(os.path.dirname(self.folder), "camera.csv")
        if os.path.exists(csv_path):
            latest = self._latest_from_camera_csv()
            if latest is None:
                latest = self._latest_from_scandir()
        else:
            latest = self._latest_from_scandir()
        if latest is None or latest == self.last_file:
            return None

        image = read_image(os.path.join(self.folder, latest), self.thermal)
        if image is None:
            return None

        self.last_file = latest
        self.count += 1
        return image, latest

    def show(self, image):
        """Show a frame in the stream's OpenCV window."""
        if self.window is None:
            cv2.namedWindow(self.name, cv2.WINDOW_NORMAL)
            self.window = self.name
        cv2.imshow(self.window, image)
        title = f"{self.name} | {self.count} frames"
        cv2.setWindowTitle(self.window, title)


def get_sessions(data_dir):
    """Return all recording folders in ``data_dir``."""
    try:
        return [
            os.path.join(data_dir, name)
            for name in os.listdir(data_dir)
            if os.path.isdir(os.path.join(data_dir, name))
        ]
    except OSError:
        return []


def latest_session(data_dir):
    """Return the newest recording folder in ``data_dir``, or ``None``."""
    sessions = get_sessions(data_dir)
    if not sessions:
        return None

    def _mtime(path):
        try:
            return os.path.getmtime(path)
        except OSError:
            return 0.0

    return max(
        sessions,
        key=lambda path: (_mtime(path), os.path.basename(path)),
    )


def session_frame_counts(folder):
    """Return mono and thermal frame counts for one session folder."""
    mono = count_frames(os.path.join(folder, MONO_FOLDER))
    thermal = count_frames(os.path.join(folder, THERMAL_FOLDER))
    if mono or thermal:
        return mono, thermal
    try:
        from edgesyncdaq.dataset import SessionDataset

        dataset = SessionDataset(folder)
        try:
            return (
                len(dataset.camera_table(0)),
                len(dataset.camera_table(1)),
            )
        finally:
            dataset.close()
    except Exception:
        return mono, thermal


def list_sessions(data_dir):
    """Print the recording folders and their frame counts."""
    sessions = get_sessions(data_dir)
    if not sessions:
        print(f"No sessions found in: {data_dir}")
        return

    print(f"Sessions in {data_dir}:")
    for folder in sorted(sessions, key=os.path.basename):
        mono, thermal = session_frame_counts(folder)
        complete = os.path.exists(
            os.path.join(folder, "record_summary.json")
        )
        state = "complete" if complete else "no summary"
        print(
            f"  {folder}  mono={mono}  thermal={thermal}  ({state})"
        )


def _set_axis(ax, title, xlabel, ylabel):
    ax.set_title(title)
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    ax.grid(True)


def clear_plots(dashboard):
    """Clear all plots and set their default titles and labels."""
    for key, title, xlabel, ylabel in AXIS_SPECS:
        ax = dashboard[key]
        ax.clear()
        _set_axis(ax, title, xlabel, ylabel)
    for key, ylabel in (
        ("ax_bmp_p", "Pressure (hPa)"),
        ("ax_board_p", "CPU (%)"),
    ):
        ax = dashboard[key]
        ax.clear()
        ax.set_ylabel(ylabel)


def set_active_tab(dashboard, name):
    """Show only the plot axes that belong to one tab."""
    visible = dict(TAB_SPECS)[name]
    for key in PLOT_AXIS_KEYS:
        dashboard[key].set_visible(key in visible)
    for label, button in dashboard["tab_buttons"].items():
        color = "#cfe3ff" if label == name else "0.92"
        button.ax.set_facecolor(color)
        button.color = color
    dashboard["active_tab"] = name
    dashboard["fig"].canvas.draw_idle()


def create_dashboard():
    """Create the tabbed Matplotlib dashboard and return its parts."""
    plt.ion()
    fig, axes = plt.subplots(3, 2, figsize=(13, 9))
    fig.subplots_adjust(top=0.88, bottom=0.07, left=0.08, right=0.92)
    fig.suptitle("EdgeSyncDAQ Live Monitoring")

    dashboard = {
        "fig": fig,
        "ax_acc": axes[0][0],
        "ax_gyro": axes[0][1],
        "ax_mag": axes[1][0],
        "ax_bmp": axes[1][1],
        "ax_board": axes[2][0],
        "ax_gps": axes[2][1],
    }
    dashboard["ax_bmp_p"] = dashboard["ax_bmp"].twinx()
    dashboard["ax_board_p"] = dashboard["ax_board"].twinx()

    # One button per tab, above the plot area.
    tab_buttons = {}
    width = 0.16
    gap = 0.012
    for index, (label, _) in enumerate(TAB_SPECS):
        tab_ax = fig.add_axes([0.08 + index * (width + gap), 0.91, width, 0.045])
        button = Button(tab_ax, label, color="0.92", hovercolor="0.8")
        button.on_clicked(
            lambda event, tab_name=label: set_active_tab(dashboard, tab_name)
        )
        tab_buttons[label] = button
    dashboard["tab_buttons"] = tab_buttons

    clear_plots(dashboard)
    set_active_tab(dashboard, TAB_SPECS[0][0])
    return dashboard


def plot_imu_axes(ax_acc, ax_gyro, data):
    """Draw accelerometer and gyroscope data on two axes."""
    time_axis = data["time"]

    ax_acc.clear()
    ax_acc.plot(time_axis, data["ax"], label="Acc X")
    ax_acc.plot(time_axis, data["ay"], label="Acc Y")
    ax_acc.plot(time_axis, data["az"], label="Acc Z")
    _set_axis(ax_acc, "Accelerometer", "Time (s)", "Acceleration")
    ax_acc.legend(loc="upper left", fontsize="small")

    ax_gyro.clear()
    ax_gyro.plot(time_axis, data["gx"], label="Gyro X")
    ax_gyro.plot(time_axis, data["gy"], label="Gyro Y")
    ax_gyro.plot(time_axis, data["gz"], label="Gyro Z")
    _set_axis(ax_gyro, "Gyroscope", "Time (s)", "Angular velocity")
    ax_gyro.legend(loc="upper left", fontsize="small")


def plot_imu(dashboard, data):
    """Plot accelerometer and gyroscope axes."""
    plot_imu_axes(dashboard["ax_acc"], dashboard["ax_gyro"], data)


def plot_mag(dashboard, data):
    """Plot the three magnetometer axes."""
    time_axis = data["time"]
    ax = dashboard["ax_mag"]
    ax.clear()
    ax.plot(time_axis, data["mx"], label="Mag X")
    ax.plot(time_axis, data["my"], label="Mag Y")
    ax.plot(time_axis, data["mz"], label="Mag Z")
    _set_axis(ax, "Magnetometer", "Time (s)", "Field (uT)")
    ax.legend(loc="upper left", fontsize="small")


def plot_bmp(dashboard, data):
    """Plot barometer temperature and pressure."""
    time_axis = data["time"]
    ax = dashboard["ax_bmp"]
    ax_p = dashboard["ax_bmp_p"]
    ax.clear()
    ax_p.clear()
    ax.plot(time_axis, data["temp"], color="tab:red", label="Temperature")
    ax_p.plot(time_axis, data["pressure"], color="tab:blue", label="Pressure")
    _set_axis(ax, "Barometer", "Time (s)", "Temperature (C)")
    ax_p.set_ylabel("Pressure (hPa)")
    lines = ax.get_legend_handles_labels()
    lines_p = ax_p.get_legend_handles_labels()
    ax.legend(
        lines[0] + lines_p[0],
        lines[1] + lines_p[1],
        loc="upper left",
        fontsize="small",
    )


def plot_board(dashboard, data):
    """Plot board temperature and CPU usage."""
    time_axis = data["time"]
    ax = dashboard["ax_board"]
    ax_p = dashboard["ax_board_p"]
    ax.clear()
    ax_p.clear()
    temp_points = [
        (t, v)
        for t, v in zip(time_axis, data["temp"])
        if v is not None
    ]
    if temp_points:
        ax.plot(
            [p[0] for p in temp_points],
            [p[1] for p in temp_points],
            color="tab:red",
            label="SoC temp",
        )
    cpu_points = [
        (t, v)
        for t, v in zip(time_axis, data["cpu"])
        if v is not None
    ]
    if cpu_points:
        ax_p.plot(
            [p[0] for p in cpu_points],
            [p[1] for p in cpu_points],
            color="tab:green",
            label="CPU",
        )
    _set_axis(ax, "Board Telemetry", "Time (s)", "SoC temp (C)")
    ax_p.set_ylabel("CPU (%)")
    lines = ax.get_legend_handles_labels()
    lines_p = ax_p.get_legend_handles_labels()
    ax.legend(
        lines[0] + lines_p[0],
        lines[1] + lines_p[1],
        loc="upper left",
        fontsize="small",
    )


def plot_gps(dashboard, data):
    """Plot the GPS latitude/longitude track."""
    ax = dashboard["ax_gps"]
    ax.clear()
    ax.plot(
        data["lon"],
        data["lat"],
        "-o",
        markersize=2,
        linewidth=1,
        label="Track",
    )
    title = "GPS Track"
    sats = data.get("sats") or []
    if sats and sats[-1] is not None:
        title += f" | sats: {int(sats[-1])}"
    alt = data.get("alt") or []
    if alt and alt[-1] is not None:
        title += f" | alt: {alt[-1]:.1f} m"
    _set_axis(ax, title, "Longitude", "Latitude")
    ax.ticklabel_format(style="plain", useOffset=False)
    ax.legend(loc="upper left", fontsize="small")


def update_dashboard(dashboard, session):
    """Read new samples and redraw the plots that have data."""
    streams = {key: session.read(key) for key in STREAM_FILES}

    if streams["imu"] is not None:
        plot_imu(dashboard, streams["imu"])
    if streams["mag"] is not None:
        plot_mag(dashboard, streams["mag"])
    if streams["bmp"] is not None:
        plot_bmp(dashboard, streams["bmp"])
    if streams["board"] is not None:
        plot_board(dashboard, streams["board"])
    if streams["gps"] is not None:
        plot_gps(dashboard, streams["gps"])


def parse_args(argv=None):
    """Parse command line arguments."""
    parser = argparse.ArgumentParser(
        description="Enhanced live viewer for EdgeSyncDAQ recordings."
    )
    parser.add_argument(
        "--data-dir",
        default="data",
        help="Folder with recording sessions (default: data).",
    )
    parser.add_argument(
        "--session",
        default=None,
        help="View only this recording folder. "
        "Default: follow the newest folder in --data-dir.",
    )
    parser.add_argument(
        "--no-camera",
        action="store_true",
        help="Show only the plots (no camera windows).",
    )
    parser.add_argument(
        "--list",
        action="store_true",
        help="List the sessions in --data-dir and exit.",
    )
    parser.add_argument(
        "--minimal",
        action="store_true",
        help="Lightweight mode: only the monochrome frame window and "
        "the 2-panel IMU plot.",
    )
    return parser.parse_args(argv)


def run_minimal(args):
    """Run the lightweight mono frame and two-panel IMU viewer."""
    plt.ion()
    fig, (ax_acc, ax_gyro) = plt.subplots(
        2, 1, figsize=(10, 7), sharex=True
    )
    fig.suptitle("Real-Time IMU Monitoring")
    _set_axis(ax_acc, "Accelerometer", "Time (s)", "Acceleration")
    _set_axis(ax_gyro, "Gyroscope", "Time (s)", "Angular velocity")
    if not args.no_camera:
        cv2.namedWindow("Live Frame Viewer", cv2.WINDOW_NORMAL)

    session = None
    session_path = None
    mono_stream = None
    last_plot = 0.0
    last_frame_poll = 0.0
    paused = False
    reset_requested = False

    try:
        while True:
            folder = args.session or latest_session(args.data_dir)
            if folder is not None and folder != session_path:
                session_path = folder
                session = SessionData(folder)
                mono_stream = FrameStream(
                    os.path.join(folder, MONO_FOLDER),
                    "Live Frame Viewer",
                    False,
                )
                ax_acc.clear()
                _set_axis(
                    ax_acc, "Accelerometer", "Time (s)", "Acceleration"
                )
                ax_gyro.clear()
                _set_axis(
                    ax_gyro, "Gyroscope", "Time (s)", "Angular velocity"
                )
                fig.suptitle(
                    "Real-Time IMU Monitoring  |  "
                    + os.path.basename(os.path.normpath(folder))
                )
                print(f"Reading session: {folder}")

            if reset_requested:
                reset_requested = False
                if session is not None:
                    session.reset()
                    mono_stream.reset()
                print("Reading files again from the start")

            if not paused and session is not None:
                now = time.time()
                if (
                    not args.no_camera
                    and now - last_frame_poll >= FRAME_POLL_INTERVAL
                ):
                    last_frame_poll = now
                    result = mono_stream.latest()
                    if result is not None:
                        mono_stream.show(result[0])

                if now - last_plot >= PLOT_INTERVAL:
                    data = session.read("imu")
                    if data is not None:
                        plot_imu_axes(ax_acc, ax_gyro, data)
                        fig.canvas.draw_idle()
                    last_plot = now

            if args.no_camera:
                plt.pause(POLL_INTERVAL)
            else:
                plt.pause(0.001)
                key = cv2.waitKey(1) & 0xFF
                if key in (ord("q"), 27):
                    break
                if key == ord("p"):
                    paused = not paused
                    print("Paused" if paused else "Resumed")
                elif key == ord("r"):
                    reset_requested = True
                time.sleep(POLL_INTERVAL)
    finally:
        plt.close("all")
        if not args.no_camera:
            cv2.destroyAllWindows()


def main(argv=None):
    """Run the enhanced live viewer."""
    args = parse_args(argv)

    if args.list:
        list_sessions(args.data_dir)
        return
    if args.session and not os.path.isdir(args.session):
        raise SystemExit(f"Session folder not found: {args.session}")

    if args.minimal:
        run_minimal(args)
        return

    dashboard = create_dashboard()
    fig = dashboard["fig"]
    keys = {"quit": False, "pause": False, "reset": False}

    def handle_key(key):
        if key in ("q", "escape"):
            keys["quit"] = True
        elif key == "p":
            keys["pause"] = not keys["pause"]
        elif key == "r":
            keys["reset"] = True
        elif key in {str(i + 1) for i in range(len(TAB_SPECS))}:
            set_active_tab(dashboard, TAB_SPECS[int(key) - 1][0])

    def on_key_event(event):
        if event.key:
            handle_key(event.key)

    fig.canvas.mpl_connect("key_press_event", on_key_event)

    session = None
    session_path = None
    session_label = "-"
    mono_stream = None
    thermal_stream = None
    paused = False
    last_plot = 0.0
    last_frame_poll = 0.0

    try:
        while not keys["quit"]:
            folder = args.session or latest_session(args.data_dir)
            if folder is not None and folder != session_path:
                session_path = folder
                session = SessionData(folder)
                session_label = os.path.basename(os.path.normpath(folder))
                mono_stream = FrameStream(
                    os.path.join(folder, MONO_FOLDER),
                    "Mono Camera",
                    False,
                    camera_id=0,
                )
                thermal_stream = FrameStream(
                    os.path.join(folder, THERMAL_FOLDER),
                    "Thermal Camera",
                    True,
                    camera_id=1,
                )
                clear_plots(dashboard)
                fig.canvas.draw_idle()
                print(f"Reading session: {folder}")

            if not paused and session is not None:
                now = time.time()
                if (
                    not args.no_camera
                    and now - last_frame_poll >= FRAME_POLL_INTERVAL
                ):
                    last_frame_poll = now
                    for stream in (mono_stream, thermal_stream):
                        result = stream.latest()
                        if result is not None:
                            stream.show(result[0])

                if now - last_plot >= PLOT_INTERVAL:
                    update_dashboard(dashboard, session)
                    parts = [
                        session_label,
                        f"mono: {mono_stream.count} frames",
                        f"thermal: {thermal_stream.count} frames",
                    ]
                    for key, name in STREAM_LABELS:
                        total = session.readers[key].total
                        if total:
                            parts.append(f"{name}: {total}")
                    fig.suptitle(
                        "EdgeSyncDAQ Live Monitoring  |  "
                        + "  |  ".join(parts),
                        fontsize=10,
                    )
                    fig.canvas.draw_idle()
                    last_plot = now

            if args.no_camera:
                plt.pause(POLL_INTERVAL)
            else:
                plt.pause(0.001)
                key = cv2.waitKey(1) & 0xFF
                if key in (ord("q"), 27):
                    break
                if key == ord("p"):
                    keys["pause"] = not keys["pause"]
                elif key == ord("r"):
                    keys["reset"] = True
                time.sleep(POLL_INTERVAL)

            if keys["pause"] != paused:
                paused = keys["pause"]
                print("Paused" if paused else "Resumed")
                if paused:
                    fig.suptitle(
                        "EdgeSyncDAQ Live Monitoring  |  PAUSED  |  "
                        + session_label,
                        fontsize=10,
                    )
                fig.canvas.draw_idle()

            if keys["reset"]:
                keys["reset"] = False
                if session is not None:
                    session.reset()
                    mono_stream.reset()
                    thermal_stream.reset()
                print("Reading files again from the start")

    finally:
        plt.close("all")
        if not args.no_camera:
            cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
