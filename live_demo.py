import os
import time
import cv2

DATA_DIR = "data"
POLL_INTERVAL = 0.02

IMAGE_EXTENSIONS = (".jpg", ".jpeg", ".png", ".bmp")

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
            current_folder = latest_folder
            frame_folder = os.path.join(current_folder, "frame_m")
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

    except Exception as e:
        print("Viewer error:", e)

    if cv2.waitKey(1) & 0xFF == ord("q"):
        break

    time.sleep(POLL_INTERVAL)

cv2.destroyAllWindows()