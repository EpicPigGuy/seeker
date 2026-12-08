"""Desktop version of the dashboard's Calibration page (for when you have a screen
attached instead of a browser). Normally you don't need this: open
http://<pi-ip>:5801/calibrate and do it there.

    python calibration/calibrate.py                    # click on calibration/calibration_frame.jpg
    python calibration/calibrate.py --camera 0         # grab a fresh frame from camera 0 first

Click a floor mark, then type its floor position in the terminal as "X Y" in meters
(X = sideways, right of the camera centerline is +; Y = straight ahead).
At least 4 points; 6-10 spread over the whole area is better.

Keys in the picture window:  s = save   u = undo last point   q = quit without saving
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
import homography  # noqa: E402


def grab_frame(index: int, width: int, height: int) -> np.ndarray:
    cap = cv2.VideoCapture(index)
    if width and height:
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, width)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, height)
    frame = None
    for _ in range(15):  # let auto exposure settle
        ok, image = cap.read()
        if ok:
            frame = image
    cap.release()
    if frame is None:
        raise RuntimeError(f"Could not read from camera {index}.")
    return frame


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--image", default=str(homography.CALIBRATION_IMAGE))
    parser.add_argument("--camera", type=int, default=None, help="Grab a new frame from this camera index.")
    parser.add_argument("--width", type=int, default=0, help="Capture width (must match what webgui.py uses).")
    parser.add_argument("--height", type=int, default=0)
    args = parser.parse_args()

    if args.camera is not None:
        base = grab_frame(args.camera, args.width, args.height)
    else:
        base = cv2.imread(args.image)
        if base is None:
            raise FileNotFoundError(f"Could not read calibration image: {args.image}")
    height, width = base.shape[:2]

    pixels: list[list[float]] = []
    world: list[list[float]] = []
    saved = homography.saved_points()
    if saved and saved[2] and tuple(saved[2]) == (width, height):
        answer = input(f"Start from the {len(saved[0])} saved points? [y/N] ").strip().lower()
        if answer == "y":
            pixels, world = [list(p) for p in saved[0]], [list(w) for w in saved[1]]

    clicked: list[tuple[int, int]] = []

    def on_click(event, x, y, flags, param):
        if event == cv2.EVENT_LBUTTONDOWN:
            clicked.append((x, y))

    def redraw():
        image = base.copy()
        errors = None
        if len(pixels) >= 4:
            try:
                errors = homography.fit(pixels, world, (width, height)).errors_m * 100.0
            except ValueError as exc:
                print(f"  (fit not possible yet: {exc})")
        for i, (px, py) in enumerate(pixels):
            color = (255, 160, 60)
            if errors is not None:
                color = (80, 255, 80) if errors[i] < 5 else (60, 210, 255) if errors[i] < 15 else (60, 60, 255)
            cv2.circle(image, (int(px), int(py)), 6, color, 2)
            label = f"{i + 1}" + (f" {errors[i]:.0f}cm" if errors is not None else "")
            cv2.putText(image, label, (int(px) + 8, int(py) - 6), cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 1)
        cv2.imshow("Calibration", image)

    cv2.namedWindow("Calibration")
    cv2.setMouseCallback("Calibration", on_click)
    print("Click a floor mark, then type its X Y here. Keys in the picture: s = save, u = undo, q = quit.")
    redraw()
    while True:
        key = cv2.waitKey(30) & 0xFF
        if clicked:
            x, y = clicked.pop(0)
            text = input(f"Point {len(pixels) + 1} at pixel ({x}, {y}) -> floor 'X Y' in meters (blank = skip): ").strip()
            try:
                X, Y = (float(v) for v in text.replace(",", " ").split())
                pixels.append([float(x), float(y)])
                world.append([X, Y])
            except ValueError:
                if text:
                    print("  needs two numbers, e.g.  -0.5 2.0   (point skipped)")
            redraw()
        elif key == ord("u") and pixels:
            pixels.pop()
            world.pop()
            redraw()
        elif key == ord("s"):
            try:
                calibration = homography.save(pixels, world, (width, height))
            except ValueError as exc:
                print(f"Not saved: {exc}")
                continue
            homography.atomic_write_bytes(homography.CALIBRATION_IMAGE, cv2.imencode(".jpg", base)[1].tobytes())
            print(f"Saved {len(pixels)} points to {homography.CALIBRATION_FILE.name} "
                  f"(average error {np.mean(calibration.errors_m) * 100:.1f} cm). "
                  "A running webgui.py picks it up on its next start.")
            break
        elif key == ord("q"):
            print("Quit without saving.")
            break
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
