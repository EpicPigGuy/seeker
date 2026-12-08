"""Interactively select the four corners used for ground-plane calibration."""
from pathlib import Path
import argparse
import json
import cv2


ORDER = ("top-left", "top-right", "bottom-right", "bottom-left")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--image", default="calibration/calibration_frame.jpg")
    parser.add_argument("--output", default="calibrate.json")
    args = parser.parse_args()

    image_path = Path(args.image)
    img = cv2.imread(str(image_path))
    if img is None:
        raise FileNotFoundError(f"Could not read calibration image: {image_path}")

    clicked = []

    def click_event(event, x, y, flags, param):
        if event != cv2.EVENT_LBUTTONDOWN or len(clicked) >= 4:
            return
        clicked.append([int(x), int(y)])
        cv2.circle(img, (x, y), 5, (0, 0, 255), -1)
        cv2.imshow("Click Corners", img)
        print(f"Point {len(clicked)} ({ORDER[len(clicked)-1]}): [{x}, {y}]")
        if len(clicked) == 4:
            data = {
                "clicked_points": [
                    {f"point_{i + 1}": point} for i, point in enumerate(clicked)
                ],
                "camera_pixels": dict(zip(ORDER, clicked)),
            }
            output = Path(args.output)
            output.parent.mkdir(parents=True, exist_ok=True)
            output.write_text(json.dumps(data, indent=2))
            print(f"Saved calibration to {output}")

    cv2.namedWindow("Click Corners")
    cv2.setMouseCallback("Click Corners", click_event)
    print("Click: Top-Left, Top-Right, Bottom-Right, Bottom-Left. Press q to quit.")
    while True:
        cv2.imshow("Click Corners", img)
        key = cv2.waitKey(20) & 0xFF
        if key == ord("q") or len(clicked) == 4:
            break
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
