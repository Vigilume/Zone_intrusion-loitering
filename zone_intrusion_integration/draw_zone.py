"""Draw or update one named zone on a source-video frame with OpenCV."""

import argparse
from pathlib import Path

import cv2
import numpy as np

from intrusion.zones import Zone, load_zones, save_zone


def main():
    parser = argparse.ArgumentParser(description="Draw a named restricted zone on a video frame")
    parser.add_argument("--video", required=True)
    parser.add_argument("--frame", type=int, default=0)
    parser.add_argument("--camera-id", required=True,
                        help="Zone config key: camera ID for production or video name for tests")
    parser.add_argument("--zone-id", default="restricted_01", help="Zone to add or replace")
    parser.add_argument("--zones", default="zones.json")
    args = parser.parse_args()
    if args.frame < 0:
        parser.error("--frame cannot be negative")
    capture = cv2.VideoCapture(args.video)
    if not capture.isOpened():
        raise RuntimeError(f"Cannot open video {args.video}")
    try:
        for _ in range(args.frame):
            if not capture.grab():
                raise ValueError(f"Cannot reach video frame {args.frame}")
        ok, frame = capture.read()
        if not ok:
            raise ValueError(f"Cannot read video frame {args.frame}")
    finally:
        capture.release()
    height, width = frame.shape[:2]
    existing = []
    if Path(args.zones).is_file():
        existing = load_zones(args.zones).get(args.camera_id, [])
    if existing and any(z.resolution != (width, height) for z in existing):
        raise ValueError("Saved zones have a different video resolution")
    points = []
    title = "Restricted zone | click:add | U:undo | C:clear | S:save | ESC:cancel"

    def mouse(event, x, y, flags, userdata):
        if event == cv2.EVENT_LBUTTONDOWN:
            points.append([float(x), float(y)])
        elif event == cv2.EVENT_RBUTTONDOWN and points:
            points.pop()

    cv2.namedWindow(title, cv2.WINDOW_NORMAL)
    cv2.setMouseCallback(title, mouse)
    try:
        while True:
            view = frame.copy()
            for z in existing:
                if z.zone_id == args.zone_id:
                    continue
                vertices = np.array(z.polygon, np.int32)
                cv2.polylines(view, [vertices], True, (255, 190, 40), 2)
                ox, oy = vertices[0]
                cv2.putText(view, z.zone_id, (max(0, int(ox)), max(20, int(oy) - 4)),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 190, 40), 2)
            if points:
                cv2.polylines(view, [np.array(points, np.int32)], len(points) >= 3,
                              (0, 0, 255), 2)
                for idx, point in enumerate(points):
                    x, y = map(int, point)
                    cv2.circle(view, (x, y), 4, (0, 255, 255), -1)
                    cv2.putText(view, str(idx + 1), (x + 5, y - 5),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 255, 255), 1)
            cv2.imshow(title, view)
            key = cv2.waitKey(40) & 255
            if key == 27:
                print("Cancelled; no zone saved")
                raise SystemExit(2)
            if key in (ord("c"), ord("C")):
                points.clear()
            if key in (ord("u"), ord("U")) and points:
                points.pop()
            if key in (ord("s"), ord("S")):
                zone = Zone(args.zone_id, (width, height), points.copy())
                zone.validate()
                save_zone(args.zones, args.camera_id, zone)
                print(f"Saved zone {zone.zone_id!r} for {args.camera_id!r} in {args.zones}")
                return
    finally:
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
