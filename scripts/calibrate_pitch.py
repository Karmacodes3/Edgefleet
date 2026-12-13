#!/usr/bin/env python3
"""Manual pitch calibration for the end-on camera (use when auto-detection fails).

  python scripts/calibrate_pitch.py --video clip.mp4 --time 1.0 --out calib/match1.json

Click 4 points on the pitch EDGES: left-top, left-bottom, right-top, right-bottom
(top = batter's end). Press 'r' to restart, 's' to save, 'q' to quit.
With --auto it saves the automatic detection plus a preview image instead.
"""
from __future__ import annotations

import argparse
import json
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
import cv2  # noqa: E402

from src.cricket.geometry import PitchModel, detect_pitch  # noqa: E402
from src.cricket.rule_overlay import draw_pitch  # noqa: E402


def grab(video, t):
    cap = cv2.VideoCapture(video)
    cap.set(cv2.CAP_PROP_POS_MSEC, t * 1000)
    ok, f = cap.read()
    if not ok:
        sys.exit("could not read frame")
    return f


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--video", required=True)
    ap.add_argument("--time", type=float, default=0.5)
    ap.add_argument("--out", required=True)
    ap.add_argument("--auto", action="store_true")
    a = ap.parse_args()
    frame = grab(a.video, a.time)
    os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
    if a.auto:
        pm = detect_pitch(frame)
        if pm is None:
            sys.exit("auto-detection failed on this frame; calibrate manually")
        json.dump(pm.to_dict(), open(a.out, "w"), indent=2)
        span = pm.y_bottom - pm.y_top
        draw_pitch(frame, pm, pm.y_top + 0.12 * span)
        cv2.imwrite(os.path.splitext(a.out)[0] + "_preview.jpg", frame)
        print("saved", a.out)
        return
    pts = []
    names = ["left-top", "left-bottom", "right-top", "right-bottom"]

    def on_click(ev, x, y, *_):
        if ev == cv2.EVENT_LBUTTONDOWN and len(pts) < 4:
            pts.append((x, y))

    cv2.namedWindow("calib")
    cv2.setMouseCallback("calib", on_click)
    while True:
        view = frame.copy()
        for p in pts:
            cv2.circle(view, p, 5, (0, 0, 255), -1)
        msg = f"click {names[len(pts)]}" if len(pts) < 4 else "s = save, r = reset"
        if len(pts) == 4:
            pm = PitchModel.from_points(pts)
            draw_pitch(view, pm, pm.y_top + 0.12 * (pm.y_bottom - pm.y_top))
        cv2.putText(view, msg, (20, 40), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 255), 2)
        cv2.imshow("calib", view)
        k = cv2.waitKey(30) & 0xFF
        if k == ord("r"):
            pts.clear()
        elif k == ord("s") and len(pts) == 4:
            json.dump({"points": pts}, open(a.out, "w"), indent=2)
            print("saved", a.out)
            break
        elif k == ord("q"):
            break
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
