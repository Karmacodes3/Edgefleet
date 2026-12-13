"""Cricket-ball detection and tracking.

Detectors (all return candidates [(x, y, r, conf), ...] per frame):
  * "yolo"  - Ultralytics YOLO. Use weights fine-tuned on a cricket-ball dataset
              (class name containing "ball"); with stock COCO weights the
              "sports ball" class is used as a weak zero-shot fallback.
              Run at high resolution (imgsz 1280): the ball is only a few pixels.
  * "blob"  - classical fallback: moving + white/red + small + roughly round.
The tracker links candidates with a constant-velocity model and gating, so
isolated false positives (logos, shoes, stumps) are ignored.
"""
from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np


class YoloBallDetector:
    def __init__(self, weights: str = "yolo11n.pt", imgsz: int = 1280, conf: float = 0.05,
                 device: str | None = None):
        from ultralytics import YOLO
        self.model = YOLO(weights)
        names = self.model.names
        ids = [i for i, n in names.items() if "ball" in n.lower()]
        if not ids:
            raise ValueError(f"{weights} has no class containing 'ball': {names}")
        self.cls = ids
        self.imgsz, self.conf, self.device = imgsz, conf, device

    def __call__(self, frame: np.ndarray, prev: np.ndarray | None = None):
        r = self.model.predict(frame, imgsz=self.imgsz, conf=self.conf, classes=self.cls,
                               verbose=False, device=self.device)[0]
        out = []
        for (x0, y0, x1, y1), c in zip(r.boxes.xyxy.cpu().numpy(), r.boxes.conf.cpu().numpy()):
            out.append(((x0 + x1) / 2, (y0 + y1) / 2, max(x1 - x0, y1 - y0) / 2, float(c)))
        return out


class BlobBallDetector:
    """Moving, bright-white or saturated-red, small, round blobs."""

    def __init__(self, max_radius_frac: float = 0.015, color: str = "auto"):
        self.max_r = max_radius_frac
        self.color = color

    def __call__(self, frame: np.ndarray, prev: np.ndarray | None = None):
        if prev is None:
            return []
        h = frame.shape[0]
        hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
        white = (hsv[..., 2] > 170) & (hsv[..., 1] < 70)
        red = ((hsv[..., 0] < 10) | (hsv[..., 0] > 170)) & (hsv[..., 1] > 120) & (hsv[..., 2] > 60)
        colour = white if self.color == "white" else red if self.color == "red" else (white | red)
        diff = cv2.absdiff(cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY), cv2.cvtColor(prev, cv2.COLOR_BGR2GRAY)) > 20
        mask = (colour & diff).astype(np.uint8)
        n, _, stats, cents = cv2.connectedComponentsWithStats(mask, 8)
        rmax = self.max_r * h
        out = []
        for i in range(1, n):
            x, y, w, hh, area = stats[i]
            r = max(w, hh) / 2
            if area < 3 or r > rmax:
                continue
            fill = area / (np.pi * r * r + 1e-6)
            if fill < 0.35 or max(w, hh) > 2.5 * max(1, min(w, hh)):
                continue
            out.append((float(cents[i][0]), float(cents[i][1]), float(r), float(min(1.0, fill))))
        return sorted(out, key=lambda c: -c[3])[:10]


def build_ball_detector(kind: str, weights: str = "yolo11n.pt", imgsz: int = 1280, device=None):
    if kind == "yolo":
        return YoloBallDetector(weights, imgsz, device=device)
    if kind == "blob":
        return BlobBallDetector()
    raise ValueError(kind)


@dataclass
class BallState:
    x: float
    y: float
    r: float
    conf: float
    detected: bool      # False = predicted through a missed detection
    track_id: int


class BallTracker:
    def __init__(self, frame_h: int, max_miss: int = 6, start_conf: float = 0.1):
        self.h = frame_h
        self.max_miss, self.start_conf = max_miss, start_conf
        self.reset()
        self.next_id = 0

    def reset(self):
        self.pos = None
        self.vel = np.zeros(2)
        self.miss = 0
        self.r = 0.0
        self.tid = -1

    def update(self, cands) -> BallState | None:
        if self.pos is not None:
            pred = self.pos + self.vel
            gate = max(0.05 * self.h, 2.5 * np.linalg.norm(self.vel))
            best, bd = None, 1e9
            for c in cands:
                d = np.hypot(c[0] - pred[0], c[1] - pred[1])
                score = d - 0.2 * gate * c[3]
                if d < gate and score < bd:
                    best, bd = c, score
            if best is not None:
                new = np.array(best[:2])
                self.vel = 0.6 * (new - self.pos) + 0.4 * self.vel if self.miss == 0 else (new - self.pos) / (self.miss + 1)
                self.pos, self.r, self.miss = new, best[2], 0
                return BallState(*new, best[2], best[3], True, self.tid)
            self.miss += 1
            if self.miss > self.max_miss:
                self.reset()
            else:
                self.pos = pred
                return BallState(*pred, self.r, 0.0, False, self.tid)
        strong = [c for c in cands if c[3] >= self.start_conf]
        if strong:
            c = max(strong, key=lambda c: c[3])
            self.pos, self.vel, self.r, self.miss = np.array(c[:2]), np.zeros(2), c[2], 0
            self.tid = self.next_id
            self.next_id += 1
            return BallState(c[0], c[1], c[2], c[3], True, self.tid)
        return None
