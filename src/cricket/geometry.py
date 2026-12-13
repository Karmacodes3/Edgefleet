"""Scene geometry from broadcast frames.

* PitchModel  - left/right edges of the pitch strip as lines x = a*y + b in the
                end-on (behind-the-bowler) camera. The pitch is 3.05 m wide and
                the stumps sit on its centre line, so at any image row the edges
                give a pixels-per-metre scale and the middle-stump line.
                Wide guidelines and protected-area markers are then drawn at
                fixed distances from middle stump (ICC dimensions below).
* field_mask  - the playing area (largest grass region, holes filled). The ball
                leaving it onto the boards / crowd = boundary.
* is_cut      - hard shot-change detector (colour-histogram correlation).
"""
from __future__ import annotations

import json
from dataclasses import dataclass

import cv2
import numpy as np

PITCH_WIDTH_M = 3.05          # Law 6: 5 ft either side of the middle-stump line
WIDE_LINE_M = 0.89            # 4 ft 4 in return crease minus 17 in (ICC wide guideline)
PROTECTED_MARKER_M = 0.305    # 1 ft from middle stump (leg-side reference, ODI/T20I wide rule)


def _grass(hsv: np.ndarray) -> np.ndarray:
    h, s, v = hsv[..., 0], hsv[..., 1], hsv[..., 2]
    return (h >= 28) & (h <= 95) & (s > 45) & (v > 35)


@dataclass
class PitchModel:
    left: tuple[float, float]    # (a, b) for x = a*y + b
    right: tuple[float, float]
    y_top: float
    y_bottom: float
    source: str = "auto"

    def edges_at(self, y: float) -> tuple[float, float]:
        return self.left[0] * y + self.left[1], self.right[0] * y + self.right[1]

    def center_x(self, y: float) -> float:
        l, r = self.edges_at(y)
        return (l + r) / 2

    def px_per_m(self, y: float) -> float:
        l, r = self.edges_at(y)
        return max(1e-6, (r - l) / PITCH_WIDTH_M)

    def lateral_m(self, x: float, y_ref: float) -> float:
        """Signed metres from middle stump (+ = image right), measured on row y_ref."""
        return (x - self.center_x(y_ref)) / self.px_per_m(y_ref)

    def x_at_offset(self, metres: float, y: float) -> float:
        return self.center_x(y) + metres * self.px_per_m(y)

    def to_dict(self):
        return {"left": list(self.left), "right": list(self.right),
                "y_top": self.y_top, "y_bottom": self.y_bottom, "source": self.source}

    @staticmethod
    def from_points(pts, source="manual") -> "PitchModel":
        """pts: [left_top, left_bottom, right_top, right_bottom] as (x, y)."""
        (lx0, ly0), (lx1, ly1), (rx0, ry0), (rx1, ry1) = pts
        la = (lx1 - lx0) / (ly1 - ly0 + 1e-9)
        ra = (rx1 - rx0) / (ry1 - ry0 + 1e-9)
        return PitchModel((la, lx0 - la * ly0), (ra, rx0 - ra * ry0),
                          min(ly0, ry0), max(ly1, ry1), source)

    @staticmethod
    def load(path: str) -> "PitchModel":
        d = json.load(open(path))
        if "points" in d:
            return PitchModel.from_points(d["points"])
        return PitchModel(tuple(d["left"]), tuple(d["right"]), d["y_top"], d["y_bottom"], "manual")


def _robust_line(ys: np.ndarray, xs: np.ndarray):
    keep = np.ones(len(ys), bool)
    for _ in range(3):
        if keep.sum() < 5:
            return None
        a, b = np.polyfit(ys[keep], xs[keep], 1)
        res = np.abs(xs - (a * ys + b))
        thr = max(2.0, 2.5 * np.median(res[keep]))
        keep = res < thr
    return float(a), float(b), keep.mean()


def detect_pitch(frame: np.ndarray) -> PitchModel | None:
    """Find the pitch strip in an end-on view. Returns None for other views."""
    H, W = frame.shape[:2]
    small = cv2.resize(frame, (W // 2, H // 2), interpolation=cv2.INTER_AREA)
    h, w = small.shape[:2]
    hsv = cv2.cvtColor(small, cv2.COLOR_BGR2HSV)
    grass = _grass(hsv)
    if grass.mean() < 0.25:          # not a field view (crowd, close-up, graphics)
        return None
    cand = (~grass) & (hsv[..., 2] > 90) & (hsv[..., 1] < 140)
    k = max(3, h // 90) | 1
    m = cv2.morphologyEx(cand.astype(np.uint8), cv2.MORPH_OPEN, np.ones((k, k), np.uint8))
    m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, np.ones((3 * k, k), np.uint8))
    n, lab, stats, _ = cv2.connectedComponentsWithStats(m, 8)
    band = lab[:, int(0.38 * w):int(0.62 * w)]
    best, best_score = None, 0
    for i in range(1, n):
        x, y, bw, bh, area = stats[i]
        if bh < 0.25 * h or bw > 0.7 * w:
            continue
        score = (band == i).sum()
        if score > best_score:
            best, best_score = i, score
    if best is None:
        return None
    ys, lefts, rights = [], [], []
    x, y, bw, bh, _ = stats[best]
    comp = lab == best
    for yy in range(y, y + bh, max(1, bh // 120)):
        xs = np.flatnonzero(comp[yy])
        if len(xs) > 2:
            ys.append(yy)
            lefts.append(xs[0])
            rights.append(xs[-1])
    if len(ys) < 10:
        return None
    ys, lefts, rights = map(np.asarray, (ys, lefts, rights))
    L, R = _robust_line(ys, lefts), _robust_line(ys, rights)
    if L is None or R is None or min(L[2], R[2]) < 0.5:
        return None
    s = 2.0  # back to full resolution
    pm = PitchModel((L[0], L[1] * s), (R[0], R[1] * s), float(ys.min() * s), float(ys.max() * s))
    wt, wb = np.subtract(*pm.edges_at(pm.y_top)[::-1]), np.subtract(*pm.edges_at(pm.y_bottom)[::-1])
    if not (0.02 * W < wt <= wb * 1.1 and wb < 0.6 * W):
        return None
    return pm


def smooth_pitch(prev: PitchModel | None, new: PitchModel | None, a: float = 0.3):
    if new is None or prev is None:
        return new or prev
    mix = lambda p, q: (p[0] * (1 - a) + q[0] * a, p[1] * (1 - a) + q[1] * a)  # noqa: E731
    return PitchModel(mix(prev.left, new.left), mix(prev.right, new.right),
                      prev.y_top * (1 - a) + new.y_top * a,
                      prev.y_bottom * (1 - a) + new.y_bottom * a, new.source)


def field_mask(frame: np.ndarray) -> np.ndarray | None:
    """Binary mask (full res, uint8 0/255) of the playing area, or None."""
    H, W = frame.shape[:2]
    small = cv2.resize(frame, (W // 4, H // 4), interpolation=cv2.INTER_AREA)
    g = _grass(cv2.cvtColor(small, cv2.COLOR_BGR2HSV)).astype(np.uint8)
    if g.mean() < 0.15:
        return None
    k = max(5, small.shape[0] // 25) | 1
    g = cv2.morphologyEx(g, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k)))
    n, lab, stats, _ = cv2.connectedComponentsWithStats(g, 8)
    if n < 2:
        return None
    big = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
    m = (lab == big).astype(np.uint8) * 255
    cnts, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    filled = np.zeros_like(m)
    cv2.drawContours(filled, cnts, -1, 255, -1)          # fill players, pitch, lines
    return cv2.resize(filled, (W, H), interpolation=cv2.INTER_NEAREST)


def frame_hist(frame: np.ndarray):
    """Compact frame signature: (H-S histogram, 160x90 grey thumbnail)."""
    small = cv2.resize(frame, (160, 90), interpolation=cv2.INTER_AREA)
    hsv = cv2.cvtColor(small, cv2.COLOR_BGR2HSV)
    h = cv2.calcHist([hsv], [0, 1], None, [30, 16], [0, 180, 0, 256])
    return cv2.normalize(h, h).flatten(), cv2.cvtColor(small, cv2.COLOR_BGR2GRAY).astype(np.int16)


def is_cut(prev, cur, bhat_thr: float = 0.4) -> bool:
    """Hard cut = big colour-distribution change, or a moderate one together with
    a large pixel change. (Correlation alone fails: grass dominates every shot.)"""
    if prev is None:
        return False
    b = cv2.compareHist(prev[0], cur[0], cv2.HISTCMP_BHATTACHARYYA)
    d = float(np.abs(prev[1] - cur[1]).mean())
    return b > bhat_thr or (b > 0.25 and d > 30)
