"""Overlays for the rule-based pipeline: pitch + wide box, ball trail,
striker skeleton, field boundary and the decision banner."""
from __future__ import annotations

import cv2
import numpy as np

from .config import EVENT_COLORS
from .geometry import PROTECTED_MARKER_M, WIDE_LINE_M
from .overlay import _panel, _text
from .pose import SKELETON

YELLOW, CYAN, WHITE, RED = (0, 220, 255), (255, 220, 0), (255, 255, 255), (60, 60, 255)
LABEL_COLORS = {**EVENT_COLORS, "boundary": (60, 200, 60)}
LABEL_TEXT = {"wide": "WIDE", "leg_bye": "LEG BYE", "boundary": "BOUNDARY",
              "four": "BOUNDARY - FOUR", "six": "BOUNDARY - SIX", "normal": "NO EXTRA / IN PLAY"}


def draw_pitch(img, pitch, y_crease, thr_left=WIDE_LINE_M, thr_right=WIDE_LINE_M):
    s = img.shape[0] / 720
    yt, yb = pitch.y_top, pitch.y_bottom
    for (a, b) in (pitch.left, pitch.right):
        cv2.line(img, (int(a * yt + b), int(yt)), (int(a * yb + b), int(yb)), WHITE, 1, cv2.LINE_AA)
    span = yb - yt
    y0, y1 = yt, min(yb, y_crease + 0.08 * span)
    # the wide box: legal corridor at the batting end
    poly = np.array([[pitch.x_at_offset(-thr_left, y0), y0], [pitch.x_at_offset(thr_right, y0), y0],
                     [pitch.x_at_offset(thr_right, y1), y1], [pitch.x_at_offset(-thr_left, y1), y1]], np.int32)
    over = img.copy()
    cv2.fillPoly(over, [poly], (0, 200, 255))
    cv2.addWeighted(over, 0.18, img, 0.82, 0, dst=img)
    cv2.polylines(img, [poly], True, YELLOW, max(1, int(2 * s)), cv2.LINE_AA)
    for m in (-PROTECTED_MARKER_M, PROTECTED_MARKER_M):  # protected-area markers (dashed)
        for k in range(8):
            ya, yb2 = y0 + (y1 - y0) * k / 8, y0 + (y1 - y0) * (k + 0.5) / 8
            cv2.line(img, (int(pitch.x_at_offset(m, ya)), int(ya)),
                     (int(pitch.x_at_offset(m, yb2)), int(yb2)), YELLOW, 1, cv2.LINE_AA)
    l, r = pitch.edges_at(y_crease)
    cv2.line(img, (int(l), int(y_crease)), (int(r), int(y_crease)), WHITE, max(1, int(2 * s)), cv2.LINE_AA)
    cx = pitch.center_x(y_crease)
    cv2.line(img, (int(cx), int(y_crease - 0.04 * span)), (int(cx), int(y_crease + 0.04 * span)), WHITE, 1)


def draw_ball(img, trail, state):
    s = img.shape[0] / 720
    for i in range(1, len(trail)):
        cv2.line(img, tuple(map(int, trail[i - 1])), tuple(map(int, trail[i])), (0, 140, 255),
                 max(1, int(2 * s)), cv2.LINE_AA)
    if state is not None:
        c = (int(state.x), int(state.y))
        rad = int(max(6 * s, state.r * 2.2))
        cv2.circle(img, c, rad, (0, 140, 255) if state.detected else (160, 160, 160), max(1, int(2 * s)), cv2.LINE_AA)
        _text(img, "ball" if state.detected else "ball?", (c[0] + rad + 3, c[1] - rad), 0.45 * s, WHITE, 1)


def draw_person(img, p, label="STRIKER", color=(255, 160, 0)):
    s = img.shape[0] / 720
    x0, y0, x1, y1 = map(int, p.box)
    cv2.rectangle(img, (x0, y0), (x1, y1), color, max(1, int(2 * s)))
    _text(img, label, (x0, max(12, y0 - 5)), 0.45 * s, color, 1)
    if p.kpts is not None:
        k = p.kpts
        for i, j in SKELETON:
            if k[i, 2] > 0.3 and k[j, 2] > 0.3:
                cv2.line(img, tuple(map(int, k[i, :2])), tuple(map(int, k[j, :2])), (0, 255, 120), max(1, int(2 * s)), cv2.LINE_AA)


def draw_field(img, poly):
    if poly is not None and len(poly) > 2:
        cv2.polylines(img, [poly.astype(np.int32)], True, CYAN, max(1, int(2 * img.shape[0] / 720)), cv2.LINE_AA)


def draw_marker(img, xy, text, color):
    s = img.shape[0] / 720
    x, y = map(int, xy)
    cv2.drawMarker(img, (x, y), color, cv2.MARKER_TILTED_CROSS, int(22 * s), max(2, int(3 * s)), cv2.LINE_AA)
    _text(img, text, (x + int(14 * s), y + int(20 * s)), 0.55 * s, color, max(1, int(2 * s)))


def draw_banner(img, label, conf, reason, source, active):
    h, w = img.shape[:2]
    s = h / 720
    x0, y0, bw, bh = int(16 * s), int(16 * s), int(640 * s), int(112 * s)
    if active and label != "normal":
        col = LABEL_COLORS.get(label, (200, 200, 200))
        _panel(img, x0, y0, x0 + bw, y0 + bh, col, 0.85)
        th = max(4, int(8 * s))
        cv2.rectangle(img, (th // 2, th // 2), (w - th // 2, h - th // 2), col, th)
        title = f"{LABEL_TEXT.get(label, label.upper())}  {conf * 100:.0f}%"
    elif active:
        _panel(img, x0, y0, x0 + bw, y0 + bh, (60, 60, 60), 0.75)
        title = f"{LABEL_TEXT['normal']}  {conf * 100:.0f}%"
    else:
        _panel(img, x0, y0, x0 + bw, y0 + bh, (25, 25, 25), 0.55)
        title, reason, source = "tracking ball...", "", ""
    _text(img, "DELIVERY OUTCOME (rules)", (x0 + int(14 * s), y0 + int(26 * s)), 0.55 * s, WHITE, 1)
    _text(img, title, (x0 + int(14 * s), y0 + int(66 * s)), 1.05 * s, WHITE, max(2, int(2 * s)))
    if reason:
        _text(img, f"{reason}  [{source}]"[:90], (x0 + int(14 * s), y0 + int(96 * s)), 0.48 * s, WHITE, 1)
