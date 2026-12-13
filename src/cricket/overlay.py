"""Drawing helpers for the processed videos (OpenCV, antialiased text)."""
from __future__ import annotations

import cv2
import numpy as np

from .config import DISPLAY_NAMES, EVENT_COLORS

FONT = cv2.FONT_HERSHEY_SIMPLEX


def _panel(img, x0, y0, x1, y1, color=(20, 20, 20), alpha=0.6):
    h, w = img.shape[:2]
    x0, y0, x1, y1 = max(0, x0), max(0, y0), min(w, x1), min(h, y1)
    roi = img[y0:y1, x0:x1]
    bg = np.empty_like(roi)
    bg[:] = color
    cv2.addWeighted(bg, alpha, roi, 1 - alpha, 0, dst=roi)


def _text(img, s, org, scale, color=(255, 255, 255), thick=1):
    # all text sits on a semi-opaque panel, so no outline is needed
    cv2.putText(img, s, org, FONT, scale, color, max(1, thick), cv2.LINE_AA)


def draw_activity(img: np.ndarray, classes: list[str], probs: np.ndarray,
                  event: str | None, event_conf: float, t: float,
                  verdict: tuple[str, float] | None = None) -> np.ndarray:
    """Event banner (top-left), live class-probability bars (top-right),
    coloured frame border while an event is active."""
    h, w = img.shape[:2]
    s = h / 720.0
    # --- event banner -----------------------------------------------------
    bw, bh = int(520 * s), int(92 * s)
    x0, y0 = int(16 * s), int(16 * s)
    if event and event != "normal":
        col = EVENT_COLORS[event]
        _panel(img, x0, y0, x0 + bw, y0 + bh, col, 0.85)
        _text(img, "EVENT DETECTED", (x0 + int(14 * s), y0 + int(28 * s)), 0.6 * s, (255, 255, 255), 1)
        _text(img, f"{DISPLAY_NAMES[event]}  {event_conf * 100:.0f}%",
              (x0 + int(14 * s), y0 + int(74 * s)), 1.25 * s, (255, 255, 255), max(2, int(3 * s)))
        th = max(4, int(8 * s))
        cv2.rectangle(img, (th // 2, th // 2), (w - th // 2, h - th // 2), col, th)
    else:
        _panel(img, x0, y0, x0 + bw, y0 + bh, (25, 25, 25), 0.55)
        _text(img, "DELIVERY OUTCOME", (x0 + int(14 * s), y0 + int(28 * s)), 0.6 * s, (200, 200, 200), 1)
        _text(img, "monitoring...", (x0 + int(14 * s), y0 + int(72 * s)), 1.0 * s, (220, 220, 220), max(1, int(2 * s)))
    # --- probability bars -------------------------------------------------
    rows = len(classes)
    pw, rh = int(330 * s), int(26 * s)
    px0, py0 = w - pw - int(16 * s), int(16 * s)
    _panel(img, px0, py0, px0 + pw, py0 + rh * rows + int(40 * s), (25, 25, 25), 0.55)
    _text(img, "activity confidence (live)", (px0 + int(10 * s), py0 + int(22 * s)), 0.5 * s, (220, 220, 220), 1)
    for i, c in enumerate(classes):
        y = py0 + int(34 * s) + i * rh
        _text(img, DISPLAY_NAMES[c].replace("BOUNDARY - ", ""), (px0 + int(10 * s), y + int(17 * s)),
              0.48 * s, (255, 255, 255), 1)
        bx0, bx1 = px0 + int(130 * s), px0 + pw - int(60 * s)
        cv2.rectangle(img, (bx0, y + int(5 * s)), (bx1, y + int(19 * s)), (70, 70, 70), -1)
        cv2.rectangle(img, (bx0, y + int(5 * s)),
                      (bx0 + int((bx1 - bx0) * float(probs[i])), y + int(19 * s)), EVENT_COLORS[c], -1)
        _text(img, f"{probs[i]:.2f}", (bx1 + int(6 * s), y + int(17 * s)), 0.45 * s, (255, 255, 255), 1)
    # --- footer -------------------------------------------------------------
    foot = f"t={t:6.2f}s"
    if verdict:
        foot += f"   clip verdict: {DISPLAY_NAMES[verdict[0]]} ({verdict[1]:.2f})"
    _panel(img, 0, h - int(30 * s), int(620 * s), h, (20, 20, 20), 0.5)
    _text(img, foot, (int(12 * s), h - int(9 * s)), 0.55 * s, (230, 230, 230), 1)
    return img
