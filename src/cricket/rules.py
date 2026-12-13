"""Rule engine: turns per-frame observations (ball, pitch, striker pose, field
mask) into delivery-outcome decisions with confidence and human-readable evidence.

Rules (end-on camera unless stated):
  WIDE     ball passes the batting crease outside the wide line and touches
           neither bat nor batter. Off side: 0.89 m from middle stump. Leg side:
           the protected-area marker (0.305 m) under the current ODI/T20I rule,
           or 0.89 m when the batter's handedness is unknown.
  LEG BYE  ball meets the striker's body (legs / torso keypoints), not the
           hands/bat zone, AND its trajectory deflects there.
  BOUNDARY (any camera) ball tracked inside the playing area, then seen outside it
           (onto boards / crowd). Four vs six cannot be told reliably in 2-D, so it
           is resolved by the learned classifier when one is supplied.
Per delivery, extras take precedence: wide > leg_bye > boundary > normal
(a wide or leg bye that runs to the rope is still scored as extras).
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from .ball import BallState
from .geometry import PROTECTED_MARKER_M, WIDE_LINE_M, PitchModel
from .pose import KP, Person

BODY_SEGS = [(5, 6), (5, 11), (6, 12), (11, 12), (11, 13), (13, 15), (12, 14), (14, 16)]
HAND_SEGS = [(7, 9), (8, 10)]


@dataclass
class FrameObs:
    idx: int
    shot: int
    pitch: PitchModel | None = None
    ball: BallState | None = None
    striker: Person | None = None
    field_dist: float | None = None      # signed px from field edge at ball (+ inside)
    field_poly: np.ndarray | None = None  # simplified contour for drawing


@dataclass
class Decision:
    label: str                 # wide | leg_bye | boundary | normal
    conf: float
    frame: int                 # frame where the evidence occurs
    shot: int
    evidence: dict = field(default_factory=dict)


def _seg_dist(p, a, b):
    ab, ap = b - a, p - a
    t = np.clip(np.dot(ap, ab) / (np.dot(ab, ab) + 1e-9), 0, 1)
    return float(np.linalg.norm(p - (a + t * ab)))


def _min_dist(p, kpts, segs, vis=0.3):
    d = 1e9
    for i, j in segs:
        if kpts[i, 2] > vis and kpts[j, 2] > vis:
            d = min(d, _seg_dist(p, kpts[i, :2], kpts[j, :2]))
    return d


def bat_zone_dist(p, person: Person) -> float:
    """Distance to the hands + a bat segment hanging from the hands.
    The bat is approximated as a 0.5 x body-height segment from the wrist midpoint,
    continuing the shoulder->wrist direction (crude but conservative)."""
    k, h = person.kpts, person.height
    d = _min_dist(p, k, HAND_SEGS)
    wr = [k[i, :2] for i in (KP["l_wr"], KP["r_wr"]) if k[i, 2] > 0.3]
    sh = [k[i, :2] for i in (KP["l_sh"], KP["r_sh"]) if k[i, 2] > 0.3]
    if wr:
        w = np.mean(wr, 0)
        d = min(d, float(np.linalg.norm(p - w)))
        if sh:
            v = w - np.mean(sh, 0)
            v = v / (np.linalg.norm(v) + 1e-9)
            d = min(d, _seg_dist(p, w, w + v * 0.5 * h))
    return d


def batter_hand(obs: list[FrameObs], before: int) -> str:
    """From behind the bowler a right-hander's body is on the image-right (leg)
    side of middle stump in his stance, a left-hander's on the left."""
    lats = []
    for o in obs:
        if o.idx >= before or o.striker is None or o.pitch is None or o.striker.kpts is None:
            continue
        k = o.striker.kpts
        hips = [k[i, :2] for i in (KP["l_hip"], KP["r_hip"]) if k[i, 2] > 0.3]
        if hips:
            hx = np.mean(hips, 0)[0]
            lats.append(o.pitch.lateral_m(hx, o.striker.feet[1]))
    if len(lats) < 3:
        return "unknown"
    m = float(np.median(lats))
    return "right" if m > 0.08 else "left" if m < -0.08 else "unknown"


def _main_track(obs, min_move):
    by = {}
    for o in obs:
        if o.ball is not None:
            by.setdefault(o.ball.track_id, []).append(o)
    best = None
    for tid, os_ in by.items():
        det = [o for o in os_ if o.ball.detected]
        if len(det) < 3:
            continue
        pts = np.array([[o.ball.x, o.ball.y] for o in det])
        if np.ptp(pts, 0).max() < min_move:
            continue
        if best is None or len(det) > len(best):
            best = det
    return best or []


def analyse_end_on(obs: list[FrameObs], H: int, hand: str = "auto") -> Decision | None:
    shot = obs[0].shot
    pitch_obs = [o for o in obs if o.pitch is not None]
    if not pitch_obs:
        return None
    track = _main_track([o for o in obs if o.pitch is not None], 0.05 * H)
    if len(track) < 3:
        return Decision("normal", 0.0, obs[-1].idx, shot, {"reason": "ball not tracked"})
    # Ball travels up the image toward the batter: keep the approach segment.
    ys = np.array([o.ball.y for o in track])
    turn = int(np.argmin(ys))
    approach = track[: turn + 1]
    feet = [o.striker.feet[1] for o in obs if o.striker is not None]
    span = np.median([o.pitch.y_bottom - o.pitch.y_top for o in pitch_obs])
    top = np.median([o.pitch.y_top for o in pitch_obs])
    y_crease = float(np.median(feet)) if feet else float(top + 0.12 * span)
    knees = []
    for o in obs:
        if o.striker is not None and o.striker.kpts is not None:
            kk = [o.striker.kpts[i, 1] for i in (KP["l_kn"], KP["r_kn"]) if o.striker.kpts[i, 2] > 0.3]
            if kk:
                knees.append(np.mean(kk))
    y_arrive = float(np.median(knees)) if knees else y_crease

    # x where the ball reaches the batter (interpolated / extrapolated)
    arr_i, x_arr, how = None, None, "interpolated"
    for i in range(1, len(approach)):
        a, b = approach[i - 1].ball, approach[i].ball
        if a.y > y_arrive >= b.y:
            t = (a.y - y_arrive) / (a.y - b.y + 1e-9)
            x_arr, arr_i = a.x + t * (b.x - a.x), approach[i].idx
            break
    if x_arr is None:
        last = approach[-1].ball
        if len(approach) >= 2 and last.y - y_arrive < 0.25 * span:
            prev = approach[-2].ball
            vy = last.y - prev.y
            if vy < 0:
                t = (y_arrive - last.y) / vy
                x_arr = last.x + t * (last.x - prev.x)
                arr_i = approach[-1].idx + int(round(t))
                how = "extrapolated"
    if x_arr is None:
        return Decision("normal", 0.0, approach[-1].idx, shot,
                        {"reason": "ball never reached the batter in this shot"})
    p_at = min(pitch_obs, key=lambda o: abs(o.idx - arr_i)).pitch
    lateral = p_at.lateral_m(x_arr, y_crease)

    # Contact with striker around the arrival frame
    near = [o for o in obs if abs(o.idx - arr_i) <= 4 and o.ball is not None
            and o.striker is not None and o.striker.kpts is not None]
    d_body, d_bat, contact_frame = 1e9, 1e9, arr_i
    for o in near:
        p = np.array([o.ball.x, o.ball.y])
        tol = o.ball.r + 0.05 * o.striker.height
        db = _min_dist(p, o.striker.kpts, BODY_SEGS) - tol
        dt = bat_zone_dist(p, o.striker) - tol
        if db < d_body:
            d_body, contact_frame = db, o.idx
        d_bat = min(d_bat, dt)
    # Deflection: compare motion before vs after arrival
    before = [o.ball for o in track if o.idx <= arr_i][-4:]
    after = [o.ball for o in track if o.idx > arr_i][:6]
    deflect, defl_info = False, "no track after arrival"
    if len(before) >= 2 and len(after) >= 2:
        v0 = np.array([before[-1].x - before[0].x, before[-1].y - before[0].y]) / max(1, len(before) - 1)
        v1 = np.array([after[-1].x - after[0].x, after[-1].y - after[0].y]) / max(1, len(after) - 1)
        cos = np.dot(v0, v1) / (np.linalg.norm(v0) * np.linalg.norm(v1) + 1e-9)
        ratio = np.linalg.norm(v1) / (np.linalg.norm(v0) + 1e-9)
        deflect = cos < np.cos(np.radians(30)) or ratio < 0.5
        defl_info = f"angle {np.degrees(np.arccos(np.clip(cos, -1, 1))):.0f} deg, speed x{ratio:.2f}"
    elif len(before) >= 2 and not after:
        deflect, defl_info = True, "ball lost at the batter (weak)"

    hand_used = batter_hand(obs, arr_i) if hand == "auto" else hand
    off_sign = -1 if hand_used == "right" else 1 if hand_used == "left" else 0
    if off_sign == 0:
        side, thr = ("right" if lateral > 0 else "left"), WIDE_LINE_M
    else:
        side = "off" if np.sign(lateral) == off_sign else "leg"
        thr = WIDE_LINE_M if side == "off" else PROTECTED_MARKER_M
    ev = {"arrival_frame": int(arr_i), "x_arrival": round(float(x_arr), 1), "y_crease": round(y_crease, 1),
          "lateral_m": round(float(lateral), 3), "side": side, "threshold_m": thr,
          "batter_hand": hand_used, "arrival_estimate": how,
          "body_gap_px": round(float(d_body), 1) if d_body < 1e8 else None,
          "bat_gap_px": round(float(d_bat), 1) if d_bat < 1e8 else None,
          "deflection": defl_info, "n_track_points": len(track)}
    quality = min(1.0, len(before) / 3) * (0.8 if how == "extrapolated" else 1.0)

    if d_bat <= 0 and deflect:
        return Decision("normal", 0.7 * quality, int(arr_i), shot, {**ev, "reason": "ball met the bat/hands zone"})
    if d_body <= 0 and deflect:
        conf = (0.55 + 0.35 * min(1.0, -d_body / 10 + 0.5)) * quality
        return Decision("leg_bye", float(conf), int(contact_frame), shot,
                        {**ev, "reason": "ball deflected off the striker's body, not the bat"})
    margin = abs(lateral) - thr
    conf = float(0.5 + 0.5 * np.tanh(abs(margin) / 0.12)) * quality
    if margin > 0:
        return Decision("wide", conf, int(arr_i), shot,
                        {**ev, "reason": f"passed {abs(lateral):.2f} m {side} of middle stump (> {thr} m)"})
    return Decision("normal", conf, int(arr_i), shot,
                    {**ev, "reason": f"passed {abs(lateral):.2f} m {side} of middle stump (inside {thr} m)"})


def analyse_boundary(obs: list[FrameObs], H: int) -> Decision | None:
    shot = obs[0].shot
    pts = [o for o in obs if o.ball is not None and o.ball.detected and o.field_dist is not None]
    inside_run = 0
    for i, o in enumerate(pts):
        if o.field_dist > 0:
            inside_run += 1
            continue
        if inside_run >= 3:
            outs = [q for q in pts[i:i + 3] if q.field_dist < 0]
            depth = -min(q.field_dist for q in outs) / H
            if len(outs) >= 2 or depth > 0.02:
                conf = float(min(0.95, 0.6 + 0.1 * len(outs) + 5 * depth))
                return Decision("boundary", conf, o.idx, shot,
                                {"reason": "ball left the playing area", "exit_xy":
                                 [round(o.ball.x, 1), round(o.ball.y, 1)], "frames_outside": len(outs)})
        inside_run = 0 if o.field_dist < 0 else inside_run
    # weak rule: track lost right at the edge while moving outward
    if len(pts) >= 4 and 0 < pts[-1].field_dist < 0.03 * H and pts[-1].field_dist < pts[-4].field_dist:
        return Decision("boundary", 0.45, pts[-1].idx, shot,
                        {"reason": "ball lost at the edge of the playing area, moving outward (weak)"})
    return None


PRIORITY = {"wide": 3, "leg_bye": 2, "boundary": 1, "normal": 0}


def decide(obs: list[FrameObs], H: int, end_on_frac: float = 0.5, hand: str = "auto"):
    """Split into shots, analyse each, then group shots into deliveries
    (a delivery starts at each end-on shot)."""
    shots: dict[int, list[FrameObs]] = {}
    for o in obs:
        shots.setdefault(o.shot, []).append(o)
    per_shot, deliveries, cur = [], [], None
    for sid in sorted(shots):
        s = shots[sid]
        end_on = np.mean([o.pitch is not None for o in s]) >= end_on_frac and len(s) > 5
        decs = []
        if end_on:
            d = analyse_end_on(s, H, hand)
            if d:
                decs.append(d)
        b = analyse_boundary(s, H)
        if b:
            decs.append(b)
        per_shot.append({"shot": sid, "start_frame": s[0].idx, "end_frame": s[-1].idx,
                         "view": "end_on" if end_on else "other",
                         "decisions": [d.__dict__ for d in decs]})
        if end_on or cur is None:
            cur = {"start_frame": s[0].idx, "end_frame": s[-1].idx, "decisions": []}
            deliveries.append(cur)
        cur["end_frame"] = s[-1].idx
        cur["decisions"] += decs
    for d in deliveries:
        ds = d["decisions"]
        events = [x for x in ds if x.label != "normal"]
        if events:
            best = max(events, key=lambda x: (PRIORITY[x.label], x.conf))
        elif ds:
            best = max(ds, key=lambda x: x.conf)
        else:
            best = Decision("normal", 0.0, d["start_frame"], -1, {"reason": "no evidence"})
        d["rule"] = best
        d["decisions"] = [x.__dict__ for x in ds]
    return per_shot, deliveries


def fuse(rule: Decision, model_probs: dict | None, thr: float = 0.6) -> dict:
    """Combine the rule decision with the learned clip classifier (optional)."""
    out = {"label": rule.label, "conf": rule.conf, "source": "rules"}
    if rule.label == "boundary":
        if model_probs:
            six = model_probs.get("six", 0) > model_probs.get("four", 0)
            out.update(label="six" if six else "four", source="rules+model (4 vs 6)")
        else:
            out["label"] = "boundary"
        return out
    if model_probs:
        m_lab = max(model_probs, key=model_probs.get)
        m_conf = model_probs[m_lab]
        if rule.conf < thr and m_lab != "normal" and m_conf >= thr:
            return {"label": m_lab, "conf": m_conf, "source": "model (rules inconclusive)"}
        if rule.label == m_lab:
            out.update(conf=1 - (1 - rule.conf) * (1 - m_conf), source="rules+model agree")
    return out
