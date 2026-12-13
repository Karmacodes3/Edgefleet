"""Task 2: player detection, tracking and role classification.

Pipeline
  1. Shot cuts: colour-histogram change OR a pixel-change spike (same camera, new shot).
  2. Detection + tracking: Ultralytics YOLO (person class) + ByteTrack. The tracker is
     reset at every cut; IDs are offset per shot so they stay unique in the video.
     Duplicate boxes (one person detected twice) and broadcast-graphics "people"
     (head-shots in the score bar) are filtered.
  3. Roles are decided per TRACK and per SHOT from the geometry of the camera view
     behind the bowler (no pitch calibration needed):
        far end (top of image)  : striker = tallest central person;
                                  wicketkeeper = behind the striker, smaller (crouched)
        near end (bottom)       : umpire = most central, nearly static;
                                  bowler = the fastest-moving central person;
                                  non-striker = the remaining central person
        everyone else           : fielder
     Shots that are not this end-on view (close-ups, follow cameras) get role "player".
  4. Role confidence = geometric fit of the track to its role x track-length factor.
  Optional: a YOLO model fine-tuned on role classes (batsman / bowler / umpire /
  wicketkeeper ...) is used as a prior; geometry still separates striker/non-striker.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from .geometry import frame_hist, is_cut

ROLES = ["striker", "non_striker", "wicketkeeper", "umpire", "bowler", "fielder", "player"]
# The brief's categories: striker, non-striker, umpire, wicketkeeper, other person.
# The bowler is a fielding player, so he is reported as "other" - he is still identified
# internally (it is what separates him from the non-striker) and kept as sub_role.
OUTPUT_ROLES = ["striker", "non_striker", "umpire", "wicketkeeper", "other"]


def output_role(role: str) -> tuple[str, str]:
    """internal role -> (category required by the brief, sub_role)"""
    if role in ("striker", "non_striker", "umpire", "wicketkeeper"):
        return role, ""
    return "other", {"player": "unassigned"}.get(role, role)

ROLE_COLORS = {  # BGR
    "striker": (0, 165, 255), "non_striker": (230, 200, 0), "wicketkeeper": (255, 0, 200),
    "umpire": (255, 255, 255), "bowler": (60, 60, 255), "fielder": (60, 200, 60),
    "player": (180, 180, 180), "other": (60, 200, 60),
}
ROLE_TEXT = {"striker": "STRIKER", "non_striker": "NON-STRIKER", "wicketkeeper": "KEEPER",
             "umpire": "UMPIRE", "bowler": "BOWLER", "fielder": "FIELDER", "player": "PLAYER",
             "other": "OTHER"}
# names a fine-tuned detector may use -> role prior ("batter" = striker or non-striker)
CLASS_PRIOR = {"umpire": "umpire", "bowler": "bowler", "wicketkeeper": "wicketkeeper",
               "wicket keeper": "wicketkeeper", "wicket-keeper": "wicketkeeper", "keeper": "wicketkeeper",
               "batsman": "batter", "batter": "batter", "striker": "striker",
               "non-striker": "non_striker", "non_striker": "non_striker", "nonstriker": "non_striker",
               "fielder": "fielder", "players": "fielder", "player": "fielder"}


class ShotDetector:
    """Hard cut = colour change, or a sudden pixel-change spike vs the recent frames."""

    def __init__(self):
        self.prev, self.diffs = None, []

    def __call__(self, frame) -> bool:
        sig = frame_hist(frame)
        cut = False
        if self.prev is not None:
            d = float(np.abs(sig[1] - self.prev[1]).mean())
            base = float(np.median(self.diffs[-6:])) if self.diffs else 0.0
            cut = is_cut(self.prev, sig) or (d > 18 and d > 4 * base + 6)
            self.diffs = [] if cut else self.diffs + [d]
        self.prev = sig
        return cut


@dataclass
class Det:
    frame: int
    tid: int            # globally unique track id
    box: np.ndarray     # x0, y0, x1, y1 (pixels)
    conf: float
    cls_name: str
    color: np.ndarray | None = None   # mean Lab colour of the torso (team kit)


@dataclass
class TrackInfo:
    tid: int
    shot: int
    frames: list = field(default_factory=list)
    role: str = "player"
    conf: float = 0.0
    reason: str = ""
    sub_role: str = ""


def _iou_contain(a, b):
    x0, y0 = max(a[0], b[0]), max(a[1], b[1])
    x1, y1 = min(a[2], b[2]), min(a[3], b[3])
    inter = max(0, x1 - x0) * max(0, y1 - y0)
    area_a = (a[2] - a[0]) * (a[3] - a[1])
    area_b = (b[2] - b[0]) * (b[3] - b[1])
    return inter / (area_a + area_b - inter + 1e-9), inter / (min(area_a, area_b) + 1e-9)


def torso_color(frame, box):
    """Mean Lab colour of the upper body (team kit), ignoring head and legs."""
    import cv2
    x0, y0, x1, y1 = box
    w, h = x1 - x0, y1 - y0
    xa, xb = int(x0 + 0.3 * w), int(x1 - 0.3 * w)
    ya, yb = int(y0 + 0.18 * h), int(y0 + 0.5 * h)
    roi = frame[max(0, ya):max(ya + 1, yb), max(0, xa):max(xa + 1, xb)]
    if roi.size == 0:
        return None
    return cv2.cvtColor(roi, cv2.COLOR_BGR2LAB).reshape(-1, 3).mean(0).astype(np.float32)


class PlayerTracker:
    def __init__(self, weights="yolo11s.pt", imgsz=960, conf=0.25, device=None,
                 tracker="bytetrack.yaml", role_weights=None, role_imgsz=640):
        from ultralytics import YOLO
        self.model = YOLO(weights)
        # optional second model fine-tuned on role classes (e.g. a Roboflow cricket set):
        # the COCO person detector still finds and tracks everyone; the role model only
        # votes a class onto each tracked box (IoU match).
        self.role_model = YOLO(role_weights) if role_weights else None
        self.role_imgsz = role_imgsz
        names = {i: n.lower() for i, n in self.model.names.items()}
        self.names = names
        self.custom = "person" not in names.values()
        self.classes = None if self.custom else [k for k, v in names.items() if v == "person"]
        self.imgsz, self.conf, self.device, self.tracker = imgsz, conf, device, tracker
        self.offset, self.max_local = 0, 0

    def reset(self):
        """New shot: restart the tracker; keep IDs unique by offsetting."""
        pred = getattr(self.model, "predictor", None)
        for t in getattr(pred, "trackers", []) or []:
            t.reset()
        self.offset += self.max_local
        self.max_local = 0

    def __call__(self, frame, idx) -> list[Det]:
        H, W = frame.shape[:2]
        r = self.model.track(frame, persist=True, imgsz=self.imgsz, conf=self.conf, iou=0.5,
                             classes=self.classes, tracker=self.tracker, verbose=False,
                             device=self.device)[0]
        if r.boxes is None or r.boxes.id is None:
            return []
        dets = []
        for b, c, k, t in zip(r.boxes.xyxy.cpu().numpy(), r.boxes.conf.cpu().numpy(),
                              r.boxes.cls.cpu().numpy(), r.boxes.id.cpu().numpy()):
            h = (b[3] - b[1]) / H
            # broadcast graphics: small "people" (head-shots) in the bottom score bar
            if b[3] / H > 0.88 and h < 0.15:
                continue
            self.max_local = max(self.max_local, int(t))
            dets.append(Det(idx, self.offset + int(t), b, float(c), self.names[int(k)],
                            torso_color(frame, b)))
        # duplicate boxes on one person: keep the more confident
        dets.sort(key=lambda d: -d.conf)
        keep = []
        for d in dets:
            if all(max(_iou_contain(d.box, k.box)[0], _iou_contain(d.box, k.box)[1] * 0.85) < 0.7
                   for k in keep):
                keep.append(d)
        if self.role_model is not None and keep:
            rr = self.role_model.predict(frame, imgsz=self.role_imgsz, conf=0.3, verbose=False,
                                         device=self.device)[0]
            rn = {i: n.lower().strip() for i, n in self.role_model.names.items()}
            rb = [(b, rn[int(k)]) for b, k in zip(rr.boxes.xyxy.cpu().numpy(), rr.boxes.cls.cpu().numpy())
                  if rn[int(k)] in CLASS_PRIOR]
            for d in keep:
                best = max(rb, key=lambda x: _iou_contain(d.box, x[0])[0], default=None)
                if best is not None and _iou_contain(d.box, best[0])[0] >= 0.4:
                    d.cls_name = best[1]
        return keep


def camera_motion(shot_tracks: dict[int, list[Det]]) -> dict[int, np.ndarray]:
    """Per frame, a 2x3 similarity transform (scale/rotation/shift) mapping the previous
    frame's player positions to the current ones: the broadcast camera's pan + zoom."""
    import cv2
    pos = {}
    for t, ds in shot_tracks.items():
        for d in ds:
            pos.setdefault(d.frame, {})[t] = np.array([(d.box[0] + d.box[2]) / 2, d.box[3]], np.float32)
    M = {}
    frames = sorted(pos)
    for a, b in zip(frames[:-1], frames[1:]):
        common = [t for t in pos[a] if t in pos[b]]
        if len(common) >= 3:
            src = np.stack([pos[a][t] for t in common])
            dst = np.stack([pos[b][t] for t in common])
            m, _ = cv2.estimateAffinePartial2D(src, dst, method=cv2.LMEDS)
            if m is not None:
                M[b] = m
    return M


def _stats(dets: list[Det], W: int, H: int, cam: dict | None = None) -> dict:
    fx = np.array([(d.box[0] + d.box[2]) / 2 / W for d in dets])
    fy = np.array([d.box[3] / H for d in dets])
    hh = np.array([(d.box[3] - d.box[1]) / H for d in dets])
    step = []
    for a, b in zip(dets[:-1], dets[1:]):
        dt = max(1, b.frame - a.frame)
        pa = np.array([(a.box[0] + a.box[2]) / 2, a.box[3]], np.float32)
        pb = np.array([(b.box[0] + b.box[2]) / 2, b.box[3]], np.float32)
        if cam and dt == 1 and b.frame in cam:   # remove the camera's own pan/zoom
            pa = cam[b.frame][:, :2] @ pa + cam[b.frame][:, 2]
        step.append(np.linalg.norm(pb - pa) / max(1.0, (b.box[3] - b.box[1])) / dt)
    cols = [d.color for d in dets if d.color is not None]
    speed = float(np.percentile(step, 75)) if step else 0.0
    names = [d.cls_name for d in dets]
    prior = max(set(names), key=names.count)
    return {"x": float(np.median(fx)), "y": float(np.median(fy)), "h": float(np.median(hh)),
            "speed": speed, "n": len(dets), "prior": CLASS_PRIOR.get(prior.lower().strip()),
            "color": np.median(np.stack(cols), 0) if cols else None,
            "prior_share": names.count(prior) / len(names)}


def frame_is_end_on(dets: list[Det], W: int, H: int) -> bool:
    """Standard view from behind the bowler: >= 1 central person at the far end and
    >= 2 at the near end, near-end people clearly larger (perspective)."""
    far, near = [], []
    for d in dets:
        x, y, h = (d.box[0] + d.box[2]) / 2 / W, d.box[3] / H, (d.box[3] - d.box[1]) / H
        if abs(x - 0.5) >= 0.3:
            continue
        if 0.12 < y < 0.6:
            far.append(h)
        elif 0.55 <= y < 0.97:
            near.append(h)
    return bool(far) and len(near) >= 2 and float(np.median(near)) >= 1.1 * max(far)


def find_anchor(flags: list[bool], min_run: int = 8, max_len: int = 25):
    """Indices of the first run of >= min_run consecutive end-on frames (capped)."""
    run = []
    for i, f in enumerate(flags):
        if f:
            run.append(i)
            if len(run) >= max_len:
                return run
        else:
            if len(run) >= min_run:
                return run
            run = []
    return run if len(run) >= min_run else []


def assign_roles(shot_tracks: dict[int, list[Det]], W: int, H: int, min_frames: int = 4,
                 role_mode: str = "fused"):
    """Roles for all tracks of one shot. Returns ({tid: (role, conf, reason)}, is_end_on).
    role_mode (only matters with a role-trained detector): "fused" = geometry first, the
    detector fills roles geometry left open; "detector" = detector classes only (ablation)."""
    cam = camera_motion(shot_tracks)
    S = {t: _stats(d, W, H, cam) for t, d in shot_tracks.items() if len(d) >= min_frames}
    out = {t: ("player", 0.3, "too short / no context") for t in shot_tracks}
    if not S:
        return out, False
    lenf = {t: min(1.0, s["n"] / 15) for t, s in S.items()}

    # ---- is this the end-on view? central people at both ends, near end bigger --------
    central = {t: s for t, s in S.items() if abs(s["x"] - 0.5) < 0.3}
    far = {t: s for t, s in central.items() if 0.12 < s["y"] < 0.6}
    near = {t: s for t, s in central.items() if 0.55 <= s["y"] < 0.97}
    if not far or len(near) < 2:
        return {t: ("player", 0.5 * lenf.get(t, 0.3), "not the end-on view") for t in shot_tracks}, False
    far_h = max(s["h"] for s in far.values())
    near_h = np.median([s["h"] for s in near.values()])
    if near_h < 1.1 * far_h:
        return {t: ("player", 0.5 * lenf.get(t, 0.3), "not the end-on view") for t in shot_tracks}, False

    roles: dict[int, tuple] = {}
    # ---- far end: striker, then wicketkeeper ---------------------------------------
    striker = max(far, key=lambda t: far[t]["h"] - 0.5 * abs(far[t]["x"] - 0.5))
    s = far[striker]
    others_h = [f["h"] for t, f in far.items() if t != striker]
    margin = 1 - (max(others_h) / s["h"] if others_h else 0.0)
    roles[striker] = ("striker", 0.55 + 0.45 * min(1.0, margin / 0.4),
                      "tallest central player at the far end")
    cx = s["x"]  # the stumps line runs through the striker's position
    keep_c = {t: f for t, f in far.items()
              if t != striker and f["y"] <= s["y"] + 0.03
              and (f["h"] < 0.9 * s["h"] or f["y"] < s["y"] - 0.04)   # smaller, or clearly behind
              and abs(f["x"] - cx) < 0.18}
    if keep_c:
        k = min(keep_c, key=lambda t: abs(keep_c[t]["x"] - cx) + abs(keep_c[t]["y"] - (s["y"] - 0.06)))
        fit = 1 - abs(keep_c[k]["x"] - cx) / 0.18
        roles[k] = ("wicketkeeper", 0.5 + 0.5 * fit, "behind the striker, smaller (crouched)")

    # ---- near end: umpire, non-striker, bowler -------------------------------------------
    # Umpire: geometry is reliable (stands behind the bowler's stumps, nearest the camera).
    # Bowler vs non-striker, in order of reliability:
    #   1. kit colour - the non-striker wears the striker's kit, the bowler the fielding
    #      kit (keeper / fielders). Chroma only, so shadows/lighting matter less.
    #      Unusable when both teams wear whites (Tests).
    #   2. camera-compensated motion - the bowler is running in, the non-striker is not.
    #   3. lateral offset - the non-striker stands wide of the stumps.
    n_c = {t: v for t, v in near.items() if t not in roles}
    taken = lambda r: r in (x[0] for x in roles.values())   # noqa: E731

    def cdist(a, b):
        return float(np.linalg.norm((a - b) * np.array([0.3, 1.0, 1.0], np.float32)))

    bat_c = s.get("color")
    keeper = next((t for t, r in roles.items() if r[0] == "wicketkeeper"), None)
    field_cols = [S[keeper]["color"]] if keeper is not None and S[keeper]["color"] is not None else \
        [f["color"] for t, f in far.items() if t not in roles and f["color"] is not None]
    field_c = np.median(np.stack(field_cols), 0) if field_cols else None
    team_d = cdist(bat_c, field_c) if bat_c is not None and field_c is not None else 0.0

    def wears_team_kit(t):   # the umpire wears neither team's kit
        c = n_c[t]["color"]
        return team_d > 12 and c is not None and \
            min(cdist(c, bat_c), cdist(c, field_c)) < 0.3 * team_d

    ump_c = [t for t in n_c if abs(n_c[t]["x"] - cx) < 0.15 and not wears_team_kit(t)]
    if ump_c:
        ump = max(ump_c, key=lambda t: n_c[t]["y"] - 0.5 * abs(n_c[t]["x"] - cx))
        roles[ump] = ("umpire", 0.55 + 0.4 * (1 - min(1.0, abs(n_c[ump]["x"] - cx) / 0.15)),
                      "central at the bowler's end, closest to the camera")
        n_c.pop(ump)

    cand = sorted(n_c, key=lambda t: abs(n_c[t]["x"] - cx))[:3]
    if len(cand) >= 2:
        col = {t: cdist(n_c[t]["color"], field_c) - cdist(n_c[t]["color"], bat_c)
               for t in cand if n_c[t]["color"] is not None} if team_d > 12 else {}
        sp = sorted(cand, key=lambda t: -n_c[t]["speed"])
        if len(col) >= 2 and max(col.values()) - min(col.values()) > 10:
            ns, b = max(col, key=col.get), min(col, key=col.get)
            gap = min(1.0, (col[ns] - col[b]) / 40)
            roles[ns] = ("non_striker", 0.6 + 0.4 * gap, "wears the striker's team kit, at the bowler's end")
            roles[b] = ("bowler", 0.6 + 0.4 * gap, "wears the fielding team's kit, near the bowler's stumps")
        elif n_c[sp[0]]["speed"] > 1.5 * n_c[sp[1]]["speed"] and n_c[sp[0]]["speed"] > 0.01:
            b = sp[0]
            ns = max((t for t in cand if t != b), key=lambda t: abs(n_c[t]["x"] - cx))
            roles[b] = ("bowler", 0.6, "running in (moves most once camera motion is removed)")
            roles[ns] = ("non_striker", 0.55, "standing beside the pitch at the bowler's end")
        else:
            ns = max(cand, key=lambda t: abs(n_c[t]["x"] - cx))
            b = min(cand, key=lambda t: abs(n_c[t]["x"] - cx))
            roles[ns] = ("non_striker", 0.5, "widest player at the bowler's end (no colour/motion cue)")
            roles[b] = ("bowler", 0.5, "most central player near the bowler's stumps (no colour/motion cue)")
    elif len(cand) == 1 and not taken("bowler"):
        t = cand[0]
        if abs(n_c[t]["x"] - cx) >= 0.1:
            roles[t] = ("non_striker", 0.45, "batter-sized player wide of the stumps at the bowler's end")
        else:
            roles[t] = ("bowler", 0.45, "central player near the bowler's stumps")

    # ---- square-leg umpire: dressed like the bowler's-end umpire, unlike both teams -----
    ump = next((t for t, r in roles.items() if r[0] == "umpire"), None)
    if ump is not None and team_d > 12 and S[ump]["color"] is not None:
        u_c = S[ump]["color"]
        if min(cdist(u_c, bat_c), cdist(u_c, field_c)) > 0.5 * team_d:   # umpire kit is distinctive
            for t, st in S.items():
                if t in roles or st["color"] is None:
                    continue
                du = cdist(st["color"], u_c)
                if du < 12 and du < 0.5 * min(cdist(st["color"], bat_c), cdist(st["color"], field_c)):
                    roles[t] = ("umpire", 0.5 + 0.3 * (1 - du / 12),
                                "wears the umpires' kit (square-leg umpire)")

    # ---- optional prior from a role-trained detector ---------------------------------
    if role_mode == "detector":
        roles = {}
        for t, st in S.items():
            if st["prior"] and st["prior_share"] >= 0.5:
                p = st["prior"]
                if p == "batter":
                    p = "striker" if st["y"] < 0.55 else "non_striker"
                roles[t] = (p, 0.5 + 0.5 * st["prior_share"], "role detector class")
    for t, st in S.items():
        p = st["prior"]
        if p and st["prior_share"] >= 0.6 and p not in ("fielder",):
            if p == "batter":
                p = "striker" if st["y"] < 0.55 else "non_striker"
            cur = roles.get(t, ("fielder", 0.5, ""))[0]
            if cur != p and p not in (r[0] for r in roles.values()):
                roles[t] = (p, 0.5 + 0.4 * st["prior_share"], "role detector prior")

    for t in S:
        role, conf, why = roles.get(t, ("fielder", 0.6, "outside the pitch area"))
        out[t] = (role, round(float(conf * (0.6 + 0.4 * lenf[t])), 3), why)
    return out, True


def stitch_roles(shot_tracks: dict[int, list[Det]], roles: dict, max_gap: int = 20) -> dict:
    """Carry a role across a broken track: when a role track is lost (occlusion, motion
    blur, a fast zoom) and a new, unassigned track appears shortly after near where it
    was lost, with a similar size and kit colour, the new track inherits the role.
    Returns the added {tid: (role, conf, reason)}."""
    added = {}
    open_ends = {t: shot_tracks[t][-1] for t in roles if t in shot_tracks and roles[t][0] != "player"}
    for u in sorted((t for t in shot_tracks if t not in roles), key=lambda t: shot_tracks[t][0].frame):
        first = shot_tracks[u][0]
        alive = {roles.get(t, added.get(t, ("",)))[0] for t, ds in shot_tracks.items()
                 if t != u and ds[0].frame <= first.frame <= ds[-1].frame}
        best, best_cost = None, 1e9
        for r, last in open_ends.items():
            gap = first.frame - last.frame
            role = (roles.get(r) or added[r])[0]
            if gap <= 0 or gap > max_gap or (role in alive and role != "fielder"):
                continue
            h0, h1 = last.box[3] - last.box[1], first.box[3] - first.box[1]
            if not 0.6 < h1 / max(h0, 1.0) < 1.6:
                continue
            c0 = np.array([(last.box[0] + last.box[2]) / 2, last.box[3]])
            c1 = np.array([(first.box[0] + first.box[2]) / 2, first.box[3]])
            dist = float(np.linalg.norm(c1 - c0)) / max(h0, 1.0)
            if dist > 1.0 + 0.05 * gap:
                continue
            col = 0.0
            if last.color is not None and first.color is not None:
                col = float(np.linalg.norm((last.color - first.color) * np.array([0.3, 1, 1])))
                if col > 25:
                    continue
            cost = dist + 0.02 * gap + col / 50
            if cost < best_cost:
                best, best_cost = r, cost
        if best is not None:
            role, conf, _ = roles.get(best) or added[best]
            added[u] = (role, round(conf * 0.9, 3), f"re-linked to track #{best} after it was lost")
            open_ends.pop(best)
            open_ends[u] = shot_tracks[u][-1]
    return added
