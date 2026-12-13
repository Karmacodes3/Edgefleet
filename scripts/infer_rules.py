#!/usr/bin/env python3
"""Rule-based delivery outcome: ball tracking + pitch geometry + striker pose
+ field boundary, optionally fused with the learned clip classifier.

  python scripts/infer_rules.py --video clip.mp4 \
      --ball-weights weights/cricket_ball.pt --pose yolo \
      [--activity-ckpt runs/activity_clip/best.pt] [--pitch-json calib.json]

Outputs in --out (default outputs/):
  <name>_rules.mp4            overlay video
  <name>_rules_frames.csv     per-frame ball / pitch / striker / field measurements
  <name>_rules.json           deliveries, decisions with evidence, per-shot analysis
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
import cv2  # noqa: E402
import pandas as pd  # noqa: E402
from tqdm import tqdm  # noqa: E402

from src.cricket.ball import BallTracker, build_ball_detector  # noqa: E402
from src.cricket.geometry import (PROTECTED_MARKER_M, WIDE_LINE_M, PitchModel,  # noqa: E402
                                  detect_pitch, field_mask, frame_hist, is_cut, smooth_pitch)
from src.cricket.pose import build_pose, pick_striker  # noqa: E402
from src.cricket.rule_overlay import (draw_ball, draw_banner, draw_field, draw_marker,  # noqa: E402
                                      draw_person, draw_pitch)
from src.cricket.rules import FrameObs, decide, fuse  # noqa: E402
from src.cricket.video import H264Writer, iter_frames, probe  # noqa: E402


def analyse(args, meta):
    det = build_ball_detector(args.ball_detector, args.ball_weights, args.ball_imgsz, args.device)
    pose = build_pose(args.pose, args.device)
    manual = PitchModel.load(args.pitch_json) if args.pitch_json else None
    tracker = BallTracker(meta.height)
    obs, prev, h_prev, shot, pitch = [], None, None, 0, None
    for i, frame in tqdm(iter_frames(args.video), total=meta.n_frames, desc="analyse"):
        h = frame_hist(frame)
        if is_cut(h_prev, h):
            shot += 1
            tracker.reset()
            pitch = None
            prev = None
        h_prev = h
        o = FrameObs(i, shot)
        auto = detect_pitch(frame)
        if args.force_end_on or auto is not None:
            pitch = manual or smooth_pitch(pitch, auto)
            o.pitch = pitch
        else:
            pitch = None
        o.ball = tracker.update(det(frame, prev))
        if o.pitch is not None and pose is not None:
            people = pose(frame)
            st = pick_striker(people, o.pitch)
            if st is not None and hasattr(pose, "refine"):
                st = pose.refine(frame, st)
            o.striker = st
        else:
            fm = field_mask(frame)
            if fm is not None:
                cnts, _ = cv2.findContours(fm, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
                c = max(cnts, key=cv2.contourArea)
                o.field_poly = cv2.approxPolyDP(c, 0.004 * meta.height, True).reshape(-1, 2)
                if o.ball is not None:
                    o.field_dist = cv2.pointPolygonTest(c, (float(o.ball.x), float(o.ball.y)), True)
                    # the frame border is not the boundary: ignore exits through it
                    m = 0.01 * meta.height
                    if not (m < o.ball.x < meta.width - m and m < o.ball.y < meta.height - m):
                        o.field_dist = None
        obs.append(o)
        prev = frame
    return obs


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--video", required=True)
    ap.add_argument("--out", default="outputs")
    ap.add_argument("--ball-detector", choices=["yolo", "blob"], default="yolo")
    ap.add_argument("--ball-weights", default="yolo11n.pt",
                    help="YOLO weights with a 'ball' class (fine-tuned cricket ball recommended)")
    ap.add_argument("--ball-imgsz", type=int, default=1280)
    ap.add_argument("--pose", choices=["yolo", "mediapipe", "none"], default="yolo")
    ap.add_argument("--hand", choices=["auto", "right", "left", "unknown"], default="auto")
    ap.add_argument("--pitch-json", default=None, help="manual pitch calibration (calibrate_pitch.py)")
    ap.add_argument("--force-end-on", action="store_true",
                    help="treat every frame as the end-on view (needs --pitch-json)")
    ap.add_argument("--activity-ckpt", default=None, help="learned classifier to fuse with")
    ap.add_argument("--device", default=None)
    args = ap.parse_args()
    if args.force_end_on and not args.pitch_json:
        sys.exit("--force-end-on needs --pitch-json")

    t0 = time.time()
    meta = probe(args.video)
    obs = analyse(args, meta)
    per_shot, deliveries = decide(obs, meta.height, hand=args.hand)

    model_probs = None
    if args.activity_ckpt:
        from src.cricket.activity_infer import ActivityPredictor
        res = ActivityPredictor(args.activity_ckpt).run(args.video, mode="clip")
        model_probs = {c: float(p) for c, p in zip(res.classes, res.clip_probs)}
    for d in deliveries:
        d["final"] = fuse(d["rule"], model_probs)
        rr = d["rule"].evidence.get("reason", "")
        d["final"]["reason"] = rr if d["final"]["source"].startswith("rules") else \
            f"model p={d['final']['conf']:.2f}; rules: {rr}"
        d["final"]["frame"] = d["rule"].frame
        d["rule"] = d["rule"].__dict__

    # --- render ---------------------------------------------------------------
    name = os.path.splitext(os.path.basename(args.video))[0]
    os.makedirs(args.out, exist_ok=True)
    out_mp4 = os.path.join(args.out, f"{name}_rules.mp4")
    shot_info = {s["shot"]: s for s in per_shot}
    rows, trail, last_tid = [], [], None
    with H264Writer(out_mp4, meta.width, meta.height, meta.fps) as wr:
        for i, frame in iter_frames(args.video):
            o = obs[i] if i < len(obs) else FrameObs(i, -1)
            dl = next((d for d in deliveries if d["start_frame"] <= i <= d["end_frame"]), None)
            ev = {}
            for dd in (shot_info.get(o.shot, {}).get("decisions", [])):
                ev.update(dd["evidence"])
            if o.pitch is not None:
                span = o.pitch.y_bottom - o.pitch.y_top
                yc = ev.get("y_crease", o.pitch.y_top + 0.12 * span)
                tl, tr = WIDE_LINE_M, WIDE_LINE_M
                if ev.get("batter_hand") in ("right", "left"):
                    # off side is image-left for a right-hander
                    leg_right = ev["batter_hand"] == "right"
                    tl, tr = (WIDE_LINE_M, PROTECTED_MARKER_M) if leg_right else (PROTECTED_MARKER_M, WIDE_LINE_M)
                draw_pitch(frame, o.pitch, yc, tl, tr)
            else:
                draw_field(frame, o.field_poly)
            if o.striker is not None:
                draw_person(frame, o.striker)
            if o.ball is None or o.ball.track_id != last_tid:
                trail = []
            if o.ball is not None:
                trail = (trail + [(o.ball.x, o.ball.y)])[-20:]
                last_tid = o.ball.track_id
            draw_ball(frame, trail, o.ball)
            if "arrival_frame" in ev and i >= ev["arrival_frame"] and o.pitch is not None:
                lat = ev["lateral_m"]
                draw_marker(frame, (ev["x_arrival"], ev["y_crease"]),
                            f"{abs(lat):.2f} m {ev['side']}", (0, 0, 255) if abs(lat) > ev["threshold_m"] else (0, 220, 0))
            active = dl is not None and i >= dl["final"]["frame"]
            f = dl["final"] if dl else {"label": "normal", "conf": 0, "reason": "", "source": ""}
            draw_banner(frame, f["label"], f["conf"], f.get("reason", ""), f.get("source", ""), active)
            wr.write(frame)
            rows.append({
                "frame": i, "time_s": round(i / meta.fps, 3), "shot": o.shot,
                "view": "end_on" if o.pitch is not None else "other",
                "ball_x": round(o.ball.x, 1) if o.ball else "", "ball_y": round(o.ball.y, 1) if o.ball else "",
                "ball_r": round(o.ball.r, 1) if o.ball else "",
                "ball_detected": int(o.ball.detected) if o.ball else "",
                "ball_track": o.ball.track_id if o.ball else "",
                "ball_lateral_m": round(o.pitch.lateral_m(o.ball.x, ev.get("y_crease", o.ball.y)), 3)
                if (o.ball and o.pitch) else "",
                "striker_box": [round(v, 1) for v in o.striker.box.tolist()] if o.striker else "",
                "field_dist_px": round(o.field_dist, 1) if o.field_dist is not None else "",
                "event_label": f["label"] if active else "", "event_conf": round(f["conf"], 4) if active else ""})

    pd.DataFrame(rows).to_csv(os.path.join(args.out, f"{name}_rules_frames.csv"), index=False)
    out = {"video": os.path.basename(args.video), "fps": meta.fps, "n_frames": meta.n_frames,
           "config": {k: v for k, v in vars(args).items() if k not in ("video", "out")},
           "model_clip_probs": model_probs, "deliveries": deliveries, "shots": per_shot}
    with open(os.path.join(args.out, f"{name}_rules.json"), "w") as fh:
        json.dump(out, fh, indent=1, default=lambda x: x.tolist() if hasattr(x, "tolist") else str(x))
    for d in deliveries:
        print(f"frames {d['start_frame']}-{d['end_frame']}: {d['final']['label']} "
              f"({d['final']['conf']:.2f}, {d['final']['source']}) - {d['final']['reason']}")
    print(f"wrote {out_mp4} in {time.time() - t0:.1f}s")


if __name__ == "__main__":
    main()
