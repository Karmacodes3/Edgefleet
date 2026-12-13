#!/usr/bin/env python3
"""Task 2 (+ Task 1 overlay): detect, track and classify players; write the processed video.

  python scripts/track_players.py --video clip.mp4 \
      [--activity-ckpt runs/final_v4/best.pt --ensemble runs/final_v4/ensemble/ensemble.json] \
      [--det-weights yolo11s.pt] [--export-labels labels/]

Outputs in --out (default outputs/):
  <name>_full.mp4        boxes coloured by role, "#id ROLE conf" labels, view indicator,
                         plus the Task 1 event banner / probability bars if a checkpoint is given
  <name>_players.csv     one row per detection per frame: track id, bbox, detector conf,
                         role (striker / non_striker / umpire / wicketkeeper / other), role conf,
                         sub_role (bowler / fielder / unassigned for "other")
  <name>_frames.csv      one row per frame: view, player count and, with --activity-ckpt,
                         activity probabilities, detected event + confidence, clip verdict
  <name>_full.json       tracks (role, confidence, reason), shots, per-frame players and,
                         with --activity-ckpt, the delivery verdict / events
  --export-labels DIR    one image per track (>= 8 frames) + labels_<name>.csv to fill in the
                         true role (for scripts/eval_players.py)
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from collections import defaultdict

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
import cv2  # noqa: E402
import pandas as pd  # noqa: E402
from tqdm import tqdm  # noqa: E402

from src.cricket.overlay import _panel, _text, draw_activity  # noqa: E402
from src.cricket.players import (ROLE_COLORS, ROLE_TEXT, PlayerTracker, ShotDetector,  # noqa: E402
                                 OUTPUT_ROLES, TrackInfo, assign_roles, output_role, find_anchor, frame_is_end_on,
                                 stitch_roles)
from src.cricket.video import H264Writer, iter_frames, probe  # noqa: E402


def draw_player(img, box, tid, role, conf):
    s = img.shape[0] / 720
    x0, y0, x1, y1 = map(int, box)
    col = ROLE_COLORS[role]
    th = max(2, int(3 * s)) if role != "other" else max(1, int(2 * s))
    cv2.rectangle(img, (x0, y0), (x1, y1), col, th, cv2.LINE_AA)
    label = f"#{tid} {ROLE_TEXT[role]} {conf:.2f}"
    (tw, tht), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.5 * s, 1)
    ty = max(int(tht + 6 * s), y0 - int(4 * s))
    cv2.rectangle(img, (x0, ty - tht - int(5 * s)), (x0 + tw + int(6 * s), ty + int(3 * s)), col, -1)
    dark = (0, 0, 0) if sum(col) > 400 else (255, 255, 255)
    cv2.putText(img, label, (x0 + int(3 * s), ty), cv2.FONT_HERSHEY_SIMPLEX, 0.5 * s, dark, 1, cv2.LINE_AA)


def draw_view_tag(img, end_on, n_players):
    h, w = img.shape[:2]
    s = h / 720
    txt = f"view: {'end-on' if end_on else 'other camera (roles carried by tracking)'}   players: {n_players}"
    x0 = w - int(600 * s)
    _panel(img, x0, h - int(30 * s), w, h, (20, 20, 20), 0.5)
    _text(img, txt, (x0 + int(10 * s), h - int(9 * s)), 0.5 * s, (230, 230, 230), 1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--video", required=True)
    ap.add_argument("--out", default="outputs")
    ap.add_argument("--det-weights", default="yolo11s.pt",
                    help="YOLO weights; COCO (person) by default, or a role-trained model")
    ap.add_argument("--imgsz", type=int, default=960)
    ap.add_argument("--conf", type=float, default=0.25)
    ap.add_argument("--activity-ckpt", default=None, help="Task 1 model: adds the event overlay")
    ap.add_argument("--ensemble", default=None, help="Task 1 ensemble.json (clip verdict fusion)")
    ap.add_argument("--mode", choices=["clip", "stream"], default="clip")
    ap.add_argument("--export-labels", default=None)
    ap.add_argument("--role-weights", default=None,
                    help="YOLO fine-tuned on role classes (e.g. Roboflow): votes a class onto each track; "
                         "'auto' = runs/role_detector/train/weights/best.pt from train_role_detector.py")
    ap.add_argument("--role-mode", choices=["fused", "detector"], default="fused",
                    help="fused = geometry + detector fills gaps; detector = detector classes only")
    ap.add_argument("--device", default=None)
    args = ap.parse_args()

    t0 = time.time()
    meta = probe(args.video)
    W, H = meta.width, meta.height
    name = os.path.splitext(os.path.basename(args.video))[0]
    os.makedirs(args.out, exist_ok=True)

    # ---- pass 1: shots + detection + tracking ------------------------------------------
    if args.role_weights == "auto":
        args.role_weights = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                                         "runs", "role_detector", "train", "weights", "best.pt")
        if not os.path.isfile(args.role_weights):
            sys.exit(f"--role-weights auto: {args.role_weights} not found - run scripts/train_role_detector.py first")
    tracker = PlayerTracker(args.det_weights, args.imgsz, args.conf, args.device,
                            role_weights=args.role_weights)
    cuts = ShotDetector()
    shot, frame_shot, per_frame = 0, [], []
    tracks: dict[int, list] = defaultdict(list)
    for i, frame in tqdm(iter_frames(args.video), total=meta.n_frames, desc="tracking"):
        if cuts(frame):
            shot += 1
            tracker.reset()
        dets = tracker(frame, i)
        frame_shot.append(shot)
        per_frame.append(dets)
        for d in dets:
            tracks[d.tid].append(d)

    # ---- pass 2: roles per shot, decided in an "anchor window" -------------------------
    # The broadcast camera zooms and pans during a delivery, so roles are decided in the
    # first moments where the standard end-on layout is visible, then carried along each
    # track for the rest of the shot.
    frame_end_on = [frame_is_end_on(d, W, H) for d in per_frame]
    infos: dict[int, TrackInfo] = {}
    shots = []
    for s in sorted(set(frame_shot)):
        frames = [i for i, fs in enumerate(frame_shot) if fs == s]
        anchor = [frames[k] for k in find_anchor([frame_end_on[i] for i in frames])]
        win = defaultdict(list)
        for i in anchor:
            for d in per_frame[i]:
                win[d.tid].append(d)
        roles, end_on = assign_roles(win, W, H, role_mode=args.role_mode) if anchor else ({}, False)
        shots.append({"shot": s, "start_frame": frames[0], "end_frame": frames[-1], "end_on": end_on,
                      "anchor_frames": [anchor[0], anchor[-1]] if anchor else None})
        shot_tids = {d.tid for i in frames for d in per_frame[i]}
        if roles:   # re-link roles across broken tracks (occlusion, zoom, blur)
            roles.update(stitch_roles({t: tracks[t] for t in shot_tids}, roles))
        for tid in shot_tids:
            role, conf, why = roles.get(tid, ("player", 0.3, "not visible in the end-on view"))
            cat, sub = output_role(role)
            infos[tid] = TrackInfo(tid, s, [d.frame for d in tracks[tid]], cat, conf, why, sub)
    end_on_frame = frame_end_on

    # ---- optional Task 1 -------------------------------------------------------------------
    act = None
    if args.activity_ckpt:
        from src.cricket.activity_infer import ActivityPredictor
        pred = ActivityPredictor(args.activity_ckpt, "auto")
        fuse = None
        if args.ensemble:
            sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
            from infer_activity import make_fuser
            fuse, _ = make_fuser(args.ensemble, pred.device)
        act = pred.run(args.video, mode=args.mode, fuse_clip=fuse)

    # ---- pass 3: render + outputs ----------------------------------------------------------
    rows, frames_json, frame_rows = [], [], []
    out_mp4 = os.path.join(args.out, f"{name}_full.mp4")
    with H264Writer(out_mp4, W, H, meta.fps) as wr:
        for i, frame in iter_frames(args.video):
            if i >= len(per_frame):
                break
            dets = per_frame[i]
            players = []
            for d in dets:
                inf = infos.get(d.tid)
                role, rconf, sub = (inf.role, inf.conf, inf.sub_role) if inf else ("other", 0.3, "unassigned")
                draw_player(frame, d.box, d.tid, role, rconf)
                players.append({"track_id": d.tid, "bbox": [round(float(v), 1) for v in d.box],
                                "det_conf": round(d.conf, 3), "role": role, "role_conf": rconf,
                                "sub_role": sub})
                rows.append({"frame": i, "time_s": round(i / meta.fps, 3), "shot": frame_shot[i],
                             "end_on_view": int(end_on_frame[i]), "track_id": d.tid,
                             "x0": round(float(d.box[0]), 1), "y0": round(float(d.box[1]), 1),
                             "x1": round(float(d.box[2]), 1), "y1": round(float(d.box[3]), 1),
                             "det_conf": round(d.conf, 3), "role": role, "role_conf": rconf,
                             "sub_role": sub})
            rec = {"frame": i, "time_s": round(i / meta.fps, 3), "shot": frame_shot[i],
                   "end_on_view": bool(end_on_frame[i]), "players": players}
            if act is not None:
                st = act.step_for_frame(i)
                probs = act.probs_smooth[st]
                ev = act.step_event[st]
                draw_activity(frame, act.classes, probs, ev[0] if ev else None, ev[1] if ev else 0.0,
                              i / meta.fps, act.verdict if args.mode == "clip" else None)
                rec["activity"] = {"probs": {c: round(float(p), 4) for c, p in zip(act.classes, probs)}}
                rec["event"] = {"label": ev[0], "confidence": round(ev[1], 4)} if ev else None
            draw_view_tag(frame, end_on_frame[i], len(dets))
            wr.write(frame)
            frames_json.append(rec)
            fr = {"frame": i, "time_s": rec["time_s"], "shot": frame_shot[i],
                  "end_on_view": int(end_on_frame[i]), "n_players": len(dets),
                  **{f"n_{r}": sum(p["role"] == r for p in players) for r in OUTPUT_ROLES}}
            if act is not None:
                fr.update({f"p_{c}": v for c, v in rec["activity"]["probs"].items()})
                fr["event"] = ev[0] if ev else ""
                fr["event_conf"] = round(ev[1], 4) if ev else ""
                fr["clip_verdict"], fr["clip_verdict_conf"] = act.verdict[0], round(act.verdict[1], 4)
            frame_rows.append(fr)

    pd.DataFrame(rows).to_csv(os.path.join(args.out, f"{name}_players.csv"), index=False)
    pd.DataFrame(frame_rows).to_csv(os.path.join(args.out, f"{name}_frames.csv"), index=False)
    summary = {
        "video": os.path.basename(args.video), "fps": meta.fps, "n_frames": meta.n_frames,
        "width": W, "height": H, "detector": args.det_weights, "shots": shots,
        "role_categories": OUTPUT_ROLES,
        "tracks": [{"track_id": t.tid, "shot": t.shot, "role": t.role, "role_conf": t.conf,
                    "sub_role": t.sub_role,
                    "n_frames": len(t.frames), "first_frame": t.frames[0], "last_frame": t.frames[-1],
                    "reason": t.reason} for t in sorted(infos.values(), key=lambda x: x.tid)],
        "frames": frames_json,
    }
    if act is not None:
        lab, conf = act.verdict
        summary["delivery"] = {"label": lab, "confidence": round(conf, 4), "events": act.events,
                               "probs": {c: round(float(p), 4) for c, p in zip(act.classes, act.clip_probs)}}
    with open(os.path.join(args.out, f"{name}_full.json"), "w") as fh:
        json.dump(summary, fh)

    # ---- optional: images for hand-labelling roles (one per track in end-on shots) -----
    if args.export_labels:
        os.makedirs(args.export_labels, exist_ok=True)
        lab_rows = []
        cap = cv2.VideoCapture(args.video)
        for t in sorted(infos.values(), key=lambda x: x.tid):
            if len(t.frames) < 8:
                continue
            fi = t.frames[len(t.frames) // 2]
            cap.set(cv2.CAP_PROP_POS_FRAMES, fi)
            ok, img = cap.read()
            if not ok:
                continue
            box = next(d.box for d in tracks[t.tid] if d.frame == fi)
            x0, y0, x1, y1 = map(int, box)
            cv2.rectangle(img, (x0, y0), (x1, y1), (0, 0, 255), max(3, H // 200))
            cv2.putText(img, f"#{t.tid}", (x0, max(30, y0 - 10)), cv2.FONT_HERSHEY_SIMPLEX,
                        1.0 * H / 720, (0, 0, 255), 2, cv2.LINE_AA)
            fn = f"{name}_track{t.tid}.jpg"
            cv2.imwrite(os.path.join(args.export_labels, fn), cv2.resize(img, (W * 720 // H, 720)))
            lab_rows.append({"video": os.path.basename(args.video), "track_id": t.tid, "image": fn,
                             "pred_role": t.role, "pred_sub_role": t.sub_role, "true_role": ""})
        cap.release()
        pd.DataFrame(lab_rows, columns=["video", "track_id", "image", "pred_role", "pred_sub_role", "true_role"]).to_csv(os.path.join(args.export_labels, f"labels_{name}.csv"), index=False)

    n_role = sum(1 for t in infos.values() if t.role != "other")
    print(f"{len(shots)} shot(s), {sum(s['end_on'] for s in shots)} with an end-on anchor; {len(infos)} tracks, "
          f"{n_role} with a role: " + ", ".join(f"#{t.tid}={t.role}({t.conf:.2f})" for t in
                                                 sorted(infos.values(), key=lambda x: x.tid)
                                                 if t.role != "other"))
    print(f"wrote {out_mp4} + CSV/JSON in {time.time() - t0:.1f}s")


if __name__ == "__main__":
    main()
