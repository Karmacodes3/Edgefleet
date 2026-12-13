#!/usr/bin/env python3
"""Classify the delivery outcome in a video and render the overlay video.

  # trimmed delivery clip (one outcome per clip)
  python scripts/infer_activity.py --video clip.mp4 --ckpt runs/activity_clip/best.pt

  # longer, untrimmed footage (several deliveries -> event segments)
  python scripts/infer_activity.py --video match.mp4 --ckpt ... --mode stream

Outputs in --out (default outputs/):
  <name>_activity.mp4     H.264 video with overlays
  <name>_frames.csv       one row per frame: live label/conf, class probs, event
  <name>_annotations.json clip verdict, event list and per-frame records
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
import pandas as pd  # noqa: E402

from src.cricket.activity_infer import ActivityPredictor  # noqa: E402
from src.cricket.overlay import draw_activity  # noqa: E402
from src.cricket.video import H264Writer, iter_frames  # noqa: E402


# The 3D CNN weights (~125 MB) are too large for a normal git file; they are published as a
# GitHub Release asset and fetched on first use if not found locally.
CNN3D_RELEASE_URL = os.environ.get(
    "EDGEFLEET_CNN3D_URL",
    "https://github.com/Karmacodes3/Edgefleet/releases/download/v1.0/r2plus1d_best.pt")


def find_cnn3d(cfg, ensemble_json):
    """Locate the 3D CNN checkpoint: the path saved in ensemble.json (absolute, from the
    training machine), then <run>/r2plus1d/best.pt next to the ensemble folder, then
    download it from the GitHub Release. Returns None if none of these works."""
    run_dir = os.path.dirname(os.path.dirname(os.path.abspath(ensemble_json)))
    local = os.path.join(run_dir, "r2plus1d", "best.pt")
    for c in (cfg.get("cnn3d_ckpt"), local):
        if c and os.path.isfile(c):
            return c
    try:
        import torch
        os.makedirs(os.path.dirname(local), exist_ok=True)
        print(f"3D CNN weights not found locally - downloading {CNN3D_RELEASE_URL}")
        torch.hub.download_url_to_file(CNN3D_RELEASE_URL, local, progress=True)
        return local
    except Exception as e:  # offline, or the release is not there
        print(f"WARNING: could not get the 3D CNN weights ({e}); using the TCN alone")
        return None


def make_fuser(ensemble_json, device):
    """TCN + 3D CNN fusion for the clip verdict, using the calibration from ensemble.py.
    Returns (None, None) when the 3D CNN weights are unavailable: callers then use the TCN."""
    import numpy as np
    import torch
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    from ensemble import calibrate
    from train_video_cnn import decode_clip, eval_tensor, load_cnn3d, logits_of
    cfg = json.load(open(ensemble_json))
    ckpt = find_cnn3d(cfg, ensemble_json)
    if ckpt is None:
        return None, None
    model, meta = load_cnn3d(ckpt, device)

    @torch.no_grad()
    def fuse(video, p_tcn):
        x = eval_tensor(decode_clip(video), meta["frames"], meta["crop"])[None].to(device)
        p3 = torch.softmax(logits_of(model, x).float(), -1)[0].cpu().numpy()
        a = calibrate(np.asarray(p_tcn)[None], cfg["temperature_tcn"])[0]
        b = calibrate(p3[None], cfg["temperature_cnn3d"])[0]
        fuse.parts = {"tcn": a.round(4).tolist(), "cnn3d": b.round(4).tolist()}
        return (a + b) / 2

    return fuse, {"rule": cfg["final_rule"], "ensemble": os.path.abspath(ensemble_json)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--video", required=True)
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--out", default="outputs")
    ap.add_argument("--mode", choices=["clip", "stream"], default="clip")
    ap.add_argument("--on-thr", type=float, default=0.6)
    ap.add_argument("--off-thr", type=float, default=0.4)
    ap.add_argument("--window", type=float, default=None,
                    help="seconds of context per live prediction (default: 6 stream / 12 clip)")
    ap.add_argument("--hold", type=float, default=2.0,
                    help="stream mode: keep the event banner up this many seconds")
    ap.add_argument("--ensemble", default=None,
                    help="ensemble.json from scripts/ensemble.py: the clip verdict then fuses the "
                         "TCN with the 3D CNN (live bars stay TCN-only)")
    ap.add_argument("--device", default="auto")
    ap.add_argument("--no-pretrained", action="store_true", help="offline smoke test only")
    args = ap.parse_args()

    t0 = time.time()
    pred = ActivityPredictor(args.ckpt, args.device, pretrained=not args.no_pretrained)
    fuse_clip, fusion_info = None, None
    if args.ensemble:
        fuse_clip, fusion_info = make_fuser(args.ensemble, pred.device)
    res = pred.run(args.video, mode=args.mode, on_thr=args.on_thr, off_thr=args.off_thr,
                   fuse_clip=fuse_clip,
                  window_s=args.window)
    meta, classes = res.meta, res.classes
    name = os.path.splitext(os.path.basename(args.video))[0]
    os.makedirs(args.out, exist_ok=True)
    out_mp4 = os.path.join(args.out, f"{name}_activity.mp4")

    rows, frames_json = [], []
    held, held_until = None, -1.0
    verdict = res.verdict if args.mode == "clip" else None
    with H264Writer(out_mp4, meta.width, meta.height, meta.fps) as wr:
        for i, frame in iter_frames(args.video):
            t = i / meta.fps
            s = res.step_for_frame(i)
            probs = res.probs_smooth[s]
            ev = res.step_event[s]
            if ev:
                held, held_until = ev, t + args.hold
            elif args.mode == "stream" and held and t <= held_until:
                ev = held
            live_i = int(probs.argmax())
            draw_activity(frame, classes, probs, ev[0] if ev else None,
                          ev[1] if ev else 0.0, t, verdict)
            wr.write(frame)
            rec = {"frame": i, "time_s": round(t, 3), "live_label": classes[live_i],
                   "live_conf": round(float(probs[live_i]), 4),
                   **{f"p_{c}": round(float(probs[k]), 4) for k, c in enumerate(classes)},
                   "event_label": ev[0] if ev else "", "event_conf": round(ev[1], 4) if ev else ""}
            rows.append(rec)
            frames_json.append({
                "frame": i, "time_s": rec["time_s"],
                "activity": {"label": rec["live_label"], "confidence": rec["live_conf"],
                             "probs": {c: rec[f"p_{c}"] for c in classes}},
                "event": {"label": ev[0], "confidence": round(ev[1], 4)} if ev else None,
                "players": [],  # filled by the player pipeline (task 2)
            })

    pd.DataFrame(rows).to_csv(os.path.join(args.out, f"{name}_frames.csv"), index=False)
    v_lab, v_conf = res.verdict
    summary = {
        "video": os.path.basename(args.video), "fps": meta.fps, "n_frames": meta.n_frames,
        "width": meta.width, "height": meta.height, "mode": args.mode,
        "model": {"checkpoint": os.path.basename(args.ckpt), **pred.meta["features"]},
        "clip_prediction": {"label": v_lab, "confidence": round(v_conf, 4),
                            "probs": {c: round(float(p), 4) for c, p in zip(classes, res.clip_probs)}},
        "events": res.events,
        "fusion": ({**fusion_info, "calibrated_probs": getattr(fuse_clip, "parts", None)}
                   if fusion_info else None),
        "frames": frames_json,
    }
    with open(os.path.join(args.out, f"{name}_annotations.json"), "w") as fh:
        json.dump(summary, fh)
    print(f"clip verdict: {v_lab} ({v_conf:.2f}); events: "
          f"{[(e['label'], e['start_s'], e['end_s']) for e in res.events]}")
    print(f"wrote {out_mp4} + CSV/JSON in {time.time() - t0:.1f}s")


if __name__ == "__main__":
    main()
