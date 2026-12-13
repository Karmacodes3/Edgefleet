#!/usr/bin/env python3
"""Cut a highlights compilation ("all the sixes", "boundaries", "wides") into
one clip per delivery, labelled with the compilation's class.

How deliveries are found: every delivery starts with the camera behind the
bowler (end-on view). Frames are encoded with the same CLIP model as training
and compared with the end-on frames you already have (e.g. the Kaggle clips'
features). A run of >= 1 s of end-on frames = the start of a delivery; the clip
runs until the next delivery starts (capped). Replays of a ball become extra
clips unless --skip-replays drops near-duplicates (off by default: different
balls from the same camera can also look near-identical). Either way all clips of
one compilation share a group, so a replay never lands in a different split.

  python scripts/mine_compilation.py --url "https://www.youtube.com/watch?v=..." \
      --label six --out ../datasets/train --proto data/features/clip
  python scripts/mine_compilation.py --video sixes.mp4 --label six --out ../datasets/train

Output: <out>/<label>/<video_id>__NNN.mp4 (the "__" keeps one compilation in one
split) plus <out>/<label>/<video_id>_contact.jpg, a contact sheet for a quick
visual check. Delete any clip that is not a <label> delivery before training.
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import re
import shutil
import subprocess
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
import cv2  # noqa: E402
import numpy as np  # noqa: E402

from src.cricket.backbones import FrameEncoder  # noqa: E402
from src.cricket.config import CLASSES, label_to_index  # noqa: E402
from src.cricket.geometry import frame_hist, is_cut  # noqa: E402
from src.cricket.video import sample_frames  # noqa: E402


def download(url: str, folder: str) -> tuple[str, str]:
    if shutil.which("yt-dlp") is None:
        sys.exit("yt-dlp not found (pip install yt-dlp)")
    os.makedirs(folder, exist_ok=True)
    vid = subprocess.run(["yt-dlp", "--get-id", "--no-playlist", url], capture_output=True,
                         text=True, check=True).stdout.strip().splitlines()[0]
    path = os.path.join(folder, f"{vid}.mp4")
    if not os.path.exists(path):
        subprocess.run(["yt-dlp", "-q", "--no-playlist", "-f",
                        "bv*[height<=720]+ba/b[height<=720]/bv*+ba/b",
                        "--merge-output-format", "mp4", "-o", path, url], check=True)
    return path, vid


def prototype(proto_dir: str, backbone: str) -> tuple[np.ndarray, float]:
    """Mean 'full'-crop embedding of known end-on frames, and a similarity threshold."""
    info = json.load(open(os.path.join(proto_dir, "features_info.json")))
    if info["backbone"] != backbone:
        sys.exit(f"--proto features use {info['backbone']}, not {backbone}")
    if "full" not in info["crops"]:
        sys.exit("--proto features have no 'full' crop")
    k = info["crops"].index("full")
    d = info["dim"] // len(info["crops"])
    feats = [np.load(f).astype(np.float32)[:, k * d:(k + 1) * d]
             for f in sorted(glob.glob(os.path.join(proto_dir, "*.npy")))]
    if not feats:
        sys.exit(f"no feature files in {proto_dir}")
    X = np.concatenate(feats)
    X /= np.linalg.norm(X, axis=1, keepdims=True) + 1e-9
    p = X.mean(0)
    p /= np.linalg.norm(p) + 1e-9
    sims = X @ p
    return p, float(np.percentile(sims, 10))


def runs(mask: np.ndarray):
    """(start, end) index pairs of consecutive True values."""
    out, s = [], None
    for i, m in enumerate(mask):
        if m and s is None:
            s = i
        if not m and s is not None:
            out.append((s, i))
            s = None
    if s is not None:
        out.append((s, len(mask)))
    return out


def contact_sheet(clips: list[str], path: str, cols: int = 6) -> None:
    tiles = []
    for i, c in enumerate(clips):
        cap = cv2.VideoCapture(c)
        n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        cap.set(cv2.CAP_PROP_POS_FRAMES, max(0, int(n * 0.35)))
        ok, f = cap.read()
        cap.release()
        f = cv2.resize(f, (320, 180)) if ok else np.zeros((180, 320, 3), np.uint8)
        cv2.rectangle(f, (0, 0), (120, 26), (0, 0, 0), -1)
        cv2.putText(f, os.path.basename(c).split("__")[-1][:-4], (6, 19),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1, cv2.LINE_AA)
        tiles.append(f)
    if not tiles:
        return
    while len(tiles) % cols:
        tiles.append(np.zeros_like(tiles[0]))
    rows = [np.hstack(tiles[i:i + cols]) for i in range(0, len(tiles), cols)]
    cv2.imwrite(path, np.vstack(rows))


def main():
    ap = argparse.ArgumentParser()
    src = ap.add_mutually_exclusive_group(required=True)
    src.add_argument("--url")
    src.add_argument("--video")
    ap.add_argument("--label", required=True, help=f"one of {CLASSES}")
    ap.add_argument("--out", default="datasets/train", help="clips go to <out>/<label>/")
    ap.add_argument("--proto", default="data/features/clip",
                    help="features of known end-on clips (from extract_features.py)")
    ap.add_argument("--backbone", default="clip")
    ap.add_argument("--fps", type=float, default=5.0)
    ap.add_argument("--min-end-on", type=float, default=1.0, help="seconds of end-on view")
    ap.add_argument("--max-len", type=float, default=12.0, help="longest clip, seconds")
    ap.add_argument("--min-len", type=float, default=3.0, help="shortest clip, seconds")
    ap.add_argument("--skip-replays", action="store_true",
                    help="drop segments nearly identical to one shortly before")
    ap.add_argument("--replay-sim", type=float, default=0.985)
    ap.add_argument("--replay-window", type=float, default=60.0)
    ap.add_argument("--thr-margin", type=float, default=0.02,
                    help="lower the end-on threshold by this much (more permissive)")
    ap.add_argument("--device", default="auto")
    ap.add_argument("--no-pretrained", action="store_true", help="offline smoke test only")
    args = ap.parse_args()

    label = CLASSES[label_to_index(args.label)]
    if args.url:
        video, vid = download(args.url, "data/downloads")
    else:
        video = args.video
        vid = os.path.splitext(os.path.basename(video))[0]
    vid = re.sub(r"[^A-Za-z0-9_-]+", "_", vid)

    proto, thr = prototype(args.proto, args.backbone)
    thr -= args.thr_margin
    enc = FrameEncoder(args.backbone, ["full"], args.device, pretrained=not args.no_pretrained)
    frames, idxs, meta = sample_frames(video, args.fps)
    F = enc.encode(frames)
    F /= np.linalg.norm(F, axis=1, keepdims=True) + 1e-9
    sim = F @ proto
    end_on = sim >= thr
    # 3-step median filter removes single-frame flickers
    end_on = np.array([np.median(end_on[max(0, i - 1):i + 2]) >= 0.5 for i in range(len(end_on))])

    # hard cuts split end-on runs: a replay is often followed directly by the next
    # ball, both filmed from behind the bowler
    sig = [frame_hist(cv2.cvtColor(f, cv2.COLOR_RGB2BGR)) for f in frames]
    diff = np.array([0.0] + [float(np.abs(sig[i][1] - sig[i - 1][1]).mean()) for i in range(1, len(sig))])
    cut = [False]
    for i in range(1, len(sig)):
        ctx = np.concatenate([diff[max(1, i - 3):i], diff[i + 1:i + 4]])
        base = float(np.median(ctx)) if len(ctx) else 0.0
        # colour change (different camera) OR a pixel-change spike (same camera, new shot)
        cut.append(is_cut(sig[i - 1], sig[i]) or (diff[i] > 8 and diff[i] > 3 * base + 4))
    pieces = []
    for s, e in runs(end_on):
        start = s
        for i in range(s + 1, e):
            if cut[i]:
                pieces.append((start, i))
                start = i
        pieces.append((start, e))
    min_steps = int(round(args.min_end_on * args.fps))
    segs = [(s, e) for s, e in pieces if e - s >= min_steps]
    print(f"{meta.duration:.0f}s video, {len(segs)} end-on segments (threshold {thr:.3f})")

    starts, kept_emb, kept_t, skipped = [], [], [], 0
    for s, e in segs:
        emb = F[s:e].mean(0)
        emb /= np.linalg.norm(emb) + 1e-9
        t = s / args.fps
        dup = args.skip_replays and any(
            abs(t - t0) <= args.replay_window and float(emb @ e0) > args.replay_sim
            for e0, t0 in zip(kept_emb, kept_t))
        if dup:
            skipped += 1
            continue
        kept_emb.append(emb)
        kept_t.append(t)
        starts.append(s)

    out_dir = os.path.join(args.out, label)
    os.makedirs(out_dir, exist_ok=True)
    seg_starts = [s for s, _ in segs]
    written = []
    for n, s in enumerate(starts, 1):
        t0 = max(0.0, s / args.fps - 0.3)
        later = [x for x in seg_starts if x > s]
        t1 = min((later[0] / args.fps - 0.3) if later else meta.duration, t0 + args.max_len)
        if t1 - t0 < args.min_len:
            continue
        dst = os.path.join(out_dir, f"{vid}__{n:03d}.mp4")
        subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-ss", f"{t0:.2f}", "-i", video,
                        "-t", f"{t1 - t0:.2f}", "-vf", "scale=-2:'min(720,ih)',fps=25", "-an",
                        "-c:v", "libx264", "-preset", "veryfast", "-crf", "20",
                        "-pix_fmt", "yuv420p", dst], check=True)
        written.append(dst)
    sheet = os.path.join(out_dir, f"{vid}_contact.jpg")
    contact_sheet(written, sheet)
    msg = f"  ({skipped} probable replays skipped)" if args.skip_replays else ""
    print(f"{len(written)} '{label}' clips -> {out_dir}{msg}")
    print(f"review {sheet} and delete clips that are not a {label} delivery")


if __name__ == "__main__":
    main()
