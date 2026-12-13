#!/usr/bin/env python3
"""Encode every clip in the manifest into a [T, D] feature array.

  python scripts/extract_features.py --manifest data/manifest.csv \
      --backbone clip --out data/features/clip

Features are cached; re-running only encodes new clips.
"""
from __future__ import annotations

import argparse
import json
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
import numpy as np  # noqa: E402
from tqdm import tqdm  # noqa: E402

from src.cricket.activity_data import load_manifest  # noqa: E402
from src.cricket.backbones import FrameEncoder  # noqa: E402
from src.cricket.config import FEATURE_FPS  # noqa: E402
from src.cricket.video import sample_frames  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifest", default="data/manifest.csv")
    ap.add_argument("--backbone", default="clip", choices=["clip", "clip-l", "resnet50", "pix"],
                    help="clip = ViT-B/32 (fast); clip-l = ViT-L/14 (stronger, use a GPU)")
    ap.add_argument("--crops", default="full,center,batting",
                    help="comma list from: full, center, batting (see backbones.CROPS)")
    ap.add_argument("--fps", type=float, default=FEATURE_FPS)
    ap.add_argument("--out", default=None, help="default: data/features/<backbone>")
    ap.add_argument("--device", default="auto")
    ap.add_argument("--no-pretrained", action="store_true",
                    help="random weights (offline smoke test only)")
    args = ap.parse_args()

    out = args.out or os.path.join("data", "features", args.backbone)
    os.makedirs(out, exist_ok=True)
    enc = FrameEncoder(args.backbone, args.crops.split(","), args.device,
                       pretrained=not args.no_pretrained)
    info = {**enc.describe(), "fps": args.fps}
    info_path = os.path.join(out, "features_info.json")
    if os.path.exists(info_path):
        old = json.load(open(info_path))
        if old != info:
            sys.exit(f"{out} holds features made with {old}; use another --out")
    json.dump(info, open(info_path, "w"), indent=2)

    df = load_manifest(args.manifest)
    for _, r in tqdm(df.iterrows(), total=len(df), desc="clips"):
        dst = os.path.join(out, f"{r['clip_id']}.npy")
        if os.path.exists(dst):
            continue
        frames, _, _ = sample_frames(r["path"], args.fps)
        np.save(dst, enc.encode(frames).astype(np.float16))
    print(f"features in {out} ({info})")


if __name__ == "__main__":
    main()
