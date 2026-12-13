#!/usr/bin/env python3
"""Import the Kaggle dataset "Cricket Videos of Legal, Wide, LBW and No Balls"
(shujaanazhar, CC0) into this project's clip manifest.

  kaggle datasets download shujaanazhar/cricket-videos-of-legal-wide-lbw-and-no-balls
  unzip cricket-videos-of-legal-wide-lbw-and-no-balls.zip -d data/kaggle_deliveries
  python scripts/import_kaggle_deliveries.py --root data/kaggle_deliveries

IMPORTANT: the dataset's own train/test split is NOT used. Its test folders hold
horizontally-mirrored copies ("*_mirr.mp4") of clips that are also in train, so
scores on it are inflated. Here each original and its mirror share a group id
(match_id), so assign_splits() keeps them in the same split.

Class mapping (folder -> label):
  Wide Balls  -> wide
  Legal Balls -> normal
  LBW         -> skipped by default. These are pad hits with LBW appeals, NOT leg
                 byes (no runs). --lbw-as leg_bye uses them as a "ball hits the
                 body" proxy; say so in the report if you do.
  No balls    -> skipped (too few clips for a class)
Writes clips to data/clips/<label>/kg_*.mp4 and data/manifest_kaggle.csv.
Pass both manifests to training: --manifest data/manifest.csv,data/manifest_kaggle.csv
"""
from __future__ import annotations

import argparse
import os
import re
import subprocess
import sys

import pandas as pd

FOLDER_MAP = {"wide balls": "wide", "legal balls": "normal", "lbw": "lbw", "no balls": "no_ball"}


def base_id(name: str) -> str:
    stem = os.path.splitext(name)[0].lower()
    stem = re.sub(r"[\s_-]*mirr$", "", stem)
    return re.sub(r"\s+", "", stem)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True, help="folder containing Dataset/train, Dataset/test")
    ap.add_argument("--out", default="data/clips")
    ap.add_argument("--manifest", default="data/manifest_kaggle.csv")
    ap.add_argument("--lbw-as", choices=["skip", "leg_bye"], default="skip")
    ap.add_argument("--drop-mirrors", action="store_true", help="ignore *_mirr.mp4 copies")
    args = ap.parse_args()

    rows = []
    for dirpath, _, files in os.walk(args.root):
        folder = os.path.basename(dirpath).strip().lower()
        if folder not in FOLDER_MAP:
            continue
        label = FOLDER_MAP[folder]
        if label == "lbw":
            if args.lbw_as == "skip":
                continue
            label = args.lbw_as
        if label == "no_ball":
            continue
        for f in sorted(files):
            if not f.lower().endswith(".mp4"):
                continue
            mirrored = bool(re.search(r"mirr\.mp4$", f.lower()))
            if mirrored and args.drop_mirrors:
                continue
            b = base_id(f)
            clip_id = "kg_" + re.sub(r"[^a-z0-9]+", "_", os.path.splitext(f.lower())[0]).strip("_")
            dst_dir = os.path.join(args.out, label)
            os.makedirs(dst_dir, exist_ok=True)
            dst = os.path.join(dst_dir, clip_id + ".mp4")
            if not os.path.exists(dst):
                subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-i", os.path.join(dirpath, f),
                                "-vf", "scale=-2:'min(720,ih)',fps=25", "-an", "-c:v", "libx264",
                                "-preset", "veryfast", "-crf", "20", "-pix_fmt", "yuv420p", dst], check=True)
            rows.append({"clip_id": clip_id, "path": dst, "label": label,
                         "match_id": f"kaggle_{label}_{b}", "split": "",
                         "source": f"kaggle:shujaanazhar/{os.path.relpath(os.path.join(dirpath, f), args.root)}",
                         "start": "", "end": "", "notes": "mirrored copy" if mirrored else ""})
    if not rows:
        sys.exit(f"no clips found under {args.root}")
    df = pd.DataFrame(rows).drop_duplicates("clip_id")
    df.to_csv(args.manifest, index=False)
    print(df.groupby("label").agg(clips=("clip_id", "count"), unique_deliveries=("match_id", "nunique")))
    print(f"-> {args.manifest}")


if __name__ == "__main__":
    main()
