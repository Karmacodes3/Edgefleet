#!/usr/bin/env python3
"""Download / cut delivery clips listed in data/sources.csv.

Each row = one delivery:
  clip_id,source,start,end,label,match_id,split,notes
  - source : a YouTube (or any yt-dlp supported) URL, or a path to a local video
  - start/end : "ss", "mm:ss" or "hh:mm:ss" (decimals allowed)
  - label : normal | wide | leg_bye | four | six
  - match_id : anything identifying the match (keeps matches inside one split)
  - split : optional train/val/test (left blank -> assigned by train script)

Clips are normalised to H.264, 25 fps, max 720p, no audio, and written to
data/clips/<label>/<clip_id>.mp4. A manifest (data/manifest.csv) is written
with the clips that exist on disk.

Usage:
  python scripts/fetch_clips.py --sources data/sources.csv
"""
from __future__ import annotations

import argparse
import io
import os
import shutil
import subprocess
import sys
import tempfile

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
import pandas as pd  # noqa: E402

from src.cricket.config import CLASSES, label_to_index  # noqa: E402


def to_seconds(t: str) -> float:
    parts = [float(p) for p in str(t).strip().split(":")]
    s = 0.0
    for p in parts:
        s = s * 60 + p
    return s


def normalise(src: str, dst: str, start: float | None, end: float | None) -> None:
    cmd = ["ffmpeg", "-y", "-loglevel", "error"]
    if start is not None:
        cmd += ["-ss", f"{start:.3f}"]
    cmd += ["-i", src]
    if end is not None and start is not None:
        cmd += ["-t", f"{end - start:.3f}"]
    cmd += ["-vf", "scale=-2:'min(720,ih)',fps=25", "-an", "-c:v", "libx264",
            "-preset", "veryfast", "-crf", "20", "-pix_fmt", "yuv420p", dst]
    subprocess.run(cmd, check=True)


def fetch_remote(url: str, start: float, end: float, tmpdir: str) -> str:
    if shutil.which("yt-dlp") is None:
        raise RuntimeError("yt-dlp not installed (pip install yt-dlp)")
    out = os.path.join(tmpdir, "raw.%(ext)s")
    cmd = ["yt-dlp", "-q", "--no-playlist",
           "-f", "bv*[height<=720]+ba/b[height<=720]/bv*+ba/b",
           "--download-sections", f"*{start:.2f}-{end:.2f}",
           "--force-keyframes-at-cuts", "--merge-output-format", "mp4",
           "-o", out, url]
    subprocess.run(cmd, check=True)
    files = [f for f in os.listdir(tmpdir) if f.startswith("raw.")]
    if not files:
        raise RuntimeError("yt-dlp produced no file")
    return os.path.join(tmpdir, files[0])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sources", default="data/sources.csv")
    ap.add_argument("--out", default="data/clips")
    ap.add_argument("--manifest", default="data/manifest.csv")
    ap.add_argument("--overwrite", action="store_true")
    args = ap.parse_args()

    with open(args.sources, encoding="utf-8") as fh:  # skip full-line comments only
        text = "".join(l for l in fh if not l.lstrip().startswith("#"))
    df = pd.read_csv(io.StringIO(text), dtype=str).fillna("")
    df["clip_id"] = df["clip_id"].str.strip()
    if df["clip_id"].duplicated().any():
        sys.exit(f"Duplicate clip_id(s): {df[df.clip_id.duplicated()].clip_id.tolist()}")

    ok_rows, failed = [], []
    for _, r in df.iterrows():
        label = CLASSES[label_to_index(r["label"])]
        dst_dir = os.path.join(args.out, label)
        os.makedirs(dst_dir, exist_ok=True)
        dst = os.path.join(dst_dir, f"{r['clip_id']}.mp4")
        try:
            if args.overwrite or not os.path.exists(dst):
                start = to_seconds(r["start"]) if r["start"] else None
                end = to_seconds(r["end"]) if r["end"] else None
                src = r["source"].strip()
                if os.path.exists(src):
                    normalise(src, dst, start, end)
                else:
                    if start is None or end is None:
                        raise ValueError("remote sources need start and end")
                    with tempfile.TemporaryDirectory() as tmp:
                        raw = fetch_remote(src, start, end, tmp)
                        normalise(raw, dst, None, None)
                print(f"[ok]   {r['clip_id']:<20} {label}")
            ok_rows.append({**r.to_dict(), "label": label, "path": dst})
        except Exception as e:  # keep going; report at the end
            failed.append((r["clip_id"], str(e)))
            print(f"[fail] {r['clip_id']:<20} {e}")

    man = pd.DataFrame(ok_rows)
    cols = ["clip_id", "path", "label", "match_id", "split", "source", "start", "end", "notes"]
    man = man[[c for c in cols if c in man.columns]]
    man.to_csv(args.manifest, index=False)
    print(f"\n{len(man)} clips in {args.manifest}; {len(failed)} failed")
    print(man["label"].value_counts().to_string() if len(man) else "")


if __name__ == "__main__":
    main()
