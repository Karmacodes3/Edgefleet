#!/usr/bin/env python3
"""Task 2 evaluation: role-classification accuracy + tracking statistics.

Role accuracy needs ground truth. Workflow:
  1. python scripts/track_players.py --video clip.mp4 --export-labels labels/
     -> labels/<clip>_track<N>.jpg (one crop per role track) + labels/labels_<clip>.csv
  2. Open each CSV, look at the crop and fill the `true_role` column with one of
     striker, non_striker, umpire, wicketkeeper, other  (bowler / fielder are accepted and
     counted as other; leave blank to skip).
  3. python scripts/eval_players.py --labels labels/labels_*.csv --json outputs/*_full.json --out runs/task2_eval

Tracking statistics (no labels needed) come from the *_full.json files.
"""
import argparse
import glob
import json
import os
from collections import defaultdict
from pathlib import Path

import pandas as pd

# the brief's five categories; bowler / fielders / staff all count as "other"
ROLE_SET = ["striker", "non_striker", "umpire", "wicketkeeper", "other"]
ALIASES = {"non-striker": "non_striker", "nonstriker": "non_striker", "keeper": "wicketkeeper",
           "wicket keeper": "wicketkeeper", "wicket-keeper": "wicketkeeper", "batter": "",
           "other person": "other", "other_person": "other", "bowler": "other", "fielder": "other",
           "player": "other", "staff": "other"}


def _norm(r):
    r = str(r).strip().lower() if isinstance(r, str) else ""
    return ALIASES.get(r, r)


def _read(paths):
    dfs = [pd.read_csv(p, dtype=str) for p in paths if os.path.getsize(p) > 0]
    return pd.concat(dfs, ignore_index=True) if dfs else \
        pd.DataFrame(columns=["video", "track_id", "pred_role", "true_role"])


def role_metrics(paths, out, truth_paths=()):
    df = _read(paths)
    if truth_paths:   # reuse labels made once (track IDs are the same across role modes)
        t = _read(truth_paths)[["video", "track_id", "true_role"]]
        df = df.drop(columns=["true_role"]).merge(t, on=["video", "track_id"], how="left")
    df["true_role"] = df["true_role"].map(_norm)
    df["pred_role"] = df["pred_role"].map(_norm)
    df = df[df["true_role"] != ""]
    if df.empty:
        print("no rows with true_role filled in - skipping role accuracy")
        return None
    from sklearn.metrics import classification_report, confusion_matrix
    labels = [r for r in ROLE_SET if r in set(df.true_role) | set(df.pred_role)]
    rep = classification_report(df.true_role, df.pred_role, labels=labels, output_dict=True,
                                zero_division=0)
    cm = confusion_matrix(df.true_role, df.pred_role, labels=labels)
    acc = float((df.true_role == df.pred_role).mean())
    print(f"\nrole accuracy: {acc:.3f} over {len(df)} labelled tracks in {df.video.nunique()} clips")
    print(classification_report(df.true_role, df.pred_role, labels=labels, zero_division=0))
    print("confusion (rows = true, cols = predicted):")
    print(pd.DataFrame(cm, index=labels, columns=labels).to_string())
    wrong = df[df.true_role != df.pred_role]
    if len(wrong):
        print("\nerrors:")
        print(wrong[["video", "track_id", "pred_role", "true_role"]].to_string(index=False))
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        fig, ax = plt.subplots(figsize=(6, 5))
        ax.imshow(cm, cmap="Blues")
        ax.set_xticks(range(len(labels)), labels, rotation=45, ha="right")
        ax.set_yticks(range(len(labels)), labels)
        for i in range(len(labels)):
            for j in range(len(labels)):
                ax.text(j, i, cm[i, j], ha="center", va="center",
                        color="white" if cm[i, j] > cm.max() / 2 else "black")
        ax.set_xlabel("predicted")
        ax.set_ylabel("true")
        ax.set_title(f"Task 2 roles - accuracy {acc:.2f}")
        fig.tight_layout()
        fig.savefig(out / "role_confusion.png", dpi=130)
    except Exception as e:  # plotting is optional
        print("confusion plot skipped:", e)
    return {"accuracy": acc, "n_tracks": int(len(df)), "n_clips": int(df.video.nunique()),
            "per_role": {k: v for k, v in rep.items() if k in labels},
            "macro_f1": rep["macro avg"]["f1-score"], "confusion": cm.tolist(), "labels": labels,
            "errors": wrong[["video", "track_id", "pred_role", "true_role"]].to_dict("records")}


def tracking_stats(paths):
    rows = []
    for p in paths:
        d = json.load(open(p))
        tracks = d["tracks"]
        lens = [t["n_frames"] for t in tracks]
        end_on = [f for f in d["frames"] if f["end_on_view"]]
        cover = defaultdict(int)
        by_role = defaultdict(list)
        for t in tracks:
            if t["role"] in ROLE_SET and t["role"] not in ("other", "umpire"):
                by_role[(t["shot"], t["role"])].append((t["first_frame"], t["last_frame"]))
        # two tracks with the same unique role alive at the same time = a role error
        dup = sum(1 for spans in by_role.values() for i, a in enumerate(spans) for b in spans[i + 1:]
                  if a[0] <= b[1] and b[0] <= a[1])
        for f in end_on:
            present = {pl["role"] for pl in f["players"]}
            for r in ROLE_SET[:4]:
                cover[r] += r in present
        rows.append({
            "video": Path(d["video"]).name,
            "frames": d["n_frames"],
            "shots": len(d["shots"]),
            "end_on_shots": sum(bool(s["anchor_frames"]) for s in d["shots"]),
            "tracks": len(tracks),
            "mean_track_len": round(sum(lens) / max(1, len(lens)), 1),
            "short_tracks_lt10": round(sum(n < 10 for n in lens) / max(1, len(lens)), 3),
            # identity lost and recovered by re-linking (fragmentation that was repaired)
            "relinked_tracks": sum(t["reason"].startswith("re-linked") for t in tracks),
            "role_conflicts": dup,
            **{f"cover_{r}": round(cover[r] / max(1, len(end_on)), 3) for r in ROLE_SET[:4]},
            "mean_players_per_frame": round(sum(len(f["players"]) for f in d["frames"]) / max(1, len(d["frames"])), 2),
        })
    df = pd.DataFrame(rows)
    print("\ntracking statistics (cover_* = share of end-on frames where that role is on screen):")
    print(df.to_string(index=False))
    return df


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--labels", nargs="*", default=[], help="labels_*.csv with true_role filled in")
    ap.add_argument("--truth", nargs="*", default=[],
                    help="labelled CSVs to take true_role from (joined on video + track_id)")
    ap.add_argument("--json", nargs="*", default=[], help="*_full.json from track_players.py")
    ap.add_argument("--out", default="runs/task2_eval")
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    lab = sorted({p for g in a.labels for p in glob.glob(g)})
    js = sorted({p for g in a.json for p in glob.glob(g)})
    res = {}
    if lab:
        tru = sorted({p for g in a.truth for p in glob.glob(g)})
        res["roles"] = role_metrics(lab, out, tru)
    if js:
        df = tracking_stats(js)
        df.to_csv(out / "tracking_stats.csv", index=False)
        res["tracking_mean"] = df.drop(columns=["video"]).mean(numeric_only=True).round(3).to_dict()
    json.dump(res, open(out / "task2_metrics.json", "w"), indent=2)
    print(f"\nwrote {out}/task2_metrics.json")


if __name__ == "__main__":
    main()
