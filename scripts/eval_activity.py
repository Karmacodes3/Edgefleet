#!/usr/bin/env python3
"""Evaluate a trained activity model on the held-out test split.

  python scripts/eval_activity.py --run runs/activity_clip --features data/features/clip

Writes <run>/eval/: metrics.json, predictions.csv, confusion_matrix.png,
confusion_matrix_coarse.png (four+six merged into 'boundary', as in the brief).
"""
from __future__ import annotations

import argparse
import json
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import torch  # noqa: E402
from sklearn.metrics import (accuracy_score, classification_report,  # noqa: E402
                             confusion_matrix, f1_score)

from src.cricket.activity_data import to_window  # noqa: E402
from src.cricket.activity_model import load_checkpoint  # noqa: E402
from src.cricket.config import COARSE_MAP  # noqa: E402


def plot_cm(cm, labels, title, path):
    fig, ax = plt.subplots(figsize=(1.2 * len(labels) + 2, 1.1 * len(labels) + 1.5))
    norm = cm / np.maximum(cm.sum(1, keepdims=True), 1)
    ax.imshow(norm, cmap="Blues", vmin=0, vmax=1)
    for i in range(len(labels)):
        for j in range(len(labels)):
            ax.text(j, i, f"{cm[i, j]}", ha="center", va="center",
                    color="white" if norm[i, j] > 0.6 else "black", fontsize=11)
    ax.set_xticks(range(len(labels)), labels, rotation=30, ha="right")
    ax.set_yticks(range(len(labels)), labels)
    ax.set_xlabel("predicted")
    ax.set_ylabel("true")
    ax.set_title(title)
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)


def block(y, p, labels):
    # macro averages only over classes that occur (absent classes would count as F1=0)
    labels = [c for c in labels if c in set(y) | set(p)]
    return {
        "n": int(len(y)),
        "accuracy": float(accuracy_score(y, p)),
        "macro_f1": float(f1_score(y, p, labels=labels, average="macro", zero_division=0)),
        "per_class": classification_report(y, p, labels=labels, output_dict=True,
                                           zero_division=0),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True)
    ap.add_argument("--features", required=True)
    ap.add_argument("--split", default="test")
    args = ap.parse_args()

    model, meta = load_checkpoint(os.path.join(args.run, "best.pt"))
    classes = meta["classes"]
    df = pd.read_csv(os.path.join(args.run, "splits.csv"), dtype=str).fillna("")
    df = df[df.split == args.split]
    if df.empty:
        sys.exit(f"no clips in split '{args.split}'")

    probs = []
    with torch.no_grad():
        for cid in df.clip_id:
            f = np.load(os.path.join(args.features, f"{cid}.npy")).astype(np.float32)
            x, m = to_window(f, meta["max_len"], meta.get("fixed_steps", 0))
            probs.append(torch.softmax(model(x[None], m[None]), -1)[0].numpy())
    probs = np.stack(probs)
    y_true = [classes[int(i)] for i in df.y]
    y_pred = [classes[i] for i in probs.argmax(1)]

    out = os.path.join(args.run, "eval")
    os.makedirs(out, exist_ok=True)
    pred_df = df[["clip_id", "label", "match_id"]].copy()
    pred_df["pred"] = y_pred
    pred_df["conf"] = probs.max(1).round(4)
    for i, c in enumerate(classes):
        pred_df[f"p_{c}"] = probs[:, i].round(4)
    pred_df.to_csv(os.path.join(out, "predictions.csv"), index=False)

    coarse = list(dict.fromkeys(COARSE_MAP[c] for c in classes))
    yt_c = [COARSE_MAP[c] for c in y_true]
    yp_c = [COARSE_MAP[c] for c in y_pred]
    metrics = {"split": args.split, "checkpoint_epoch": meta.get("epoch"),
               "fine": block(y_true, y_pred, classes),
               "coarse_boundary_merged": block(yt_c, yp_c, coarse)}
    json.dump(metrics, open(os.path.join(out, "metrics.json"), "w"), indent=2)
    present = [c for c in classes if c in set(y_true) | set(y_pred)]
    coarse_present = [c for c in coarse if c in set(yt_c) | set(yp_c)]
    plot_cm(confusion_matrix(y_true, y_pred, labels=present), present,
            f"Delivery outcome ({args.split}, n={len(df)})",
            os.path.join(out, "confusion_matrix.png"))
    plot_cm(confusion_matrix(yt_c, yp_c, labels=coarse_present), coarse_present,
            f"Boundary merged ({args.split})", os.path.join(out, "confusion_matrix_coarse.png"))

    print(classification_report(y_true, y_pred, labels=present, zero_division=0))
    print(f"accuracy {metrics['fine']['accuracy']:.3f}  macro-F1 {metrics['fine']['macro_f1']:.3f}"
          f"  | boundary-merged macro-F1 {metrics['coarse_boundary_merged']['macro_f1']:.3f}")
    print(f"-> {out}")


if __name__ == "__main__":
    main()
