#!/usr/bin/env python3
"""Combine the CLIP+TCN model and the R(2+1)D-18 3D CNN, and compare fusion rules.

  python scripts/ensemble.py --tcn-run runs/all_classes --features data/features/clip \
      --cnn3d-run runs/all_classes/r2plus1d

Both models score the same validation and test clips (the TCN run's split).
1. Temperature scaling, fitted on VALIDATION only, calibrates each model so that
   its confidences are comparable (an overfit model is otherwise over-confident).
2. Fusion rules, all reported on TEST:
     tcn, cnn3d            each model alone
     max_conf_raw          take the more confident model (raw softmax)
     max_conf_calibrated   same, after calibration
     average_calibrated    mean of calibrated probabilities  <- the final rule (fixed in
                           advance, so the test set is not used to pick a winner)
3. Writes <tcn-run>/ensemble/: ensemble.json (temperatures, rule, table) and
   predictions.csv; inference uses ensemble.json via infer_activity.py --ensemble.
"""
from __future__ import annotations

import argparse
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, ".."))
sys.path.insert(0, HERE)
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import torch  # noqa: E402
from sklearn.metrics import accuracy_score, f1_score  # noqa: E402

from src.cricket.activity_data import to_window  # noqa: E402
from src.cricket.activity_model import load_checkpoint  # noqa: E402
from src.cricket.backbones import pick_device  # noqa: E402
from src.cricket.config import CLASSES, label_to_index  # noqa: E402

FINAL_RULE = "average_calibrated"


def calibrate(p: np.ndarray, T: float) -> np.ndarray:
    z = np.log(np.clip(p, 1e-12, 1)) / T
    z -= z.max(1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(1, keepdims=True)


def nll(p, y):
    return float(-np.log(np.clip(p[np.arange(len(y)), y], 1e-12, 1)).mean())


def fit_temperature(p_val, y_val) -> float:
    # >= 0.5: with a few dozen validation clips, sharpening a model that happened to be
    # perfect on them would only make it over-confident
    grid = np.exp(np.linspace(np.log(0.5), np.log(10), 60))
    return float(min(grid, key=lambda T: nll(calibrate(p_val, T), y_val)))


def fuse(rule, p1, p2, p1c, p2c):
    if rule == "tcn":
        return p1
    if rule == "cnn3d":
        return p2
    if rule == "max_conf_raw":
        return np.where((p1.max(1) >= p2.max(1))[:, None], p1, p2)
    if rule == "max_conf_calibrated":
        return np.where((p1c.max(1) >= p2c.max(1))[:, None], p1c, p2c)
    if rule == "average_calibrated":
        return (p1c + p2c) / 2
    raise ValueError(rule)


RULES = ["tcn", "cnn3d", "max_conf_raw", "max_conf_calibrated", "average_calibrated"]


def scores(p, y):
    pred = p.argmax(1)
    return {"accuracy": float(accuracy_score(y, pred)),
            "macro_f1": float(f1_score(y, pred, average="macro",
                                       labels=sorted(set(y) | set(pred)), zero_division=0)),
            "nll": nll(p, y)}


@torch.no_grad()
def tcn_probs(ckpt, feat_dir, ids, device):
    model, meta = load_checkpoint(ckpt, device)
    out = []
    for cid in ids:
        f = np.load(os.path.join(feat_dir, f"{cid}.npy")).astype(np.float32)
        x, m = to_window(f, meta["max_len"], meta.get("fixed_steps", 0))
        out.append(torch.softmax(model(x[None].to(device), m[None].to(device)), -1)[0].cpu().numpy())
    return np.stack(out)


@torch.no_grad()
def cnn3d_probs(ckpt, cache_dir, ids, device):
    from train_video_cnn import eval_tensor, load_cnn3d, logits_of
    model, meta = load_cnn3d(ckpt, device)
    out = []
    for cid in ids:
        x = eval_tensor(np.load(os.path.join(cache_dir, f"{cid}.npy")), meta["frames"], meta["crop"])
        with torch.autocast("cuda", dtype=torch.float16, enabled=device.type == "cuda"):
            out.append(torch.softmax(logits_of(model, x[None].to(device)).float(), -1)[0].cpu().numpy())
    return np.stack(out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tcn-run", required=True)
    ap.add_argument("--features", required=True, help="feature folder the TCN was trained on")
    ap.add_argument("--cnn3d-run", required=True)
    ap.add_argument("--cache", default="data/video_cache")
    ap.add_argument("--device", default="auto")
    args = ap.parse_args()

    device = pick_device(args.device)
    sp = pd.read_csv(os.path.join(args.tcn_run, "splits.csv"), dtype=str).fillna("")
    sp["y"] = sp["label"].map(label_to_index)
    val, te = sp[sp.split == "val"], sp[sp.split == "test"]
    if val.empty or te.empty:
        sys.exit("need both validation and test clips in the split")

    P = {}
    for name, rows in (("val", val), ("test", te)):
        ids = rows["clip_id"].tolist()
        P[name] = (tcn_probs(os.path.join(args.tcn_run, "best.pt"), args.features, ids, device),
                   cnn3d_probs(os.path.join(args.cnn3d_run, "best.pt"), args.cache, ids, device))
    yv, yt = val["y"].astype(int).values, te["y"].astype(int).values

    T1 = fit_temperature(P["val"][0], yv)
    T2 = fit_temperature(P["val"][1], yv)
    print(f"temperatures (fitted on {len(yv)} validation clips): TCN {T1:.2f}, 3D CNN {T2:.2f}"
          "   (>1 = model was over-confident)")

    table = {}
    for rule in RULES:
        row = {}
        for name, y in (("val", yv), ("test", yt)):
            p1, p2 = P[name]
            row[name] = scores(fuse(rule, p1, p2, calibrate(p1, T1), calibrate(p2, T2)), y)
        table[rule] = row

    print(f"\n{'rule':22s} {'val acc':>8s} {'val F1':>7s} | {'test acc':>8s} {'test F1':>8s} {'test NLL':>9s}")
    for rule, r in table.items():
        mark = "  <- final" if rule == FINAL_RULE else ""
        print(f"{rule:22s} {r['val']['accuracy']:8.3f} {r['val']['macro_f1']:7.3f} | "
              f"{r['test']['accuracy']:8.3f} {r['test']['macro_f1']:8.3f} {abs(r['test']['nll']):9.3f}{mark}")
    p1, p2 = P["test"]
    agree = float((p1.argmax(1) == p2.argmax(1)).mean())
    print(f"\nthe two models agree on {agree:.0%} of test clips "
          "(an ensemble can only help where they disagree)")

    out = os.path.join(args.tcn_run, "ensemble")
    os.makedirs(out, exist_ok=True)
    fused = fuse(FINAL_RULE, p1, p2, calibrate(p1, T1), calibrate(p2, T2))
    pred = te[["clip_id", "label"]].copy()
    pred["tcn"] = [CLASSES[i] for i in p1.argmax(1)]
    pred["cnn3d"] = [CLASSES[i] for i in p2.argmax(1)]
    pred["ensemble"] = [CLASSES[i] for i in fused.argmax(1)]
    pred["ensemble_conf"] = fused.max(1).round(4)
    pred.to_csv(os.path.join(out, "predictions.csv"), index=False)
    json.dump({"final_rule": FINAL_RULE, "temperature_tcn": T1, "temperature_cnn3d": T2,
               "tcn_ckpt": os.path.abspath(os.path.join(args.tcn_run, "best.pt")),
               "cnn3d_ckpt": os.path.abspath(os.path.join(args.cnn3d_run, "best.pt")),
               "test_agreement": agree, "results": table},
              open(os.path.join(out, "ensemble.json"), "w"), indent=2)
    print(f"-> {out}/ensemble.json, predictions.csv")


if __name__ == "__main__":
    main()
