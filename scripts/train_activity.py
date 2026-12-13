#!/usr/bin/env python3
"""Train the delivery-outcome classifier on cached frame features.

  python scripts/train_activity.py --manifest data/manifest.csv \
      --features data/features/clip --run runs/activity_clip

Writes to the run folder:
  best.pt            model weights + everything inference needs
  splits.csv         the exact train/val/test assignment used (by match)
  history.json       per-epoch losses / val metrics
  baseline.json      logistic-regression baseline on pooled features (for the report)
"""
from __future__ import annotations

import argparse
import json
import os
import random
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
import numpy as np  # noqa: E402
import torch  # noqa: E402
import torch.nn as nn  # noqa: E402
from sklearn.linear_model import LogisticRegression  # noqa: E402
from sklearn.metrics import accuracy_score, f1_score  # noqa: E402
from torch.utils.data import DataLoader  # noqa: E402

from src.cricket.activity_data import (FeatureSequenceDataset, assign_splits,  # noqa: E402
                                       load_manifest)
from src.cricket.activity_model import ActivityHead, save_checkpoint  # noqa: E402
from src.cricket.backbones import pick_device  # noqa: E402
from src.cricket.config import CLASSES, WINDOW_SECONDS  # noqa: E402


def seed_all(s):
    random.seed(s)
    np.random.seed(s)
    torch.manual_seed(s)


@torch.no_grad()
def predict(model, loader, device):
    model.eval()
    ys, ps = [], []
    for x, m, y in loader:
        ps.append(torch.softmax(model(x.to(device), m.to(device)), -1).cpu())
        ys.append(y)
    return torch.cat(ys).numpy(), torch.cat(ps).numpy()


def plot_curves(history, best_ep, path):
    """Train (no augmentation) vs validation loss and accuracy per epoch.
    A widening gap = overfitting; both high = underfitting."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    ep = [h["epoch"] for h in history]
    fig, ax = plt.subplots(1, 2, figsize=(10, 3.8))
    ax[0].plot(ep, [h["train_eval_loss"] for h in history], label="train")
    if "val_loss" in history[0]:
        ax[0].plot(ep, [h["val_loss"] for h in history], label="validation")
    ax[0].set_title("loss (cross-entropy, no smoothing)")
    ax[1].plot(ep, [h["train_eval_acc"] for h in history], label="train")
    if "val_acc" in history[0]:
        ax[1].plot(ep, [h["val_acc"] for h in history], label="validation")
    ax[1].set_title("accuracy")
    ax[1].set_ylim(-0.02, 1.02)
    for a in ax:
        a.axvline(best_ep, color="grey", ls="--", lw=1, label=f"saved (epoch {best_ep})")
        a.set_xlabel("epoch")
        a.grid(alpha=0.3)
    ax[1].legend(loc="lower right")
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)


def pooled(rows, feat_dir):
    X = []
    for cid in rows["clip_id"]:
        f = np.load(os.path.join(feat_dir, f"{cid}.npy")).astype(np.float32)
        X.append(np.concatenate([f.mean(0), f.max(0)]))
    return np.stack(X), rows["y"].astype(int).values


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifest", default="data/manifest.csv")
    ap.add_argument("--features", default="data/features/clip")
    ap.add_argument("--run", default="runs/activity")
    ap.add_argument("--epochs", type=int, default=80)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--hidden", type=int, default=256)
    ap.add_argument("--blocks", type=int, default=3)
    ap.add_argument("--patience", type=int, default=20)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--fixed-steps", type=int, default=0,
                    help="resample every clip to N time steps so clip length is no cue (e.g. 32)")
    ap.add_argument("--folder-test", action="store_true",
                    help="clips whose notes say folder:test form the test split")
    ap.add_argument("--val-frac", type=float, default=0.15)
    ap.add_argument("--test-frac", type=float, default=0.2,
                    help="share of unassigned groups sent to test (0 if a test split is given)")
    ap.add_argument("--device", default="auto")
    args = ap.parse_args()

    seed_all(args.seed)
    os.makedirs(args.run, exist_ok=True)
    finfo = json.load(open(os.path.join(args.features, "features_info.json")))
    max_len = int(round(WINDOW_SECONDS * finfo["fps"]))

    df = load_manifest(args.manifest)
    if args.folder_test and "notes" in df:
        df.loc[df["notes"] == "folder:test", "split"] = "test"
    df = assign_splits(df, seed=args.seed,
                       val_frac=args.val_frac, test_frac=args.test_frac)
    df.to_csv(os.path.join(args.run, "splits.csv"), index=False)
    tr, va, te = (df[df.split == s] for s in ("train", "val", "test"))
    print("clips per split / class:")
    print(df.pivot_table(index="label", columns="split", values="clip_id",
                         aggfunc="count", fill_value=0).to_string())
    leak = set(tr.match_id) & (set(va.match_id) | set(te.match_id)) - {""}
    if leak:
        print(f"WARNING: matches in both train and val/test: {sorted(leak)}")

    device = pick_device(args.device)
    fs = args.fixed_steps
    dl_tr = DataLoader(FeatureSequenceDataset(tr, args.features, max_len, True, fs),
                       batch_size=args.batch, shuffle=True, drop_last=len(tr) > args.batch)
    # same training clips without augmentation, for a fair train-vs-val learning curve
    dl_tr_eval = DataLoader(FeatureSequenceDataset(tr, args.features, max_len, False, fs), batch_size=64)
    dl_va = DataLoader(FeatureSequenceDataset(va, args.features, max_len, False, fs),
                       batch_size=64) if len(va) else None

    model = ActivityHead(finfo["dim"], len(CLASSES), args.hidden, args.blocks).to(device)
    counts = np.bincount(tr["y"].astype(int), minlength=len(CLASSES)).astype(float)
    active = counts > 0
    # Only classes present in train can be predicted. Absent classes get weight 0:
    # a large weight on them, combined with label smoothing, would push every
    # prediction toward classes that have no examples at all.
    model.class_mask.copy_(torch.from_numpy(active))
    w = np.zeros(len(CLASSES))
    w[active] = counts.sum() / counts[active] / active.sum()
    weights = torch.tensor(w, dtype=torch.float32, device=device)
    print("training classes:", [c for c, a in zip(CLASSES, active) if a],
          "| class weights:", np.round(w[active], 2).tolist())
    loss_fn = nn.CrossEntropyLoss(weight=weights, label_smoothing=0.1)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.05)
    sched = torch.optim.lr_scheduler.OneCycleLR(
        opt, max_lr=args.lr, total_steps=args.epochs * max(1, len(dl_tr)))

    meta = {"classes": CLASSES, "active_classes": [c for c, a in zip(CLASSES, active) if a],
            "fixed_steps": fs, "in_dim": finfo["dim"], "hidden": args.hidden,
            "n_blocks": args.blocks, "max_len": max_len, "features": finfo}
    best, best_ep, history = (-1.0, 1e9), -1, []
    for ep in range(1, args.epochs + 1):
        model.train()
        tot = 0.0
        for x, m, y in dl_tr:
            x, m, y = x.to(device), m.to(device), y.to(device)
            loss = loss_fn(model(x, m), y)
            opt.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            sched.step()
            tot += loss.item() * len(y)
        rec = {"epoch": ep, "train_loss": tot / len(tr)}
        yt, pt = predict(model, dl_tr_eval, device)
        rec["train_eval_acc"] = accuracy_score(yt, pt.argmax(1))
        rec["train_eval_loss"] = float(-np.log(pt[np.arange(len(yt)), yt] + 1e-9).mean())
        if dl_va:
            yv, pv = predict(model, dl_va, device)
            rec["val_acc"] = accuracy_score(yv, pv.argmax(1))
            rec["val_macro_f1"] = f1_score(yv, pv.argmax(1), average="macro",
                                           labels=sorted(set(yv) | set(pv.argmax(1))), zero_division=0)
            rec["val_loss"] = float(-np.log(pv[np.arange(len(yv)), yv] + 1e-9).mean())
            score = (rec["val_macro_f1"], -rec["val_loss"])
        else:
            score = (ep, 0.0)  # no val set: keep the last epoch
        history.append(rec)
        if score > best:
            best, best_ep = score, ep
            save_checkpoint(os.path.join(args.run, "best.pt"), model, {**meta, "epoch": ep})
        if ep % 5 == 0 or ep == 1:
            print({k: round(v, 4) if isinstance(v, float) else v for k, v in rec.items()})
        if ep - best_ep >= args.patience:
            print(f"early stop at epoch {ep}")
            break
    json.dump(history, open(os.path.join(args.run, "history.json"), "w"), indent=1)
    plot_curves(history, best_ep, os.path.join(args.run, "learning_curves.png"))
    print(f"best epoch {best_ep} -> {args.run}/best.pt")

    # Baseline for the report: logistic regression on mean+max pooled features.
    Xtr, ytr = pooled(tr, args.features)
    base = {}
    if len(set(ytr)) > 1:
        clf = LogisticRegression(max_iter=2000, class_weight="balanced").fit(Xtr, ytr)
        for name, part in (("val", va), ("test", te)):
            if len(part):
                X, y = pooled(part, args.features)
                p = clf.predict(X)
                base[name] = {"acc": accuracy_score(y, p),
                              "macro_f1": f1_score(y, p, average="macro",
                                                   labels=sorted(set(y) | set(p)),
                                                   zero_division=0)}
    json.dump(base, open(os.path.join(args.run, "baseline.json"), "w"), indent=2)
    print("pooled-feature logistic-regression baseline:", base)


if __name__ == "__main__":
    main()
