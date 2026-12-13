#!/usr/bin/env python3
"""End-to-end 3D CNN baseline: fine-tune R(2+1)D-18 (Kinetics-400 pretrained,
torchvision) on the delivery clips, on the SAME split as the CLIP+TCN model.

  python scripts/train_video_cnn.py --manifest data/manifest_local.csv \
      --splits runs/all_classes/splits.csv --run runs/all_classes/r2plus1d

Pipeline:
  * every clip is decoded once and cached (data/video_cache): 32 frames spread
    evenly over the clip, resized to 171x128 (the model's native preprocessing)
  * training sample: 16 of those frames (random offset) + random 112x112 crop +
    random horizontal flip; evaluation: 16 evenly spaced frames, centre crop
  * only layer4 (23.5 M of 31.3 M weights) + the new head are trained by default, the
    pretrained block at a 10x lower learning rate; --train-layers "" trains the head
    only (frozen 3D-CNN features: safest with very few clips)
  * AdamW, mixed precision on GPU, class-weighted cross-entropy (absent classes
    masked, as in the TCN), early stopping on validation macro-F1
Writes <run>/best.pt, history.json, learning_curves.png and eval/ (metrics.json,
predictions.csv, confusion matrices) in the same format as eval_activity.py.
"""
from __future__ import annotations

import argparse
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, ".."))
sys.path.insert(0, HERE)
import cv2  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import torch  # noqa: E402
import torch.nn as nn  # noqa: E402
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score  # noqa: E402
from torch.utils.data import DataLoader, Dataset  # noqa: E402
from tqdm import tqdm  # noqa: E402

from src.cricket.activity_data import assign_splits, load_manifest  # noqa: E402
from src.cricket.backbones import pick_device  # noqa: E402
from src.cricket.config import CLASSES, COARSE_MAP  # noqa: E402

MEAN = np.array([0.43216, 0.394666, 0.37645], np.float32)   # Kinetics-400 statistics
STD = np.array([0.22803, 0.22145, 0.216989], np.float32)
CACHE_T, CACHE_W, CACHE_H = 32, 171, 128


def decode_clip(path: str) -> np.ndarray:
    """CACHE_T frames spread evenly over the clip, resized to CACHE_W x CACHE_H, RGB uint8."""
    cap = cv2.VideoCapture(path)
    frames = []
    while True:
        ok, f = cap.read()
        if not ok:
            break
        frames.append(cv2.resize(f, (CACHE_W, CACHE_H), interpolation=cv2.INTER_AREA))
    cap.release()
    if not frames:
        raise IOError(f"no frames decoded from {path}")
    idx = np.round(np.linspace(0, len(frames) - 1, CACHE_T)).astype(int)
    return np.stack([cv2.cvtColor(frames[i], cv2.COLOR_BGR2RGB) for i in idx])  # T,H,W,3


def cache_clip(path: str, cache_dir: str, clip_id: str) -> str:
    dst = os.path.join(cache_dir, f"{clip_id}.npy")
    if not os.path.exists(dst):
        np.save(dst, decode_clip(path))
    return dst


def eval_tensor(arr: np.ndarray, frames: int, crop: int) -> torch.Tensor:
    """Evaluation transform: evenly spaced frames, centre crop, Kinetics normalisation."""
    T, H, W, _ = arr.shape
    idx = np.round(np.linspace(0, T - 1, frames)).astype(int)
    y0, x0 = (H - crop) // 2, (W - crop) // 2
    x = (arr[idx, y0:y0 + crop, x0:x0 + crop].astype(np.float32) / 255.0 - MEAN) / STD
    return torch.from_numpy(np.ascontiguousarray(x)).permute(3, 0, 1, 2)


def load_cnn3d(ckpt: str, device):
    ck = torch.load(ckpt, map_location=device, weights_only=False)
    m = ck["meta"]
    model = build_model(len(m["classes"]), False, [s for s in m["train_layers"].split(",") if s])
    model.load_state_dict(ck["state_dict"])
    return model.to(device).eval(), m


class ClipDataset(Dataset):
    def __init__(self, rows, cache_dir, frames, crop, train):
        self.rows = rows.reset_index(drop=True)
        self.cache_dir, self.frames, self.crop, self.train = cache_dir, frames, crop, train

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, i):
        r = self.rows.iloc[i]
        a = np.load(os.path.join(self.cache_dir, f"{r['clip_id']}.npy"))  # T,H,W,3
        T, H, W, _ = a.shape
        if self.train:
            step = T / self.frames
            off = np.random.uniform(0, step)
            idx = np.minimum((off + step * np.arange(self.frames)).astype(int), T - 1)
            y0 = np.random.randint(0, H - self.crop + 1)
            x0 = np.random.randint(0, W - self.crop + 1)
        else:
            idx = np.round(np.linspace(0, T - 1, self.frames)).astype(int)
            y0, x0 = (H - self.crop) // 2, (W - self.crop) // 2
        x = a[idx, y0:y0 + self.crop, x0:x0 + self.crop].astype(np.float32) / 255.0
        if self.train and np.random.rand() < 0.5:
            x = x[:, :, ::-1]
        x = (x - MEAN) / STD
        x = torch.from_numpy(np.ascontiguousarray(x)).permute(3, 0, 1, 2)  # C,T,H,W
        return x, int(r["y"])


def build_model(n_classes, pretrained, train_layers, dropout=0.5):
    from torchvision.models.video import R2Plus1D_18_Weights, r2plus1d_18
    m = r2plus1d_18(weights=R2Plus1D_18_Weights.KINETICS400_V1 if pretrained else None)
    m.fc = nn.Sequential(nn.Dropout(dropout), nn.Linear(m.fc.in_features, n_classes))
    for name, p in m.named_parameters():
        p.requires_grad = name.startswith("fc") or any(name.startswith(l) for l in train_layers)
    m.register_buffer("class_mask", torch.ones(n_classes, dtype=torch.bool))
    return m


def logits_of(m, x):
    return m(x).masked_fill(~m.class_mask, -1e4)


@torch.no_grad()
def predict(m, loader, device):
    m.eval()
    ys, ps = [], []
    for x, y in loader:
        with torch.autocast("cuda", dtype=torch.float16, enabled=device.type == "cuda"):
            ps.append(torch.softmax(logits_of(m, x.to(device)).float(), -1).cpu())
        ys.append(y)
    return torch.cat(ys).numpy(), torch.cat(ps).numpy()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifest", required=True, help="one or more manifests, comma-separated")
    ap.add_argument("--splits", default=None,
                    help="splits.csv of a CLIP+TCN run, to train/test on the identical split")
    ap.add_argument("--run", default="runs/r2plus1d")
    ap.add_argument("--cache", default="data/video_cache")
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--lr", type=float, default=1e-3, help="head learning rate (backbone: lr/10)")
    ap.add_argument("--frames", type=int, default=16)
    ap.add_argument("--crop", type=int, default=112)
    ap.add_argument("--train-layers", default="layer4",
                    help='comma list of blocks to fine-tune, e.g. "layer3,layer4"; "" = head only')
    ap.add_argument("--patience", type=int, default=8)
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--device", default="auto")
    ap.add_argument("--no-pretrained", action="store_true", help="offline smoke test only")
    args = ap.parse_args()

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    os.makedirs(args.run, exist_ok=True)
    os.makedirs(args.cache, exist_ok=True)
    device = pick_device(args.device)
    print(f"device: {device}")

    df = load_manifest(args.manifest)
    if args.splits:
        sp = pd.read_csv(args.splits, dtype=str).fillna("")[["clip_id", "split"]]
        df = df.drop(columns=["split"]).merge(sp, on="clip_id", how="inner")
        print(f"using the split from {args.splits}")
    else:
        df = assign_splits(df, seed=args.seed)
    df.to_csv(os.path.join(args.run, "splits.csv"), index=False)
    tr, va, te = (df[df.split == s] for s in ("train", "val", "test"))
    print(df.pivot_table(index="label", columns="split", values="clip_id",
                         aggfunc="count", fill_value=0).to_string())

    for _, r in tqdm(df.iterrows(), total=len(df), desc="caching clips (once)"):
        cache_clip(r["path"], args.cache, r["clip_id"])

    mk = lambda rows, train: DataLoader(  # noqa: E731
        ClipDataset(rows, args.cache, args.frames, args.crop, train),
        batch_size=args.batch, shuffle=train, num_workers=args.workers,
        drop_last=train and len(rows) > args.batch, pin_memory=device.type == "cuda")
    dl_tr, dl_tr_eval, dl_va = mk(tr, True), mk(tr, False), (mk(va, False) if len(va) else None)

    model = build_model(len(CLASSES), not args.no_pretrained,
                        [s for s in args.train_layers.split(",") if s]).to(device)
    counts = np.bincount(tr["y"].astype(int), minlength=len(CLASSES)).astype(float)
    active = counts > 0
    model.class_mask.copy_(torch.from_numpy(active))
    w = np.zeros(len(CLASSES))
    w[active] = counts.sum() / counts[active] / active.sum()
    loss_fn = nn.CrossEntropyLoss(weight=torch.tensor(w, dtype=torch.float32, device=device),
                                  label_smoothing=0.1)
    params = [p for p in model.parameters() if p.requires_grad]
    print(f"trainable parameters: {sum(p.numel() for p in params):,} of "
          f"{sum(p.numel() for p in model.parameters()):,}")
    head = [p for n, p in model.named_parameters() if p.requires_grad and n.startswith("fc")]
    body = [p for n, p in model.named_parameters() if p.requires_grad and not n.startswith("fc")]
    groups = [{"params": head, "lr": args.lr}] + ([{"params": body, "lr": args.lr / 10}] if body else [])
    opt = torch.optim.AdamW(groups, weight_decay=0.05)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.epochs)
    scaler = torch.amp.GradScaler("cuda", enabled=device.type == "cuda")

    meta = {"arch": "r2plus1d_18", "classes": CLASSES,
            "active_classes": [c for c, a in zip(CLASSES, active) if a],
            "frames": args.frames, "crop": args.crop, "train_layers": args.train_layers}
    history, best, best_ep = [], (-1.0, -1e9), 0
    for ep in range(1, args.epochs + 1):
        model.train()
        tot = 0.0
        for x, y in dl_tr:
            x, y = x.to(device, non_blocking=True), y.to(device)
            with torch.autocast("cuda", dtype=torch.float16, enabled=device.type == "cuda"):
                loss = loss_fn(logits_of(model, x).float(), y)
            opt.zero_grad()
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()
            tot += loss.item() * len(y)
        sched.step()
        yt, pt = predict(model, dl_tr_eval, device)
        rec = {"epoch": ep, "train_loss": tot / len(tr),
               "train_eval_acc": accuracy_score(yt, pt.argmax(1)),
               "train_eval_loss": float(-np.log(pt[np.arange(len(yt)), yt] + 1e-9).mean())}
        if dl_va:
            yv, pv = predict(model, dl_va, device)
            rec["val_acc"] = accuracy_score(yv, pv.argmax(1))
            rec["val_macro_f1"] = f1_score(yv, pv.argmax(1), average="macro",
                                           labels=sorted(set(yv) | set(pv.argmax(1))), zero_division=0)
            rec["val_loss"] = float(-np.log(pv[np.arange(len(yv)), yv] + 1e-9).mean())
            score = (rec["val_macro_f1"], -rec["val_loss"])
        else:
            score = (ep, 0.0)
        history.append(rec)
        print({k: round(v, 4) if isinstance(v, float) else v for k, v in rec.items()})
        if score > best:
            best, best_ep = score, ep
            torch.save({"state_dict": model.state_dict(), "meta": {**meta, "epoch": ep}},
                       os.path.join(args.run, "best.pt"))
        if ep - best_ep >= args.patience:
            print(f"early stop at epoch {ep}")
            break
    json.dump(history, open(os.path.join(args.run, "history.json"), "w"), indent=1)
    from train_activity import plot_curves
    plot_curves(history, best_ep, os.path.join(args.run, "learning_curves.png"))
    print(f"best epoch {best_ep} -> {args.run}/best.pt")

    # ---- test evaluation (same files/format as eval_activity.py) -------------------
    if not len(te):
        print("no test clips")
        return
    from eval_activity import block, plot_cm
    model.load_state_dict(torch.load(os.path.join(args.run, "best.pt"), map_location=device,
                                     weights_only=False)["state_dict"])
    yt, pt = predict(model, mk(te, False), device)
    y_true = [CLASSES[i] for i in yt]
    y_pred = [CLASSES[i] for i in pt.argmax(1)]
    out = os.path.join(args.run, "eval")
    os.makedirs(out, exist_ok=True)
    pred = te[["clip_id", "label", "match_id"]].copy()
    pred["pred"], pred["conf"] = y_pred, pt.max(1).round(4)
    for i, c in enumerate(CLASSES):
        pred[f"p_{c}"] = pt[:, i].round(4)
    pred.to_csv(os.path.join(out, "predictions.csv"), index=False)
    yt_c, yp_c = [COARSE_MAP[c] for c in y_true], [COARSE_MAP[c] for c in y_pred]
    metrics = {"model": "r2plus1d_18", "split": "test", "checkpoint_epoch": best_ep,
               "fine": block(y_true, y_pred, CLASSES),
               "coarse_boundary_merged": block(yt_c, yp_c, list(dict.fromkeys(COARSE_MAP.values())))}
    json.dump(metrics, open(os.path.join(out, "metrics.json"), "w"), indent=2)
    present = [c for c in CLASSES if c in set(y_true) | set(y_pred)]
    plot_cm(confusion_matrix(y_true, y_pred, labels=present), present,
            f"R(2+1)D-18 (test, n={len(te)})", os.path.join(out, "confusion_matrix.png"))
    f = metrics["fine"]
    print(f"\nR(2+1)D-18 test: accuracy {f['accuracy']:.3f}  macro-F1 {f['macro_f1']:.3f}  (n={f['n']})")
    if args.splits:  # side-by-side with the CLIP+TCN run that produced the split
        tcn = os.path.join(os.path.dirname(os.path.abspath(args.splits)), "eval", "metrics.json")
        if os.path.exists(tcn):
            t = json.load(open(tcn))["fine"]
            print(f"CLIP+TCN   test: accuracy {t['accuracy']:.3f}  macro-F1 {t['macro_f1']:.3f}  (n={t['n']})")


if __name__ == "__main__":
    main()
