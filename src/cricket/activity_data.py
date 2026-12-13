"""Clip manifest, train/val/test splitting and the feature-sequence dataset."""
from __future__ import annotations

import os

import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset

from .config import CLASSES, label_to_index


def load_manifest(path: str) -> pd.DataFrame:
    """path may be several manifests separated by commas (e.g. own clips + Kaggle)."""
    df = pd.concat([pd.read_csv(p.strip(), dtype=str) for p in path.split(",")],
                   ignore_index=True).fillna("")
    if df["clip_id"].duplicated().any():
        raise ValueError(f"duplicate clip_id across manifests: {df[df.clip_id.duplicated()].clip_id.tolist()[:5]}")
    df["y"] = df["label"].map(label_to_index)
    return df


def assign_splits(df: pd.DataFrame, seed: int = 0, val_frac: float = 0.15,
                  test_frac: float = 0.2) -> pd.DataFrame:
    """Fill empty 'split' cells, keeping every match inside a single split.

    Splitting by match (not by clip) stops the model from being tested on the
    same ground, kit, broadcast graphics and lighting it was trained on.
    Rows that already have a split are left untouched.
    """
    df = df.copy()
    todo = df["split"] == ""
    if not todo.any():
        return df
    rng = np.random.default_rng(seed)
    groups = df.loc[todo, "match_id"].replace("", np.nan)
    # Clips without a match id become their own group.
    groups = groups.fillna(df.loc[todo, "clip_id"].radd("clip:"))
    uniq = np.array(groups.unique(), dtype=object)
    rng.shuffle(uniq)
    # Greedy fill: try to keep class balance close to the global one.
    target = {"test": test_frac, "val": val_frac}
    counts = {"train": np.zeros(len(CLASSES)), "val": np.zeros(len(CLASSES)),
              "test": np.zeros(len(CLASSES))}
    total = np.bincount(df.loc[todo, "y"], minlength=len(CLASSES)).astype(float)
    assign = {}
    for g in uniq:
        ys = np.bincount(df.loc[todo][groups == g]["y"], minlength=len(CLASSES))
        best, best_gap = "train", 0.0
        for s in ("test", "val"):
            want = total * target[s] - counts[s]
            gap = float((np.minimum(want, ys)).clip(min=0).sum())
            if gap > best_gap:
                best, best_gap = s, gap
        assign[g] = best
        counts[best] += ys
    df.loc[todo, "split"] = groups.map(assign).values
    return df


class FeatureSequenceDataset(Dataset):
    """Loads [T, D] feature arrays and returns fixed-length padded windows."""

    def __init__(self, rows: pd.DataFrame, feat_dir: str, max_len: int, train: bool,
                 fixed_steps: int = 0):
        self.rows = rows.reset_index(drop=True)
        self.fixed_steps = fixed_steps
        self.feat_dir = feat_dir
        self.max_len = max_len
        self.train = train
        self.cache = {cid: np.load(os.path.join(feat_dir, f"{cid}.npy"))
                      for cid in self.rows["clip_id"]}

    def __len__(self):
        return len(self.rows)

    def _augment(self, f: np.ndarray, rng) -> np.ndarray:
        T = len(f)
        # 1) speed jitter (resample the time axis)
        speed = rng.uniform(0.8, 1.25)
        n = max(2, int(round(T / speed)))
        f = f[np.clip(np.round(np.linspace(0, T - 1, n)).astype(int), 0, T - 1)]
        # 2) random crop keeping >= 50% of the delivery (stream-mode inference
        #    sees ~6 s windows, so the model must cope with partial deliveries)
        T = len(f)
        if rng.random() < 0.6 and T > 4:
            L = max(2, int(rng.uniform(0.5, 1.0) * T))
            s = rng.integers(0, T - L + 1)
            f = f[s:s + L]
        # 3) feature noise + whole-step dropout
        f = f + rng.normal(0, 0.01, f.shape).astype(np.float32)
        drop = rng.random(len(f)) < 0.1
        f[drop] = 0
        return f

    def __getitem__(self, i):
        r = self.rows.iloc[i]
        f = self.cache[r["clip_id"]].astype(np.float32)
        if self.train:
            f = self._augment(f, np.random.default_rng())
        return to_window(f, self.max_len, self.fixed_steps) + (int(r["y"]),)


def to_window(f: np.ndarray, max_len: int, fixed_steps: int = 0):
    """Uniformly subsample to max_len if longer; right-pad + mask otherwise.

    fixed_steps > 0: resample EVERY clip to exactly that many steps (short clips
    repeat frames, long ones skip), no padding - the model then cannot use clip
    length as a cue."""
    T, D = f.shape
    if fixed_steps > 0:
        idx = np.round(np.linspace(0, T - 1, fixed_steps)).astype(int)
        return (torch.from_numpy(np.ascontiguousarray(f[idx], dtype=np.float32)),
                torch.ones(fixed_steps, dtype=torch.bool))
    if T > max_len:
        f = f[np.round(np.linspace(0, T - 1, max_len)).astype(int)]
        T = max_len
    x = np.zeros((max_len, D), np.float32)
    x[:T] = f
    mask = np.zeros(max_len, bool)
    mask[:T] = True
    return torch.from_numpy(x), torch.from_numpy(mask)
