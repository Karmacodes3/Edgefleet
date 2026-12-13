#!/usr/bin/env python3
"""K-fold cross-validation by match group: is the test score stable, or a lucky split?

  python scripts/cv_activity.py --manifest data/manifest_local.csv \
      --features data/features/clip --folds 5 --out runs/cv

Each fold: one group-fold is the test set, the next one validation, the rest train.
Groups are match_id (a clip and its mirror / one compilation / one match always stay
together) and folds are stratified by class. Every fold is trained and evaluated
with the normal train_activity.py / eval_activity.py, then the results are
summarised as mean +- std in <out>/cv_summary.json and cv_summary.csv.
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from sklearn.model_selection import StratifiedGroupKFold  # noqa: E402

from src.cricket.activity_data import load_manifest  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifest", required=True, help="one or more manifests, comma-separated")
    ap.add_argument("--features", required=True)
    ap.add_argument("--out", default="runs/cv")
    ap.add_argument("--folds", type=int, default=5)
    ap.add_argument("--epochs", type=int, default=80)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--fixed-steps", type=int, default=0)
    ap.add_argument("--device", default="auto")
    args = ap.parse_args()

    df = load_manifest(args.manifest)
    groups = df["match_id"].where(df["match_id"] != "", "clip:" + df["clip_id"])
    per_class = df.assign(g=groups).groupby("label")["g"].nunique()
    print("distinct groups per class:", per_class.to_dict())
    thin = per_class[per_class < args.folds]
    if len(thin):
        print(f"WARNING: {list(thin.index)} have fewer groups than folds - "
              "some test folds will not contain them")

    k = args.folds
    sgkf = StratifiedGroupKFold(n_splits=k, shuffle=True, random_state=args.seed)
    fold_of = np.empty(len(df), int)
    for i, (_, te) in enumerate(sgkf.split(df, df["y"], groups)):
        fold_of[te] = i

    os.makedirs(args.out, exist_ok=True)
    rows = []
    for i in range(k):
        run = os.path.join(args.out, f"fold_{i}")
        os.makedirs(run, exist_ok=True)
        split = np.where(fold_of == i, "test", np.where(fold_of == (i + 1) % k, "val", "train"))
        man = os.path.join(run, "manifest.csv")
        df.assign(split=split).drop(columns=["y"]).to_csv(man, index=False)
        print(f"\n=== fold {i + 1}/{k}: train {int((split == 'train').sum())}, "
              f"val {int((split == 'val').sum())}, test {int((split == 'test').sum())} clips ===")
        subprocess.run([sys.executable, os.path.join(HERE, "train_activity.py"), "--manifest", man,
                        "--features", args.features, "--run", run, "--epochs", str(args.epochs),
                        "--seed", str(args.seed), "--device", args.device,
                        "--fixed-steps", str(args.fixed_steps)], check=True,
                       stdout=subprocess.DEVNULL)
        subprocess.run([sys.executable, os.path.join(HERE, "eval_activity.py"), "--run", run,
                        "--features", args.features], check=True, stdout=subprocess.DEVNULL)
        m = json.load(open(os.path.join(run, "eval", "metrics.json")))["fine"]
        base = json.load(open(os.path.join(run, "baseline.json"))).get("test", {})
        row = {"fold": i, "n_test": m["n"], "accuracy": m["accuracy"], "macro_f1": m["macro_f1"],
               "baseline_accuracy": base.get("acc"), "baseline_macro_f1": base.get("macro_f1")}
        for c, r in m["per_class"].items():
            if isinstance(r, dict) and c not in ("macro avg", "weighted avg", "micro avg"):
                row[f"f1_{c}"] = r["f1-score"]
        rows.append(row)
        print(f"fold {i}: accuracy {m['accuracy']:.3f}  macro-F1 {m['macro_f1']:.3f}"
              f"   (baseline acc {base.get('acc', float('nan')):.3f})")

    res = pd.DataFrame(rows)
    res.to_csv(os.path.join(args.out, "cv_summary.csv"), index=False)
    summary = {c: {"mean": float(res[c].mean()), "std": float(res[c].std(ddof=0)),
                   "min": float(res[c].min()), "max": float(res[c].max())}
               for c in res.columns if c not in ("fold", "n_test") and res[c].notna().any()}
    json.dump({"folds": k, "per_fold": rows, "summary": summary},
              open(os.path.join(args.out, "cv_summary.json"), "w"), indent=2)
    print(f"\n=== {k}-fold cross-validation (grouped by match) ===")
    for c, s in summary.items():
        print(f"  {c:20s} {s['mean']:.3f} +- {s['std']:.3f}   (min {s['min']:.3f}, max {s['max']:.3f})")
    print(f"-> {args.out}/cv_summary.json")


if __name__ == "__main__":
    main()
