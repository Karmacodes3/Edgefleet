#!/usr/bin/env python3
"""Fine-tune a YOLO detector on a cricket role dataset (e.g. from Roboflow Universe,
exported in "YOLOv11" / "YOLOv8" format) for use as `track_players.py --role-weights`.

  python scripts/train_role_detector.py            # finds ../datasets/roboflow_roles itself

--data is the unzipped Roboflow folder (contains data.yaml + train/ valid/ [test/]). If not
given, these are searched (first hit wins): <repo>/../datasets/roboflow_roles,
<repo>/datasets/roboflow_roles, ~/task2/roboflow_roles. data.yaml may sit in a subfolder
(some zips unpack into one), and Windows paths (C:\\Users\\...) are accepted.
Roboflow's data.yaml often has relative paths like ../train/images that break depending
on where you run from, so a fixed copy (absolute paths) is written next to the run.
Writes <out>/train/weights/best.pt (default <repo>/runs/role_detector) and
<out>/role_detector_metrics.json. track_players.py --role-weights auto uses that file.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import yaml

REPO = Path(__file__).resolve().parents[1]
DATA_CANDIDATES = [REPO.parent / "datasets" / "roboflow_roles", REPO / "datasets" / "roboflow_roles",
                   Path.home() / "task2" / "roboflow_roles"]


def to_unix(p: str) -> Path:
    """C:\\Users\\x or C:/Users/x -> /mnt/c/Users/x (WSL); other paths unchanged."""
    p = p.strip().strip('"')
    if len(p) > 2 and p[1] == ":" and p[0].isalpha() and not Path(p).exists():
        p = f"/mnt/{p[0].lower()}{p[2:]}".replace("\\", "/")
    return Path(p).expanduser()


def find_dataset(arg: str | None) -> Path:
    cands = [to_unix(arg)] if arg else DATA_CANDIDATES
    for c in cands:
        if (c / "data.yaml").is_file():
            return c.resolve()
        if c.is_dir():   # zip unpacked into a subfolder
            hits = sorted(c.glob("*/data.yaml")) + sorted(c.glob("*/*/data.yaml"))
            if hits:
                return hits[0].parent.resolve()
    raise SystemExit("no Roboflow dataset (data.yaml) found in:\n  " + "\n  ".join(map(str, cands)) +
                     "\nunzip the YOLOv11 export there, or pass --data <folder>")


def fixed_yaml(root: Path, out: Path) -> Path:
    cfg = yaml.safe_load(open(root / "data.yaml"))
    for split, cands in {"train": ["train"], "val": ["valid", "val"], "test": ["test"]}.items():
        for c in cands:
            if (root / c / "images").is_dir():
                cfg[split] = str((root / c / "images").resolve())
                break
        else:
            cfg.pop(split, None)
    if "val" not in cfg:               # no validation split exported: use train (warned)
        print("WARNING: no valid/ split found - validating on train (metrics will be optimistic)")
        cfg["val"] = cfg["train"]
    cfg.pop("path", None)
    names = cfg["names"] if isinstance(cfg["names"], list) else list(cfg["names"].values())
    print("classes:", names)
    out.mkdir(parents=True, exist_ok=True)
    p = out / "data_fixed.yaml"
    yaml.safe_dump(cfg, open(p, "w"))
    return p


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default=None, help="unzipped Roboflow folder (default: searched, see top)")
    ap.add_argument("--out", default=str(REPO / "runs" / "role_detector"))
    ap.add_argument("--model", default="yolo11s.pt", help="start from COCO weights")
    ap.add_argument("--epochs", type=int, default=60)
    ap.add_argument("--imgsz", type=int, default=640)
    ap.add_argument("--batch", type=int, default=8, help="8 fits a 4 GB GPU at 640 px")
    ap.add_argument("--device", default=None)
    a = ap.parse_args()

    from ultralytics import YOLO
    out = to_unix(a.out).resolve()
    root = find_dataset(a.data)
    print("dataset:", root)
    data = fixed_yaml(root, out)
    model = YOLO(a.model)
    model.train(data=str(data), epochs=a.epochs, imgsz=a.imgsz, batch=a.batch, device=a.device,
                project=str(out), name="train", exist_ok=True, patience=15, workers=2,
                fliplr=0.5, mosaic=1.0, close_mosaic=10, plots=True)
    best = out / "train" / "weights" / "best.pt"
    res = {"weights": str(best)}
    cfg = yaml.safe_load(open(data))
    for split in ("val", "test"):
        if split in cfg and (split == "val" or cfg[split] != cfg["train"]):
            m = YOLO(str(best)).val(data=str(data), split=split, imgsz=a.imgsz, batch=a.batch,
                                    device=a.device, project=str(out), name=f"eval_{split}",
                                    exist_ok=True, verbose=False)
            names = m.names
            res[split] = {"mAP50": round(float(m.box.map50), 4), "mAP50_95": round(float(m.box.map), 4),
                          "per_class_mAP50_95": {names[int(c)]: round(float(v), 4)
                                                 for c, v in zip(m.box.ap_class_index, m.box.maps[m.box.ap_class_index])}}
            print(f"{split}: mAP50 {res[split]['mAP50']:.3f}  mAP50-95 {res[split]['mAP50_95']:.3f}")
    json.dump(res, open(out / "role_detector_metrics.json", "w"), indent=2)
    print(f"\nrole detector: {best}\nuse it with: python scripts/track_players.py --video clip.mp4 "
          f"--role-weights auto" + ("" if out == REPO / "runs" / "role_detector" else f"  (or {best})"))


if __name__ == "__main__":
    main()
