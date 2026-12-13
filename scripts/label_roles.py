#!/usr/bin/env python3
"""Quick keyboard labelling of Task 2 role crops (fills true_role in labels_*.csv).

  python scripts/label_roles.py ~/task2/out_geometry/labels

A window shows each person (boxed in red) with the predicted role. Press:
  Enter / Space = prediction is correct
  s = striker   n = non-striker   u = umpire   k = wicketkeeper   o = other
  x = unsure (skip)   b = back one   q = save and quit
Answers are saved to the CSVs after every key press; re-running resumes where you stopped.
If no window can be opened (no display), it falls back to opening each image in Windows
and asking for the letter in the terminal.
"""
import glob
import os
import subprocess
import sys

import cv2
import pandas as pd

KEYS = {"s": "striker", "n": "non_striker", "u": "umpire", "k": "wicketkeeper", "o": "other"}


def load(folder):
    items = []
    for p in sorted(glob.glob(os.path.join(folder, "labels_*.csv"))):
        if os.path.getsize(p) == 0:
            continue
        df = pd.read_csv(p, dtype=str).fillna("")
        for c in ("true_role", "pred_sub_role"):
            if c not in df:
                df[c] = ""
        items.append((p, df))
    return items


def save(items):
    for p, df in items:
        df.to_csv(p, index=False)


def banner(img, lines):
    h = img.shape[0]
    s = h / 720
    y = int(30 * s)
    cv2.rectangle(img, (0, 0), (img.shape[1], int((14 + 32 * len(lines)) * s)), (0, 0, 0), -1)
    for ln in lines:
        cv2.putText(img, ln, (int(12 * s), y), cv2.FONT_HERSHEY_SIMPLEX, 0.75 * s, (255, 255, 255), 2, cv2.LINE_AA)
        y += int(32 * s)
    return img


def main():
    folder = os.path.expanduser(sys.argv[1] if len(sys.argv) > 1 else "~/task2/out_geometry/labels")
    items = load(folder)
    rows = [(i, j) for i, (_, df) in enumerate(items) for j in range(len(df))]
    if not rows:
        sys.exit(f"no labels_*.csv with rows in {folder}")
    gui = bool(os.environ.get("DISPLAY") or os.environ.get("WAYLAND_DISPLAY"))
    if gui:
        try:
            cv2.namedWindow("label", cv2.WINDOW_NORMAL)
            cv2.resizeWindow("label", 1280, 720)
        except cv2.error:
            gui = False
    if not gui:
        print("no display for a window - using Windows image viewer + terminal input")

    k = next((n for n, (i, j) in enumerate(rows) if not items[i][1].at[j, "true_role"]), len(rows))
    while k < len(rows):
        i, j = rows[k]
        df = items[i][1]
        r = df.loc[j]
        pred = r["pred_role"] + (f" ({r['pred_sub_role']})" if r.get("pred_sub_role") else "")
        done = sum(1 for a, b in rows if items[a][1].at[b, "true_role"])
        head = f"[{done}/{len(rows)} labelled]  {r['video']}  track #{r['track_id']}  predicted: {pred.upper()}"
        keys = "Enter=correct  s=striker n=non-striker u=umpire k=keeper o=other  x=skip b=back q=quit"
        img_path = os.path.join(folder, r["image"])
        if gui:
            img = cv2.imread(img_path)
            if img is None:
                k += 1
                continue
            cv2.imshow("label", banner(img, [head, keys]))
            key = cv2.waitKey(0) & 0xFF
            ch = "enter" if key in (13, 10, 32) else chr(key).lower()
        else:
            try:
                win = subprocess.run(["wslpath", "-w", img_path], capture_output=True, text=True).stdout.strip()
                subprocess.run(["explorer.exe", win or img_path])
            except FileNotFoundError:
                print("image:", img_path)
            ans = input(f"{head}\n{keys}\n> ").strip().lower()
            ch = "enter" if ans == "" else ans[:1]
        if ch == "q":
            break
        if ch == "b":
            k = max(0, k - 1)
            continue
        if ch == "enter":
            df.at[j, "true_role"] = r["pred_role"]
        elif ch in KEYS:
            df.at[j, "true_role"] = KEYS[ch]
        elif ch == "x":
            df.at[j, "true_role"] = ""
        else:
            continue          # unknown key: ask again
        save(items)
        k += 1
    save(items)
    if gui:
        cv2.destroyAllWindows()
    done = sum(1 for a, b in rows if items[a][1].at[b, "true_role"])
    print(f"saved: {done}/{len(rows)} tracks labelled in {folder}")


if __name__ == "__main__":
    main()
