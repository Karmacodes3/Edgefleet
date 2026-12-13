# EdgeFleet.AI – Cricket Activity Tagging

One pipeline that takes broadcast cricket footage and produces processed MP4s with:

* **Task 1 – delivery outcome** (wide, four, six, normal; leg bye not trained, see below):
  frozen CLIP ViT-B/32 features + a temporal convolutional network, compared with a fine-tuned
  R(2+1)D-18 3D CNN and combined in a temperature-calibrated ensemble.
* **Task 2 – players**: YOLO11s person detection + ByteTrack IDs, and roles (striker, non-striker,
  umpire, wicketkeeper, other) from the broadcast camera layout, kit colour and camera-compensated motion.
* Per-frame annotations (CSV + JSON) with detector, role and class confidences.

The full method, decisions, results and limitations are in the technical report:
**[docs/technical_report.pdf](docs/technical_report.pdf)**.

## Results

| Task | Measure | Result |
|---|---|---|
| 1 | 5-fold cross-validation, grouped by match (586 clips) | **92.5 ± 2.9 %** accuracy, macro-F1 0.920 |
| 1 | Held-out test split, 130 clips: TCN / 3D CNN / ensemble | 84.6 % / 81.5 % / **87.7 %** |
| 1 | 12 external broadcast clips (never used in training) | **10 / 12** |
| 1 | Pooled-feature logistic-regression baseline (CV) | 87.9 ± 4.1 % |
| 2 | Role accuracy, 127 hand-labelled people in 12 clips | **87.4 %**, macro-F1 0.85 |
| 2 | Fine-tuned YOLO role detector alone (Roboflow data) | 59.1 % (rules kept as the method) |

All metrics, confusion matrices, learning curves, splits and logs are in [`results/`](results/).

## What is where (brief → repository)

| Requirement | Location |
|---|---|
| Source code: detection, tracking, activity classification, inference | `src/cricket/`, `scripts/` |
| One processed video per scenario (wide, four, six, normal) | [`samples/videos/`](samples/videos/) |
| Sample per-frame annotation files (CSV / JSON) | [`samples/annotations/`](samples/annotations/) |
| Trained weights | `runs/final_v4/best.pt`, `runs/final_v4/ensemble/ensemble.json`, `runs/role_detector/train/weights/best.pt`; 3D CNN weights in the GitHub Release (see below) |
| Train / validation / test assignment | `results/task1/splits.csv` (grouped by match) |
| Evaluation results and metrics | `results/task1/`, `results/task2/` |
| Dataset sources, preparation and annotation | [`docs/DATA.md`](docs/DATA.md) |
| Technical report | [`docs/technical_report.pdf`](docs/technical_report.pdf) |

Leg bye: no usable labelled leg-bye footage was found, so the class is masked (never
predicted) and has no sample video. The report explains the options considered.

## Quick start for reviewers (one command)

```bash
git clone https://github.com/Karmacodes3/Edgefleet.git && cd Edgefleet
sudo apt install -y ffmpeg git python3-venv      # Ubuntu / WSL
./run_demo.sh                                    # or: ./run_demo.sh path/to/your_clips/
```

`run_demo.sh` creates a virtual env and installs `requirements.txt` (first run only),
downloads the 12 public broadcast test clips (from
[nandeeshib/Multimodal-Action-Recognition-on-Cricket-Dataset](https://github.com/nandeeshib/Multimodal-Action-Recognition-on-Cricket-Dataset),
never used for training), runs Task 1 + Task 2 on each clip and prints the clip verdicts.
Results go to `demo_outputs/`: `<clip>_full.mp4` (role boxes `#id ROLE conf`, outcome panel,
live class probabilities, event banner), `<clip>_players.csv` (one row per person per frame),
`<clip>_frames.csv` (one row per frame) and `<clip>_full.json`.

* Uses the GPU when available; on CPU expect about 1–3 minutes per clip.
* CLIP, YOLO11s and Kinetics weights download automatically. The 3D CNN weights (~125 MB) are
  fetched from this repository's Release on first use; if that fails, the verdict falls back
  to the TCN alone, with a warning.
* Single clip, same thing by hand:

```bash
python scripts/track_players.py --video your_clip.mp4 --out outputs \
    --activity-ckpt runs/final_v4/best.pt --ensemble runs/final_v4/ensemble/ensemble.json
```

Retraining needs the training clips, which are not redistributed (broadcast copyright);
`docs/DATA.md` lists the sources and how they were prepared.

## Trained weights

| Model | File | Size | In repo |
|---|---|---|---|
| CLIP + TCN head (Task 1) | `runs/final_v4/best.pt` | small | yes |
| Ensemble temperatures and rule | `runs/final_v4/ensemble/ensemble.json` | tiny | yes |
| R(2+1)D-18 3D CNN (Task 1) | `runs/final_v4/r2plus1d/best.pt` | ~125 MB | Release `v1.0`, asset `r2plus1d_best.pt` (over GitHub's 100 MB file limit); downloaded automatically |
| YOLO11s role detector (Task 2 ablation) | `runs/role_detector/train/weights/best.pt` | 19 MB | yes |

## Reproducing everything

```bash
# Task 1: index class folders, features, TCN, evaluation, 5-fold CV, 3D CNN + ensemble, demo videos
./run_pipeline.sh --raw ../datasets --run runs/final_v4 --cv 5 --video-cnn --demo data/external_test

# Task 1 + 2 processed videos and annotations
for v in data/external_test/*.mp4; do
  python scripts/track_players.py --video "$v" --out outputs_task2 \
    --activity-ckpt runs/final_v4/best.pt --ensemble runs/final_v4/ensemble/ensemble.json \
    --export-labels outputs_task2/labels
done

# Task 2 evaluation: label the exported crops by keyboard, then score
python scripts/label_roles.py outputs_task2/labels
python scripts/eval_players.py --labels "outputs_task2/labels/labels_*.csv" \
    --json "outputs_task2/*_full.json" --out runs/task2_eval

# Optional role detector (Roboflow YOLOv11 export unzipped in ../datasets/roboflow_roles)
python scripts/train_role_detector.py
```

Tested on Windows 11 + WSL Ubuntu, Python 3.12, PyTorch 2.15 (CUDA), Ultralytics 8.4,
NVIDIA RTX 3050 Laptop (4 GB). The Task 1 pipeline takes about 55 minutes end to end;
Task 2 takes 15–30 s per clip.

## Setup

`./run_pipeline.sh` installs everything on its first run (Ubuntu / WSL):

* **System packages:** ffmpeg and python3-venv via `apt` (sudo asks for your password once).
* **Virtual env** at `~/.venvs/edgefleet`. It lives outside the repo, so OneDrive or `/mnt/c`
  never has to sync it.
* **PyTorch:** the CPU build, or the CUDA build if `nvidia-smi` sees a GPU.
* **Python packages:** everything in `requirements.txt`, plus `requirements-optional.txt`
  (mediapipe) on a best-effort basis.

Later runs skip installation unless the requirements change. `--skip-install` turns it
off, and `VENV=/other/path` puts the env elsewhere. Manual alternative:

```bash
python3 -m venv ~/.venvs/edgefleet && source ~/.venvs/edgefleet/bin/activate
pip install -r requirements.txt && sudo apt install -y ffmpeg
```

A GPU is used automatically. On WSL with an NVIDIA card, the script installs the CUDA
build of PyTorch and prints `device: GPU <name>` each run. WSL gets CUDA from the Windows
NVIDIA driver, so keep that driver updated and don't install a Linux driver inside WSL.
With a GPU, `--backbone clip-l` (CLIP ViT-L/14) gives stronger features at about 4× the
compute; feature extraction runs in half precision on the GPU.

## One-command run

Put videos in one folder per class (`wide`, `normal`, `leg_bye`, `four`, `six`). Name each
file `<match_id>__<anything>.mp4` so every match stays inside a single split.

```bash
./run_pipeline.sh --raw data/raw --kaggle data/kaggle_deliveries --sources data/sources.csv \
                  --demo data/demo --backbone clip --run runs/activity_clip
```

The script runs these steps, logging each one through `tee` to `logs/pipeline_<time>.log`:

1. Index the class folders (`find | sort | awk`) into a clip list.
2. Normalise the clips.
3. Import the Kaggle clips and download the YouTube clips listed in `sources.csv`
   (each of these is optional).
4. Extract features.
5. Train.
6. Evaluate on the held-out matches.
7. Render every video in `--demo` (`find | while read`).
8. Print a metrics summary.

Folders that already contain a train/test split also work:
`datasets/{train,test}/{wide_balls,legal_balls}/*.mp4`. Common folder names are mapped to
classes (`wide_balls`→wide, `legal_balls`→normal, `leg_byes`, `fours`, `sixes`, and so on).

* `--split-mode regroup` (default) ignores those folders and re-splits by clip group.
  A clip and its `_mirr` copy count as one group.
* `--split-mode folders` keeps your test folder as the test set and takes the validation
  set from train.

Either way, any group found in both the train and test folders is listed in
`data/leaky_groups.txt`.

```bash
./run_pipeline.sh --raw datasets --backbone clip --run runs/kaggle_wide
```

`set -o pipefail` makes a failing step stop the run even though its output is piped into
`tee`. Use `--skip-fetch` to reuse clips that were already prepared.

## Task 1 – Delivery-outcome classification

### Approach

```
clip ──► sample 5 fps ──► frozen CLIP ViT-B/32 on 3 crops ──► [T, 1536] features
          (full frame: umpire signal, crowd, boundary shots;
           centre crop: pitch / bowler / umpire;
           batting-end crop: crease, wide lines, striker, keeper at ~2x resolution)
                         ──► temporal head (3 dilated residual 1-D convs,
                             attention + max pooling) ──► 5-way softmax
```

* The backbone is frozen. Only the small temporal head (~1.3 M params) is trained,
  which is what a dataset of a few hundred clips can support.
* Training augmentations: speed jitter (0.8–1.25×), random crops keeping ≥50 % of
  the delivery, feature noise and step dropout. The loss is class-weighted and uses
  label smoothing.
* Train/val/test are split **by match**, so no match appears in more than one split.
* A logistic-regression model on pooled features is trained as a baseline for the report.
* Inference:
  * **clip mode** (one trimmed delivery): gives a clip-level verdict, and the event
    banner switches on once the live score for that class becomes convincing.
  * **stream mode** (untrimmed footage): uses 6 s causal windows, EMA smoothing and
    hysteresis thresholds to produce event segments with start and end times.

### 0. Mine clips from highlight compilations (fast way to get fours, sixes and so on)

```bash
python scripts/mine_compilation.py --url "<youtube url of a sixes compilation>" \
    --label six --out ../datasets/train --proto data/features/clip
```

The script splits the video into one clip per delivery. It finds each delivery by spotting
the camera behind the bowler: frames are compared with the CLIP features of clips you
already have, and the video is split at hard cuts. Clips are saved as
`<out>/six/<videoid>__NNN.mp4`, so one compilation stays in one split, along with a contact
sheet `<videoid>_contact.jpg`. **Review the sheet and delete wrong clips.**

Options:
* `--thr-margin 0.04` catches more deliveries.
* `--skip-replays` drops near-duplicate replays. It's off by default because different
  balls from the same camera can also look near-identical.

### 1. Collect clips

Add one row per delivery to `data/sources.csv` (see the header comments). The
source can be a YouTube URL or a local file. Labels are found with ESPNcricinfo
ball-by-ball commentary; see `docs/DATA.md`.

```bash
python scripts/fetch_clips.py --sources data/sources.csv      # -> data/clips/, data/manifest.csv
```

Optional: add the Kaggle wide/legal-ball clips (CC0); see `docs/DATA.md`.

```bash
python scripts/import_kaggle_deliveries.py --root data/kaggle_deliveries   # -> data/manifest_kaggle.csv
# then pass --manifest data/manifest.csv,data/manifest_kaggle.csv to the next two steps
```

### 2. Extract features

```bash
python scripts/extract_features.py --manifest data/manifest.csv --backbone clip
```

Ablation for the report (does the batting-end crop help?):

```bash
python scripts/extract_features.py --manifest ... --crops full,center --out data/features/clip_2crop
# train + eval on each feature folder with separate --run dirs and compare eval/metrics.json
```

### 3. Train and evaluate

```bash
python scripts/train_activity.py --manifest data/manifest.csv \
    --features data/features/clip --run runs/activity_clip
python scripts/eval_activity.py --run runs/activity_clip --features data/features/clip
```

`runs/activity_clip/` will then contain `best.pt`, `splits.csv`, `history.json`,
`baseline.json`, and `eval/` (metrics.json, predictions.csv, confusion matrices,
including one with four and six merged into "boundary" as the brief groups them).

### Overfitting checks

* Every training run saves `learning_curves.png`, showing train (measured without
  augmentation) vs validation loss and accuracy per epoch. The saved epoch is marked.
  * A training curve that keeps improving while validation stalls or worsens means overfitting.
  * Both curves staying poor means underfitting.
* `--cv 5` in `run_pipeline.sh`, or `scripts/cv_activity.py`, runs 5-fold cross-validation
  grouped by match. It reports mean ± std accuracy, macro-F1 and per-class F1, next to the
  logistic-regression baseline, in `<run>/cv/cv_summary.json`. This shows whether a test
  score is stable or comes from a lucky split.
* `--fixed-steps 32` resamples every clip to exactly 32 time steps, with no padding. Clip
  length then carries no information, which makes it a test of whether the model relies
  on duration. The setting is stored in the checkpoint, so inference applies it
  automatically.
* `--fps 10` samples twice as many frames, which matters for a fast ball. Features go to
  their own folder (`data/features/<backbone>_fps10`).

### 3D CNN comparison (R(2+1)D-18)

`--video-cnn` (or `scripts/train_video_cnn.py --splits <run>/splits.csv`) fine-tunes a
Kinetics-400-pretrained R(2+1)D-18 end to end on the **same** split as the CLIP+TCN model,
and prints both test scores side by side. Details:

* Clips are decoded once into `data/video_cache`.
* Each training sample is 16 frames with a 112×112 crop.
* Only `layer4` and the head are fine-tuned by default. `--train-layers ""` trains the head
  only.
* Training uses mixed precision on the GPU.
* Each run takes roughly 10–20 min on an RTX 3080 laptop GPU.

### Ensemble: TCN + 3D CNN

With `--video-cnn`, `scripts/ensemble.py` scores the validation and test clips with both
models. Each model is calibrated with temperature scaling, fitted on **validation only**.
It then reports on **test**:

* each model alone,
* max-confidence (raw and calibrated),
* the calibrated average.

The calibrated average is the final rule, fixed in advance so the test set never picks the
winner. Calibrating first matters: an over-fitted model is over-confident, and with raw
max-confidence it would win every disagreement. The demo verdicts then use the ensemble
(`infer_activity.py --ensemble <run>/ensemble/ensemble.json`).

### 4. Inference and processed video

```bash
python scripts/infer_activity.py --video data/clips/six/<id>.mp4 --ckpt runs/activity_clip/best.pt
python scripts/infer_activity.py --video full_over.mp4 --ckpt runs/activity_clip/best.pt --mode stream
```

Outputs in `outputs/`:

* `<name>_activity.mp4`: H.264 video with an event banner, live confidence bars and a
  colour-coded border while an event is active.
* `<name>_frames.csv`: one row per frame with the live label, confidence, class
  probabilities and current event.
* `<name>_annotations.json`: the clip verdict, an event list with start and end times,
  and per-frame records. The `players` field is filled in by Task 2.

## Task 1b – Rule-based geometry engine (explainable, fused with the model)

```
frame ─► shot-cut detector ─► end-on view?  (pitch strip found by colour + robust line fit)
            │ yes                                  │ no (follow / wide cameras)
            ▼                                      ▼
  ball tracker (YOLO @1280 + gating)        ball tracker + playing-area mask
  pitch edges ─► px/m + middle stump         (largest grass region, holes filled)
  striker pose (YOLO-pose | MediaPipe)        ─► ball inside → outside = BOUNDARY
  ─► where the ball reaches the batter:
       |lateral| > wide line, no contact  = WIDE
       hits legs/torso + deflects, no bat = LEG BYE
```

* **Wide:** the pitch is 3.05 m wide with the stumps on its centre line, so the
  detected pitch edges give metres-per-pixel at the batting crease. The ball's x
  where it reaches the striker's knees is converted to metres from middle stump.
  * Off-side wide line: 0.89 m (return crease 1.32 m minus 17 in).
  * Leg side: the protected-area marker at 0.305 m (current ODI/T20I rule).
    When the batter's handedness is unknown, 0.89 m is used on both sides.
  * Handedness is inferred from the stance (`--hand` overrides it).
* **Leg bye:** the distance from the ball to the striker's leg and torso keypoint
  segments, versus a hands + bat zone. Contact counts only if the trajectory
  deflects (angle > 30° or speed drop > 50 %), which removes 2-D overlaps where the
  ball passes in front of or behind the batter.
* **Boundary:** the ball is tracked inside the playing-area mask and then seen
  outside it, onto the boards or crowd. Exits through the frame border are ignored.
  Four vs six can't be told in 2-D, so with `--activity-ckpt` the learned model decides it.
* **Delivery priority:** wide > leg bye > boundary > normal, because extras that reach
  the rope are scored as extras.
* **Fusion:** confident rule decisions win. When the ball isn't tracked or the rules
  are unsure, the learned classifier's verdict is used and marked `model (rules inconclusive)`.

### Ball model (recommended: fine-tune YOLO on a cricket-ball dataset)

Stock COCO weights ("sports ball") rarely see a 4–8 px cricket ball. Export a
cricket ball dataset from Roboflow Universe in YOLO format, merge in a few hundred
frames from your own clips, then:

```bash
yolo detect train data=ball_data/data.yaml model=yolo11s.pt imgsz=1280 epochs=60 batch=8
cp runs/detect/train/weights/best.pt weights/cricket_ball.pt
```

`--ball-detector blob` is a no-training fallback (moving, white/red, small, round).

### Run

```bash
# optional: check or fix the pitch detection for a match
python scripts/calibrate_pitch.py --video clip.mp4 --auto --out calib/m1.json   # or click 4 points (omit --auto)

python scripts/infer_rules.py --video clip.mp4 --ball-weights weights/cricket_ball.pt \
    --pose yolo --activity-ckpt runs/activity_clip/best.pt          # --pose mediapipe also supported
```

This writes `outputs/<name>_rules.mp4`, showing the wide box, protected-area markers,
crease line, ball trail, arrival point with its distance from middle stump, striker
skeleton, field boundary and decision banner. It also writes `<name>_rules_frames.csv`
and `<name>_rules.json`, which hold every decision with its evidence.

### Known limitations (put these in the report)

* Wide geometry assumes the standard end-on telephoto view. A ball in the air is
  measured on the crease row, so a large lateral error can appear when the camera is
  low or zoomed wide. The batter moving across the crease (which changes the wide
  call under the Laws) is not modelled.
* 2-D contact can't separate pad from bat when they overlap; such cases default to
  "bat". Leg byes also need runs, which aren't checked. An LBW appeal or a dot ball
  off the pad looks the same, so fusion with the umpire-signal/learned model matters.
* Boundary detection needs the follow camera to show the ball reaching the edge.
  Broadcasts often cut away first, and then the learned model decides.

### Offline smoke test

`--backbone pix` (16×9 thumbnails) and `--no-pretrained` exercise every code path
without downloading weights. They are for debugging only.

## Task 2 – Player detection, tracking and role classification

Output categories (as in the brief): **striker, non-striker, umpire, wicketkeeper, other**
(other = fielders incl. the bowler, support staff, anyone else). Internally the bowler is
still identified – he is what has to be separated from the non-striker – and is kept as
`sub_role` (`bowler` / `fielder` / `unassigned`) in the CSV/JSON. Every detected person gets
a box, a tracking ID, a role and a role confidence (plus the detector confidence).

### Approach

1. **Detect + track.** YOLO11 person detector (COCO weights, `--det-weights`) + ByteTrack.
   On-screen graphics (score bars, player headshots) are filtered out and duplicate boxes merged.
   Shot cuts (colour-histogram + pixel-spike test) reset the tracker so IDs never jump across cuts.
2. **Find the end-on view.** Roles are only well defined in the standard bowler's-end camera.
   Each frame is tested structurally: at least one small, central person in the far half
   (batting end) and at least two larger people in the near half (bowler's end). The first
   run of ≥ 8 such frames in a shot is the **anchor window**. (Per-frame, because the
   broadcast camera pans and zooms within a single shot.)
3. **Assign roles inside the anchor window** (per track, from its median position, height,
   kit colour and camera-compensated motion):
   * **striker** – tallest central person at the far end;
   * **wicketkeeper** – smaller central person behind the striker;
   * **umpire** – central at the bowler's end, closest to the camera, and *not* wearing
     either team's kit;
   * **bowler vs non-striker** – (a) kit colour: the non-striker wears the striker's kit, the
     bowler the fielding side's kit (keeper / fielders), compared in Lab chroma so shadows
     matter less; (b) if both teams wear whites (Tests), motion after removing the camera's
     own pan/zoom (a similarity transform fitted to all tracks) – the bowler is running in;
     (c) otherwise lateral offset – the non-striker stands wide of the stumps;
   * **square-leg umpire** – any other person wearing the bowler's-end umpire's kit when
     that kit differs from both teams';
   * everyone else → **other** (sub_role fielder / bowler); people only seen outside the
     end-on view → **other** with low confidence (sub_role unassigned).
   Each role carries a confidence and a plain-language reason (saved in the JSON).
4. **Carry roles through the shot.** Roles follow the track IDs after the camera leaves the
   end-on view. When a role track is lost (occlusion, fast zoom) and a new track appears
   shortly after near the same spot with similar size and kit colour, it inherits the role
   (`re-linked to track #N` in the JSON).
5. Optional **role detector**: a second YOLO fine-tuned on role classes (e.g. a Roboflow
   Universe cricket dataset). The COCO person detector still finds and tracks everyone
   (so fielders the role dataset never labelled are kept); the role model only votes a class
   onto each tracked box by IoU. `--role-mode fused` (default) keeps geometry first and lets
   the detector fill roles geometry left open; `--role-mode detector` uses the detector's
   classes alone, for the ablation.

### Role detector (optional, Roboflow)

1. On Roboflow Universe pick a dataset with role classes (Batsman / Bowler / Umpire /
   Wicketkeeper [/ Fielder]) → *Download Dataset* → format **YOLOv11** (or YOLOv8) →
   *Download zip to computer*; unzip to e.g. `~/task2/roboflow_roles/`.
2. Train (about 10–30 min on a 4 GB GPU for under 1k images):
   ```bash
   python scripts/train_role_detector.py --data ~/task2/roboflow_roles --out ~/task2/runs/roles
   ```
   Writes `train/weights/best.pt`, training curves, and `role_detector_metrics.json`
   (mAP50, mAP50-95 per class on valid/test).
3. Ablation on the same clips – geometry vs detector vs fused:
   ```bash
   for mode in geometry detector fused; do
     extra=""; [[ $mode != geometry ]] && extra="--role-weights $HOME/task2/runs/roles/train/weights/best.pt --role-mode $mode"
     for v in data/external_test/*.mp4; do
       python scripts/track_players.py --video "$v" --out ~/task2/out_$mode --export-labels ~/task2/out_$mode/labels $extra
     done
   done
   ```
   Track IDs are identical in all three runs (the role model never changes tracking), so
   label only once – fill `true_role` in `~/task2/out_geometry/labels/` – and reuse it:
   ```bash
   for mode in geometry detector fused; do
     python scripts/eval_players.py --labels "$HOME/task2/out_$mode/labels/labels_*.csv" \
       --truth "$HOME/task2/out_geometry/labels/labels_*.csv" --json "$HOME/task2/out_$mode/*_full.json" \
       --out $HOME/task2/eval_$mode
   done
   ```

### Run

```bash
# Task 2 only
python scripts/track_players.py --video clip.mp4 --out outputs --export-labels outputs/labels

# Task 1 + Task 2 in one processed video (delivery verdict + role boxes)
python scripts/track_players.py --video clip.mp4 --out outputs \
    --activity-ckpt runs/final_v4/best.pt --ensemble runs/final_v4/ensemble/ensemble.json

# or through the pipeline: demo videos get both overlays + Task 2 eval
./run_pipeline.sh --raw datasets --skip-fetch --run runs/final_v4 --video-cnn --demo data/demo --players
```

Outputs per clip: `<name>_full.mp4` (boxes coloured by role: `#id ROLE conf`; with
`--activity-ckpt` also the delivery-outcome panel, probability bars and event banner),
`<name>_players.csv` (one row per person per frame: track ID, bbox, detector confidence, role,
role confidence, sub_role, shot, end-on flag), `<name>_frames.csv` (one row per frame:
people per role, activity probabilities, detected event + confidence, clip verdict),
`<name>_full.json` (shots + anchor windows, tracks with role/confidence/reason, per-frame
players, and the Task 1 verdict/probabilities when `--activity-ckpt` is given).

### Evaluation

```bash
# 1. fill the true_role column in outputs/labels/labels_<clip>.csv by looking at the crops
#    (striker / non_striker / umpire / wicketkeeper / other)
# 2. score roles + tracking statistics
python scripts/eval_players.py --labels "outputs/labels/labels_*.csv" --json "outputs/*_full.json" --out runs/task2_eval
```

Reports role accuracy, per-role precision/recall/F1, a confusion matrix
(`role_confusion.png`), and per-clip tracking statistics: track count and length, share of
short tracks, re-linked tracks, role conflicts (two tracks with the same unique role at the
same time), and coverage (share of end-on frames in which each role is on screen).

### Known limitations

* Roles are assigned only in the end-on broadcast view; clips that never show it (e.g. a
  wide replay angle) get tracks but no roles.
* Square-leg umpire is found only by kit colour (needs the bowler's-end umpire as reference
  and kits that differ from both teams); otherwise he is labelled other.
* Close-ups after a cut start new tracks that are labelled other (low confidence) even when
  they show a batter - identities are not carried across cuts.
* After a big zoom-out the striker/non-striker identities can be lost (they run and swap
  ends); re-linking only bridges short gaps.
* COCO person detector misses very small far fielders at broadcast resolution; a larger
  `--imgsz` or `yolo11m.pt` helps at a speed cost.

## Acknowledgements

* Ultralytics YOLO11 + ByteTrack (AGPL-3.0) for person detection, tracking and the role-detector fine-tune.
* CLIP ViT-B/32 (`openai/clip-vit-base-patch32`, MIT licence) via Hugging Face Transformers.
* R(2+1)D-18 pretrained on Kinetics-400 (torchvision, BSD-3-Clause).
* ResNet-50 ImageNet weights (torchvision), an optional alternative backbone.
* Kaggle: [Cricket videos of legal, wide, LBW and no-balls](https://www.kaggle.com/datasets/shujaanazhar/cricket-videos-of-legal-wide-lbw-and-no-balls) (shujaanazhar).
* External test clips: [Multimodal-Action-Recognition-on-Cricket-Dataset](https://github.com/nandeeshib/Multimodal-Action-Recognition-on-Cricket-Dataset) (nandeeshib).
* Roboflow Universe: [cricket_player_detection](https://universe.roboflow.com/richa/cricket_player_detection-uvr6z) (richa, CC BY 4.0).
* Broadcast highlights on public YouTube channels (sources in `docs/DATA.md`). Raw broadcast
  video is **not** redistributed; `samples/videos/` holds only short processed outputs for
  assessment.
