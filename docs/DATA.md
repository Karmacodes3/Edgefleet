# Data: sources, preparation and annotation

## Task 1 – delivery outcome

### Classes and labelling rules

| Label | Definition used when labelling |
|---|---|
| `wide` | Delivery called wide (outside the wide guideline, or the umpire signals wide). |
| `four` | Ball reaches the boundary after bouncing. |
| `six` | Ball clears the boundary on the full. |
| `normal` | Any other legal delivery: dot ball, runs off the bat, wicket, ball fielded in the deep or stopped at the rope. |
| `leg_bye` | Ball hits the batter's body (not bat or glove) and runs are taken. **No usable clips found; the class is masked and never predicted.** |

Each clip is one delivery, from the bowler's run-up (start of the end-on camera shot) to the
outcome, as broadcast.

### Sources and how each class was labelled

| Class | Clips (v4) | Source | How the label was assigned |
|---|---:|---|---|
| wide | 74 | Kaggle *Cricket videos of legal, wide, LBW and no-balls* (shujaanazhar) | Dataset's own class folder (`Wide Balls`) |
| normal | 294 | Kaggle legal deliveries; deliveries cut from broadcast wicket compilations; about 60 boundary saves | Kaggle `Legal Balls` folder; compilation segments take the compilation's outcome (wicket → normal); boundary saves collected by hand from highlights and named `*bsave*` |
| four | 89 | YouTube highlight compilations of fours from four different series and broadcasters | Segments of a fours-only compilation are labelled four |
| six | 129 | YouTube highlight compilations of sixes (Big Bash, CPL, NZ domestic T20, SA20, MLC, internationals) | Segments of a sixes-only compilation are labelled six |

Clips are stored in one folder per class (`datasets/{train,val,test}/<class>/`); the folder is
the label. Common folder names are mapped automatically (`Wide_Balls` → wide, `Legal_Balls` →
normal, `fours`, `sixes`, …).

### Cutting compilations into deliveries

`scripts/mine_compilation.py` splits a compilation video into single deliveries:

1. Shot cuts are detected (colour-histogram change, or a pixel-change spike for cuts between
   similar views).
2. A segment is kept if it opens on the standard end-on camera view, recognised by CLIP
   feature similarity to example end-on frames.
3. Kept segments are written as numbered clips; files are named `<source>_p<block>__<nnn>.mp4`,
   where the block number groups 10 consecutive deliveries (see Splits).
4. Replays can be skipped with `--skip-replays`.

### Normalisation

Every clip is re-encoded to H.264 (`run_pipeline.sh`, step "normalise local clips") and indexed
into `data/manifest_local.csv` with its label, group and source path.

### Splits

* **Group = match.** The group ID is the file-name prefix before `__` (mirrored copies `_mirr`
  join their original). Compilation clips are grouped in blocks of 10 consecutive deliveries,
  so one long video cannot become a single giant group.
* **Held-out split (v4):** stratified by class, grouped, 362 train / 94 validation / 130 test.
  The exact assignment is saved in `results/task1/splits.csv`.
* **Cross-validation:** 5-fold `StratifiedGroupKFold` on the same groups.
* The provided `train`/`test` folders shared 6 groups; regrouping by match removed that leak
  (`data/leaky_groups.txt` lists them).

| Class | Train | Val | Test |
|---|---:|---:|---:|
| normal | 178 | 48 | 68 |
| six | 81 | 20 | 28 |
| four | 57 | 14 | 18 |
| wide | 46 | 12 | 16 |

### External test set

12 broadcast clips from the public repository *Multimodal-Action-Recognition-on-Cricket-Dataset*
(nandeeshib), folder `test_videos`: 3 fours, 3 sixes, 3 wickets, 3 others. Wickets and others are
scored as normal. Used only for testing; never trained on.

## Task 2 – player roles

### Ground truth for evaluation

1. `scripts/track_players.py --export-labels DIR` writes one image per tracked person (tracks of
   at least 8 frames), with the person boxed in red, plus `labels_<clip>.csv`.
2. `scripts/label_roles.py DIR` shows each image with the predicted role; one key press records
   the true role: striker, non-striker, umpire, wicketkeeper or other (bowler, fielders, staff).
3. 127 people across the 12 external clips were labelled this way
   (`results/task2/role_labels/`).

### Role-detector training data (ablation)

Roboflow Universe *cricket_player_detection* v1 (richa, CC BY 4.0), exported in YOLOv11 format:
classes Batsman, Bowler, Umpire, Wicketkeeper; 583 train images (about 195 originals with
augmented copies), 56 validation, 28 test, using the dataset's own split.

## Licensing and redistribution

Broadcast footage is copyrighted and was used only for this non-commercial assessment. Raw
clips are not committed to this repository (`.gitignore` excludes them); `samples/videos/`
contains a few short processed outputs required by the brief. The Roboflow dataset is used
under CC BY 4.0 with attribution above.
