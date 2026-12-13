#!/usr/bin/env bash
# End-to-end Task 1 pipeline: folders of videos -> clips -> features -> model ->
# evaluation -> processed demo videos. Every step is logged to logs/pipeline_<time>.log.
#
# Accepted input layouts (class folder names are normalised: wide_balls -> wide,
# legal_balls -> normal, leg_byes -> leg_bye, fours -> four, sixes -> six):
#   <raw>/<class>/*.mp4                 e.g. data/raw/wide/a.mp4
#   <raw>/<train|test|val>/<class>/*.mp4 e.g. datasets/train/wide_balls/v1.mp4
# With split folders, --split-mode regroup (default) re-splits by group and ignores the
# folders (safe if train/test share clips, e.g. mirrored copies); --split-mode folders
# keeps your test folder as the test set and carves validation out of train.
# Name files  <match_id>__<anything>.mp4  (double underscore) so clips from the same
# match stay in one split; otherwise each file is its own group.
#
# Usage:
# First run installs everything: system packages (ffmpeg, python3-venv via apt/sudo),
# a virtual env at ~/.venvs/edgefleet and all Python packages. Later runs skip this
# unless requirements change. --skip-install skips it entirely.
#
#   ./run_pipeline.sh --raw datasets [--repo <repo path, Windows or WSL style>] \
#       [--kaggle data/kaggle_deliveries] \
#       [--sources data/sources.csv] [--demo data/demo] [--backbone clip|clip-l] [--run runs/activity]
#   --backbone clip-l = CLIP ViT-L/14 (stronger features; use with a GPU)
#   --fps N   frames per second fed to the model (default 5; try 10)
#   --cv K    also run K-fold cross-validation by match group (e.g. --cv 5)
#   --fixed-steps N  resample every clip to N time steps: clip length carries no information
#   --video-cnn  also fine-tune a 3D CNN (R(2+1)D-18) on the same split, build the
#                calibrated TCN + 3D CNN ensemble, and use it for the demo verdicts
#   --players    Task 2: demo videos also get player tracking + roles (striker, non-striker,
#                bowler, umpire, keeper, fielders) in the same overlay, plus labels/ for eval
set -Eeuo pipefail
# never fail silently: report the line and command that failed
trap 'echo "ERROR: run_pipeline.sh line $LINENO failed: $BASH_COMMAND" >&2' ERR

REPO="${REPO:-}"   # optional override; otherwise the repo is found automatically

# Windows path (C:\a\b) -> WSL path (/mnt/c/a/b); anything else unchanged
to_unix() {
  local p="$1"
  if [[ "$p" =~ ^[A-Za-z]:[\\/] ]]; then
    if command -v wslpath >/dev/null; then p=$(wslpath -u "$p")
    else p=$(printf '%s' "$p" | sed -E 's|\\|/|g; s|^([A-Za-z]):|/mnt/\L\1|'); fi
  fi
  printf '%s' "$p"
}

PLAYERS=0
RAW="" KAGGLE="" SOURCES="" DEMO="" BACKBONE="clip" RUN="runs/activity" DEVICE="auto"
FPS=5 CV=0 VIDEO_CNN=0 FIXED_STEPS=0 EPOCHS=80 SKIP_FETCH=0 SKIP_INSTALL=0 SPLIT_MODE="regroup" PY="${PYTHON:-python3}"
# Virtual env lives in your Linux home, NOT in the repo: a venv inside OneDrive / on
# /mnt/c would be synced file by file and is very slow under WSL.
VENV="${VENV:-$HOME/.venvs/edgefleet}"

usage() { sed -n '2,15p' "$0" | sed 's/^# \{0,1\}//'; exit "${1:-0}"; }
while [[ $# -gt 0 ]]; do
  case "$1" in
    --repo) REPO="$2"; shift 2 ;;
    --raw) RAW="$2"; shift 2 ;;
    --kaggle) KAGGLE="$2"; shift 2 ;;
    --sources) SOURCES="$2"; shift 2 ;;
    --demo) DEMO="$2"; shift 2 ;;
    --backbone) BACKBONE="$2"; shift 2 ;;
    --run) RUN="$2"; shift 2 ;;
    --device) DEVICE="$2"; shift 2 ;;
    --epochs) EPOCHS="$2"; shift 2 ;;
    --fps) FPS="$2"; shift 2 ;;
    --cv) CV="$2"; shift 2 ;;
    --video-cnn) VIDEO_CNN=1; shift ;;
    --players) PLAYERS=1; shift ;;
    --fixed-steps) FIXED_STEPS="$2"; shift 2 ;;
    --skip-fetch) SKIP_FETCH=1; shift ;;
    --skip-install) SKIP_INSTALL=1; shift ;;
    --split-mode) SPLIT_MODE="$2"; shift 2 ;;
    -h|--help) usage 0 ;;
    *) echo "unknown option: $1" >&2; usage 1 ;;
  esac
done
[[ "$SPLIT_MODE" == "regroup" || "$SPLIT_MODE" == "folders" ]] || { echo "--split-mode must be regroup or folders" >&2; exit 1; }
[[ -z "$RAW$KAGGLE$SOURCES" ]] && { echo "give at least one of --raw / --kaggle / --sources" >&2; usage 1; }

# ---- locate the repo (the folder holding scripts/fetch_clips.py + scripts/train_activity.py)
is_repo() { [[ -f "$1/scripts/fetch_clips.py" && -f "$1/scripts/train_activity.py" ]]; }
walk_up() {   # print the first ancestor of $1 (inclusive) that is the repo
  local d="$1"
  while [[ -n "$d" && "$d" != "/" ]]; do is_repo "$d" && { printf '%s' "$d"; return 0; }; d=$(dirname "$d"); done
  return 1
}
search_repo() {   # find scripts/fetch_clips.py under likely folders, nearest first
  local roots=("$PWD" "$HOME") r
  for r in /mnt/c/Users/*/; do                      # WSL: the Windows user folders
    case "$r" in */Public/|*/Default/|*/"All Users"/|*/"Default User"/) continue ;; esac
    roots+=("${r}Desktop" "${r}OneDrive" "${r}Documents" "${r}Downloads")
  done
  for r in "${roots[@]}"; do
    [[ -d "$r" ]] || continue
    find "$r" -maxdepth 6 \( -name '.?*' -o -name node_modules -o -name AppData -o -name __pycache__ \
         -o -name venv -o -name datasets -o -name site-packages \) -prune \
         -o -type f -path '*/scripts/fetch_clips.py' -print 2>/dev/null | sort
  done | while IFS= read -r f; do d=$(dirname "$(dirname "$f")"); is_repo "$d" && printf '%s\n' "$d"; done \
       | awk '!seen[$0]++'
}
HERE="$(cd "$(dirname "$0")" && pwd)"
CACHE="${XDG_CACHE_HOME:-$HOME/.cache}/edgefleet_repo"
if [[ -n "$REPO" ]]; then
  REPO=$(to_unix "$REPO")
elif REPO=$(walk_up "$HERE") || REPO=$(walk_up "$PWD"); then
  :                                                  # script or cwd is inside the repo
elif [[ -f "$CACHE" ]] && is_repo "$(cat "$CACHE")"; then
  REPO=$(cat "$CACHE"); echo "repo (remembered from last run): $REPO"
else
  echo "searching for the edgefleet-cricket repo (pass --repo to skip)..."
  mapfile -t FOUND < <(search_repo)
  [[ ${#FOUND[@]} -gt 0 ]] || { echo "repo not found - pass --repo <path to edgefleet-cricket>" >&2; exit 1; }
  REPO="${FOUND[0]}"
  if [[ ${#FOUND[@]} -gt 1 ]]; then
    echo "found ${#FOUND[@]} copies, using the first (pass --repo to choose another):"
    printf '   %s\n' "${FOUND[@]}"
  fi
fi
is_repo "$REPO" || { echo "not the repo (no scripts/fetch_clips.py): $REPO" >&2; exit 1; }
mkdir -p "$(dirname "$CACHE")" && printf '%s' "$REPO" > "$CACHE"

# Input paths may be Windows-style, absolute, relative to where you run this, or
# relative to the repo. Resolve them before changing directory.
resolve() {
  local p; p=$(to_unix "$1")
  [[ -z "$p" ]] && return 0
  if [[ "$p" = /* ]]; then printf '%s' "$p"
  elif [[ -e "$PWD/$p" ]]; then printf '%s' "$PWD/$p"
  else printf '%s' "$REPO/$p"; fi
}
RAW=$(resolve "$RAW"); KAGGLE=$(resolve "$KAGGLE"); SOURCES=$(resolve "$SOURCES"); DEMO=$(resolve "$DEMO")

cd "$REPO"
echo "repo: $REPO"
# ---- dependencies -----------------------------------------------------------------------
SUDO=""; [[ $EUID -ne 0 ]] && SUDO="sudo"
apt_install() {   # best effort: needs apt-get and (unless root) sudo
  command -v apt-get >/dev/null || return 1
  [[ -z "$SUDO" ]] || command -v sudo >/dev/null || return 1
  echo "installing system packages: $* (sudo may ask for your password)"
  $SUDO apt-get update -qq && $SUDO apt-get install -y -qq "$@"
}

install_deps() {
  command -v "$PY" >/dev/null || apt_install python3 || {
    echo "missing: python3 - install it, e.g. sudo apt install -y python3" >&2; exit 1; }
  "$PY" -c 'import sys; sys.exit(sys.version_info < (3, 9))' || {
    echo "Python >= 3.9 needed (found $("$PY" -V 2>&1))" >&2; exit 1; }

  # system packages: ffmpeg + venv support (Ubuntu ships python without ensurepip)
  local pkgs=()
  command -v ffmpeg >/dev/null || pkgs+=(ffmpeg)
  if ! "$PY" -c 'import venv, ensurepip' 2>/dev/null; then
    pkgs+=(python3-venv python3-pip "python3.$("$PY" -c 'import sys; print(sys.version_info[1])')-venv")
  fi
  if [[ ${#pkgs[@]} -gt 0 ]]; then
    apt_install "${pkgs[@]}" || echo "warning: could not apt-install ${pkgs[*]} - continuing" >&2
  fi

  # virtual environment
  if [[ ! -x "$VENV/bin/python" ]]; then
    echo "creating virtual env: $VENV"
    mkdir -p "$(dirname "$VENV")"
    "$PY" -m venv "$VENV" || { echo "could not create a venv; run: sudo apt install -y python3-venv" >&2; exit 1; }
  fi
  PY="$VENV/bin/python"
  export VIRTUAL_ENV="$VENV" PATH="$VENV/bin:$PATH"   # yt-dlp etc. from the venv

  # python packages - only when requirements (or GPU availability) changed
  local torch_kind="cpu"
  command -v nvidia-smi >/dev/null && nvidia-smi >/dev/null 2>&1 && torch_kind="cuda"
  [[ -f requirements.txt ]] || { echo "requirements.txt not found in $REPO - copy it from the repo zip" >&2; exit 1; }
  local reqfiles=(requirements.txt) want
  [[ -f requirements-optional.txt ]] && reqfiles+=(requirements-optional.txt)
  want=$(cat "${reqfiles[@]}" | cksum | cut -d' ' -f1)-$torch_kind
  if [[ "$(cat "$VENV/.installed" 2>/dev/null)" != "$want" ]]; then
    echo "installing python packages into $VENV (torch: $torch_kind build) - first run takes a few minutes"
    "$PY" -m pip install -q --upgrade pip wheel
    # (no -q below: the downloads are large, so show progress)
    # a torch build of the wrong kind (CPU vs CUDA) already "satisfies" torch>=2.2, so pip
    # would keep it - remove it first when it doesn't match this machine
    local have_kind
    have_kind=$("$PY" -c "import torch; print('cuda' if torch.version.cuda else 'cpu')" 2>/dev/null || echo none)
    if [[ $have_kind != none && $have_kind != "$torch_kind" ]]; then
      echo "replacing the $have_kind build of torch with the $torch_kind build"
      "$PY" -m pip uninstall -y -q torch torchvision
    fi
    if [[ $torch_kind == cuda ]]; then
      "$PY" -m pip install "torch>=2.2" "torchvision>=0.17"
    else  # CPU wheels are ~10x smaller than the default CUDA ones
      "$PY" -m pip install "torch>=2.2" "torchvision>=0.17" --index-url https://download.pytorch.org/whl/cpu \
        || "$PY" -m pip install "torch>=2.2" "torchvision>=0.17"
    fi
    "$PY" -m pip install -r requirements.txt imageio-ffmpeg
    if [[ -f requirements-optional.txt ]]; then
      "$PY" -m pip install -r requirements-optional.txt \
        || echo "warning: optional packages (mediapipe) failed to install - only --pose mediapipe needs them" >&2
    fi
    "$PY" -c "import torch, torchvision, transformers, cv2, pandas, sklearn, matplotlib, tqdm, ultralytics" \
      || { echo "package check failed - see the pip output above" >&2; exit 1; }
    if [[ $torch_kind == cuda ]] && ! "$PY" -c "import torch; assert torch.cuda.is_available()" 2>/dev/null; then
      echo "warning: NVIDIA GPU found but PyTorch cannot use it - update the Windows NVIDIA driver" \
           "(WSL gets CUDA from it; do not install a Linux NVIDIA driver inside WSL). Running on CPU." >&2
    fi
    printf '%s' "$want" > "$VENV/.installed"
  else
    echo "python packages up to date ($VENV)"
  fi
}

if [[ $SKIP_INSTALL -eq 0 ]]; then
  install_deps
elif [[ -x "$VENV/bin/python" ]]; then
  PY="$VENV/bin/python"; export VIRTUAL_ENV="$VENV" PATH="$VENV/bin:$PATH"
fi
command -v "$PY" >/dev/null || { echo "missing: $PY (set PYTHON=/path/to/python)" >&2; exit 1; }
"$PY" -c "import torch; print('device:', 'GPU ' + torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU')" 2>/dev/null || true

# ffmpeg: system one, else the binary bundled with the imageio-ffmpeg pip package
if ! command -v ffmpeg >/dev/null; then
  FF=$("$PY" -c "import imageio_ffmpeg as m; print(m.get_ffmpeg_exe())" 2>/dev/null || true)
  if [[ -n "$FF" && -x "$FF" ]]; then
    mkdir -p "$VENV/bin" && ln -sf "$FF" "$VENV/bin/ffmpeg" && export PATH="$VENV/bin:$PATH"
    echo "using ffmpeg bundled with imageio-ffmpeg: $FF"
  else
    echo "missing: ffmpeg - in WSL run:  sudo apt update && sudo apt install -y ffmpeg" >&2; exit 1
  fi
fi
case "$REPO" in /mnt/*) echo "note: repo is on the Windows drive (/mnt/...); video I/O is much faster" \
  "from the WSL filesystem, e.g. cp -r \"$REPO\" ~/" ;; esac
mkdir -p logs data
LOG="logs/pipeline_$(date +%Y%m%d_%H%M%S).log"
FEAT="data/features/$BACKBONE"
[[ "$FPS" == "5" ]] || FEAT="data/features/${BACKBONE}_fps${FPS}"   # never mix frame rates
MANIFESTS=()

# step "title" cmd args...  -> runs cmd, streams stdout+stderr through tee into the log.
# pipefail makes a failing cmd fail the step even though tee succeeds.
step() {
  local title="$1"; shift
  printf '\n=== [%s] %s ===\n' "$(date +%H:%M:%S)" "$title" | tee -a "$LOG"
  if ! "$@" 2>&1 | tee -a "$LOG"; then
    echo "ERROR: step \"$title\" failed - see the messages above (also in $LOG)" | tee -a "$LOG" >&2
    exit 1
  fi
}

# --- 1. folders -> sources CSV -> normalised clips + manifest ---------------------
if [[ -n "$RAW" && $SKIP_FETCH -eq 0 ]]; then
  [[ -d "$RAW" ]] || { echo "no such folder: $RAW" >&2; exit 1; }
  RAW="${RAW%/}"
  printf '\n=== [%s] index videos in %s ===\n' "$(date +%H:%M:%S)" "$RAW" | tee -a "$LOG"
  {
    echo "clip_id,source,start,end,label,match_id,split,notes"
    find "$RAW" -mindepth 2 -type f \( -iname '*.mp4' -o -iname '*.mov' -o -iname '*.mkv' -o -iname '*.avi' \) \
      | sort \
      | awk -v raw="$RAW" '
          BEGIN {
            ok["wide"]=ok["normal"]=ok["leg_bye"]=ok["four"]=ok["six"]=1
            alias["legal"]="normal"; alias["legal_ball"]="normal"; alias["not_wide"]="normal"
            alias["wd"]="wide"; alias["lb"]="leg_bye"; alias["legbye"]="leg_bye"; alias["leg_byes"]="leg_bye"
            alias["fours"]="four"; alias["sixes"]="six"; alias["boundary_four"]="four"; alias["boundary_six"]="six"
            sp["train"]="train"; sp["test"]="test"; sp["val"]="val"; sp["valid"]="val"; sp["validation"]="val"
          }
          {
            path = $0; rel = substr(path, length(raw) + 2)
            n = split(rel, part, "/"); file = part[n]; split_dir = ""; k = 1
            if ((tolower(part[1]) in sp) && n >= 3) { split_dir = sp[tolower(part[1])]; k = 2 }
            label = tolower(part[k]); gsub(/[ -]+/, "_", label)
            if (!(label in ok) && !(label in alias)) sub(/_?balls?$/, "", label)
            if (label in alias) label = alias[label]
            if (!(label in ok)) { print "skip (unknown class folder \"" part[k] "\"): " path > "/dev/stderr"; next }
            stem = file; sub(/\.[^.]*$/, "", stem)
            match_id = stem
            if (index(stem, "__") > 0) match_id = substr(stem, 1, index(stem, "__") - 1)
            sub(/[_ -]*mirr$/, "", match_id)                 # augmented copy = same group
            sub(/[_ -]+$/, "", match_id); gsub(/ /, "", match_id)
            # match_id is NOT prefixed with the class: one match = one split for all classes
            id = "loc_" label "_" (split_dir != "" ? split_dir "_" : "") tolower(stem); gsub(/[^a-z0-9_]+/, "_", id)
            if (seen[id]++) id = id "_" seen[id]              # unique clip ids
            src = path; gsub(/"/, "\"\"", src)                # CSV-quote the path
            note = (split_dir != "") ? "folder:" split_dir : ""     # split decided at train time
            printf "%s,\"%s\",,,%s,%s,,%s\n", id, src, label, "loc_" match_id, note
          }'
  } > data/sources_local.csv
  echo "$(( $(wc -l < data/sources_local.csv) - 1 )) videos indexed; per class:" | tee -a "$LOG"
  tail -n +2 data/sources_local.csv | awk -F, '{print $(NF-3), $NF}' | sort | uniq -c | tee -a "$LOG"
  # leakage check: the same group (e.g. v1.mp4 and v1_mirr.mp4) in both train and test folders
  tail -n +2 data/sources_local.csv \
    | awk -F, '$NF ~ /^folder:/ { s = substr($NF, 8); g = $(NF-2); seen[g] = seen[g] " " s }
               END { for (g in seen) if (seen[g] ~ /train/ && seen[g] ~ /test/) print g }' \
    | sort > data/leaky_groups.txt
  if [[ -s data/leaky_groups.txt ]]; then
    echo "WARNING: $(wc -l < data/leaky_groups.txt) clip groups appear in BOTH train and test folders" \
         "(e.g. $(head -3 data/leaky_groups.txt | tr '\n' ' ')) - see data/leaky_groups.txt" | tee -a "$LOG"
    [[ "$SPLIT_MODE" == "folders" ]] && echo "         --split-mode folders keeps this leak; regroup avoids it" | tee -a "$LOG"
  fi
  echo "split mode: $SPLIT_MODE" | tee -a "$LOG"
  step "normalise local clips" "$PY" scripts/fetch_clips.py --sources data/sources_local.csv \
       --manifest data/manifest_local.csv
fi
[[ -f data/manifest_local.csv && -n "$RAW" ]] && MANIFESTS+=(data/manifest_local.csv)

if [[ -n "$SOURCES" && $SKIP_FETCH -eq 0 ]]; then
  step "download + trim clips from $SOURCES" "$PY" scripts/fetch_clips.py --sources "$SOURCES" \
       --manifest data/manifest_youtube.csv
fi
[[ -f data/manifest_youtube.csv && -n "$SOURCES" ]] && MANIFESTS+=(data/manifest_youtube.csv)

if [[ -n "$KAGGLE" && $SKIP_FETCH -eq 0 ]]; then
  step "import Kaggle wide + legal balls" "$PY" scripts/import_kaggle_deliveries.py --root "$KAGGLE"
fi
[[ -f data/manifest_kaggle.csv && -n "$KAGGLE" ]] && MANIFESTS+=(data/manifest_kaggle.csv)

[[ ${#MANIFESTS[@]} -eq 0 ]] && { echo "no manifests produced" >&2; exit 1; }
MAN=$(IFS=,; echo "${MANIFESTS[*]}")
echo "manifests: $MAN" | tee -a "$LOG"

# --- 2-4. features -> train -> evaluate -----------------------------------------------
step "extract $BACKBONE features" "$PY" scripts/extract_features.py --manifest "$MAN" \
     --backbone "$BACKBONE" --out "$FEAT" --device "$DEVICE" --fps "$FPS"
TRAIN_EXTRA=(--fixed-steps "$FIXED_STEPS")
if [[ "$SPLIT_MODE" == "folders" ]]; then TRAIN_EXTRA+=(--folder-test --test-frac 0); fi  # test = your test folder
step "train" "$PY" scripts/train_activity.py --manifest "$MAN" --features "$FEAT" \
     --run "$RUN" --epochs "$EPOCHS" --device "$DEVICE" ${TRAIN_EXTRA[@]+"${TRAIN_EXTRA[@]}"}
step "evaluate on held-out test split" "$PY" scripts/eval_activity.py --run "$RUN" --features "$FEAT"
echo "learning curves: $RUN/learning_curves.png" | tee -a "$LOG"
ENS_ARGS=()
if [[ $VIDEO_CNN -eq 1 ]]; then
  step "3D CNN comparison: fine-tune R(2+1)D-18 on the same split" "$PY" scripts/train_video_cnn.py \
       --manifest "$MAN" --splits "$RUN/splits.csv" --run "$RUN/r2plus1d" --device "$DEVICE"
  step "ensemble: TCN + 3D CNN (calibrated), compare fusion rules" "$PY" scripts/ensemble.py \
       --tcn-run "$RUN" --features "$FEAT" --cnn3d-run "$RUN/r2plus1d" --device "$DEVICE"
  ENS_ARGS=(--ensemble "$RUN/ensemble/ensemble.json")
fi
if [[ "$CV" -gt 1 ]]; then
  step "$CV-fold cross-validation by match group" "$PY" scripts/cv_activity.py --manifest "$MAN" \
       --features "$FEAT" --folds "$CV" --out "$RUN/cv" --epochs "$EPOCHS" --device "$DEVICE" \
       --fixed-steps "$FIXED_STEPS"
fi

# --- 5. processed demo videos -----------------------------------------------------------
if [[ -n "$DEMO" ]]; then
  printf '\n=== [%s] render demo videos from %s ===\n' "$(date +%H:%M:%S)" "$DEMO" | tee -a "$LOG"
  find "$DEMO" -type f \( -iname '*.mp4' -o -iname '*.mov' -o -iname '*.mkv' \) -print0 \
    | sort -z \
    | while IFS= read -r -d '' v; do
        echo "--> $v"
        if [[ "$PLAYERS" == 1 ]]; then   # Task 1 + Task 2 in one processed video
          "$PY" scripts/track_players.py --video "$v" --out outputs --activity-ckpt "$RUN/best.pt" \
                --export-labels outputs/labels ${ENS_ARGS[@]+"${ENS_ARGS[@]}"} < /dev/null
        else
          "$PY" scripts/infer_activity.py --video "$v" --ckpt "$RUN/best.pt" --out outputs --device "$DEVICE" \
                ${ENS_ARGS[@]+"${ENS_ARGS[@]}"} < /dev/null
        fi
      done 2>&1 | tee -a "$LOG"
  if [[ "$PLAYERS" == 1 ]]; then
    "$PY" scripts/eval_players.py --labels "outputs/labels/labels_*.csv" --json "outputs/*_full.json" \
          --out "$RUN/task2_eval" 2>&1 | tee -a "$LOG"
  fi
fi

# --- summary ------------------------------------------------------------------------------
printf '\n=== summary ===\n' | tee -a "$LOG"
"$PY" - "$RUN/eval/metrics.json" <<'EOF' | tee -a "$LOG"
import json, sys
m = json.load(open(sys.argv[1]))
f = m["fine"]
print(f"test clips: {f['n']}   accuracy: {f['accuracy']:.3f}   macro-F1: {f['macro_f1']:.3f}"
      f"   (boundary-merged macro-F1: {m['coarse_boundary_merged']['macro_f1']:.3f})")
for c, r in f["per_class"].items():
    if isinstance(r, dict) and "support" in r and c not in ("macro avg", "weighted avg"):
        print(f"  {c:8s} P={r['precision']:.2f} R={r['recall']:.2f} F1={r['f1-score']:.2f} n={int(r['support'])}")
EOF
echo "weights: $RUN/best.pt | metrics: $RUN/eval/ | videos: outputs/ | log: $LOG"
