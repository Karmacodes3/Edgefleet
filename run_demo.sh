#!/usr/bin/env bash
# One-command demo for reviewers: Task 1 + Task 2 on broadcast clips, with the trained models.
#
#   ./run_demo.sh                 # downloads the 12 public test clips, processes them
#   ./run_demo.sh my_clips/       # or process your own folder of .mp4 clips
#
# Needs: Python 3.10+, ffmpeg, git. A GPU is used if present; CPU works (slower).
# Outputs: demo_outputs/<clip>_full.mp4, _players.csv, _frames.csv, _full.json
set -Eeuo pipefail
trap 'echo "ERROR: run_demo.sh line $LINENO failed: $BASH_COMMAND" >&2' ERR
cd "$(dirname "$0")"

IN="${1:-data/external_test}"
OUT="${OUT:-demo_outputs}"
VENV="${VENV:-$HOME/.venvs/edgefleet}"

# 1. environment (skipped if already set up)
if [[ ! -x "$VENV/bin/python" ]]; then
  echo "== creating virtual env at $VENV"
  python3 -m venv "$VENV"
  "$VENV/bin/pip" install -q --upgrade pip
  "$VENV/bin/pip" install -q -r requirements.txt
fi
PY="$VENV/bin/python"
command -v ffmpeg >/dev/null || "$PY" -c "import imageio_ffmpeg" 2>/dev/null \
  || { echo "ffmpeg not found: sudo apt install -y ffmpeg" >&2; exit 1; }

# 2. test clips: the 12 public broadcast clips used as the external test set
if [[ "$IN" == "data/external_test" && -z "$(ls -A data/external_test 2>/dev/null)" ]]; then
  echo "== downloading the 12 external test clips (nandeeshib/Multimodal-Action-Recognition-on-Cricket-Dataset)"
  tmp="$(mktemp -d)"
  git clone -q --depth 1 --filter=blob:none --sparse \
      https://github.com/nandeeshib/Multimodal-Action-Recognition-on-Cricket-Dataset.git "$tmp/src"
  git -C "$tmp/src" sparse-checkout set test_videos
  mkdir -p data/external_test
  find "$tmp/src/test_videos" -type f -iname '*.mp4' -exec cp {} data/external_test/ \;
  rm -rf "$tmp"
fi

# 3. process every clip (ensemble verdict; falls back to the TCN if the 3D CNN weights
#    cannot be downloaded from the GitHub Release)
mkdir -p "$OUT"
find "$IN" -maxdepth 1 -type f -iname '*.mp4' -print0 | sort -z | while IFS= read -r -d '' v; do
  echo "== $(basename "$v")"
  "$PY" scripts/track_players.py --video "$v" --out "$OUT" \
      --activity-ckpt runs/final_v4/best.pt --ensemble runs/final_v4/ensemble/ensemble.json \
      2>&1 | grep -E "shot\(s\)|wrote|WARNING|Error|downloading" || true
done

echo
echo "== clip verdicts"
"$PY" - "$OUT" <<'EOF'
import glob, json, os, sys
for p in sorted(glob.glob(os.path.join(sys.argv[1], "*_full.json"))):
    d = json.load(open(p)).get("delivery") or {}
    print(f"{os.path.basename(p)[:-10]:30s} {d.get('label', '-'):8s} {d.get('confidence', 0):.2f}")
EOF
echo "processed videos and annotations: $OUT/"
