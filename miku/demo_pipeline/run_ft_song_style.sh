#!/usr/bin/env bash
set -euo pipefail

# Fine-tune a song-specific style model from the 70-epoch Miku model.
# The retrieval index is initialized from the 70-epoch index and extended with
# the cleaned lead vocal features of this song.
# Usage: run_ft_song_style.sh <exp_name> <clean_lead_vocal.wav> [ft_epochs] [gpu]

NAME=${1:?usage: run_ft_song_style.sh <exp_name> <clean_lead_vocal.wav> [ft_epochs] [gpu]}
AUDIO=${2:?usage: run_ft_song_style.sh <exp_name> <clean_lead_vocal.wav> [ft_epochs] [gpu]}
FT_EPOCHS=${3:-10}
GPU=${4:-7}

ROOT=/data0/xbs66/class_project/SVC/RVC
MIKU=/data0/xbs66/class_project/SVC/miku
PY=/home/xbs66/.conda/envs/rvc/bin/python
BASE_EXP="$MIKU/exp/miku_official_40k_e50_ft_output_v2"
BASE_EPOCH=70
TOTAL_EPOCH=$((BASE_EPOCH + FT_EPOCHS))
EXP="$MIKU/exp/$NAME"
INPUT_DIR="$MIKU/exp/ft_style_inputs/$NAME"
OLD_INDEX="$BASE_EXP/added_IVF2288_Flat_nprobe_1_miku_official_40k_e50_ft_output_v2_v2.index"

export PYTHONDONTWRITEBYTECODE=1
export PYTHONPATH="$ROOT"
export CUDA_VISIBLE_DEVICES="$GPU"
export TMPDIR="$MIKU/.cache/tmp"
export XDG_CACHE_HOME="$MIKU/.cache"
export TORCH_HOME="$MIKU/.cache/torch"
export MPLCONFIGDIR="$MIKU/.cache/matplotlib"
export OMP_NUM_THREADS=1
export MKL_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export NUMEXPR_NUM_THREADS=1
export VECLIB_MAXIMUM_THREADS=1
export MALLOC_ARENA_MAX=2
export MALLOC_TRIM_THRESHOLD_=0
export PYTHONMALLOC=malloc
export RVC_NUM_WORKERS=1
export RVC_CUDA_GRAPH=0
export RVC_WEIGHT_ROOT="$EXP/weights"
export EXP="$EXP"
export TOTAL_EPOCH="$TOTAL_EPOCH"

mkdir -p "$EXP/weights" "$EXP/indices" "$INPUT_DIR" "$MIKU/.cache/tmp" "$MIKU/.cache/torch" "$MIKU/.cache/matplotlib"
ln -sf "$AUDIO" "$INPUT_DIR/$(basename "$AUDIO")"
if [ ! -e "$ROOT/logs/$NAME" ]; then
  ln -s "$EXP" "$ROOT/logs/$NAME"
fi

cd "$ROOT"
echo "[$(date '+%F %T')] preprocess"
"$PY" -m train.preprocess "$INPUT_DIR" 40000 4 "$EXP" False 3.7

echo "[$(date '+%F %T')] f0"
"$PY" -m train.dataset.extract_f0 cpu "$EXP" 4 rmvpe

echo "[$(date '+%F %T')] hubert"
"$PY" -m train.dataset.extract_hubert_feature cuda:0 1 0 0 "$EXP" v2 true

echo "[$(date '+%F %T')] filelist"
"$PY" - <<'PY'
import os
from pathlib import Path
import numpy as np
exp = Path(os.environ['EXP'])
rows = []
for wav in sorted((exp / '0_gt_wavs').glob('*.wav')):
    stem = wav.stem
    feat = exp / '3_feature768' / (stem + '.npy')
    coarse = exp / '2a_f0' / (stem + '.wav.npy')
    cont = exp / '2b-f0nsf' / (stem + '.wav.npy')
    paths = [wav, feat, coarse, cont]
    if not all(p.exists() for p in paths):
        continue
    try:
        f = np.load(feat)
        c = np.load(coarse)
        cf = np.load(cont)
    except Exception:
        continue
    if f.ndim != 2 or f.shape[0] < 2 or c.shape[0] < 2 or cf.shape[0] < 2:
        continue
    rows.append('|'.join(str(p) for p in paths) + '|0')
if not rows:
    raise RuntimeError('No training samples')
(exp / 'filelist.txt').write_text('\n'.join(rows) + '\n', encoding='utf-8')
print('filelist rows:', len(rows))
PY

echo "[$(date '+%F %T')] seed from 70-epoch checkpoint"
cp "$BASE_EXP/G_2333333.pth" "$EXP/G_2333333.pth"
cp "$BASE_EXP/D_2333333.pth" "$EXP/D_2333333.pth"
cp "$BASE_EXP/config.json" "$EXP/config.json"
"$PY" - <<'PY'
import json, os
p = os.path.join(os.environ['EXP'], 'config.json')
c = json.load(open(p, encoding='utf-8'))
c['train']['epochs'] = int(os.environ['TOTAL_EPOCH'])
json.dump(c, open(p, 'w', encoding='utf-8'), indent=2)
PY

echo "[$(date '+%F %T')] train $FT_EPOCHS epochs"
"$PY" train/train.py -e "$NAME" -sr 40k -f0 1 -bs 8 -g "$GPU" \
  -te "$TOTAL_EPOCH" -se 1 -l 1 -c 0 -sw 1 -v v2

echo "[$(date '+%F %T')] index from 70-epoch index + song features"
cp "$OLD_INDEX" "$EXP/trained_IVF4309_Flat_nprobe_1_${NAME}_v2.index"
"$PY" train/train_index.py "$NAME" v2 "$EXP/indices" 8 single

echo "[$(date '+%F %T')] all done"
