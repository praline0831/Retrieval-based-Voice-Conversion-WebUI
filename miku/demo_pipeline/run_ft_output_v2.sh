#!/usr/bin/env bash
set -euo pipefail

# Continue from the 50-epoch Miku model and fine-tune 20 epochs on output_v2.
# Produces the 70-epoch model used as the base for song-specific fine-tuning.

ROOT=/data0/xbs66/class_project/SVC/RVC
MIKU=/data0/xbs66/class_project/SVC/miku
PY=/home/xbs66/.conda/envs/rvc/bin/python
GPU=${GPU:-7}
SRC_EXP="$MIKU/exp/miku_official_40k_e50_add"
EXP_NAME=miku_official_40k_e50_ft_output_v2
EXP="$MIKU/exp/$EXP_NAME"
AUDIO="$MIKU/audio/output_v2"
BASE_EPOCH=50
FT_EPOCHS=20
TOTAL_EPOCH=$((BASE_EPOCH + FT_EPOCHS))
OLD_INDEX="$SRC_EXP/added_IVF4309_Flat_nprobe_1_miku_official_40k_e50_add_v2.index"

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

mkdir -p "$EXP/weights" "$EXP/indices" "$MIKU/.cache/tmp" "$MIKU/.cache/torch" "$MIKU/.cache/matplotlib"
if [ ! -e "$ROOT/logs/$EXP_NAME" ]; then
  ln -s "$EXP" "$ROOT/logs/$EXP_NAME"
fi

cd "$ROOT"
echo "[$(date '+%F %T')] preprocess"
"$PY" -m train.preprocess "$AUDIO" 40000 4 "$EXP" False 3.7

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

echo "[$(date '+%F %T')] seed from 50-epoch checkpoint"
cp "$SRC_EXP/G_6900.pth" "$EXP/G_6900.pth"
cp "$SRC_EXP/D_6900.pth" "$EXP/D_6900.pth"
cp "$SRC_EXP/config.json" "$EXP/config.json"
"$PY" - <<'PY'
import json, os
p = os.path.join(os.environ['EXP'], 'config.json')
c = json.load(open(p, encoding='utf-8'))
c['train']['epochs'] = 70
json.dump(c, open(p, 'w', encoding='utf-8'), indent=2)
PY

echo "[$(date '+%F %T')] train 20 epochs"
"$PY" train/train.py -e "$EXP_NAME" -sr 40k -f0 1 -bs 8 -g "$GPU" \
  -te 70 -se 1 -l 1 -c 0 -sw 1 -v v2

echo "[$(date '+%F %T')] index from old index + output_v2 features"
cp "$OLD_INDEX" "$EXP/trained_IVF4309_Flat_nprobe_1_${EXP_NAME}_v2.index"
"$PY" train/train_index.py "$EXP_NAME" v2 "$EXP/indices" 8 single

echo "[$(date '+%F %T')] all done"
