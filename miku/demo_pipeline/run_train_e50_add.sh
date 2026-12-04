#!/usr/bin/env bash
set -euo pipefail

# Train the base Miku RVC model for 50 epochs from official f0G40k/f0D40k.
# Data: external Miku dataset: output + added consonant segments.

ROOT=/data0/xbs66/class_project/SVC/RVC
MIKU=/data0/xbs66/class_project/SVC/miku
EXP="$MIKU/exp/miku_official_40k_e50_add"
EXP_NAME=miku_official_40k_e50_add
AUDIO="$MIKU/audio/merged_consonant_add"
PY=/home/xbs66/.conda/envs/rvc/bin/python
GPU=${GPU:-7}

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

mkdir -p "$EXP/weights" "$EXP/indices" "$MIKU/.cache/tmp" "$MIKU/.cache/torch" "$MIKU/.cache/matplotlib"
if [ ! -e "$ROOT/logs/$EXP_NAME" ]; then
  ln -s "$EXP" "$ROOT/logs/$EXP_NAME"
fi

cd "$ROOT"
echo "[$(date '+%F %T')] preprocess start"
"$PY" -m train.preprocess "$AUDIO" 40000 8 "$EXP" False 3.7

echo "[$(date '+%F %T')] f0 start"
"$PY" -m train.dataset.extract_f0 cpu "$EXP" 8 rmvpe

echo "[$(date '+%F %T')] hubert start"
"$PY" -m train.dataset.extract_hubert_feature cuda:0 1 0 0 "$EXP" v2 true

echo "[$(date '+%F %T')] filelist start"
"$PY" - <<'PY'
from pathlib import Path
exp = Path('/data0/xbs66/class_project/SVC/miku/exp/miku_official_40k_e50_add')
rows = []
for wav in sorted((exp / '0_gt_wavs').glob('*.wav')):
    stem = wav.stem
    wav16 = exp / '1_16k_wavs' / f'{stem}.wav'
    coarse = exp / '2a_f0' / f'{stem}.wav.npy'
    continuous = exp / '2b-f0nsf' / f'{stem}.wav.npy'
    feature = exp / '3_feature768' / f'{stem}.npy'
    if not all(p.exists() for p in (wav16, coarse, continuous, feature)):
        raise FileNotFoundError(f'Missing feature for {stem}')
    rows.append(f'{wav}|{feature}|{coarse}|{continuous}|0')
if not rows:
    raise RuntimeError('No training samples found')
(exp / 'filelist.txt').write_text('\n'.join(rows) + '\n', encoding='utf-8')
print(f'filelist rows: {len(rows)}')
PY

echo "[$(date '+%F %T')] train start"
"$PY" train/train.py \
  -e "$EXP_NAME" -sr 40k -f0 1 -bs 8 -g "$GPU" \
  -te 50 -se 25 -pg assets/pretrained_v2/f0G40k.pth \
  -pd assets/pretrained_v2/f0D40k.pth -l 0 -c 0 -sw 1 -v v2

echo "[$(date '+%F %T')] index start"
"$PY" train/train_index.py "$EXP_NAME" v2 "$EXP/indices" 8 single
echo "[$(date '+%F %T')] all done"
