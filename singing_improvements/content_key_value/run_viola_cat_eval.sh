#!/usr/bin/env bash
# CAT inference for a trained viola singing stage.
# Usage: run_viola_cat_eval.sh <arm> <model_name>
set -euo pipefail
ROOT=/data0/xbs66/class_project/SVC/RVC
ARM=$1; MODEL=$2
PY=/home/xbs66/.conda/envs/rvc/bin/python
SRC=/data0/xbs66/class_project/SVC/eval/svcc_ja_v2
OUT=$ROOT/content_key_value/converted_viola_singing
PREFIX=$ROOT/content_key_value/index/viola_kv_cvfull
GPU=${GPU:-2}
cd "$ROOT"
for GRP in tenor soprano; do
  DST="$OUT/${ARM}_cat/src_$GRP"
  mkdir -p "$DST"
  echo "== $ARM CAT $GRP =="
  CUDA_VISIBLE_DEVICES=$GPU OMP_NUM_THREADS=8 MKL_NUM_THREADS=8 OPENBLAS_NUM_THREADS=8 \
    RVC_CUDA_GRAPH=0 RVC_SEED=viola_singing weight_root=assets/weights index_root=logs \
    $PY content_key_value/reselect_convert.py --mode D --original-cat --weight-opt \
    --bonus 0.3 --weight-steps 1000 --k 4 --K 32 --index-rate 1.0 --protect 0.5 \
    --index-prefix "$PREFIX" --ref-f0 "$PREFIX.f0_50hz.npy" --model "$MODEL" \
    --input "$SRC/src_$GRP" --output "$DST" --overwrite \
    > "$OUT/${ARM}_cat_${GRP}.log" 2>&1
    $PY -I - "$DST" <<'PY'
import sys
from pathlib import Path
import numpy as np
import soundfile as sf
for p in Path(sys.argv[1]).glob("*.wav"):
    y, sr = sf.read(p, dtype="float32")
    peak = float(np.max(np.abs(y)))
    if peak > 0:
        sf.write(p, y * (0.95 / peak), sr, subtype="PCM_16")
PY
  done
echo "DONE $ARM CAT"
