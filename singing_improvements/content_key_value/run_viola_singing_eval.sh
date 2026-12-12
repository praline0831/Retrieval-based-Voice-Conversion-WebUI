#!/usr/bin/env bash
# Standard RVC inference for viola singing stages B0/B1/B2.
# Usage: run_viola_singing_eval.sh <arm> <model_name>
set -euo pipefail
ROOT=/data0/xbs66/class_project/SVC/RVC
ARM=$1; MODEL=$2
PY=/home/xbs66/.conda/envs/rvc/bin/python
SRC=/data0/xbs66/class_project/SVC/eval/svcc_ja_v2
OUT=$ROOT/content_key_value/converted_viola_singing
IDX="$ROOT/assets/vol/viola3/model_files/added_IVF832_Flat_nprobe_1_vola 3.0_v2.index"
GPU=${GPU:-2}
cd "$ROOT"
for RATE in r0 r075; do
  if [ "$RATE" = r0 ]; then rate=0.0; else rate=0.75; fi
  for GRP in tenor soprano; do
    DST="$OUT/${ARM}_${RATE}/src_$GRP"
    mkdir -p "$DST"
    echo "== $ARM $RATE $GRP =="
    if [ "$ARM" = b0 ]; then
      env -u RVC_SINGING_DIR CUDA_VISIBLE_DEVICES=$GPU OMP_NUM_THREADS=8 MKL_NUM_THREADS=8 \
        OPENBLAS_NUM_THREADS=8 RVC_CUDA_GRAPH=0 weight_root=assets/weights index_root=logs \
        $PY infer/cli.py --model "$MODEL" --input "$SRC/src_$GRP" --output "$DST" \
        --f0-method rmvpe --index-rate "$rate" --protect 0.33 --rms-mix-rate 1.0 \
        --index "$IDX" --overwrite > "$OUT/${ARM}_${RATE}_${GRP}.log" 2>&1
    else
      CUDA_VISIBLE_DEVICES=$GPU OMP_NUM_THREADS=8 MKL_NUM_THREADS=8 OPENBLAS_NUM_THREADS=8 \
        RVC_CUDA_GRAPH=0 RVC_SINGING_DIR="$ROOT/content_key_value/features/svcc_ja_v2_singing/$GRP" \
        weight_root=assets/weights index_root=logs \
        $PY infer/cli.py --model "$MODEL" --input "$SRC/src_$GRP" --output "$DST" \
        --f0-method rmvpe --index-rate "$rate" --protect 0.33 --rms-mix-rate 1.0 \
        --index "$IDX" --overwrite > "$OUT/${ARM}_${RATE}_${GRP}.log" 2>&1
    fi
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
done
echo "DONE $ARM"
