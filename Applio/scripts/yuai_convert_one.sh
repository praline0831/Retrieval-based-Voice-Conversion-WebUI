#!/usr/bin/env bash
set -euo pipefail
TAG=$1
EMB=$2
GPU=$3
MODEL=$4
ROOT=/data0/xbs66/class_project/SVC/RVC
PY=/home/xbs66/.conda/envs/rvc/bin/python
export CUDA_VISIBLE_DEVICES=$GPU
export RVC_CUDA_GRAPH=0
export RVC_SEED=ablation_20261217
export OMP_NUM_THREADS=8 MKL_NUM_THREADS=8 OPENBLAS_NUM_THREADS=1 NUMEXPR_NUM_THREADS=8
export TMPDIR=$ROOT/content_key_value/tmp
export NUMBA_CACHE_DIR=$TMPDIR/numba_cache
export MPLCONFIGDIR=$TMPDIR/mplconfig
export HF_HOME=/data0/xbs66/.cache_hf
export TORCH_HOME=/data0/xbs66/.cache_torch
export PYTHONPATH=$ROOT/content_key_value/tmp/applio_repo
"$PY" "$ROOT/Applio/scripts/convert_arm.py" \
  --embedder "$EMB" \
  --model "$MODEL" \
  --input "$ROOT/Applio/work/yuai_miku/yuai_clean_lead.wav" \
  --output "$ROOT/Applio/work/yuai_miku/yuai_miku_${TAG}_r0.wav" \
  --index "" --index-rate 0.0 --f0-method rmvpe --protect 0.33 --rms-mix-rate 1.0 --overwrite
