#\!/usr/bin/env bash
# 官方复现：viola 干净对齐数据 + 官方配置（133 slices, bs=1, 130 epochs = 17290 steps）
set -euo pipefail
ROOT=/data0/xbs66/class_project/SVC/RVC
APPLIO=$ROOT/content_key_value/tmp/applio_repo
WORK=$ROOT/Applio/work/official_repro
PY=/home/xbs66/.conda/envs/rvc/bin/python
GPU=${1:-1}
export CUDA_VISIBLE_DEVICES=$GPU
export PYTHONPATH=$APPLIO
export PYTHONUNBUFFERED=1 OMP_NUM_THREADS=8 MKL_NUM_THREADS=8 OPENBLAS_NUM_THREADS=1 NUMEXPR_NUM_THREADS=8
export TMPDIR=$ROOT/content_key_value/tmp
export NUMBA_CACHE_DIR=$TMPDIR/numba_cache MPLCONFIGDIR=$TMPDIR/mplconfig
export APPLIO_CONFIG_DIR=$WORK/config APPLIO_LOGS_DIR=$WORK/exp_root
export HF_HOME=/data0/xbs66/.cache_hf TORCH_HOME=/data0/xbs66/.cache_torch
cd "$APPLIO"
LOG=$WORK/train_viola_repro_cv.log
mkdir -p "$(dirname "$LOG")"
echo "[$(date +%F\ %T)] start official repro gpu=$GPU" > "$LOG"
exec "$PY" rvc/train/train.py \
  viola_repro_cv 130 130 $ROOT/assets/pretrained_v2/f0G48k.pth $ROOT/assets/pretrained_v2/f0D48k.pth 0 1 48000 \
  1 1 0 0 HiFi-GAN 0 >> "$LOG" 2>&1
