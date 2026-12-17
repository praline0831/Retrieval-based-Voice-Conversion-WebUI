#\!/usr/bin/env bash
# 干净对齐数据 + 官方配置(133 slices, bs=1, 130 epochs = 17290 steps)训练单个消融臂
# 用法: run_train_repro_arm.sh <arm> <gpu> [pretrainG]
set -euo pipefail
ROOT=/data0/xbs66/class_project/SVC/RVC
APPLIO=$ROOT/content_key_value/tmp/applio_repo
WORK=$ROOT/Applio/work/official_repro
PY=/home/xbs66/.conda/envs/rvc/bin/python
ARM=$1; GPU=$2
PG=${3:-$ROOT/assets/pretrained_v2/f0G48k.pth}
BS=${4:-1}
PD=$ROOT/assets/pretrained_v2/f0D48k.pth
export CUDA_VISIBLE_DEVICES=$GPU
export PYTHONPATH=$APPLIO
export PYTHONUNBUFFERED=1 OMP_NUM_THREADS=8 MKL_NUM_THREADS=8 OPENBLAS_NUM_THREADS=1 NUMEXPR_NUM_THREADS=8
export TMPDIR=$ROOT/content_key_value/tmp
export NUMBA_CACHE_DIR=$TMPDIR/numba_cache MPLCONFIGDIR=$TMPDIR/mplconfig
export APPLIO_CONFIG_DIR=$WORK/config APPLIO_LOGS_DIR=$WORK/exp_root
export HF_HOME=/data0/xbs66/.cache_hf TORCH_HOME=/data0/xbs66/.cache_torch
cd "$APPLIO"
LOG=$WORK/train_${ARM}.log
echo "[$(date +%F\ %T)] start $ARM gpu=$GPU pg=$PG" > "$LOG"
exec "$PY" rvc/train/train.py "$ARM" 130 130 "$PG" "$PD" 0 "$BS" 48000 1 1 0 0 HiFi-GAN 0 >> "$LOG" 2>&1
