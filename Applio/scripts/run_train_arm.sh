#!/usr/bin/env bash
# 启动 viola Embedder 消融的单个训练臂（Applio 训练代码）
# 用法: run_train_arm.sh <arm_name> <gpu_physical_id> [batch_size] [epochs]
set -euo pipefail

ROOT=/data0/xbs66/class_project/SVC/RVC
APPLIO=$ROOT/content_key_value/tmp/applio_repo
WORK=$ROOT/Applio/work
PY=/home/xbs66/.conda/envs/rvc/bin/python

ARM=$1
GPU=$2
BS=${3:-4}
EPOCHS=${4:-130}
SAVE=${5:-$EPOCHS}

PG=$ROOT/assets/pretrained_v2/f0G48k.pth
if [ "$ARM" != "viola_cv_clean" ]; then
  PG=$WORK/pretrained/${ARM}_f0G48k.pth
fi
PD=$ROOT/assets/pretrained_v2/f0D48k.pth

export CUDA_VISIBLE_DEVICES=$GPU
export PYTHONPATH=$APPLIO
export PYTHONUNBUFFERED=1
export OMP_NUM_THREADS=8
export MKL_NUM_THREADS=8
export OPENBLAS_NUM_THREADS=1
export NUMEXPR_NUM_THREADS=8
export TMPDIR=$ROOT/content_key_value/tmp
export NUMBA_CACHE_DIR=$TMPDIR/numba_cache
export MPLCONFIGDIR=$TMPDIR/mplconfig
export APPLIO_CONFIG_DIR=$WORK/config
export APPLIO_LOGS_DIR=$WORK/arms
export HF_HOME=/data0/xbs66/.cache_hf
export TORCH_HOME=/data0/xbs66/.cache_torch

cd "$APPLIO"
LOG=$WORK/logs/train_${ARM}.log
mkdir -p "$(dirname "$LOG")"
echo "[$(date +%F\ %T)] start/resume arm=$ARM gpu=$GPU bs=$BS epochs=$EPOCHS pg=$PG" >> "$LOG"
# sys.argv: model_name save_every_epoch total_epoch pretrainG pretrainD gpu batch_size sr \
#           save_only_latest save_every_weights cache_data_in_gpu cleanup vocoder checkpointing
exec "$PY" rvc/train/train.py \
  "$ARM" "$SAVE" "$EPOCHS" "$PG" "$PD" 0 "$BS" 48000 \
  1 1 0 0 HiFi-GAN 0 >> "$LOG" 2>&1
