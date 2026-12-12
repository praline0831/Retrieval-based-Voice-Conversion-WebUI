#!/usr/bin/env bash
# 软拼接成本 lambda=0.2 的日语 ASR 评测；复用 lambda=0.05 目录里的 C/k4 缓存。
set -euo pipefail
ROOT=/data0/xbs66/class_project/SVC/RVC
CONV=$ROOT/content_key_value/converted_ja_reselect_v4_soft_k4_l020
PY=/home/xbs66/.conda/envs/xbs_wespeaker/bin/python
GPU=${KV_GPU:-1}
export MODELSCOPE_CACHE=/data0/xbs66/.cache_modelscope
cd "$ROOT"
for grp in tenor soprano; do
  echo "== [asr] soft-k4 lambda=0.2 D / $grp =="
  CUDA_VISIBLE_DEVICES=$GPU systemd-run --user --scope -p MemoryMax=100G -p MemorySwapMax=0 -p CPUQuota=3200% --same-dir \
    $PY content_key_value/asr_cache_uniasr_ja.py \
      --conv-dir "$CONV/D/src_$grp" \
      --arm "ja_reselect_v4_soft_k4_l020_D" --group "$grp" --gpu cuda:0
done
echo "JA ASR RESELECT V4 SOFT K4 L020 DONE"
