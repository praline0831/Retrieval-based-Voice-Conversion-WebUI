#!/usr/bin/env bash
# 固定种子候选重选三臂评测：UniASR-ja 字错率。
set -euo pipefail
ROOT=/data0/xbs66/class_project/SVC/RVC
CONV=$ROOT/content_key_value/converted_ja_reselect_v3_seeded
PY=/home/xbs66/.conda/envs/xbs_wespeaker/bin/python
GPU=${KV_GPU:-1}
export MODELSCOPE_CACHE=/data0/xbs66/.cache_modelscope
cd "$ROOT"
for mode in C D E; do
  for grp in tenor soprano; do
    echo "== [asr] $mode / $grp =="
    CUDA_VISIBLE_DEVICES=$GPU systemd-run --user --scope -p MemoryMax=100G -p MemorySwapMax=0 -p CPUQuota=3200% --same-dir \
      $PY content_key_value/asr_cache_uniasr_ja.py \
        --conv-dir "$CONV/$mode/src_$grp" \
        --arm "ja_reselect_v3_seeded_$mode" --group "$grp" --gpu cuda:0
  done
done
echo "JA ASR RESELECT V3 SEEDED DONE"
