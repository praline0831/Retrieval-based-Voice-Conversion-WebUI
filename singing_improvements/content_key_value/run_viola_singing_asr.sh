#!/usr/bin/env bash
# Generate UniASR-ja caches for viola singing stage outputs.
# Usage: run_viola_singing_asr.sh b0_r0 b0_r075 b1_r0 ...
set -euo pipefail
ROOT=/data0/xbs66/class_project/SVC/RVC
CONV=$ROOT/content_key_value/converted_viola_singing
PY=/home/xbs66/.conda/envs/xbs_wespeaker/bin/python
GPU=${KV_GPU:-1}
export MODELSCOPE_CACHE=/data0/xbs66/.cache_modelscope
cd "$ROOT"
for arm in "$@"; do
  for grp in tenor soprano; do
    echo "== [ASR] $arm $grp =="
    CUDA_VISIBLE_DEVICES=$GPU systemd-run --user --scope -p MemoryMax=100G -p MemorySwapMax=0 -p CPUQuota=3200% --same-dir \
      $PY content_key_value/asr_cache_uniasr_ja.py --conv-dir "$CONV/$arm/src_$grp" \
      --arm "viola_singing_$arm" --group "$grp" --gpu cuda:0
  done
done
echo "VIOLA SINGING ASR DONE"
