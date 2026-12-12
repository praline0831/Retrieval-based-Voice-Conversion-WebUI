#!/usr/bin/env bash
# 原版 CAT C/F：日语 CER + F0 保持 + SingMOS。
set -euo pipefail
ROOT=/data0/xbs66/class_project/SVC/RVC
CONV=${CAT_DIR:-$ROOT/content_key_value/converted_ja_cat_original}
OUT=$ROOT/content_key_value/eval_out
SRC=/data0/xbs66/class_project/SVC/eval/svcc_ja_v2
WSPY=/home/xbs66/.conda/envs/xbs_wespeaker/bin/python
GPU=${KV_GPU:-1}
ARMS=${CAT_ARMS:-C F}
TAG=${CAT_TAG:-cat_original}
export MODELSCOPE_CACHE=/data0/xbs66/.cache_modelscope
cd "$ROOT"
for arm in $ARMS; do
  for grp in tenor soprano; do
    echo "== [ASR] $arm / $grp =="
    CUDA_VISIBLE_DEVICES=$GPU systemd-run --user --scope -p MemoryMax=100G -p MemorySwapMax=0 -p CPUQuota=3200% --same-dir \
      $WSPY content_key_value/asr_cache_uniasr_ja.py \
        --conv-dir "$CONV/$arm/src_$grp" --arm "ja_${TAG}_$arm" \
        --group "$grp" --gpu cuda:0
    echo "== [F0] $arm / $grp =="
    $WSPY evaluation/scripts/f0_eval.py "$SRC/src_$grp" "$CONV/$arm/src_$grp" \
      "$OUT/f0_${TAG}_${arm}_${grp}.csv" \
      > "$OUT/f0_${TAG}_${arm}_${grp}.log" 2>&1
  done
done
if [ "${RUN_SINGMOS:-1}" = 1 ]; then
  echo "== [SingMOS] $ARMS =="
  CUDA_VISIBLE_DEVICES=$GPU $WSPY content_key_value/score_singmos.py \
    --dir "$(basename "$CONV")" --arms $ARMS --tag "$TAG" --device cuda:0
fi
echo "CAT $TAG ASR/F0 DONE"
