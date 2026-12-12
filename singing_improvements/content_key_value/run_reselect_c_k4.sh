#!/usr/bin/env bash
# 软拼接成本实验的严格对照：同一索引/门控/种子，k=4，无连续性奖励。
set -euo pipefail
ROOT=/data0/xbs66/class_project/SVC/RVC
PY=/home/xbs66/.conda/envs/rvc/bin/python
SRC=/data0/xbs66/class_project/SVC/eval/svcc_ja_v2
OUT=$ROOT/content_key_value/converted_ja_reselect_v4_soft_k4_l005
GPU=${R_GPU:-2}
cd "$ROOT"
export OMP_NUM_THREADS=8 MKL_NUM_THREADS=8 OPENBLAS_NUM_THREADS=8 \
       RVC_SEED=reselect RVC_CUDA_GRAPH=0
for GRP in tenor soprano; do
  DST="$OUT/C/src_$GRP"
  echo "[run] C k=4 $GRP -> $DST"
  systemd-run --user --scope -p MemoryMax=100G -p MemorySwapMax=0 --same-dir \
    env CUDA_VISIBLE_DEVICES=$GPU $PY content_key_value/reselect_convert.py \
      --mode C --k 4 --gate f0 \
      --input "$SRC/src_$GRP" --output "$DST" --overwrite
done
echo "[done] C k=4 -> $OUT"
