#!/usr/bin/env bash
# 原版软拼接成本消融：k=4，lambda=0.05，固定种子。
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
  DST="$OUT/D/src_$GRP"
  echo "[run] soft k=4 lambda=0.05 $GRP -> $DST"
  systemd-run --user --scope -p MemoryMax=100G -p MemorySwapMax=0 --same-dir \
    env CUDA_VISIBLE_DEVICES=$GPU $PY content_key_value/reselect_convert.py \
      --mode D --soft-concat --k 4 --bonus 0.05 --gate f0 \
      --input "$SRC/src_$GRP" --output "$DST" --overwrite
done
echo "[done] soft k=4 lambda=0.05 -> $OUT"
