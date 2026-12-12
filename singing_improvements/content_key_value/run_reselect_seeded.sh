#!/usr/bin/env bash
# 固定种子的候选重选 C/D/E 三臂对照（2026-12-11）。
# 修复：reselect_convert.py 逐文件设置 RVC_SEED；所有臂统一测量真后继命中。
set -euo pipefail
ROOT=/data0/xbs66/class_project/SVC/RVC
PY=/home/xbs66/.conda/envs/rvc/bin/python
SRC=/data0/xbs66/class_project/SVC/eval/svcc_ja_v2
OUT=$ROOT/content_key_value/converted_ja_reselect_v3_seeded
GPU=${R_GPU:-2}
cd "$ROOT"
export OMP_NUM_THREADS=8 MKL_NUM_THREADS=8 OPENBLAS_NUM_THREADS=8 \
       RVC_SEED=reselect RVC_CUDA_GRAPH=0

for MODE in C D E; do
  for GRP in tenor soprano; do
    DST="$OUT/$MODE/src_$GRP"
    echo "[run] mode=$MODE $GRP -> $DST"
    systemd-run --user --scope -p MemoryMax=100G -p MemorySwapMax=0 --same-dir \
      env CUDA_VISIBLE_DEVICES=$GPU $PY content_key_value/reselect_convert.py \
        --mode "$MODE" --bonus 0.3 --gate f0 \
        --input "$SRC/src_$GRP" --output "$DST" --overwrite
  done
done
echo "[done] C/D/E 三臂转换完成 -> $OUT"
