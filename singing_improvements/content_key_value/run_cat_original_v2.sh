#!/usr/bin/env bash
# 原版 CAT 审计版三臂：
# C = RVC L2 top-4 + 1/d²；O = 余弦 top-4 + 均匀平均（原版 kNN-VC 基线）；
# F = 修正后的完整 CAT（余弦初始近邻 + 软拼接 + F0 + 权重优化）。
set -euo pipefail
ROOT=/data0/xbs66/class_project/SVC/RVC
PY=/home/xbs66/.conda/envs/rvc/bin/python
SRC=/data0/xbs66/class_project/SVC/eval/svcc_ja_v2
OUT=$ROOT/content_key_value/converted_ja_cat_original_v2
GPU=${R_GPU:-2}
cd "$ROOT"
export OMP_NUM_THREADS=8 MKL_NUM_THREADS=8 OPENBLAS_NUM_THREADS=8 \
       RVC_SEED=originalcat RVC_CUDA_GRAPH=0
for MODE in C O F; do
  for GRP in tenor soprano; do
    DST="$OUT/$MODE/src_$GRP"
    extra=(); mode_arg=C
    if [ "$MODE" = O ]; then
      extra=(--cosine-baseline --uniform-weights --index-rate 1.0 --protect 0.5)
    elif [ "$MODE" = F ]; then
      mode_arg=D
      extra=(--original-cat --weight-opt --bonus 0.3 --weight-steps 1000
             --index-rate 1.0 --protect 0.5
             --ref-f0 "$ROOT/content_key_value/features/viola_lib/f0_50hz.npy")
    fi
    echo "[run] CAT audit $MODE $GRP -> $DST"
    systemd-run --user --scope -p MemoryMax=100G -p MemorySwapMax=0 --same-dir \
      env CUDA_VISIBLE_DEVICES=$GPU $PY content_key_value/reselect_convert.py \
        --mode "$mode_arg" --k 4 --K 32 "${extra[@]}" \
        --input "$SRC/src_$GRP" --output "$DST" --overwrite
  done
done
echo "[done] CAT audit C/O/F -> $OUT"
