#!/usr/bin/env bash
# kNN-SVC 原版 CAT：真实 k=4，软余弦拼接成本 + F0 成本 + 推理权重优化。
# C = 同索引/同种子/同 k=4 基线；F = 完整 CAT。
set -euo pipefail
ROOT=/data0/xbs66/class_project/SVC/RVC
PY=/home/xbs66/.conda/envs/rvc/bin/python
SRC=/data0/xbs66/class_project/SVC/eval/svcc_ja_v2
OUT=$ROOT/content_key_value/converted_ja_cat_original
GPU=${R_GPU:-2}
cd "$ROOT"
export OMP_NUM_THREADS=8 MKL_NUM_THREADS=8 OPENBLAS_NUM_THREADS=8 \
       RVC_SEED=originalcat RVC_CUDA_GRAPH=0
for MODE in C F; do
  for GRP in tenor soprano; do
    DST="$OUT/$MODE/src_$GRP"
    extra=()
    mode_arg=C
    if [ "$MODE" = F ]; then
      mode_arg=D
      extra=(--original-cat --weight-opt --bonus 0.3 --weight-steps 1000
             --ref-f0 "$ROOT/content_key_value/features/viola_lib/f0_50hz.npy")
    fi
    echo "[run] original CAT $MODE $GRP -> $DST"
    systemd-run --user --scope -p MemoryMax=100G -p MemorySwapMax=0 --same-dir \
      env CUDA_VISIBLE_DEVICES=$GPU $PY content_key_value/reselect_convert.py \
        --mode "$mode_arg" --k 4 --K 32 "${extra[@]}" \
        --input "$SRC/src_$GRP" --output "$DST" --overwrite
  done
done
echo "[done] original CAT C/F -> $OUT"
