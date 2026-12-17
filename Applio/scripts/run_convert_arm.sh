#!/usr/bin/env bash
# 将中文评测集（M4Singer 四声部 100 句）转换为 viola 音色：单臂全声部
# 用法: run_convert_arm.sh <arm> <gpu> [rate]  (rate=0 表示不检索)
set -euo pipefail

ROOT=/data0/xbs66/class_project/SVC/RVC
WORK=$ROOT/Applio/work
PY=/home/xbs66/.conda/envs/rvc/bin/python
SRC=/data0/xbs66/class_project/SVC/eval/data100

ARM=$1
GPU=$2
RATE=${3:-0.75}
case "$ARM" in
  viola_cv_clean) EMB=cv ;;
  viola_zh_clean) EMB=zh ;;
  viola_jpzh_clean) EMB=jpzh ;;
  *) echo "unknown arm $ARM"; exit 1 ;;
esac

MODEL=$(ls "$WORK/arms/$ARM"/${ARM}_*e_*s.pth 2>/dev/null | sort -V | tail -1)
if [ -z "$MODEL" ]; then echo "model pth not found for $ARM"; exit 1; fi
TAG=$(python3 -c "r=$RATE; print('r0' if r==0 else ('r%03d' % round(r*100)))")
OUT=$WORK/converted/${ARM}_${TAG}
IDX=$WORK/indexes/${ARM}.index
if [ "$TAG" = "r0" ]; then IDX=""; fi

export CUDA_VISIBLE_DEVICES=$GPU
export OMP_NUM_THREADS=8 MKL_NUM_THREADS=8 OPENBLAS_NUM_THREADS=1 NUMEXPR_NUM_THREADS=8
export TMPDIR=$ROOT/content_key_value/tmp
export NUMBA_CACHE_DIR=$TMPDIR/numba_cache MPLCONFIGDIR=$TMPDIR/mplconfig
export HF_HOME=/data0/xbs66/.cache_hf TORCH_HOME=/data0/xbs66/.cache_torch
export weight_root=$ROOT/assets/weights index_root=$ROOT/logs
export RVC_SEED=ablation_20261217
export RVC_CUDA_GRAPH=0

if [ -z "$IDX" ]; then
  for GRP in tenor soprano alto bass; do
    echo "== $ARM $TAG $GRP =="
    $PY "$ROOT/Applio/scripts/convert_arm.py" --embedder "$EMB" --model "$MODEL" \
      --input "$SRC/src_$GRP" --output "$OUT/src_$GRP" \
      --f0-method rmvpe --index-rate 0.0 --protect 0.33 --rms-mix-rate 1.0 --overwrite
  done
else
  for GRP in tenor soprano alto bass; do
    echo "== $ARM $TAG $GRP =="
    $PY "$ROOT/Applio/scripts/convert_arm.py" --embedder "$EMB" --model "$MODEL" \
      --input "$SRC/src_$GRP" --output "$OUT/src_$GRP" \
      --index "$IDX" --f0-method rmvpe --index-rate "$RATE" --protect 0.33 --rms-mix-rate 1.0 --overwrite
  done
fi
echo "DONE $ARM $TAG"
