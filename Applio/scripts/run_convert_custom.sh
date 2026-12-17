#\!/usr/bin/env bash
# 用法: run_convert_custom.sh <out_tag> <embedder> <gpu> <rate> <model_pth> <index_path_or_empty>
set -euo pipefail
ROOT=/data0/xbs66/class_project/SVC/RVC
PY=/home/xbs66/.conda/envs/rvc/bin/python
SRC=/data0/xbs66/class_project/SVC/eval/data100
OUTTAG=$1; EMB=$2; GPU=$3; RATE=$4; MODEL=$5; IDX=${6:-}
export CUDA_VISIBLE_DEVICES=$GPU RVC_CUDA_GRAPH=0 RVC_SEED=ablation_20261217
export OMP_NUM_THREADS=8 MKL_NUM_THREADS=8 OPENBLAS_NUM_THREADS=1 NUMEXPR_NUM_THREADS=8
export TMPDIR=$ROOT/content_key_value/tmp
export NUMBA_CACHE_DIR=$TMPDIR/numba_cache MPLCONFIGDIR=$TMPDIR/mplconfig
export HF_HOME=/data0/xbs66/.cache_hf TORCH_HOME=/data0/xbs66/.cache_torch
export weight_root=$ROOT/assets/weights index_root=$ROOT/logs
for GRP in tenor soprano alto bass; do
  echo "== $OUTTAG $GRP =="
  $PY $ROOT/Applio/scripts/convert_arm.py --embedder $EMB --model "$MODEL" \
    --input $SRC/src_$GRP --output $ROOT/Applio/work/converted/${OUTTAG}/src_$GRP \
    ${IDX:+--index "$IDX"} --f0-method rmvpe --index-rate $RATE --protect 0.33 --rms-mix-rate 1.0 --overwrite
done
echo DONE $OUTTAG
