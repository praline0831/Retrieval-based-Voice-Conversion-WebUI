#!/usr/bin/env bash
# Usage: run_viola_finetune.sh <stage> <source_exp> <end_epoch> <freeze_ddsp:0/1>
set -euo pipefail
ROOT=/data0/xbs66/class_project/SVC/RVC
STAGE=$1; SOURCE=$2; END_EPOCH=$3; FREEZE_DDSP=$4
PY=/home/xbs66/.conda/envs/rvc/bin/python
cd "$ROOT"
$PY -I prematch/prepare_viola_finetune.py --stage "$STAGE" --source "$SOURCE" --end-epoch "$END_EPOCH"
EXP="${VIOLA_BASE_EXP:-viola_ts3}_${STAGE}"
SINGING_DIR=${VIOLA_SINGING_DIR:-$ROOT/content_key_value/features/viola_ts3_singing}
SAVES=$(python -I -c "print(','.join(str(x) for x in range($((END_EPOCH-30)), $END_EPOCH+1, 10)))")
systemd-run --user --scope -p MemoryMax=100G -p MemorySwapMax=0 -p CPUQuota=1600% --same-dir \
  env CUDA_VISIBLE_DEVICES=2 OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 \
  NUMEXPR_NUM_THREADS=4 RVC_NUM_WORKERS=2 RVC_FORCE_FP32=1 RVC_LEARNING_RATE=0.00002 \
  RVC_PAIRED_VIEWS="$([ "$STAGE" = b4 ] && echo 1 || echo 0)" \
  RVC_FREEZE_DDSP="$FREEZE_DDSP" RVC_SAVE_EPOCHS="$SAVES" RVC_WEIGHT_ROOT=assets/weights \
  RVC_SINGING_DIR="$SINGING_DIR" \
  weight_root=assets/weights index_root=logs \
  $PY train/train.py -e "$EXP" -sr 48k -v v2 -f0 1 -l 0 -se 1 -bs 4 -sw 1 -c 0 \
  -pg assets/pretrained_v2/f0G48k.pth -pd assets/pretrained_v2/f0D48k.pth -te "$END_EPOCH" \
  > "prematch/train_${EXP}.log" 2>&1
echo "DONE $EXP"
