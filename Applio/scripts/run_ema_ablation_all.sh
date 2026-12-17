#!/usr/bin/env bash
# 串行调度：5 臂训练（2 臂并行、总体串行）→ 建索引 → M4Singer 转换 + ASR + CER 汇总
# 资源由外层 systemd-run cgroup 限制：MemoryMax=100G, CPUQuota=3200%
set -uo pipefail
ROOT=/data0/xbs66/class_project/SVC/RVC
APPLIO=$ROOT/content_key_value/tmp/applio_repo
WORK=$ROOT/Applio/work/ema_ablation
EXP=$WORK/exp_root
PY=/home/xbs66/.conda/envs/rvc/bin/python
WPY=/home/xbs66/.conda/envs/xbs_wespeaker/bin/python
G1=${EMA_GPU1:-0}
G2=${EMA_GPU2:-4}
LOG=$WORK/logs/orchestrator.log
STATUS=$WORK/logs/STATUS.txt
echo "[$(date '+%F %T')] ORCHESTRATOR START gpus=$G1,$G2" > "$LOG"
echo "RUNNING $(date '+%F %T')" > "$STATUS"

export PYTHONPATH=$APPLIO PYTHONUNBUFFERED=1
export OMP_NUM_THREADS=8 MKL_NUM_THREADS=8 OPENBLAS_NUM_THREADS=1 NUMEXPR_NUM_THREADS=8
export TMPDIR=$ROOT/content_key_value/tmp
export NUMBA_CACHE_DIR=$TMPDIR/numba_cache MPLCONFIGDIR=$TMPDIR/mplconfig
export APPLIO_CONFIG_DIR=$WORK/config APPLIO_LOGS_DIR=$EXP
export HF_HOME=/data0/xbs66/.cache_hf TORCH_HOME=/data0/xbs66/.cache_torch
export weight_root=$ROOT/assets/weights index_root=$ROOT/logs

run_train() { # arm gpu pg bs
  local arm=$1 gpu=$2 pg=$3 bs=$4
  local log=$WORK/logs/train_${arm}.log
  echo "[$(date '+%F %T')] train $arm gpu=$gpu bs=$bs" >> "$LOG"
  (
    cd "$APPLIO"
    CUDA_VISIBLE_DEVICES=$gpu $PY rvc/train/train.py "$arm" 50 50 "$pg" "$ROOT/assets/pretrained_v2/f0D48k.pth" 0 "$bs" 48000 1 1 0 0 HiFi-GAN 0 > "$log" 2>&1
  )
  local rc=$?
  echo "[$(date '+%F %T')] train $arm rc=$rc" >> "$LOG"
  return $rc
}

# ---- Stage 1: training 5 arms in pairs, serial between pairs ----
run_train ema_repro_cv  $G1 $ROOT/assets/pretrained_v2/f0G48k.pth 16 &
P1=$!
run_train ema_repro_zh  $G2 $WORK/pretrained/ema_repro_zh_f0G48k.pth 16 &
P2=$!
wait $P1; wait $P2
echo "[$(date '+%F %T')] wave1 done" >> "$LOG"

run_train ema_repro_jp   $G1 $WORK/pretrained/ema_repro_jp_f0G48k.pth 16 &
P1=$!
run_train ema_repro_jpzh $G2 $WORK/pretrained/ema_repro_jpzh_f0G48k.pth 16 &
P2=$!
wait $P1; wait $P2
echo "[$(date '+%F %T')] wave2 done" >> "$LOG"

run_train ema_repro_dualview $G1 $WORK/pretrained/ema_repro_dualview_f0G48k.pth 32
echo "[$(date '+%F %T')] wave3 done" >> "$LOG"

# ---- Stage 2: build flat indexes ----
echo "[$(date '+%F %T')] building indexes" >> "$LOG"
CUDA_VISIBLE_DEVICES=$G1 $PY "$ROOT/Applio/scripts/build_ema_indices.py" >> "$LOG" 2>&1

# ---- Stage 3: conversions (2 jobs parallel, serial waves) ----
run_conv() { # out_tag embedder gpu rate model index_or_empty
  local tag=$1 emb=$2 gpu=$3 rate=$4 model=$5 idx=${6:-}
  local log=$WORK/logs/conv_${tag}.log
  echo "[$(date '+%F %T')] conv $tag gpu=$gpu rate=$rate" >> "$LOG"
  (
    export CUDA_VISIBLE_DEVICES=$gpu RVC_CUDA_GRAPH=0 RVC_SEED=ablation_20261217
    for GRP in tenor soprano alto bass; do
      $PY "$ROOT/Applio/scripts/convert_arm.py" --embedder $emb --model "$model" \
        --input /data0/xbs66/class_project/SVC/eval/data100/src_$GRP \
        --output "$ROOT/Applio/work/converted/${tag}/src_$GRP" \
        ${idx:+--index "$idx"} --f0-method rmvpe --index-rate $rate --protect 0.33 --rms-mix-rate 1.0 --overwrite >> "$log" 2>&1
    done
  )
  echo "[$(date '+%F %T')] conv $tag done rc=$?" >> "$LOG"
}

model_of() { ls "$EXP/$1/$1"_*e_*s.pth 2>/dev/null | sort -V | tail -1; }
IDX=$WORK/indexes
MCV=$(model_of ema_repro_cv); MZH=$(model_of ema_repro_zh); MJP=$(model_of ema_repro_jp); MJPZH=$(model_of ema_repro_jpzh); MDV=$(model_of ema_repro_dualview)
echo "models: $MCV | $MZH | $MJP | $MJPZH | $MDV" >> "$LOG"

conv_pair() {
  run_conv "$1" "$2" $G1 "$3" "$4" "${5:-}" & local p1=$!
  run_conv "$6" "$7" $G2 "$8" "$9" "${10:-}" & local p2=$!
  wait $p1; wait $p2
}
conv_pair ema_cv_r075 cv 0.75 "$MCV" "$IDX/ema_repro_cv.index" \
          ema_cv_r0 cv 0.0 "$MCV" ""
conv_pair ema_zh_r075 zh 0.75 "$MZH" "$IDX/ema_repro_zh.index" \
          ema_zh_r0 zh 0.0 "$MZH" ""
conv_pair ema_jp_r075 jp 0.75 "$MJP" "$IDX/ema_repro_jp.index" \
          ema_jp_r0 jp 0.0 "$MJP" ""
conv_pair ema_jpzh_r075 jpzh 0.75 "$MJPZH" "$IDX/ema_repro_jpzh.index" \
          ema_jpzh_r0 jpzh 0.0 "$MJPZH" ""
conv_pair ema_dualview_zhq_r075 zh 0.75 "$MDV" "$IDX/ema_repro_dualview_mix.index" \
          ema_dualview_jpq_r075 jp 0.75 "$MDV" "$IDX/ema_repro_dualview_mix.index"
conv_pair ema_dualview_zhq_r0 zh 0.0 "$MDV" "" \
          ema_dualview_jpq_r0 jp 0.0 "$MDV" ""
echo "[$(date '+%F %T')] conversions done" >> "$LOG"

# ---- Stage 4: ASR (force zh) + CER report ----
ARMS="ema_cv_r075 ema_cv_r0 ema_zh_r075 ema_zh_r0 ema_jp_r075 ema_jp_r0 ema_jpzh_r075 ema_jpzh_r0 ema_dualview_zhq_r075 ema_dualview_zhq_r0 ema_dualview_jpq_r075 ema_dualview_jpq_r0"
echo "[$(date '+%F %T')] ASR start" >> "$LOG"
CUDA_VISIBLE_DEVICES=$G1 $WPY "$ROOT/Applio/scripts/eval_arms.py" --asr --language zh --device cuda:0 --arms $ARMS >> "$LOG" 2>&1
echo "[$(date '+%F %T')] ASR done" >> "$LOG"
$PY "$ROOT/Applio/scripts/eval_arms.py" --report --language zh --arms $ARMS > "$WORK/logs/cer_report.txt" 2>&1
cp "$ROOT/Applio/work/results/cer_summary_zh.csv" "$ROOT/Applio/work/results/ema_cer_summary_zh.csv" 2>/dev/null || true
cp "$ROOT/Applio/work/results/cer_summary_viola_zh.csv" "$ROOT/Applio/work/results/cer_summary_zh.csv" 2>/dev/null || true
echo "[$(date '+%F %T')] ALL DONE" >> "$LOG"
echo "DONE $(date '+%F %T')" > "$STATUS"
