#!/usr/bin/env bash
# Miku 消融：4 臂两阶段训练（Stage1 50ep on e50_add；Stage2 20ep 微调 on output_v2），
# 2 臂并行、总体串行；完成后自动建索引、M4Singer 转换、ASR、CER 汇总。
# 外层用 systemd-run 限制 MemoryMax=100G / CPUQuota=3200%。
set -uo pipefail
ROOT=/data0/xbs66/class_project/SVC/RVC
APPLIO=$ROOT/content_key_value/tmp/applio_repo
WORK=$ROOT/Applio/work/miku_ablation
EXP=$WORK/exp_root
PY=/home/xbs66/.conda/envs/rvc/bin/python
WPY=/home/xbs66/.conda/envs/xbs_wespeaker/bin/python
G1=${MIKU_GPU1:-0}
G2=${MIKU_GPU2:-4}
LOG=$WORK/logs/orchestrator.log
STATUS=$WORK/logs/STATUS.txt
mkdir -p "$WORK/logs"
echo "[$(date '+%F %T')] MIKU ORCHESTRATOR START gpus=$G1,$G2" > "$LOG"
echo "RUNNING $(date '+%F %T')" > "$STATUS"

export PYTHONPATH=$APPLIO PYTHONUNBUFFERED=1
export OMP_NUM_THREADS=8 MKL_NUM_THREADS=8 OPENBLAS_NUM_THREADS=1 NUMEXPR_NUM_THREADS=8
export TMPDIR=$ROOT/content_key_value/tmp
export NUMBA_CACHE_DIR=$TMPDIR/numba_cache MPLCONFIGDIR=$TMPDIR/mplconfig
export APPLIO_CONFIG_DIR=$WORK/config APPLIO_LOGS_DIR=$EXP
export HF_HOME=/data0/xbs66/.cache_hf TORCH_HOME=/data0/xbs66/.cache_torch
export weight_root=$ROOT/assets/weights index_root=$ROOT/logs
export RVC_CUDA_GRAPH=0

run_train() { # exp_name gpu pretrainG bs total_epoch
  local exp_name=$1 gpu=$2 pg=$3 bs=$4 total=$5
  local log=$WORK/logs/train_${exp_name}.log
  echo "[$(date '+%F %T')] train $exp_name gpu=$gpu bs=$bs total=$total" >> "$LOG"
  (
    cd "$APPLIO"
    CUDA_VISIBLE_DEVICES=$gpu $PY rvc/train/train.py "$exp_name" "$total" "$total" \
      "$pg" "$ROOT/assets/pretrained_v2/f0D40k.pth" 0 "$bs" 40000 1 1 0 0 HiFi-GAN 0 > "$log" 2>&1
  )
  local rc=$?
  echo "[$(date '+%F %T')] train $exp_name rc=$rc" >> "$LOG"
  return $rc
}

# ===== Stage 1: 50 epochs on e50_add (phoneme/consonant-add dataset), 2 arms per wave =====
run_train miku_zh_s1  $G1 $WORK/pretrained/miku_zh_f0G40k.pth  8 50 &
P1=$!
run_train miku_jp_s1  $G2 $WORK/pretrained/miku_jp_f0G40k.pth  8 50 &
P2=$!
wait $P1; wait $P2
echo "[$(date '+%F %T')] stage1 wave1 done" >> "$LOG"

run_train miku_jpzh_s1     $G1 $WORK/pretrained/miku_jpzh_f0G40k.pth     8  50 &
P1=$!
run_train miku_dualview_s1 $G2 $WORK/pretrained/miku_dualview_f0G40k.pth 16 50 &
P2=$!
wait $P1; wait $P2
echo "[$(date '+%F %T')] stage1 wave2 done" >> "$LOG"

# ===== seed stage2 from each arm's stage1 checkpoint (epoch 50) =====
for arm in zh jp jpzh dualview; do
  cp "$EXP/miku_${arm}_s1/G_2333333.pth" "$EXP/miku_${arm}_s2/G_2333333.pth"
  cp "$EXP/miku_${arm}_s1/D_2333333.pth" "$EXP/miku_${arm}_s2/D_2333333.pth"
done
echo "[$(date '+%F %T')] copied stage1 checkpoints to stage2" >> "$LOG"

# ===== Stage 2: fine-tune 20 epochs (epochs 51..70) on output_v2 =====
run_train miku_zh_s2  $G1 $WORK/pretrained/miku_zh_f0G40k.pth  8 70 &
P1=$!
run_train miku_jp_s2  $G2 $WORK/pretrained/miku_jp_f0G40k.pth  8 70 &
P2=$!
wait $P1; wait $P2
echo "[$(date '+%F %T')] stage2 wave1 done" >> "$LOG"

run_train miku_jpzh_s2     $G1 $WORK/pretrained/miku_jpzh_f0G40k.pth     8  70 &
P1=$!
run_train miku_dualview_s2 $G2 $WORK/pretrained/miku_dualview_f0G40k.pth 16 70 &
P2=$!
wait $P1; wait $P2
echo "[$(date '+%F %T')] stage2 wave2 done" >> "$LOG"

# ===== build indices =====
echo "[$(date '+%F %T')] building indices" >> "$LOG"
CUDA_VISIBLE_DEVICES=$G1 $PY "$ROOT/Applio/scripts/build_miku_indices.py" >> "$LOG" 2>&1
echo "[$(date '+%F %T')] indices done" >> "$LOG"

# ===== evaluate: M4Singer data100 conversions (2 jobs parallel per wave) =====
run_conv() { # tag embedder gpu rate model index_or_empty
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
  echo "[$(date '+%F %T')] conv $tag done" >> "$LOG"
}
conv_pair() {
  run_conv "$1" "$2" $G1 "$3" "$4" "${5:-}" &
  local p1=$!
  run_conv "$6" "$7" $G2 "$8" "$9" "${10:-}" &
  local p2=$!
  wait $p1; wait $p2
}
model_of() { ls "$EXP/$1/$1"_*e_*s.pth 2>/dev/null | sort -V | tail -1; }
IDX=$WORK/indexes
MZH=$(model_of miku_zh_s2); MJP=$(model_of miku_jp_s2); MJPZH=$(model_of miku_jpzh_s2); MDV=$(model_of miku_dualview_s2)
echo "models: $MZH | $MJP | $MJPZH | $MDV" >> "$LOG"

conv_pair miku_zh_r075 zh 0.75 "$MZH" "$IDX/miku_zh.index" \
          miku_jp_r075 jp 0.75 "$MJP" "$IDX/miku_jp.index"
conv_pair miku_zh_r0 zh 0.0 "$MZH" "" \
          miku_jp_r0 jp 0.0 "$MJP" ""
conv_pair miku_jpzh_r075 jpzh 0.75 "$MJPZH" "$IDX/miku_jpzh.index" \
          miku_dualview_zhq_r075 zh 0.75 "$MDV" "$IDX/miku_dualview_mix.index"
conv_pair miku_jpzh_r0 jpzh 0.0 "$MJPZH" "" \
          miku_dualview_zhq_r0 zh 0.0 "$MDV" ""
run_conv miku_dualview_jpq_r075 jp $G1 0.75 "$MDV" "$IDX/miku_dualview_mix.index" &
p1=$!
run_conv miku_dualview_jpq_r0 jp $G2 0.0 "$MDV" "" &
p2=$!
wait $p1; wait $p2
echo "[$(date '+%F %T')] conversions done" >> "$LOG"

# ===== ASR + CER report (include baseline) =====
ARMS="miku_base_r0 miku_base_r075 miku_zh_r0 miku_zh_r075 miku_jp_r0 miku_jp_r075 miku_jpzh_r0 miku_jpzh_r075 miku_dualview_zhq_r0 miku_dualview_zhq_r075 miku_dualview_jpq_r0 miku_dualview_jpq_r075"
echo "[$(date '+%F %T')] ASR start" >> "$LOG"
CUDA_VISIBLE_DEVICES=$G1 $WPY "$ROOT/Applio/scripts/eval_arms.py" --asr --language zh --device cuda:0 --arms $ARMS >> "$LOG" 2>&1
echo "[$(date '+%F %T')] ASR done" >> "$LOG"
$PY "$ROOT/Applio/scripts/eval_arms.py" --report --language zh --arms $ARMS > "$WORK/logs/cer_report.txt" 2>&1
cp "$ROOT/Applio/work/results/cer_summary_zh.csv" "$ROOT/Applio/work/results/miku_cer_summary_zh.csv" 2>/dev/null || true
cp "$ROOT/Applio/work/results/cer_summary_viola_zh.csv" "$ROOT/Applio/work/results/cer_summary_zh.csv" 2>/dev/null || true
echo "[$(date '+%F %T')] ALL DONE" >> "$LOG"
echo "DONE $(date '+%F %T')" > "$STATUS"
