#!/bin/bash
# Convert an uploaded song: separate dry vocal, then RVC-infer with a model.
# Usage: pipeline_convert.sh <job_dir> <model_pth> <index_path> <uploaded_audio>
set -uo pipefail
JOB_DIR=$1; MODEL=$2; INDEX=$3; SRC=$4
ROOT=$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)
WEBDEMO="$ROOT/miku/webdemo"
RVC="$ROOT"
MIKU="$ROOT/../miku"
SEP_VENV="$WEBDEMO/../.sep_venv"
UVR="$WEBDEMO/../r906/uvr_models"
PY=${PY:-/home/xbs66/.conda/envs/rvc/bin/python}

stage() { echo "STAGE $1" >> "$JOB_DIR/status.txt"; }
stage_done() { echo "DONE $1" >> "$JOB_DIR/status.txt"; }
fail() { echo "FAIL $1" >> "$JOB_DIR/status.txt"; exit 1; }

export PYTHONDONTWRITEBYTECODE=1
export PYTHONPATH="$RVC"
export TMPDIR="$MIKU/.cache/tmp"
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
mkdir -p "$JOB_DIR"

GPU=$(nvidia-smi --query-gpu=index,memory.used,utilization.gpu --format=csv,noheader,nounits | awk '$2<200 && $3==0 {print $1; exit}')
[ -z "$GPU" ] && GPU=0
export CUDA_VISIBLE_DEVICES=$GPU

stage separate
ffmpeg -y -loglevel error -i "$SRC" -ar 44100 -ac 2 -c:a pcm_s16le "$JOB_DIR/input.wav" || fail separate
export PYTHONPATH=""
export HF_ENDPOINT=https://hf-mirror.com
"$SEP_VENV/bin/audio-separator" "$JOB_DIR/input.wav" -m vocals_mel_band_roformer.ckpt \
  --model_file_dir "$UVR" --output_dir "$JOB_DIR" --output_format WAV >> "$JOB_DIR/log.txt" 2>&1 || fail separate
VOC=$(ls "$JOB_DIR"/*_\(vocals\)_*.wav 2>/dev/null | head -1)
[ -z "$VOC" ] && fail separate
stage_done separate

stage convert
export PYTHONPATH="$RVC"
cd "$RVC"
"$PY" infer/cli.py --model "$MODEL" --index "$INDEX" --index-rate 0.5 \
  --input "$VOC" --output "$JOB_DIR/converted.wav" --overwrite >> "$JOB_DIR/log.txt" 2>&1 || fail convert
stage_done convert
echo "ALL-DONE" >> "$JOB_DIR/status.txt"
