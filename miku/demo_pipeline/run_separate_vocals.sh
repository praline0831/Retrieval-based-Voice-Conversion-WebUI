#!/usr/bin/env bash
set -euo pipefail

# Separate vocals from a mixed song with Mel-RoFormer.
# Usage: run_separate_vocals.sh <input_song> <output_dir>

INPUT=${1:?usage: run_separate_vocals.sh <input_song> <output_dir>}
OUTPUT=${2:?usage: run_separate_vocals.sh <input_song> <output_dir>}

ROOT=/data0/xbs66/class_project/SVC/RVC
MIKU="$ROOT/miku"
SEP="$MIKU/.sep_venv/bin/audio-separator"
MODEL_DIR="$MIKU/r906/uvr_models"
MODEL=vocals_mel_band_roformer.ckpt
GPU=${GPU:-7}

export PYTHONPATH=""
export PYTHONDONTWRITEBYTECODE=1
export TMPDIR="$MIKU/.cache/tmp"
export HF_ENDPOINT=https://hf-mirror.com
export OMP_NUM_THREADS=1
export MKL_NUM_THREADS=1
export CUDA_VISIBLE_DEVICES="$GPU"

mkdir -p "$OUTPUT" "$MIKU/.cache/tmp"
"$SEP" "$INPUT" \
  -m "$MODEL" \
  --model_file_dir "$MODEL_DIR" \
  --output_dir "$OUTPUT" \
  --output_format WAV
