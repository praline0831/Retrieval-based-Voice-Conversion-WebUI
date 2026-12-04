#!/usr/bin/env bash
set -euo pipefail

# Split lead vocal from backing vocals with Mel-Band RoFormer Karaoke Gabox v2.
# The "Vocals" stem is the lead vocal; "Instrumental" is mainly backing vocal here.
# Usage: run_deharmony.sh <input_vocals.wav> <output_dir>

INPUT=${1:?usage: run_deharmony.sh <input_vocals.wav> <output_dir>}
OUTPUT=${2:?usage: run_deharmony.sh <input_vocals.wav> <output_dir>}

ROOT=/data0/xbs66/class_project/SVC/RVC
MIKU="$ROOT/miku"
SEP="$MIKU/.sep_venv/bin/audio-separator"
MODEL_DIR=/data0/xbs66/class_project/SVC/miku/r906/uvr_models
MODEL=mel_band_roformer_karaoke_gabox_v2.ckpt
GPU=${GPU:-7}

export PYTHONPATH=""
export PYTHONDONTWRITEBYTECODE=1
export TMPDIR="$MIKU/.cache/tmp"
export HF_HUB_OFFLINE=1
export OMP_NUM_THREADS=1
export MKL_NUM_THREADS=1
export CUDA_VISIBLE_DEVICES="$GPU"

mkdir -p "$OUTPUT" "$MIKU/.cache/tmp"
"$SEP" "$INPUT" \
  -m "$MODEL" \
  --model_file_dir "$MODEL_DIR" \
  --output_dir "$OUTPUT" \
  --output_format WAV
