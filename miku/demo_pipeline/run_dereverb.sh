#!/usr/bin/env bash
set -euo pipefail

# Remove reverberation from a lead vocal with UVR-DeEcho-DeReverb.
# Usage: run_dereverb.sh <lead_vocal.wav> <output_dir>

INPUT=${1:?usage: run_dereverb.sh <lead_vocal.wav> <output_dir>}
OUTPUT=${2:?usage: run_dereverb.sh <lead_vocal.wav> <output_dir>}

ROOT=/data0/xbs66/class_project/SVC/RVC
MIKU="$ROOT/miku"
SEP="$MIKU/.sep_venv/bin/audio-separator"
MODEL_DIR=/data0/xbs66/class_project/SVC/miku/r906/uvr_models
MODEL=UVR-DeEcho-DeReverb.pth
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
