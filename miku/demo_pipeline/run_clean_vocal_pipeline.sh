#!/usr/bin/env bash
set -euo pipefail

# Full cleaning pipeline for one demo song:
#   1) separate vocals from mixed song
#   2) split lead vocal from backing vocals
#   3) remove reverb from the lead vocal
# Usage: run_clean_vocal_pipeline.sh <input_song> <song_name> [work_root]

INPUT=${1:?usage: run_clean_vocal_pipeline.sh <input_song> <song_name> [work_root]}
SONG=${2:?usage: run_clean_vocal_pipeline.sh <input_song> <song_name> [work_root]}
WORK_ROOT=${3:-/data0/xbs66/class_project/SVC/RVC/miku/clean_order_work}

HERE=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
SEP_DIR="$WORK_ROOT/$SONG/01_separate"
DEHARMONY_DIR="$WORK_ROOT/$SONG/02_deharmony"
DEREVERB_DIR="$WORK_ROOT/$SONG/03_dereverb"

mkdir -p "$SEP_DIR" "$DEHARMONY_DIR" "$DEREVERB_DIR"

echo "[$(date '+%F %T')] separate vocals"
"$HERE/run_separate_vocals.sh" "$INPUT" "$SEP_DIR"

VOCALS=$(find "$SEP_DIR" -maxdepth 1 -type f -name '*vocals*.wav' ! -name '*other*' | sort | head -1)
if [ -z "$VOCALS" ]; then
  VOCALS=$(find "$SEP_DIR" -maxdepth 1 -type f -name '*.wav' | sort | head -1)
fi
if [ -z "$VOCALS" ]; then
  echo "No separated vocal file found in $SEP_DIR" >&2
  exit 1
fi

echo "[$(date '+%F %T')] deharmony"
"$HERE/run_deharmony.sh" "$VOCALS" "$DEHARMONY_DIR"

LEAD=$(find "$DEHARMONY_DIR" -maxdepth 1 -type f -name '*(Vocals)*.wav' | sort | head -1)
if [ -z "$LEAD" ]; then
  echo "No lead vocal stem found in $DEHARMONY_DIR" >&2
  exit 1
fi

echo "[$(date '+%F %T')] dereverb"
"$HERE/run_dereverb.sh" "$LEAD" "$DEREVERB_DIR"

FINAL=$(find "$DEREVERB_DIR" -maxdepth 1 -type f -name '*(No Reverb)*.wav' | sort | head -1)
if [ -z "$FINAL" ]; then
  echo "No dereverbed lead vocal found in $DEREVERB_DIR" >&2
  exit 1
fi

echo "[$(date '+%F %T')] done"
echo "$FINAL"
