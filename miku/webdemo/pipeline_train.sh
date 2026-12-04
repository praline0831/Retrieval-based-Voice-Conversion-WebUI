#!/bin/bash
# Full pipeline for one uploaded Miku song:
#   separate dry vocal -> postprocess filter -> fine-tune -> extract model
# Usage: pipeline_train.sh <job_dir> <song_name> <uploaded_audio> <epochs>
set -uo pipefail
JOB_DIR=$1; NAME=$2; SRC=$3; EPOCHS=${4:-10}
BASE_EPOCH=50
TOTAL_EPOCH=$((BASE_EPOCH + EPOCHS))
ROOT=$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)
WEBDEMO="$ROOT/miku/webdemo"
RVC="$ROOT"
MIKU="$ROOT/../miku"
SONG_DIR="$WEBDEMO/songs/$NAME"
SEP_VENV="$WEBDEMO/../.sep_venv"
UVR="$WEBDEMO/../r906/uvr_models"
PY=${PY:-/home/xbs66/.conda/envs/rvc/bin/python}
EXP_NAME=miku_official_40k_e50_ft_${NAME}_melrof
EXP="$MIKU/exp/$EXP_NAME"

stage() { echo "STAGE $1" >> "$JOB_DIR/status.txt"; }
stage_done() { echo "DONE $1" >> "$JOB_DIR/status.txt"; }
fail() { echo "FAIL $1" >> "$JOB_DIR/status.txt"; exit 1; }

export PYTHONDONTWRITEBYTECODE=1
export PYTHONPATH="$RVC"
export TMPDIR="$MIKU/.cache/tmp"
export XDG_CACHE_HOME="$MIKU/.cache"
export TORCH_HOME="$MIKU/.cache/torch"
export MPLCONFIGDIR="$MIKU/.cache/matplotlib"
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export MALLOC_ARENA_MAX=2
mkdir -p "$JOB_DIR" "$SONG_DIR"

GPU=$(nvidia-smi --query-gpu=index,memory.used,utilization.gpu --format=csv,noheader,nounits | awk '$2<200 && $3==0 {print $1; exit}')
[ -z "$GPU" ] && GPU=0

# ---- 1. separate ----
stage separate
export CUDA_VISIBLE_DEVICES=$GPU
ffmpeg -y -loglevel error -i "$SRC" -ar 44100 -ac 2 -c:a pcm_s16le "$SONG_DIR/audio_wav.wav" || fail separate
export PYTHONPATH=""
export HF_ENDPOINT=https://hf-mirror.com
"$SEP_VENV/bin/audio-separator" "$SONG_DIR/audio_wav.wav" -m vocals_mel_band_roformer.ckpt \
  --model_file_dir "$UVR" --output_dir "$SONG_DIR" --output_format WAV >> "$JOB_DIR/log.txt" 2>&1 || fail separate
VOC=$(ls "$SONG_DIR"/*_\(vocals\)_*.wav 2>/dev/null | head -1)
[ -z "$VOC" ] && fail separate
export PYTHONPATH="$RVC"
stage_done separate

# ---- 2. postprocess: drop instrumental-only windows ----
stage postprocess
env PYTHONPATH="" "$PY" "$WEBDEMO/postprocess.py" "$VOC" "$SONG_DIR/vocals_clean.wav" >> "$JOB_DIR/log.txt" 2>&1 || fail postprocess
stage_done postprocess

# ---- 3. fine-tune ----
stage finetune_preprocess
TRAIN_IN="$SONG_DIR/train_input"
mkdir -p "$TRAIN_IN"
cp "$SONG_DIR/vocals_clean.wav" "$TRAIN_IN/${NAME}_vocals.wav"
if [ ! -e "$RVC/logs/$EXP_NAME" ]; then ln -s "$EXP" "$RVC/logs/$EXP_NAME"; fi
cd "$RVC"
"$PY" -m train.preprocess "$TRAIN_IN" 40000 4 "$EXP" False 3.7 >> "$JOB_DIR/log.txt" 2>&1 || fail finetune_preprocess
stage_done finetune_preprocess

stage finetune_f0
"$PY" -m train.dataset.extract_f0 cpu "$EXP" 4 rmvpe >> "$JOB_DIR/log.txt" 2>&1 || fail finetune_f0
stage_done finetune_f0

stage finetune_hubert
"$PY" -m train.dataset.extract_hubert_feature cuda:0 1 0 0 "$EXP" v2 true >> "$JOB_DIR/log.txt" 2>&1 || fail finetune_hubert
stage_done finetune_hubert

stage finetune_filelist
"$PY" - <<PY >> "$JOB_DIR/log.txt" 2>&1 || fail finetune_filelist
from pathlib import Path
exp = Path("$EXP")
rows = []
for wav in sorted((exp / '0_gt_wavs').glob('*.wav')):
    stem = wav.stem
    parts = [
        exp / '0_gt_wavs' / f'{stem}.wav',
        exp / '3_feature768' / f'{stem}.npy',
        exp / '2a_f0' / f'{stem}.wav.npy',
        exp / '2b-f0nsf' / f'{stem}.wav.npy',
    ]
    if not all(p.exists() for p in parts):
        continue
    rows.append('|'.join(str(p) for p in parts) + '|0')
if not rows:
    raise RuntimeError('No training samples found')
(exp / 'filelist.txt').write_text('\n'.join(rows) + '\n', encoding='utf-8')
print(f'filelist rows: {len(rows)}')
PY
stage_done finetune_filelist

stage finetune_seed
mkdir -p "$EXP/weights"
cp "$MIKU/exp/miku_official_40k_e50_add/G_6900.pth" "$EXP/G_${BASE_EPOCH}00.pth"
cp "$MIKU/exp/miku_official_40k_e50_add/D_6900.pth" "$EXP/D_${BASE_EPOCH}00.pth"
cp "$MIKU/exp/miku_official_40k_e50_add/config.json" "$EXP/config.json"
"$PY" - <<PY >> "$JOB_DIR/log.txt" 2>&1 || fail finetune_seed
import json
p = "$EXP/config.json"
c = json.loads(open(p, encoding='utf-8').read())
c['train']['epochs'] = $TOTAL_EPOCH
open(p, 'w', encoding='utf-8').write(json.dumps(c, indent=2))
PY
stage_done finetune_seed

stage finetune_train
"$PY" train/train.py -e "$EXP_NAME" -sr 40k -f0 1 -bs 8 -g 0 \
  -te "$TOTAL_EPOCH" -se "$EPOCHS" -l 1 -c 0 -sw 1 -v v2 >> "$JOB_DIR/log.txt" 2>&1 || fail finetune_train
stage_done finetune_train

stage finetune_index
"$PY" train/train_index.py "$EXP_NAME" v2 "$EXP/indices" 8 single >> "$JOB_DIR/log.txt" 2>&1 || fail finetune_index
stage_done finetune_index

# ---- 4. extract inference model ----
stage extract
CKPT=$(ls -t "$EXP"/G_[0-9]*.pth | head -1)
"$PY" - <<PY >> "$JOB_DIR/log.txt" 2>&1 || fail extract
import sys
sys.path.insert(0, "$RVC")
from train.process_ckpt import extract_small_model
ret = extract_small_model("$CKPT", "miku_${NAME}_melrof_e${TOTAL_EPOCH}", "40k", 1, "webdemo ft", "v2")
print(ret)
if ret != "Success":
    raise RuntimeError(ret)
PY
stage_done extract
echo "ALL-DONE" >> "$JOB_DIR/status.txt"
