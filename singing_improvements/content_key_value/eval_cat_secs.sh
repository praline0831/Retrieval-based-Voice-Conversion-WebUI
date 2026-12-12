#!/usr/bin/env bash
# 原版 CAT C/F：ReDimNet2 音色相似度（目标 viola 参考 + 源残留）。
set -euo pipefail
ROOT=/data0/xbs66/class_project/SVC/RVC
OUT=$ROOT/content_key_value/eval_out
WSPY=/home/xbs66/.conda/envs/xbs_wespeaker/bin/python
PYWSP=/data0/xbs66/redimnet2/wespeaker/wespeaker/bin/extract.py
GPU=${SV_GPU:-1}
CONV=${CAT_DIR:-$ROOT/content_key_value/converted_ja_cat_original}
ARMS=${CAT_ARMS:-C F}
TAG=${CAT_TAG:-cat_original}
cd "$ROOT"
$WSPY content_key_value/prepare_cat_secs.py --conv-dir "$CONV" --arms $ARMS --tag "$TAG"
(
  cd /data0/xbs66/redimnet2
  PYTHONPATH=/data0/xbs66/redimnet2/wespeaker CUDA_VISIBLE_DEVICES=$GPU \
    $WSPY $PYWSP --config "$OUT/${TAG}_sv_extract.yaml" \
    > "$OUT/${TAG}_sv_extract.log" 2>&1
)
$WSPY content_key_value/score_cat_secs.py --arms $ARMS --tag "$TAG"
echo "CAT $TAG SECS DONE"
