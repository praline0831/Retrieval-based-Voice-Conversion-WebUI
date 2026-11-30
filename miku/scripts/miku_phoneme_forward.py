#!/usr/bin/env python
import json
import time
from pathlib import Path

import numpy as np
import torch

from infer.audio import load_audio
from infer.hubert import (
    extract_hubert_features,
    hubert_audio_requires_normalization,
    load_hubert_model,
)

ROOT = Path("/data0/xbs66/class_project/SVC/RVC")
PHONEME_ROOT = Path("/data0/xbs66/class_project/SVC/miku/phoneme_labeled")
EXP = Path("/data0/xbs66/class_project/SVC/miku/exp/miku_official_40k_e100")
OUT = EXP / "visualize" / "phoneme_forward"
FEATURE_DIR = OUT / "768"

PHONEME_ROOT = PHONEME_ROOT.resolve()
OUT.mkdir(parents=True, exist_ok=True)
FEATURE_DIR.mkdir(parents=True, exist_ok=True)

labels_path = PHONEME_ROOT / "labels_reliable.json"
rows = json.loads(labels_path.read_text(encoding="utf-8"))
print(f"labels={len(rows)}", flush=True)

device = torch.device("cuda:0")
normalize_audio = hubert_audio_requires_normalization()
model = load_hubert_model(device, is_half=True)
print(f"device={device} normalize={normalize_audio}", flush=True)

features = []
frame_counts = []
failed = []

start_time = time.time()
for row_index, row in enumerate(rows):
    output_path = FEATURE_DIR / f"{row_index:04d}.npy"
    if output_path.is_file():
        try:
            feature = np.load(output_path, allow_pickle=False)
            if feature.shape == (768,) and np.isfinite(feature).all():
                features.append(feature)
                frame_counts.append(-1)
                if (row_index + 1) % 100 == 0:
                    print(f"progress={row_index + 1}/{len(rows)} cached", flush=True)
                continue
        except Exception:
            pass

    audio_path = PHONEME_ROOT / row["file"]
    audio = load_audio(str(audio_path), 16000, force_mono=True)
    if audio.ndim != 1:
        raise ValueError(f"Expected mono audio, got shape {audio.shape}: {audio_path}")
    feats = torch.from_numpy(np.ascontiguousarray(audio, dtype=np.float32)).view(1, -1)
    if normalize_audio:
        with torch.no_grad():
            feats = torch.nn.functional.layer_norm(feats, feats.shape)
    padding_mask = torch.BoolTensor(feats.shape).fill_(False).to(device)
    source = feats.half().to(device)
    with torch.no_grad():
        encoded = extract_hubert_features(
            model,
            source,
            "v2",
            padding_mask=padding_mask,
        )
    encoded = encoded.squeeze(0).float().cpu().numpy()
    if encoded.ndim != 2 or encoded.shape[1] != 768 or not np.isfinite(encoded).all():
        raise ValueError(f"Invalid features from {audio_path}: {encoded.shape}")
    feature = encoded.mean(axis=0).astype(np.float32)
    if not np.isfinite(feature).all():
        raise ValueError(f"Non-finite mean feature from {audio_path}")
    np.save(output_path, feature, allow_pickle=False)
    features.append(feature)
    frame_counts.append(int(encoded.shape[0]))
    if (row_index + 1) % 50 == 0 or row_index + 1 == len(rows):
        elapsed = time.time() - start_time
        print(
            f"progress={row_index + 1}/{len(rows)} frames={encoded.shape[0]} "
            f"elapsed={elapsed:.1f}s",
            flush=True,
        )

features = np.stack(features, axis=0).astype(np.float32)
frame_counts = np.asarray(frame_counts, dtype=np.int32)
if not np.isfinite(features).all():
    raise ValueError("Non-finite values in phoneme feature matrix")
if features.shape != (len(rows), 768):
    raise ValueError(f"Unexpected phoneme feature shape: {features.shape}")

meta = {
    "rows_json": json.dumps(rows, ensure_ascii=False),
    "phoneme": [row["phoneme"] for row in rows],
    "pitch": [row["pitch"] for row in rows],
    "midi_note": np.asarray([int(row["midi_note"]) for row in rows], dtype=np.int32),
    "midi_index": np.asarray([int(row["midi_index"]) for row in rows], dtype=np.int32),
    "batch": [row["batch"] for row in rows],
    "duration_sec": np.asarray(
        [float(row["duration_sec"]) for row in rows], dtype=np.float32
    ),
    "feature_frames": frame_counts,
}
meta_path = OUT / "phoneme_features_meta.npz"
np.savez_compressed(meta_path, features=features, **meta)
print(f"features_shape={features.shape}", flush=True)
print(f"saved={meta_path}", flush=True)
print(f"phonemes={len(set(row['phoneme'] for row in rows))}", flush=True)
print("done", flush=True)
