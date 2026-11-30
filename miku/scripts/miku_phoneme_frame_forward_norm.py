#!/usr/bin/env python
import json
import time
from pathlib import Path

import numpy as np
import torch
from scipy import signal

from infer.audio import load_audio
from infer.hubert import (
    extract_hubert_features,
    hubert_audio_requires_normalization,
    load_hubert_model,
)

ROOT = Path("/data0/xbs66/class_project/SVC/RVC")
PHONEME_ROOT = Path("/data0/xbs66/class_project/SVC/miku/phoneme_labeled")
EXP = Path("/data0/xbs66/class_project/SVC/miku/exp/miku_official_40k_e100")
VIZ = EXP / "visualize"
OUT = VIZ / "phoneme_forward"
FRAME_DIR = OUT / "frames_norm"
OUT.mkdir(parents=True, exist_ok=True)
FRAME_DIR.mkdir(parents=True, exist_ok=True)

# Match RVC preprocessing: 48 Hz causal high-pass, then the same chunk
# peak/RMS normalization used by train/preprocess.py.
SR_FEATURE_INPUT = 16000
HP_B, HP_A = signal.butter(N=5, Wn=48, btype="high", fs=SR_FEATURE_INPUT)
PEAK_SCALE = 0.9
ALPHA = 0.75

labels_path = PHONEME_ROOT / "labels_reliable.json"
rows = json.loads(labels_path.read_text(encoding="utf-8"))
print(f"labels={len(rows)}", flush=True)

device = torch.device("cuda:0")
normalize_audio = hubert_audio_requires_normalization()
model = load_hubert_model(device, is_half=True)
print(f"device={device} normalize={normalize_audio}", flush=True)

frame_counts = []
start_time = time.time()

for row_index, row in enumerate(rows):
    output_path = FRAME_DIR / f"{row_index:04d}.npy"
    audio_path = PHONEME_ROOT / row["file"]
    if output_path.is_file():
        try:
            existing = np.load(output_path, allow_pickle=False)
            if existing.ndim == 2 and existing.shape[1] == 768 and np.isfinite(existing).all():
                frame_counts.append(int(existing.shape[0]))
                if (row_index + 1) % 100 == 0:
                    print(
                        f"progress={row_index + 1}/{len(rows)} cached frames={existing.shape[0]}",
                        flush=True,
                    )
                continue
        except Exception:
            pass

    audio = load_audio(str(audio_path), SR_FEATURE_INPUT, force_mono=True)
    if audio.ndim != 1:
        raise ValueError(f"Expected mono audio, got shape {audio.shape}: {audio_path}")
    audio = signal.lfilter(HP_B, HP_A, audio)
    peak = float(np.max(np.abs(audio)))
    if not np.isfinite(peak) or peak <= 0:
        raise ValueError(f"Invalid audio peak: {audio_path}")
    audio = (audio / peak * (PEAK_SCALE * ALPHA)) + (1.0 - ALPHA) * audio

    feats = torch.from_numpy(np.ascontiguousarray(audio, dtype=np.float32)).view(1, -1)
    if normalize_audio:
        with torch.no_grad():
            feats = torch.nn.functional.layer_norm(feats, feats.shape)

    source = feats.half().to(device)
    with torch.no_grad():
        encoded = extract_hubert_features(model, source, "v2", padding_mask=None)

    encoded = encoded.squeeze(0).float().cpu().numpy()
    if encoded.ndim != 2 or encoded.shape[1] != 768 or not np.isfinite(encoded).all():
        raise ValueError(f"Invalid frame features from {audio_path}: {encoded.shape}")

    np.save(output_path, encoded.astype(np.float32), allow_pickle=False)
    frame_counts.append(int(encoded.shape[0]))

    if (row_index + 1) % 50 == 0 or row_index + 1 == len(rows):
        elapsed = time.time() - start_time
        print(
            f"progress={row_index + 1}/{len(rows)} frames={encoded.shape[0]} "
            f"elapsed={elapsed:.1f}s",
            flush=True,
        )

manifest_path = OUT / "phoneme_frames_manifest_norm.npz"
np.savez_compressed(
    manifest_path,
    clip_ids=np.arange(len(rows), dtype=np.int32),
    frame_counts=np.asarray(frame_counts, dtype=np.int32),
    audio_file=np.asarray([row["file"] for row in rows], dtype="U"),
    phoneme=np.asarray([row["phoneme"] for row in rows], dtype="U"),
    pitch=np.asarray([row["pitch"] for row in rows], dtype="U"),
    batch=np.asarray([row["batch"] for row in rows], dtype="U"),
    midi_note=np.asarray([int(row["midi_note"]) for row in rows], dtype=np.int32),
    midi_index=np.asarray([int(row["midi_index"]) for row in rows], dtype=np.int32),
    duration_sec=np.asarray([float(row["duration_sec"]) for row in rows], dtype=np.float32),
    rows_json=json.dumps(rows, ensure_ascii=False),
)

print(f"total_clips={len(rows)}", flush=True)
print(f"total_frames={int(sum(frame_counts))}", flush=True)
print(f"phoneme_labels={len(set(row['phoneme'] for row in rows))}", flush=True)
print(f"saved={manifest_path}", flush=True)
print("done", flush=True)
