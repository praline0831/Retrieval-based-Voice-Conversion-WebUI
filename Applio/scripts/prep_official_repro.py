"""按 RVC 标准流程从原始 viola 11 分钟音频重建一套严格对齐的训练数据，
并构造 133 段 / batch_size=1 / 130 epoch = 17290 steps 的官方复现实验目录。

关键修复：原 logs/viola_ts3 的 0_gt_wavs 与 1_16k_wavs/特征/f0 内容错位；
这里所有模态都由同一份归一化切片派生：
  48k wav / 16k wav / ContentVec(768) / f0 coarse / f0 continuous
"""
from __future__ import annotations

import json
import os
import sys
from pathlib import Path

import librosa
import numpy as np
import soundfile as sf
import torch
from scipy import signal
from scipy.io import wavfile

ROOT = Path("/data0/xbs66/class_project/SVC/RVC")
APPLIO = ROOT / "content_key_value/tmp/applio_repo"
if str(APPLIO) not in sys.path:
    sys.path.insert(0, str(APPLIO))
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

RAW = ROOT / "assets/vol/1_薇欧拉训练音频_(Vocals).wav"
OUT_ROOT = ROOT / "Applio/work/official_repro"
EXP = OUT_ROOT / "exp_root/viola_repro_cv"
ARM = "viola_repro_cv"
N_SLICES = 133
BS = 1
EPOCHS = 130


def build_audio_slices():
    d48 = EXP / "sliced_audios"
    d16 = EXP / "1_16k_wavs"
    d48.mkdir(parents=True, exist_ok=True)
    d16.mkdir(parents=True, exist_ok=True)
    from rvc.train.preprocess.slicer import Slicer

    raw, sr = sf.read(str(RAW), dtype="float32")
    if raw.ndim > 1:
        raw = raw.mean(axis=1)
    audio = librosa.resample(raw, orig_sr=sr, target_sr=48000).astype(np.float32)
    bh, ah = signal.butter(5, 48, btype="high", fs=48000)
    audio = signal.lfilter(bh, ah, audio).astype(np.float32)
    sl = Slicer(sr=48000, threshold=-42, min_length=1500, min_interval=400,
                hop_size=15, max_sil_kept=500)
    segs = sl.slice(audio)
    # RVC DistributedBucketSampler 默认 boundaries=[100..900]，按 filesize//(3*hop) 丢弃
    # 超过 900（≈13.5s）的长切片。这里把 slicer 去静音后的所有片段首尾拼接，再等分为 133
    # 段（每段≈5s，全部落在 bucket 范围内），保证 133 slices x bs=1 = 133 steps/epoch。
    stream = np.concatenate(segs).astype(np.float32)
    total = len(stream)
    bounds = np.linspace(0, total, N_SLICES + 1).astype(np.int64)
    segs = [stream[bounds[i]:bounds[i + 1]] for i in range(N_SLICES)]
    assert len(segs) == N_SLICES

    durs = []
    for i, seg in enumerate(segs):
        mx = float(np.abs(seg).max())
        if not np.isfinite(mx) or mx <= 0 or mx > 2.5:
            raise RuntimeError(f"bad slice {i} peak={mx}")
        tmp = (seg / mx * (0.9 * 0.75)) + 0.25 * seg
        tmp = tmp.astype(np.float32)
        # PCM16 写 48k
        wavfile.write(str(d48 / f"viola_{i:04d}.wav"), 48000,
                      np.clip(np.rint(tmp * 32767.0), -32768, 32767).astype(np.int16))
        # 与 48k 同源的 16k（直接从归一化后的 48k 重采样）
        y16 = librosa.resample(tmp, orig_sr=48000, target_sr=16000).astype(np.float32)
        wavfile.write(str(d16 / f"viola_{i:04d}.wav"), 16000,
                      np.clip(np.rint(y16 * 32767.0), -32768, 32767).astype(np.int16))
        durs.append(len(tmp) / 48000.0)
    return durs


def extract_features():
    out = EXP / "extracted"
    out.mkdir(parents=True, exist_ok=True)
    from infer.hubert import load_hubert_model
    dev = "cuda:0"
    model = load_hubert_model(dev, is_half=False).eval()
    wavs = sorted((EXP / "1_16k_wavs").glob("*.wav"))
    n_frames = 0
    for i, w in enumerate(wavs):
        y, sr = sf.read(str(w), dtype="float32")
        assert sr == 16000 and y.ndim == 1
        x = torch.from_numpy(y)[None].to(dev)
        with torch.no_grad():
            out_ = model(input_values=x, attention_mask=None, return_dict=True).last_hidden_state
        feat = out_[0].float().cpu().numpy()
        np.save(str(out / (w.stem + ".npy")), feat)
        n_frames += len(feat)
        if (i + 1) % 20 == 0 or i + 1 == len(wavs):
            print(f"[cv] {i + 1}/{len(wavs)} {w.stem} {feat.shape}", flush=True)
    del model
    torch.cuda.empty_cache()
    print("total frames", n_frames)
    return n_frames


def extract_f0():
    out_dir = EXP / "f0"
    nsf_dir = EXP / "f0_voiced"
    out_dir.mkdir(parents=True, exist_ok=True)
    nsf_dir.mkdir(parents=True, exist_ok=True)
    from infer.rmvpe import RMVPE
    rmvpe = RMVPE(str(ROOT / "assets/rmvpe/rmvpe.pt"), is_half=False, device="cuda:0")
    wavs = sorted((EXP / "1_16k_wavs").glob("*.wav"))
    f0_min, f0_max = 50.0, 1100.0
    m_min = 1127.0 * np.log(1 + f0_min / 700.0)
    m_max = 1127.0 * np.log(1 + f0_max / 700.0)
    for i, w in enumerate(wavs):
        y, sr = sf.read(str(w), dtype="float32")
        f0 = rmvpe.infer_from_audio(y, thred=0.03).astype(np.float64)
        uv = f0 == 0
        filled = f0.copy()
        if np.any(~uv):
            filled[uv] = np.interp(np.where(uv)[0], np.where(~uv)[0], filled[~uv])
        mel = 1127.0 * np.log(1 + filled / 700.0)
        mel[mel > 0] = (mel[mel > 0] - m_min) * 254.0 / (m_max - m_min) + 1.0
        mel[mel <= 1] = 1.0
        mel[mel > 255] = 255.0
        coarse = np.rint(mel).astype(np.int32)
        np.save(str(out_dir / (w.stem + ".wav.npy")), coarse)
        np.save(str(nsf_dir / (w.stem + ".wav.npy")), filled.astype(np.float32))
        if (i + 1) % 20 == 0 or i + 1 == len(wavs):
            print(f"[f0] {i + 1}/{len(wavs)} {w.stem} len={len(coarse)}", flush=True)
    del rmvpe
    torch.cuda.empty_cache()


def make_arm(total_dur, n_frames):
    wavs = sorted((EXP / "sliced_audios").glob("viola_*.wav"))
    lines = []
    for w in wavs:
        stem = w.stem
        lines.append("|".join([
            str(w),
            str(EXP / "extracted" / (stem + ".npy")),
            str(EXP / "f0" / (stem + ".wav.npy")),
            str(EXP / "f0_voiced" / (stem + ".wav.npy")),
            "0",
        ]))
    (EXP / "filelist.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")

    # config 与官方 vola3 checkpoint['config'] 完全一致
    cfg = {
        "train": {
            "log_interval": 50,
            "seed": 1234,
            "learning_rate": 1e-4,
            "betas": [0.8, 0.99],
            "eps": 1e-9,
            "lr_decay": 0.999875,
            "segment_size": 17280,
            "c_mel": 45,
            "c_kl": 1.0,
            "batch_size": BS,
            "epochs": EPOCHS,
        },
        "data": {
            "max_wav_value": 32768.0,
            "sample_rate": 48000,
            "filter_length": 2048,
            "hop_length": 480,
            "win_length": 2048,
            "n_mel_channels": 128,
            "mel_fmin": 0.0,
            "mel_fmax": None,
        },
        "model": {
            "inter_channels": 192,
            "hidden_channels": 192,
            "filter_channels": 768,
            "text_enc_hidden_dim": 768,
            "n_heads": 2,
            "n_layers": 6,
            "kernel_size": 3,
            "p_dropout": 0,
            "resblock": "1",
            "resblock_kernel_sizes": [3, 7, 11],
            "resblock_dilation_sizes": [[1, 3, 5], [1, 3, 5], [1, 3, 5]],
            "upsample_rates": [12, 10, 2, 2],
            "upsample_initial_channel": 512,
            "upsample_kernel_sizes": [24, 20, 4, 4],
            "use_spectral_norm": False,
            "gin_channels": 256,
            "spk_embed_dim": 109,
        },
    }
    (EXP / "config.json").write_text(json.dumps(cfg, indent=4), encoding="utf-8")
    (EXP / "model_info.json").write_text(json.dumps({
        "embedder_model": "contentvec",
        "speakers_id": 109,
        "total_dataset_duration": round(float(total_dur), 3),
    }, ensure_ascii=False, indent=2), encoding="utf-8")
    (OUT_ROOT / "config").mkdir(parents=True, exist_ok=True)
    (OUT_ROOT / "config/config.json").write_text(json.dumps({"precision": "fp32"}), encoding="utf-8")
    print("arm files:", len(lines), "slices; total dur", round(total_dur, 1), "s; frames", n_frames)


def main():
    durs = build_audio_slices()
    n_frames = extract_features()
    extract_f0()
    make_arm(sum(durs), n_frames)
    print("DONE prep official repro")


if __name__ == "__main__":
    main()
