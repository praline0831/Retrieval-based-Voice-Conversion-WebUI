#!/usr/bin/env python3
"""Compare timbre similarity between converted audio and a reference vocal.

Uses MECT-B2 speaker encoder and the same 4-second loudest window for all files
in one comparison. Example:

  python eval_timbre_similarity.py --ref clean.wav --conv_a a.wav --conv_b b.wav
"""
import argparse
from pathlib import Path

import numpy as np
import soundfile as sf
import torch
import torch.nn.functional as F
import torchaudio
import torchaudio.compliance.kaldi as kaldi

import sys
sys.path.insert(0, "/data0/xbs66/redimnet2/steer/AntSpeaker")
import antspeaker.models
from antspeaker.utils.registry import create_model

CKPT = "/data0/xbs66/ckpt/mect/mect_b2_vb2.pt"


def mono(path):
    x, fs = sf.read(str(path), dtype="float32")
    if x.ndim > 1:
        x = x.mean(axis=1)
    return x, fs


def resample(x, fs, target):
    if fs == target:
        return x
    t = torch.from_numpy(x).unsqueeze(0)
    t = torchaudio.transforms.Resample(fs, target)(t)
    return t.squeeze(0).numpy()


def load_model():
    ckpt = torch.load(CKPT, map_location="cpu")
    model = create_model(ckpt["config"]["model"])
    model, _ = model.load_model(CKPT)
    return model.eval(), ckpt["config"]["feature"]


def embedding_from_segment(seg, feat_config, sr):
    wav = torch.from_numpy(seg).unsqueeze(0)
    fbank = kaldi.fbank(
        wav * (1 << 15),
        num_mel_bins=feat_config["num_mel_bins"],
        frame_length=feat_config["frame_length"],
        frame_shift=feat_config["frame_shift"],
        dither=feat_config["dither"],
        energy_floor=0.0,
        window_type="hamming",
        sample_frequency=sr,
    )
    fbank = fbank.unsqueeze(0).transpose(-1, -2)
    with torch.no_grad():
        emb = spk(fbank).cpu()
    return F.normalize(emb, dim=-1).squeeze(0)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ref", required=True, help="Reference vocal, e.g. the original clean vocal.")
    ap.add_argument("--conv", nargs="+", required=True, help="Converted audio files to compare.")
    args = ap.parse_args()

    global spk
    spk, feat_config = load_model()
    sr = feat_config["sampling_rate"]

    ref, fs_ref = mono(args.ref)
    ref = resample(ref, fs_ref, sr)
    n = min(int(4.0 * sr), len(ref))
    hop = max(1, sr // 5)
    starts = np.arange(0, len(ref) - n + 1, hop)
    if len(starts):
        rms = np.array([np.sqrt(np.mean(ref[i:i + n] ** 2)) for i in starts])
        start = int(starts[int(np.argmax(rms))])
    else:
        start = 0

    ref_seg = ref[start:start + n]
    if len(ref_seg) < n:
        ref_seg = np.pad(ref_seg, (0, n - len(ref_seg)))
    ref_emb = embedding_from_segment(ref_seg, feat_config, sr)

    print(f"reference: {args.ref}")
    for path in args.conv:
        x, fs = mono(path)
        x = resample(x, fs, sr)
        seg = x[start:start + n]
        if len(seg) < n:
            seg = np.pad(seg, (0, n - len(seg)))
        emb = embedding_from_segment(seg, feat_config, sr)
        cos = float(F.cosine_similarity(ref_emb, emb, dim=0))
        print(f"{cos:.4f}  {path}")


if __name__ == "__main__":
    main()
