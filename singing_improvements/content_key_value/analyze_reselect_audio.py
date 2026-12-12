"""候选重选音频对照：频谱/能量连续性 + 相对 C 的差异。

只读已有 wav，不运行模型。示例：
  python content_key_value/analyze_reselect_audio.py \
    --conv-dir content_key_value/converted_ja_reselect_v3_seeded
"""
import argparse
from pathlib import Path

import librosa
import numpy as np
import soundfile as sf


def load_mel(path):
    y, sr = sf.read(path, dtype="float32")
    if sr != 16000:
        y = librosa.resample(y, orig_sr=sr, target_sr=16000)
    if y.ndim > 1:
        y = y.mean(axis=1)
    mel = np.maximum(librosa.power_to_db(librosa.feature.melspectrogram(
        y=y, sr=16000, n_fft=1024, hop_length=256, n_mels=96), ref=np.max), -80)
    delta = np.diff(mel, axis=1)
    flux = np.sqrt(np.mean(np.maximum(delta, 0) ** 2, axis=0))
    rms = np.sqrt(np.maximum(librosa.feature.rms(
        y=y, frame_length=1024, hop_length=256)[0], 1e-8))
    rms_flux = np.abs(np.diff(np.log(rms)))
    return mel, np.array([
        flux.mean(), np.percentile(flux, 95),
        rms_flux.mean(), np.percentile(rms_flux, 95),
    ])


def aligned_mae(a, b):
    n = min(a.shape[1], b.shape[1])
    return float(np.mean(np.abs(a[:, :n] - b[:, :n])))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--conv-dir", type=Path, required=True)
    ap.add_argument("--arms", nargs="+", default=["C", "D", "E"])
    ap.add_argument("--baseline-dir", type=Path,
                    help="可选：C 臂从另一个实验目录读取，用于复用同一基线")
    args = ap.parse_args()
    groups = ["tenor", "soprano"]
    data = {}
    for arm in args.arms:
        arm_dir = args.baseline_dir if arm == args.arms[0] and args.baseline_dir else args.conv_dir
        for grp in groups:
            for p in sorted((arm_dir / arm / ("src_" + grp)).glob("*.wav")):
                data[(arm, grp, p.name)] = load_mel(p)
    for grp in groups + ["all"]:
        keys = [k for k in data if k[0] == args.arms[0] and (grp == "all" or k[1] == grp)]
        if not keys:
            continue
        print("\n[%s] n=%d" % (grp, len(keys)))
        print("arm  mel_flux_mean  mel_flux_p95  rms_flux_mean  rms_flux_p95  mel_MAE_vs_C")
        for arm in args.arms:
            vals = [data[k][1] for k in data if k[0] == arm and (grp == "all" or k[1] == grp)]
            if not vals:
                continue
            diffs = [aligned_mae(data[k][0], data[(args.arms[0], k[1], k[2])][0])
                     for k in data if k[0] == arm and (grp == "all" or k[1] == grp)
                     and (args.arms[0], k[1], k[2]) in data]
            print("%-4s %13.5f %12.5f %13.5f %12.5f %13.5f" % (
                arm, *np.mean(vals, axis=0), np.mean(diffs) if diffs else np.nan))


if __name__ == "__main__":
    main()
