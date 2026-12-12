"""为 viola_ts3 构建歌声训练/检索资产：有序 ContentVec、原始 F0/UV、50 谐波幅度。

输出：
  content_key_value/features/viola_ts3_singing/<utt>.{f0_100hz,uv_100hz,f0_50hz,harmonics_50hz}.npy
  content_key_value/features/viola_ts3_singing/manifest.json
  content_key_value/index/viola_ts3_ordered.{index,values.npy,meta.json,f0_50hz.npy,harmonics_50hz.npy,uv_50hz.npy}

说明：viola_ts3 的 99 段来自同一长音频。manifest 同时记录 song_group 和
block_group；block_group 仅用于排除相邻时间块，不宣称严格同歌排除。
"""
import argparse
import json
import os
import sys
from pathlib import Path

import librosa
import numpy as np
import soundfile as sf
from scipy.ndimage import zoom

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


def align_to_length(x, length):
    x = np.asarray(x).reshape(-1)
    if len(x) == length:
        return x
    if len(x) == 0:
        return np.zeros(length, dtype=x.dtype)
    return np.interp(np.linspace(0, len(x) - 1, length), np.arange(len(x)), x)


def extract_harmonics(y16, f0_50, n_harmonics=50):
    """kNN-SVC 式谐波幅度：16k, n_fft=400, hop=320, 50Hz。"""
    spec = np.abs(librosa.stft(
        y16.astype(np.float32), n_fft=400, hop_length=320,
        win_length=400, center=True, window="hann"))
    spec = spec.T
    spec = align_to_length_2d(spec, len(f0_50))
    spec_i = zoom(spec, (1.0, 8.0), order=1)
    out = np.zeros((len(f0_50), n_harmonics), dtype=np.float32)
    ns = np.arange(1, n_harmonics + 1, dtype=np.float32)
    for t, f0 in enumerate(f0_50):
        if f0 < 80.0:
            out[t, 0] = spec[t].max()
            continue
        bins = np.rint(ns * f0 * 2.0 * spec_i.shape[1] / 16000.0).astype(np.int64)
        valid = (bins >= 0) & (bins < spec_i.shape[1]) & (ns * f0 < 8000.0)
        vals = np.zeros(n_harmonics, dtype=np.float32)
        vals[valid] = spec_i[t, bins[valid]]
        out[t] = vals * 0.0108
    return out


def align_to_length_2d(x, length):
    if len(x) == length:
        return x
    if len(x) == 0:
        return np.zeros((length, x.shape[1]), dtype=x.dtype)
    idx = np.linspace(0, len(x) - 1, length)
    lo = np.floor(idx).astype(np.int64)
    hi = np.minimum(lo + 1, len(x) - 1)
    w = (idx - lo)[:, None]
    return x[lo] * (1 - w) + x[hi] * w


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--exp", default="viola_ts3")
    ap.add_argument("--out-dir", type=Path, default=ROOT / "content_key_value/features/viola_ts3_singing")
    ap.add_argument("--index-prefix", type=Path, default=ROOT / "content_key_value/index/viola_ts3_ordered")
    ap.add_argument("--n-harmonics", type=int, default=50)
    ap.add_argument("--nlist", type=int, default=128)
    ap.add_argument("--nprobe", type=int, default=16)
    ap.add_argument("--block-size", type=int, default=10)
    ap.add_argument("--device", default="cuda:0")
    args = ap.parse_args()

    from infer.rmvpe import RMVPE
    import faiss

    exp_dir = ROOT / "logs" / args.exp
    records = []
    for line in (exp_dir / "filelist.txt").read_text(encoding="utf-8").splitlines():
        if line.strip():
            records.append(line.split("|"))
    args.out_dir.mkdir(parents=True, exist_ok=True)
    model = RMVPE(str(ROOT / "assets/rmvpe/rmvpe.pt"), is_half=False, device=args.device)

    manifest = []
    for i, rec in enumerate(records):
        wav_path, cv_path, coarse_path, cont_path, sid = rec[:5]
        wav_path = Path(wav_path)
        cv = np.load(cv_path)
        t50 = len(cv)
        audio48, sr = sf.read(wav_path, dtype="float32")
        if sr != 48000:
            raise ValueError("%s: expected 48k, got %d" % (wav_path, sr))
        if audio48.ndim > 1:
            audio48 = audio48.mean(axis=1)
        audio16 = librosa.resample(audio48, orig_sr=48000, target_sr=16000)
        f0_raw = np.asarray(model.infer_from_audio(audio16, thred=0.03), dtype=np.float32)
        f0_100 = align_to_length(f0_raw, t50 * 2)
        uv_100 = f0_100 < 80.0
        f0_50 = f0_100[::2][:t50]
        harmonics = extract_harmonics(audio16, f0_50, args.n_harmonics)
        stem = Path(cv_path).stem
        np.save(args.out_dir / (stem + ".f0_100hz.npy"), f0_100.astype(np.float32))
        np.save(args.out_dir / (stem + ".uv_100hz.npy"), uv_100.astype(np.bool_))
        np.save(args.out_dir / (stem + ".f0_50hz.npy"), f0_50.astype(np.float32))
        np.save(args.out_dir / (stem + ".harmonics_50hz.npy"), harmonics.astype(np.float16))
        manifest.append({
            "utt": stem,
            "wav": str(wav_path),
            "contentvec": str(cv_path),
            "coarse_f0": str(coarse_path),
            "continuous_f0": str(cont_path),
            "sid": int(sid),
            "content_frames": int(t50),
            "f0_frames": int(len(f0_100)),
            "wav_frames": int(len(audio48)),
            "duration_sec": float(len(audio48) / 48000.0),
            "dataset_id": args.exp,
            "source_group": "viola_raw",
            "song_group": "viola_single_song",
            "block_group": "viola_block_%03d" % (i // args.block_size),
        })
        if (i + 1) % 10 == 0 or i + 1 == len(records):
            print("%d/%d %s cv=%d f0=%d dur=%.2fs" % (
                i + 1, len(records), stem, t50, len(f0_100), len(audio48) / 48000.0), flush=True)

    (args.out_dir / "manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=1), encoding="utf-8")

    values, f0s, harns, uvs, offsets = [], [], [], [], []
    total = 0
    for rec in manifest:
        cv = np.load(rec["contentvec"]).astype(np.float16)
        f0 = np.load(args.out_dir / (rec["utt"] + ".f0_50hz.npy"))
        h = np.load(args.out_dir / (rec["utt"] + ".harmonics_50hz.npy"))
        uv = np.load(args.out_dir / (rec["utt"] + ".uv_100hz.npy"))[::2]
        n = min(len(cv), len(f0), len(h), len(uv))
        values.append(cv[:n])
        f0s.append(f0[:n])
        harns.append(h[:n])
        uvs.append(uv[:n])
        offsets.append((rec["utt"], total, n))
        total += n
    values = np.concatenate(values)
    f0s = np.concatenate(f0s).astype(np.float32)
    harns = np.concatenate(harns).astype(np.float16)
    uvs = np.concatenate(uvs).astype(np.bool_)
    prefix = args.index_prefix
    prefix.parent.mkdir(parents=True, exist_ok=True)
    np.save(str(prefix) + ".values.npy", values)
    np.save(str(prefix) + ".f0_50hz.npy", f0s)
    np.save(str(prefix) + ".harmonics_50hz.npy", harns)
    np.save(str(prefix) + ".uv_50hz.npy", uvs)
    mat = values.astype(np.float32)
    quantizer = faiss.IndexFlatL2(mat.shape[1])
    index = faiss.IndexIVFFlat(quantizer, mat.shape[1], args.nlist, faiss.METRIC_L2)
    rng = np.random.default_rng(1234)
    sample = mat[rng.choice(len(mat), size=min(200000, len(mat)), replace=False)]
    index.train(sample)
    index.add(mat)
    index.nprobe = args.nprobe
    faiss.write_index(index, str(prefix) + ".index")
    meta = {
        "exp": args.exp,
        "ntotal": int(total),
        "nlist": args.nlist,
        "nprobe": args.nprobe,
        "value_dim": int(values.shape[1]),
        "n_harmonics": args.n_harmonics,
        "offsets": offsets,
        "manifest": str(args.out_dir / "manifest.json"),
        "note": "single-song dataset; block_group is temporal-block exclusion, not strict song exclusion",
    }
    Path(str(prefix) + ".meta.json").write_text(
        json.dumps(meta, ensure_ascii=False, indent=1), encoding="utf-8")
    print("saved", prefix, "frames", total, "values", values.shape,
          "harmonics", harns.shape, "uv", uvs.shape)


if __name__ == "__main__":
    main()
