"""对 content_key_value 现成转换臂做 SingMOS 音质打分。
默认打"修复后关键对照"那一组；可用 --dir 与 --arms 指定其它目录/臂。
用法（xbs_wespeaker 环境）:
  python content_key_value/score_singmos.py
  python content_key_value/score_singmos.py --dir converted100 --arms baseline_r075 kv_l32_fixed ...
输出: <dir>/singmos_<tag>.csv
"""
import argparse
import csv
import os
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "8")
os.environ.setdefault("MKL_NUM_THREADS", "8")

import librosa
import numpy as np
import soundfile as sf
import torch

_orig_torch_load = torch.load


def _torch_load_compat(*a, **kw):
    kw.setdefault("weights_only", False)
    return _orig_torch_load(*a, **kw)


torch.load = _torch_load_compat

ROOT = Path(__file__).resolve().parent.parent
CKV = ROOT / "content_key_value"
SR = 16000
DEFAULT_ARMS = [
    "baseline_r075", "g70_r0", "kv_cvfull_fixed", "kv_l32_fixed",
    "kv_w2vbert_fixed", "kv_hubert_orig_fixed", "kv_espeak_l24_fixed",
    "kv_cosy3_cont50_fixed", "kv_cosy2_cont50_fixed",
]


def build_predictor(spec, device):
    pred = torch.hub.load("South-Twilight/SingMOS:v1.1.2", spec, trust_repo=True)
    pred.eval().to(device)
    return pred


def score_wav(pred, path, device):
    x, sr = sf.read(str(path), dtype="float32", always_2d=False)
    if x.ndim > 1:
        x = x.mean(axis=1)
    if sr != SR:
        x = librosa.resample(x, orig_sr=sr, target_sr=SR)
    w = torch.from_numpy(np.ascontiguousarray(x)).unsqueeze(0).to(device)
    length = torch.tensor([w.shape[1]], dtype=torch.long, device=device)
    with torch.no_grad():
        return float(pred(w, length).item())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", default="converted100", help="相对 content_key_value/ 的转换目录")
    ap.add_argument("--arms", nargs="+", default=DEFAULT_ARMS)
    ap.add_argument("--tag", default="key")
    ap.add_argument("--device", default="cuda:0")
    args = ap.parse_args()

    torch.set_num_threads(8)
    device = args.device if torch.cuda.is_available() else "cpu"
    pred = build_predictor("singmos_pro", device)

    base = CKV / args.dir
    out = base / ("singmos_%s.csv" % args.tag)
    if out.is_file():
        print("skip existing", out)
        return
    rows = []
    for arm in args.arms:
        d = base / arm
        wavs = sorted(d.glob("*.wav")) + sorted(d.glob("src_*/*.wav"))
        if not wavs:
            print("skip %s: no wav" % arm, flush=True)
            continue
        vals = []
        for i, w in enumerate(wavs):
            uid = str(w.relative_to(d))
            try:
                s = score_wav(pred, w, device)
                vals.append(s)
                rows.append({"arm": arm, "uid": uid, "mos": round(s, 4)})
            except Exception as e:
                print("  fail", w, e, flush=True)
            if (i + 1) % 100 == 0:
                print("  %s %d/%d" % (arm, i + 1, len(wavs)), flush=True)
        if vals:
            print("%-24s n=%d  MOS mean=%.4f median=%.4f std=%.4f"
                  % (arm, len(vals), np.mean(vals), np.median(vals), np.std(vals)), flush=True)

    with open(out, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["arm", "uid", "mos"])
        w.writeheader()
        w.writerows(rows)
    print("saved", out)


if __name__ == "__main__":
    main()
