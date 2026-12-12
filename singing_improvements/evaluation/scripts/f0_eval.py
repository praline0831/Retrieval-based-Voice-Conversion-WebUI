"""F0 RMSE / V-UV 评测（参考 = 源音频，被测 = 转换音频）。

指标（全部在帧级对齐后计算，帧移 5ms）:
  f0_rmse_hz    : 两侧都 voiced 的帧上 F0 差的 RMSE（Hz）
  f0_rmse_st    : 同上，换算成半音后的 RMSE（semitone）
  vuv_err_rate  : 清浊判定不同的帧占比
  vuv_f1        : 以源音频 voiced 为正类的 F1
  f0_corr       : 两侧都 voiced 帧上 F0 的 Pearson 相关系数
  gpe           : gross pitch error，|Δ| > 20%（315.6 cents）的帧占比（voiced 帧内）
  ffe           : f0 frame error = GPE + VDE（voicing decision error）

用法（xbs_wespeaker 环境）:
  python eval/scripts/f0_eval.py <src_dir> <conv_dir> <out_csv>
"""
import csv
import sys
from pathlib import Path

import numpy as np
import pyworld as pw
import soundfile as sf

FRAME_PERIOD = 5.0  # ms
F0_FLOOR = 50.0
F0_CEIL = 1100.0


def read_mono(path):
    x, sr = sf.read(str(path), dtype="float64", always_2d=False)
    if x.ndim > 1:
        x = x.mean(axis=1)
    return np.ascontiguousarray(x), sr


def extract_f0(path):
    x, sr = read_mono(path)
    try:
        f0, t = pw.harvest(x, sr, f0_floor=F0_FLOOR, f0_ceil=F0_CEIL,
                           frame_period=FRAME_PERIOD)
    except Exception:
        f0, t = pw.dio(x, sr, f0_floor=F0_FLOOR, f0_ceil=F0_CEIL,
                       frame_period=FRAME_PERIOD)
    f0 = pw.stonemask(x, f0, t, sr)
    return f0, sr


def metrics(ref_f0, est_f0):
    n = min(len(ref_f0), len(est_f0))
    ref_f0 = ref_f0[:n]
    est_f0 = est_f0[:n]
    ref_v = ref_f0 > 0
    est_v = est_f0 > 0
    both = ref_v & est_v

    out = {
        "n_frames": n,
        "voiced_ref": int(ref_v.sum()),
        "voiced_est": int(est_v.sum()),
    }

    if both.sum() > 0:
        d_hz = est_f0[both] - ref_f0[both]
        rmse_hz = float(np.sqrt(np.mean(d_hz ** 2)))
        d_st = 12.0 * np.log2(est_f0[both] / ref_f0[both])
        rmse_st = float(np.sqrt(np.mean(d_st ** 2)))
        if both.sum() > 1 and np.std(ref_f0[both]) > 0 and np.std(est_f0[both]) > 0:
            corr = float(np.corrcoef(ref_f0[both], est_f0[both])[0, 1])
        else:
            corr = float("nan")
        gpe = float(np.mean(np.abs(d_st) > 3.156))  # 3.156 semitone == 20%
    else:
        rmse_hz = rmse_st = corr = gpe = float("nan")

    tp = int((ref_v & est_v).sum())
    fp = int((~ref_v & est_v).sum())
    fn = int((ref_v & ~est_v).sum())
    precision = tp / (tp + fp) if (tp + fp) else 0.0
    recall = tp / (tp + fn) if (tp + fn) else 0.0
    f1 = 2 * precision * recall / (precision + recall) if (precision + recall) else 0.0
    vde = float(np.mean(ref_v != est_v))

    out.update({
        "f0_rmse_hz": rmse_hz,
        "f0_rmse_st": rmse_st,
        "vuv_err_rate": vde,
        "vuv_f1": float(f1),
        "f0_corr": corr,
        "gpe": gpe,
        "ffe": (gpe if gpe == gpe else 0.0) + vde,
    })
    return out


def main():
    src_dir, conv_dir, out_csv = Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3])
    if out_csv.is_file():
        print("skip existing", out_csv)
        return 0
    rows = []
    for conv_path in sorted(conv_dir.glob("*.wav")):
        src_path = src_dir / conv_path.name
        if not src_path.exists():
            print("skip (no source): %s" % conv_path.name)
            continue
        ref_f0, _ = extract_f0(src_path)
        est_f0, _ = extract_f0(conv_path)
        m = metrics(ref_f0, est_f0)
        m["utt"] = conv_path.stem
        rows.append(m)
        print("%-28s rmse_hz=%6.2f rmse_st=%5.3f vuv_err=%5.3f f1=%5.3f corr=%5.3f"
              % (m["utt"], m["f0_rmse_hz"], m["f0_rmse_st"], m["vuv_err_rate"],
                 m["vuv_f1"], m["f0_corr"]))

    if not rows:
        print("no pairs found")
        return 1

    keys = ["f0_rmse_hz", "f0_rmse_st", "vuv_err_rate", "vuv_f1", "f0_corr", "gpe", "ffe"]
    mean = {"utt": "MEAN"}
    for k in keys:
        vals = [r[k] for r in rows if r[k] == r[k]]
        mean[k] = float(np.mean(vals)) if vals else float("nan")
    rows.append(mean)

    extra = ["n_frames", "voiced_ref", "voiced_est"]
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    with open(out_csv, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=["utt"] + keys + extra)
        writer.writeheader()
        writer.writerows(rows)
    print("\nMEAN: " + " ".join("%s=%.4f" % (k, mean[k]) for k in keys))
    print("saved -> %s" % out_csv)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
