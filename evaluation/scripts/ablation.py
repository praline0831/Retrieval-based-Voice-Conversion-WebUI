"""F0 提取器控制变量实验。

固定：模型（opencpop.pth e200）、源音频（src_tenor 25 条）、推理参数
（index_rate=0.75 / protect=0.33 / 变调 0），只改 --f0-method。

阶段一（本脚本）：F0 RMSE / V-UV / 相关性 / FFE
阶段二（cer_eval.py + sv_score.py）：CER 与音色相似度
阶段三：把三部分汇总成 results/f0_ablation.md

用法（xbs_wespeaker 环境）:
  python eval/scripts/ablation.py f0      # 只算 F0
  python eval/scripts/ablation.py report  # 汇总（需先跑完 CER 与相似度）
"""
import csv
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
from f0_eval import extract_f0, metrics  # noqa: E402

EVAL = Path("/data0/xbs66/class_project/SVC/eval")
RES = EVAL / "results"
ABL = EVAL / "converted" / "f0_ablation" / "tenor"
SRC = EVAL / "data" / "src_tenor"
METHODS = ["pm", "rmvpe", "fcpe", "crepe", "harvest", "dio"]

F0_KEYS = ["f0_rmse_hz", "f0_rmse_st", "vuv_err_rate", "vuv_f1", "f0_corr", "gpe", "ffe"]


def run_f0():
    src_cache = {}
    rows = []
    for method in METHODS:
        conv_dir = ABL / method
        if not conv_dir.is_dir():
            print("skip (missing): %s" % conv_dir)
            continue
        vals = {k: [] for k in F0_KEYS}
        for conv_path in sorted(conv_dir.glob("*.wav")):
            src_path = SRC / conv_path.name
            if src_path not in src_cache:
                src_cache[src_path], _ = extract_f0(src_path)
            est_f0, _ = extract_f0(conv_path)
            m = metrics(src_cache[src_path], est_f0)
            for k in F0_KEYS:
                if m[k] == m[k]:
                    vals[k].append(m[k])
        row = {"method": method}
        for k in F0_KEYS:
            row[k] = float(np.mean(vals[k])) if vals[k] else float("nan")
        rows.append(row)
        print("%-8s rmse_hz=%6.2f rmse_st=%5.3f vuv_err=%5.3f f1=%5.3f corr=%5.3f ffe=%5.3f"
              % (method, row["f0_rmse_hz"], row["f0_rmse_st"], row["vuv_err_rate"],
                 row["vuv_f1"], row["f0_corr"], row["ffe"]))
    RES.mkdir(parents=True, exist_ok=True)
    with open(RES / "abl_f0.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["method"] + F0_KEYS)
        w.writeheader()
        w.writerows(rows)
    print("saved -> %s" % (RES / "abl_f0.csv"))


def _load_cer(method):
    path = RES / ("abl_cer_%s.csv" % method)
    if not path.exists():
        return float("nan")
    rows = list(csv.DictReader(open(path, newline="", encoding="utf-8")))
    e = sum(int(r["edit"]) for r in rows)
    n = sum(int(r["ref_len"]) for r in rows)
    return e / n if n else float("nan")


def _load_sv(method):
    path = RES / "abl_sv_similarity.csv"
    if not path.exists():
        return float("nan"), float("nan")
    rows = list(csv.DictReader(open(path, newline="", encoding="utf-8")))
    sel = [r for r in rows if r["group"].startswith("conv_tenor_%s" % method)]
    if not sel:
        return float("nan"), float("nan")
    return (float(np.mean([float(r["cos_to_centroid"]) for r in sel])),
            float(np.mean([float(r["mean_pairwise"]) for r in sel])))


def report():
    f0_rows = list(csv.DictReader(open(RES / "abl_f0.csv", newline="", encoding="utf-8")))
    lines = ["# F0 提取器控制变量实验（源歌手：M4 tenor，25 条）\n",
             "固定模型 `opencpop.pth`(e200)、源音频、推理参数，仅改变 `--f0-method`。\n",
             "| F0 提取器 | 类型 | F0 RMSE (Hz) | F0 RMSE (半音) | V/UV 错误率 | V/UV F1 | F0 相关性 | FFE | CER(SenseVoice) | 音色相似度 |",
             "|---|---|---|---|---|---|---|---|---|---|"]
    kind = {"pm": "传统(Praat 自相关)", "harvest": "传统(WORLD)", "dio": "传统(WORLD)",
            "rmvpe": "神经网络", "fcpe": "神经网络", "crepe": "神经网络"}
    for r in f0_rows:
        method = r["method"]
        cer = _load_cer(method)
        cos, _ = _load_sv(method)
        lines.append("| %s | %s | %.2f | %.3f | %.3f | %.3f | %.3f | %.3f | %s | %s |" % (
            method, kind.get(method, "-"), float(r["f0_rmse_hz"]), float(r["f0_rmse_st"]),
            float(r["vuv_err_rate"]), float(r["vuv_f1"]), float(r["f0_corr"]),
            float(r["ffe"]),
            "%.4f" % cer if cer == cer else "-",
            "%.4f" % cos if cos == cos else "-"))
    lines.append("\n> CER 参考 = SenseVoice 对源音频的识别结果（同一参考，便于横向比较）；"
                 "音色相似度 = 与 opencpop heldout 参考说话人中心的余弦。\n")
    out = RES / "f0_ablation.md"
    out.write_text("\n".join(lines), encoding="utf-8")
    print("\n".join(lines))
    print("\nsaved -> %s" % out)


if __name__ == "__main__":
    stage = sys.argv[1] if len(sys.argv) > 1 else "f0"
    if stage == "f0":
        run_f0()
    else:
        report()
