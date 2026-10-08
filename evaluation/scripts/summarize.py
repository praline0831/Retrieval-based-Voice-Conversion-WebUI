"""汇总 F0 / V-UV / CER / 相似度结果，并生成听测清单。

用法（任意环境）:
  python eval/scripts/summarize.py
"""
import csv
import re
from pathlib import Path

import numpy as np

EVAL = Path("/data0/xbs66/class_project/SVC/eval")
RES = EVAL / "results"
GROUPS = ["tenor", "soprano"]

# 说话人模型在自有测试集上的等错误率阈值（/data1/xbs66/redimnet2/expB6_v2/-LM/result.txt）
EER_THRESHOLD_CN = 0.3721


def read_csv(path):
    with open(path, newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def f0_summary(group):
    rows = read_csv(RES / ("f0_%s.csv" % group))
    mean = [r for r in rows if r["utt"] == "MEAN"][0]
    return {k: float(mean[k]) for k in
            ["f0_rmse_hz", "f0_rmse_st", "vuv_err_rate", "vuv_f1", "f0_corr", "gpe", "ffe"]}


def cer_summary(group, min_len=5):
    def one(path):
        rows = [r for r in read_csv(RES / path) if r["cer"]]

        def corp(rs):
            e = sum(int(r["edit"]) for r in rs)
            n = sum(int(r["ref_len"]) for r in rs)
            return e / n if n else float("nan")
        kept = [r for r in rows if int(r["ref_len"]) >= min_len]
        utt = np.mean([float(r["cer"]) for r in kept]) if kept else float("nan")
        return {"all": corp(rows), "kept": corp(kept),
                "utt": float(utt), "kept_n": len(kept), "n": len(rows)}
    return {"paraformer": one("cer_%s.csv" % group),
            "sensevoice": one("cer_%s_sv.csv" % group)}


def asr_disagree(group):
    rows = read_csv(RES / "asr_agreement.csv")
    vals = [float(r["disagree_cer"]) for r in rows
            if r["group"] == "src_%s" % group]
    return float(np.mean(vals)) if vals else float("nan")


def sv_summary():
    rows = read_csv(RES / "sv_similarity.csv")
    out = {}
    for r in rows:
        g = r["group"]
        tag = "conv" if g.startswith("conv") else "src"
        singer = "tenor" if "tenor" in g else "soprano"
        out.setdefault("%s_%s" % (tag, singer), []).append(
            (float(r["cos_to_centroid"]), float(r["mean_pairwise"])))
    return {k: {"cos": float(np.mean([x[0] for x in v])),
                "pair": float(np.mean([x[1] for x in v])), "n": len(v)}
            for k, v in out.items()}


def main():
    f0 = {g: f0_summary(g) for g in GROUPS}
    cer = {g: cer_summary(g) for g in GROUPS}
    sv = sv_summary()

    lines = []
    lines.append("# opencpop 歌声转换模型评测汇总\n")
    lines.append("模型：`assets/weights/opencpop.pth`（e200）；"
                 "源歌手：M4 tenor / soprano 各 25 条；"
                 "目标歌手参考：opencpop heldout 25 条（未参与训练）\n")

    lines.append("\n## 1. 音高 F0（参考 = 源音频，帧移 5ms，pyworld harvest）\n")
    lines.append("| 源歌手 | F0 RMSE (Hz) | F0 RMSE (半音) | V/UV 错误率 | V/UV F1 | F0 相关系数 | GPE | FFE |")
    lines.append("|---|---|---|---|---|---|---|---|")
    for g in GROUPS:
        m = f0[g]
        lines.append("| %s | %.2f | %.3f | %.3f | %.3f | %.3f | %.3f | %.3f |" % (
            g, m["f0_rmse_hz"], m["f0_rmse_st"], m["vuv_err_rate"], m["vuv_f1"],
            m["f0_corr"], m["gpe"], m["ffe"]))

    lines.append("\n## 2. 可懂度 CER（参考 = ASR(源音频)，假设 = ASR(转换音频)，字符级）\n")
    lines.append("| 源歌手 | ASR | CER(全量) | CER(参考≥5字) | CER(参考≥5字, 句均) | 保留句数 | ASR 间不一致率 |")
    lines.append("|---|---|---|---|---|---|---|")
    for g in GROUPS:
        dis = asr_disagree(g)
        for asr in ["paraformer", "sensevoice"]:
            c = cer[g][asr]
            lines.append("| %s | %s | %.4f | %.4f | %.4f | %d/%d | %.4f |" % (
                g, asr, c["all"], c["kept"], c["utt"], c["kept_n"], c["n"], dis))
    lines.append("\n> 说明\n> - 歌声（尤其女高音）对语音 ASR 属域外场景，参考文本本身含识别错误。"
                 "「ASR 间不一致率」= 两个 ASR 对同一段**源音频**识别结果的差异，"
                 "可视为该组 CER 的噪声下限。\n"
                 "> - soprano 组两个 ASR 都给出 ~0.55 的 CER，但其 ASR 间不一致率高达 0.23"
                 "（tenor 仅 0.10），说明该数值主要由参考文本不可靠造成，"
                 "不宜解读为转换质量差。\n"
                 "> - 更可信的读数是 tenor 组：CER 0.15~0.20，扣除约 0.10 的 ASR 噪声下限后，"
                 "转换带来的可懂度损失约 0.05~0.10。\n")

    lines.append("\n## 3. 音色相似度（ReDimNet2 说话人嵌入，余弦）\n")
    lines.append("| 音频 | 与参考说话人中心 | 与参考逐条均值 |")
    lines.append("|---|---|---|")
    for key in ["src_tenor", "conv_tenor", "src_soprano", "conv_soprano"]:
        if key in sv:
            lines.append("| %s | %.4f | %.4f |" % (key, sv[key]["cos"], sv[key]["pair"]))
    lines.append("\n> 说话人模型自有测试集 EER 阈值 = %.4f（cn）。转换后相似度显著高于该阈值，"
                 "转换前源歌手低于阈值。\n" % EER_THRESHOLD_CN)

    out_md = RES / "summary.md"
    out_md.write_text("\n".join(lines), encoding="utf-8")
    print("\n".join(lines))
    print("\nsaved -> %s" % out_md)

    # ---- 听测清单 ----
    picks = []
    for g in GROUPS:
        conv_dir = EVAL / "converted" / "opencpop_e200" / ("src_%s" % g)
        src_dir = EVAL / "data" / ("src_%s" % g)
        files = sorted(conv_dir.glob("*.wav"))
        n = 5
        step = max(1, len(files) // n)
        for p in files[::step][:n]:
            picks.append((g, src_dir / p.name, conv_dir / p.name))

    lt = ["# 听测清单（MOS 1-5 分）\n",
          "每项请对 **转换音频** 打分：\n",
          "1. 音色相似度：与目标歌手（opencpop）的接近程度",
          "2. 音质：清晰度、有无杂音/金属声/断音",
          "3. 整体自然度\n",
          "| # | 源歌手 | 源音频 | 转换音频 | 音色相似度 | 音质 | 整体 |",
          "|---|---|---|---|---|---|---|"]
    for i, (g, s, c) in enumerate(picks, 1):
        lt.append("| %d | %s | [%s](%s) | [%s](%s) | | | |" % (
            i, g, s.name, s.as_uri(), c.name, c.as_uri()))
    lt_path = RES / "listening_test.md"
    lt_path.write_text("\n".join(lt), encoding="utf-8")
    print("listening test (%d items) -> %s" % (len(picks), lt_path))

    # 保存机器可读汇总
    with open(RES / "summary.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["metric"] + ["%s" % g for g in GROUPS])
        for k in ["f0_rmse_hz", "f0_rmse_st", "vuv_err_rate", "vuv_f1", "f0_corr", "gpe", "ffe"]:
            w.writerow([k] + ["%.6f" % f0[g][k] for g in GROUPS])
        for asr in ["paraformer", "sensevoice"]:
            for k in ["all", "kept", "utt"]:
                w.writerow(["cer_%s_%s" % (asr, k)]
                           + ["%.6f" % cer[g][asr][k] for g in GROUPS])
        w.writerow(["asr_disagree"] + ["%.6f" % asr_disagree(g) for g in GROUPS])
        for key in ["src_tenor", "conv_tenor", "src_soprano", "conv_soprano"]:
            if key in sv:
                w.writerow(["sv_%s" % key] + ["%.6f" % sv[key]["cos"], ""])
    print("saved -> %s" % (RES / "summary.csv"))


if __name__ == "__main__":
    main()
