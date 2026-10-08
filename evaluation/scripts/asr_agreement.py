"""诊断：两个 ASR 对同一段源音频识别结果的一致程度。

该值量化了"参考文本本身有多不可靠"——它越低，说明 CER 里的噪声越少。

用法（xbs_wespeaker 环境）:
  python eval/scripts/asr_agreement.py
"""
import csv
import json
import sys
from pathlib import Path

import editdistance

sys.path.insert(0, str(Path(__file__).parent))
from cer_eval import normalize  # noqa: E402

RES = Path("/data0/xbs66/class_project/SVC/eval/results")
GROUPS = ["src_tenor", "src_soprano"]


def main():
    rows = []
    for group in GROUPS:
        a = json.loads((RES / ("asr_paraformer_%s_src.json" % group)).read_text("utf-8"))
        b = json.loads((RES / ("asr_sensevoice_%s_src.json" % group)).read_text("utf-8"))
        for utt in sorted(a):
            ra, rb = normalize(a[utt]), normalize(b.get(utt, ""))
            if not ra:
                continue
            rows.append({"group": group, "utt": utt,
                         "paraformer": ra, "sensevoice": rb,
                         "disagree_cer": editdistance.eval(ra, rb) / len(ra)})
    with open(RES / "asr_agreement.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["group", "utt", "paraformer", "sensevoice", "disagree_cer"])
        w.writeheader()
        w.writerows(rows)
    for group in GROUPS:
        vals = [r["disagree_cer"] for r in rows if r["group"] == group]
        print("%-12s ASR 间不一致率 = %.4f (n=%d)" % (group, sum(vals) / len(vals), len(vals)))
    print("saved -> %s" % (RES / "asr_agreement.csv"))


if __name__ == "__main__":
    main()
