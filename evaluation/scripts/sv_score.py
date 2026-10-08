"""音色相似度评测：转换/源音频 vs 目标歌手(opencpop heldout)参考嵌入的余弦相似度。

- cos_to_centroid : 与 25 条参考嵌入归一化后的均值中心（speaker centroid）的余弦
- mean_pairwise   : 与该说话人每条参考嵌入逐一求余弦后取平均（对参考集内部方差更稳健）

用法（xbs_wespeaker 环境）:
  python eval/scripts/sv_score.py <embed_scp> <out_csv>
"""
import csv
import sys
from collections import defaultdict
from pathlib import Path

import kaldiio
import numpy as np


def unit(x):
    n = np.linalg.norm(x)
    return x / n if n else x


def main():
    scp_path, out_csv = Path(sys.argv[1]), Path(sys.argv[2])
    embeds = dict(kaldiio.load_scp(str(scp_path)))

    refs = {k: v for k, v in embeds.items() if k.startswith("ref_")}
    if not refs:
        print("no reference embeddings found")
        return 1
    ref_mat = np.stack([unit(v.astype(np.float64)) for v in refs.values()])
    centroid = unit(ref_mat.mean(axis=0))
    print("reference: %d utts, dim=%d" % (len(refs), ref_mat.shape[1]))

    rows = []
    for key in sorted(embeds):
        if key.startswith("ref_"):
            continue
        e = unit(embeds[key].astype(np.float64))
        rows.append({
            "utt": key,
            "group": key.rsplit("_", 2)[0] if key.count("_") > 2 else key,
            "cos_to_centroid": float(np.dot(e, centroid)),
            "mean_pairwise": float(np.mean(ref_mat @ e)),
        })

    # group 名形如 src_tenor_xxx / conv_tenor_xxx，取前两段
    for r in rows:
        parts = r["utt"].split("_")
        r["group"] = "_".join(parts[:-2]) if len(parts) > 2 else r["utt"]

    groups = defaultdict(list)
    for r in rows:
        groups[r["group"]].append(r)

    print("\n%-18s %8s %8s  %s" % ("group", "centroid", "pairwise", "n"))
    for g in sorted(groups):
        c = float(np.mean([r["cos_to_centroid"] for r in groups[g]]))
        p = float(np.mean([r["mean_pairwise"] for r in groups[g]]))
        print("%-18s %8.4f %8.4f  %d" % (g, c, p, len(groups[g])))

    out_csv.parent.mkdir(parents=True, exist_ok=True)
    with open(out_csv, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["utt", "group", "cos_to_centroid", "mean_pairwise"])
        w.writeheader()
        w.writerows(rows)
    print("\nsaved -> %s" % out_csv)
    return 0


if __name__ == "__main__":
    sys.exit(main())
