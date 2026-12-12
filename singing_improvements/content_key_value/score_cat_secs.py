"""原版 CAT C/F 的 ReDimNet2 音色相似度打分。"""
import argparse
import csv
from pathlib import Path

import kaldiio
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "content_key_value/eval_out"
ap = argparse.ArgumentParser()
ap.add_argument("--arms", nargs="+", default=["C", "F"])
ap.add_argument("--tag", default="cat_original")
args = ap.parse_args()
ARMS = args.arms
TAG = args.tag


def unit(x):
    n = np.linalg.norm(x)
    return x / n if n else x


emb = {k: np.asarray(v) for k, v in kaldiio.load_scp(
    str(OUT / ("%s_sv_embeds.scp" % TAG))).items()}
refs = [unit(emb[k].astype(np.float64)) for k in emb if k.startswith("ref_")]
centroid = unit(np.stack(refs).mean(axis=0))
ref_mat = np.stack(refs)
rows = []
for arm in ARMS:
    for grp in ["tenor", "soprano"]:
        src_keys = [k for k in emb if k.startswith("src_%s_" % grp)]
        src_centroid = unit(np.stack([unit(emb[k].astype(np.float64)) for k in src_keys]).mean(axis=0))
        for key in [k for k in emb if k.startswith("%s_%s_" % (arm, grp))]:
            e = unit(emb[key].astype(np.float64))
            rows.append({
                "utt": key, "arm": arm, "group": grp,
                "target_centroid": float(e @ centroid),
                "target_pairwise": float((ref_mat @ e).mean()),
                "src_residual": float(e @ src_centroid),
            })
out = OUT / ("%s_sv_per_utt.csv" % TAG)
with out.open("w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=["utt", "arm", "group", "target_centroid",
                                      "target_pairwise", "src_residual"])
    w.writeheader()
    w.writerows(rows)
print("arm,group,target_centroid,target_pairwise,src_residual,n")
for arm in ARMS:
    for grp in ["tenor", "soprano"]:
        v = [r for r in rows if r["arm"] == arm and r["group"] == grp]
        if v:
            print("%s,%s,%.4f,%.4f,%.4f,%d" % (
                arm, grp, np.mean([r["target_centroid"] for r in v]),
                np.mean([r["target_pairwise"] for r in v]),
                np.mean([r["src_residual"] for r in v]), len(v)))
print("saved", out)
