"""汇总原版 CAT C/F 的 CER、F0、SingMOS 与 SECS（不只盯 CER）。"""
import argparse
import csv
import json
import math
import statistics
import unicodedata
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
CKV = ROOT / "content_key_value"
OUT = CKV / "eval_out"
ARMS = ["C", "F"]
GROUPS = ["tenor", "soprano"]
CONV = CKV / "converted_ja_cat_original"
ap = argparse.ArgumentParser()
ap.add_argument("--conv-dir", type=Path, default=CONV)
ap.add_argument("--arms", nargs="+", default=ARMS)
ap.add_argument("--tag", default="cat_original")
ap.add_argument("--baseline", default=None)
args = ap.parse_args()
ARMS = args.arms
CONV = args.conv_dir
TAG = args.tag
BASELINE = args.baseline or ARMS[0]


def norm(s):
    return "".join(c for c in unicodedata.normalize("NFKC", str(s)) if not c.isspace())


def cer(gt, hyp):
    prev = list(range(len(hyp) + 1))
    for i, a in enumerate(gt, 1):
        cur = [i]
        for j, b in enumerate(hyp, 1):
            cur.append(min(cur[-1] + 1, prev[j] + 1, prev[j - 1] + (a != b)))
        prev = cur
    return prev[-1] / max(len(gt), 1)


def sign_p(pos, neg):
    n = pos + neg
    if not n:
        return 1.0
    k = min(pos, neg)
    return min(1.0, 2 * sum(math.comb(n, i) for i in range(k + 1)) / 2 ** n)


gt = {r["utt"]: r for r in csv.DictReader((OUT / "svcc_ja_v2_gt.csv").open(encoding="utf-8"))}
cer_by = {}
for arm in ARMS:
    vals = {}
    for grp in GROUPS:
        p = OUT / ("asr_cache100_ja_%s_%s" % (TAG, arm)) / ("asr_uniasrja_src_%s_conv.json" % grp)
        if not p.is_file():
            continue
        d = json.loads(p.read_text(encoding="utf-8"))
        for u, h in d.items():
            if u in gt and norm(gt[u]["gt_txt"]):
                vals[(grp, u)] = cer(norm(gt[u]["gt_txt"]), norm(h))
    cer_by[arm] = vals

print("## CER（UniASR-ja，歌词 GT）")
print("| arm | group | n | CER%% | vs %s |" % BASELINE)
print("|---|---|---:|---:|---:|")
for arm in ARMS:
    for grp in GROUPS + ["all"]:
        v = [x for (g, u), x in cer_by[arm].items() if grp == "all" or g == grp]
        if not v:
            continue
        text = "-"
        if arm != BASELINE:
            diff = [cer_by[arm][k] - cer_by[BASELINE][k] for k in cer_by[arm]
                    if k in cer_by[BASELINE] and (grp == "all" or k[0] == grp)]
            pos = sum(x > 1e-9 for x in diff)
            neg = sum(x < -1e-9 for x in diff)
            text = "%+.2fpp, p=%.3f, %d/%d/%d" % (
                100 * statistics.mean(diff), sign_p(pos, neg), neg, pos, len(diff) - pos - neg)
        print("| %s | %s | %d | %.2f | %s |" % (arm, grp, len(v), 100 * statistics.mean(v), text))

print("\n## F0 保持（源音频参考）")
print("| arm | group | RMSE_st | V/UV | F0_corr | GPE | FFE |")
print("|---|---|---:|---:|---:|---:|---:|")
for arm in ARMS:
    for grp in GROUPS:
        p = OUT / ("f0_ja_%s_%s_%s.csv" % (TAG, arm, grp))
        if not p.is_file():
            continue
        rows = list(csv.DictReader(p.open()))
        r = next((x for x in rows if x["utt"] == "MEAN"), rows[-1])
        print("| %s | %s | %s | %s | %s | %s | %s |" % (
            arm, grp, r["f0_rmse_st"], r["vuv_err_rate"], r["f0_corr"], r["gpe"], r["ffe"]))

print("\n## SingMOS")
p = CONV / ("singmos_%s.csv" % TAG)
if p.is_file():
    agg = defaultdict(list)
    for r in csv.DictReader(p.open()):
        grp = r["uid"].split("/")[0].replace("src_", "")
        agg[(r["arm"], grp)].append(float(r["mos"]))
    print("| arm | group | n | MOS |")
    print("|---|---|---:|---:|")
    for k in sorted(agg):
        print("| %s | %s | %d | %.3f |" % (k[0], k[1], len(agg[k]), statistics.mean(agg[k])))

print("\n## SECS（ReDimNet2，目标 viola 参考）")
p = OUT / ("%s_sv_per_utt.csv" % TAG)
if p.is_file():
    agg = defaultdict(list)
    for r in csv.DictReader(p.open()):
        agg[(r["arm"], r["group"])].append(r)
    print("| arm | group | target_centroid | target_pairwise | src_residual |")
    print("|---|---|---:|---:|---:|")
    for k in sorted(agg):
        v = agg[k]
        print("| %s | %s | %.4f | %.4f | %.4f |" % (
            k[0], k[1], statistics.mean(float(x["target_centroid"]) for x in v),
            statistics.mean(float(x["target_pairwise"]) for x in v),
            statistics.mean(float(x["src_residual"]) for x in v)))
