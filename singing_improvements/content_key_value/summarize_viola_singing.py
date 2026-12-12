"""CER summary for viola singing stage outputs."""
import argparse
import csv
import json
import math
import statistics
import unicodedata
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "content_key_value/eval_out"


def norm(s):
    return "".join(c for c in unicodedata.normalize("NFKC", str(s)) if not c.isspace())


def cer(ref, hyp):
    prev = list(range(len(hyp) + 1))
    for i, a in enumerate(ref, 1):
        cur = [i]
        for j, b in enumerate(hyp, 1):
            cur.append(min(cur[-1] + 1, prev[j] + 1, prev[j - 1] + (a != b)))
        prev = cur
    return prev[-1] / max(len(ref), 1)


def sign_p(pos, neg):
    n = pos + neg
    if not n:
        return 1.0
    k = min(pos, neg)
    return min(1.0, 2 * sum(math.comb(n, i) for i in range(k + 1)) / 2 ** n)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("arms", nargs="+")
    args = ap.parse_args()
    gt = {r["utt"]: r for r in csv.DictReader((OUT / "svcc_ja_v2_gt.csv").open(encoding="utf-8"))}
    by_arm = {}
    for arm in args.arms:
        vals = {}
        for grp in ("tenor", "soprano"):
            p = OUT / ("asr_cache100_viola_singing_%s" % arm) / ("asr_uniasrja_src_%s_conv.json" % grp)
            if not p.is_file():
                continue
            d = json.loads(p.read_text(encoding="utf-8"))
            for u, h in d.items():
                if u in gt and norm(gt[u]["gt_txt"]):
                    vals[(grp, u)] = cer(norm(gt[u]["gt_txt"]), norm(h))
        by_arm[arm] = vals
    base = args.arms[0]
    print("| arm | group | n | CER%% | vs %s |" % base)
    print("|---|---|---:|---:|---:|")
    for arm in args.arms:
        for grp in ("tenor", "soprano", "all"):
            vals = [v for (g, u), v in by_arm[arm].items() if grp == "all" or g == grp]
            if not vals:
                continue
            text = "-"
            if arm != base:
                diff = [by_arm[arm][k] - by_arm[base][k] for k in by_arm[arm]
                        if k in by_arm[base] and (grp == "all" or k[0] == grp)]
                pos = sum(x > 1e-9 for x in diff)
                neg = sum(x < -1e-9 for x in diff)
                text = "%+.2fpp p=%.3f %d/%d/%d" % (
                    100 * statistics.mean(diff), sign_p(pos, neg), neg, pos, len(diff) - pos - neg)
            print("| %s | %s | %d | %.2f | %s |" % (
                arm, grp, len(vals), 100 * statistics.mean(vals), text))


if __name__ == "__main__":
    main()
