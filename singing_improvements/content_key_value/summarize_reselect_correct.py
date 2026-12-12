"""候选重选 C/D/E 三臂汇总：字错率（配对）+ 后继命中率 + 距离退让。

C = 奖励 0，D = 真后继奖励，E = 随机后继奖励。
判定：D 优于 C 才算重选有效；D 必须优于 E 才算"真时间相邻"起作用。
"""
import argparse
import csv
import json
import math
import statistics
import unicodedata
from pathlib import Path

OUT = Path(__file__).resolve().parent / "eval_out"
GT = Path(__file__).resolve().parent / "eval_out" / "svcc_ja_v2_gt.csv"
CONV = Path(__file__).resolve().parent / "converted_ja_reselect_v2"
ARMS = ["C", "D", "E"]
GROUPS = ["tenor", "soprano"]


def norm(s):
    return "".join(c for c in unicodedata.normalize("NFKC", str(s)) if not c.isspace())


def cer(gt, h):
    n, m = len(gt), len(h)
    if n == 0:
        return 1.0 if m else 0.0
    dp = list(range(m + 1))
    for i in range(1, n + 1):
        prev, dp[0] = dp[0], i
        for j in range(1, m + 1):
            tmp = dp[j]
            dp[j] = min(tmp + 1, dp[j - 1] + 1, prev + (gt[i - 1] != h[j - 1]))
            prev = tmp
    return dp[m] / n


def sign_p(pos, neg):
    n = pos + neg
    if n == 0:
        return 1.0
    k = min(pos, neg)
    return min(1.0, 2 * sum(math.comb(n, i) for i in range(k + 1)) / 2 ** n)


def main():
    global CONV
    ap = argparse.ArgumentParser()
    ap.add_argument("--conv-dir", type=Path, default=CONV)
    ap.add_argument("--cache-prefix", default="ja_reselect_v2")
    ap.add_argument("--d-cache-prefix", default=None,
                    help="可选：D 臂使用另一个 ASR 缓存前缀，C/E 仍用 cache-prefix")
    ap.add_argument("--stats-dir", type=Path, default=None,
                    help="可选：机制统计从另一个目录读取")
    ap.add_argument("--d-stats-dir", type=Path, default=None,
                    help="可选：D 臂机制统计从另一个目录读取")
    ap.add_argument("--k", type=int, default=8)
    ap.add_argument("--arms", nargs="+", default=["C", "D", "E"])
    args = ap.parse_args()
    arms = args.arms
    CONV = args.conv_dir
    mp = {r["utt"]: r for r in csv.DictReader(open(GT, encoding="utf-8"))}
    cer_by = {}
    for arm in arms:
        d = {}
        for grp in GROUPS:
            prefix = args.d_cache_prefix if arm == "D" and args.d_cache_prefix else args.cache_prefix
            p = OUT / ("asr_cache100_%s_%s" % (prefix, arm)) / (
                "asr_uniasrja_src_%s_conv.json" % grp)
            if p.is_file():
                d.update(json.loads(p.read_text(encoding="utf-8")))
        cer_by[arm] = {u: cer(norm(mp[u]["gt_txt"]), norm(h))
                       for u, h in d.items()
                       if u in mp and norm(mp[u]["gt_txt"])}

    print("=== 候选重选 %s · UniASR-ja CER%% （SVCC 日语 98 句） ===" % "/".join(arms))
    print("%-4s %5s %9s %9s" % ("arm", "n", "CER%", "vs C(p)"))
    for arm in arms:
        vals = list(cer_by[arm].values())
        if not vals:
            continue
        pv = 1.0
        if arm != "C" and cer_by["C"]:
            diff = [cer_by[arm][u] - cer_by["C"][u]
                    for u in cer_by[arm] if u in cer_by["C"]]
            pos = sum(1 for x in diff if x > 1e-9)
            neg = sum(1 for x in diff if x < -1e-9)
            pv = sign_p(pos, neg)
        print("%-4s %5d %9.2f %9.4f" % (arm, len(vals), 100 * statistics.mean(vals), pv))

    print("\n=== 逐句配对（排除持平） ===")
    for arm in arms[1:]:
        diff = [cer_by[arm][u] - cer_by["C"][u]
                for u in cer_by[arm] if u in cer_by["C"]]
        pos = sum(1 for x in diff if x > 1e-9)
        neg = sum(1 for x in diff if x < -1e-9)
        print("%s vs C: %s 更好 %d, 更差 %d, 持平 %d, 均值差 %+.4f" %
              (arm, arm, neg, pos, len(diff) - pos - neg,
               statistics.mean(diff) if diff else 0))

    print("\n=== 机制统计（所有臂同一口径，仅门控且有上一帧候选的帧） ===")
    stats_dir = args.stats_dir or CONV
    for arm in arms:
        rows = []
        arm_stats_dir = args.d_stats_dir if arm == "D" and args.d_stats_dir else stats_dir
        for grp in GROUPS:
            p = arm_stats_dir / arm / ("reselect_stats_src_%s.csv" % grp)
            if p.is_file():
                rows += list(csv.DictReader(open(p)))
        if not rows:
            continue
        frames = sum(int(r["frames"]) for r in rows)
        gated = sum(int(r["gated"]) for r in rows)
        compared = sum(int(r["compared"]) for r in rows)
        active = sum(int(r["active"]) for r in rows)
        succ = sum(int(r["true_successors"]) for r in rows)
        picked = sum(int(r["picked"]) for r in rows)
        bonus_hits = sum(int(r["bonus_hits"]) for r in rows)
        regret = statistics.mean(float(r["regret_per_compared"]) for r in rows)
        print("%s: 门控帧 %d/%d = %.1f%% | 可比帧 %d | 真后继命中 %d/%d = %.1f%% | "
              "奖励帧 %d, 奖励命中 %d/%d = %.1f%% | 距离退让/可比帧 %.3f" %
              (arm, gated, frames, 100 * gated / max(frames, 1),
               compared, succ, picked, 100 * succ / max(picked, 1),
               active, bonus_hits, active * args.k, 100 * bonus_hits / max(active * args.k, 1),
               regret))
        if rows and "weight_steps" in rows[0]:
            print("   权重优化: loss %.6f->%.6f, 平均步数 %.1f, 平均最大权重 %.3f" % (
                statistics.mean(float(r["weight_loss_start"]) for r in rows),
                statistics.mean(float(r["weight_loss_end"]) for r in rows),
                statistics.mean(float(r["weight_steps"]) for r in rows),
                statistics.mean(float(r["weight_max"]) for r in rows)))


if __name__ == "__main__":
    main()
