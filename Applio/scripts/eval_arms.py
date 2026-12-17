"""SenseVoiceSmall ASR + 中文 CER 汇总（M4Singer 四声部 100 句，GT 歌词）。

用法（xbs_wespeaker 环境有 funasr）:
  python eval_arms.py --asr --arms viola_cv_clean_r075 ...
  python eval_arms.py --report --arms viola_cv_clean_r075 ...
"""
from __future__ import annotations

import argparse
import csv
import json
import re
import sys
import unicodedata
from pathlib import Path

ROOT = Path("/data0/xbs66/class_project/SVC/RVC")
WORK = ROOT / "Applio/work"
GT_CSV = ROOT / "content_key_value/eval_out/four_gt_mapping100.csv"
MODEL = "/data0/xbs66/models/sensevoice"
GROUPS = ["tenor", "soprano", "alto", "bass"]

RICHTAG = re.compile(r"<\|[^|]*\|>")
PUNCT = re.compile(r"[\s，。！？、；：“”‘’（）《》,.!?;:'\"()\[\]{}\-—…~]+")
LATIN = re.compile(r"[A-Za-z]")


def norm(t):
    return PUNCT.sub("", RICHTAG.sub("", str(t or "")))


def edit(a, b):
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        cur = [i]
        for j, cb in enumerate(b, 1):
            cur.append(min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (ca != cb)))
        prev = cur
    return prev[-1]


def run_asr(arms, device, limit=0, language="auto"):
    from funasr import AutoModel
    model = AutoModel(model=MODEL, device=device)
    suffix = "" if language == "auto" else "_" + language
    gen_kwargs = {} if language == "auto" else {"language": language}
    for arm in arms:
        cache = WORK / f"asr_cache_{arm}{suffix}"
        cache.mkdir(parents=True, exist_ok=True)
        for grp in GROUPS:
            outp = cache / f"asr_sensevoice_src_{grp}_conv.json"
            if outp.is_file():
                print("skip existing", outp, flush=True)
                continue
            wavs = sorted((WORK / "converted" / arm / f"src_{grp}").glob("*.wav"))
            if limit:
                wavs = wavs[:limit]
            print(f"[{arm}/{grp}] {len(wavs)} wavs", flush=True)
            result = {}
            for i, p in enumerate(wavs):
                try:
                    r = model.generate(str(p), **gen_kwargs)
                    result[p.stem] = r[0]["text"]
                except Exception as e:
                    print("  ERR", p.stem, str(e)[:100], flush=True)
                    result[p.stem] = ""
                if (i + 1) % 25 == 0:
                    print(f"  {i + 1}/{len(wavs)}", flush=True)
            outp.write_text(json.dumps(result, ensure_ascii=False, indent=1), encoding="utf-8")
            print("saved", outp, "n=", len(result), flush=True)


def src_asr():
    # 源音频 ASR 缓存（用于与历史 opencpop 消融同口径：过滤含 LATIN 的句子）
    cand = [
        ROOT / "content_key_value/eval_out/asr_cache100_baseline",
        ROOT / "content_key_value/eval_out/asr_cache100_src",
    ]
    for c in cand:
        if (c / "asr_sensevoice_src_tenor_src.json").is_file():
            return c
    return None


def load_src(cache_dir, grp):
    p = cache_dir / f"asr_sensevoice_src_{grp}_src.json"
    return json.loads(p.read_text(encoding="utf-8")) if p.is_file() else {}


def report(arms, language="auto"):
    gt = {r["utt"]: r for r in csv.DictReader(GT_CSV.open(encoding="utf-8"))}
    sc = src_asr()
    print("src asr cache:", sc)
    rows = {}
    suffix = "" if language == "auto" else "_" + language
    for arm in arms:
        cache = WORK / f"asr_cache_{arm}{suffix}"
        vals = {}
        for grp in GROUPS:
            conv_p = cache / f"asr_sensevoice_src_{grp}_conv.json"
            if not conv_p.is_file():
                continue
            conv = json.loads(conv_p.read_text(encoding="utf-8"))
            src = load_src(sc, grp) if sc else {}
            for u, hyp in conv.items():
                if u not in gt:
                    continue
                g = norm(gt[u]["gt_txt"])
                if not g:
                    continue
                if LATIN.search(g):
                    continue
                if u in src and LATIN.search(norm(src[u])):
                    continue
                vals[(grp, u)] = edit(g, norm(hyp)) / max(len(g), 1)
        rows[arm] = vals
        print(f"== {arm} n={len(vals)}")
        for grp in GROUPS + ["ALL"]:
            vv = [v for (g, _), v in vals.items() if grp == "ALL" or g == grp]
            if vv:
                print(f"  {grp:8s} n={len(vv):3d} CER={100*sum(vv)/len(vv):.2f}%")
    # 保存逐句 csv
    out = WORK / "results"
    out.mkdir(parents=True, exist_ok=True)
    with (out / f"cer_summary{suffix}.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["arm", "group", "n", "cer_percent"])
        for arm, vals in rows.items():
            for grp in GROUPS + ["ALL"]:
                vv = [v for (g, _), v in vals.items() if grp == "ALL" or g == grp]
                if vv:
                    w.writerow([arm, grp, len(vv), round(100 * sum(vv) / len(vv), 2)])
    print("saved", out / f"cer_summary{suffix}.csv")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--asr", action="store_true")
    ap.add_argument("--report", action="store_true")
    ap.add_argument("--arms", nargs="+", required=True)
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--language", default="auto")
    ap.add_argument("--limit", type=int, default=0)
    a = ap.parse_args()
    if a.asr:
        run_asr(a.arms, a.device, a.limit, a.language)
    if a.report:
        report(a.arms, a.language)


if __name__ == "__main__":
    main()
