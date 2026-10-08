"""CER 评测：ASR(源音频) 作为参考，ASR(转换音频) 作为假设。

SVC 不改变歌词，同一句源/转换音频识别结果之差即"转换造成的可懂度损失"。
因为歌声对语音 ASR 是域外场景，参考文本本身可能不可靠，所以脚本同时给出：
  - 全量 CER
  - 过滤掉过短参考（--min-ref-len）后的 CER（短句 CER 方差极大）
支持 paraformer / sensevoice 两个 ASR 交叉验证，结果缓存为 jsonl 便于反复重算。

用法（xbs_wespeaker 环境）:
  CUDA_VISIBLE_DEVICES=6 python eval/scripts/cer_eval.py <src_dir> <conv_dir> <out_csv> \
      [--asr paraformer|sensevoice] [--min-ref-len 5]
"""
import argparse
import csv
import json
import re
import sys
from pathlib import Path

import editdistance

ASR_MODEL = {
    "paraformer": "/data0/xbs66/models/paraformer-zh",
    "sensevoice": "/data0/xbs66/models/sensevoice",
}

PUNCT = re.compile(r"[\s，。！？、；：“”‘’（）《》,.!?;:'\"()\[\]{}\-—…~]+")
# SenseVoice 富文本标签：<|zh|><|HAPPY|><|Sing|><|woitn|>
RICHTAG = re.compile(r"<\|[^|]*\|>")


def normalize(text):
    return PUNCT.sub("", RICHTAG.sub("", str(text)).strip())


def load_cache(path):
    if path and Path(path).exists():
        return json.loads(Path(path).read_text(encoding="utf-8"))
    return {}


def save_cache(path, table):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text(json.dumps(table, ensure_ascii=False, indent=0),
                          encoding="utf-8")


def run_asr(model, files, tag):
    out = {}
    for p in files:
        res = model.generate(input=str(p), batch_size_s=300)
        text = ""
        if res and isinstance(res, list) and res[0].get("text"):
            text = res[0]["text"]
        out[p.stem] = text
        print("  [%s] %-28s %s" % (tag, p.stem, text[:40]), flush=True)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("src_dir")
    ap.add_argument("conv_dir")
    ap.add_argument("out_csv")
    ap.add_argument("--asr", default="paraformer", choices=sorted(ASR_MODEL))
    ap.add_argument("--gpu", default="cuda:0")
    ap.add_argument("--min-ref-len", type=int, default=1)
    ap.add_argument("--cache-dir", default=None)
    args = ap.parse_args()

    src_dir, conv_dir = Path(args.src_dir), Path(args.conv_dir)
    group = conv_dir.name
    cache_dir = Path(args.cache_dir) if args.cache_dir else Path(args.out_csv).parent
    cache_ref = cache_dir / ("asr_%s_%s_src.json" % (args.asr, group))
    cache_hyp = cache_dir / ("asr_%s_%s_conv.json" % (args.asr, group))

    conv_files = sorted(conv_dir.glob("*.wav"))
    src_files = [src_dir / p.name for p in conv_files if (src_dir / p.name).exists()]

    refs = load_cache(cache_ref)
    hyps = load_cache(cache_hyp)
    if refs and hyps:
        print("loaded cached ASR results (%s)" % args.asr)
    else:
        from funasr import AutoModel
        model = AutoModel(model=ASR_MODEL[args.asr], device=args.gpu,
                          disable_update=True, trust_remote_code=True)
        refs = run_asr(model, src_files, "ref")
        hyps = run_asr(model, conv_files, "hyp")
        save_cache(cache_ref, refs)
        save_cache(cache_hyp, hyps)

    rows = []
    for utt in sorted(refs):
        ref, hyp = normalize(refs[utt]), normalize(hyps.get(utt, ""))
        dist = editdistance.eval(ref, hyp) if ref else (0 if not hyp else len(hyp))
        rows.append({"utt": utt, "ref": ref, "hyp": hyp,
                     "ref_len": len(ref), "edit": dist,
                     "cer": dist / len(ref) if ref else float("nan")})

    def stats(rs):
        cers = [r["cer"] for r in rs if r["cer"] == r["cer"]]
        e = sum(r["edit"] for r in rs)
        n = sum(r["ref_len"] for r in rs)
        return (sum(cers) / len(cers) if cers else float("nan"),
                e / n if n else float("nan"), len(cers), e, n)

    m_all, c_all, k_all, _, _ = stats(rows)
    kept = [r for r in rows if r["ref_len"] >= args.min_ref_len]
    m_f, c_f, k_f, _, _ = stats(kept)

    print("\n[%s / %s] n=%d" % (args.asr, group, k_all))
    print("  CER all      : utt=%.4f corpus=%.4f" % (m_all, c_all))
    print("  CER ref>=%d  : utt=%.4f corpus=%.4f (kept %d/%d)"
          % (args.min_ref_len, m_f, c_f, k_f, k_all))

    out_csv = Path(args.out_csv)
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    with open(out_csv, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["utt", "ref", "hyp", "ref_len", "edit", "cer"])
        w.writeheader()
        w.writerows(rows)
    print("  saved -> %s" % out_csv)
    return 0


if __name__ == "__main__":
    sys.exit(main())
