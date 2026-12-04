import argparse
import json
import os
from pathlib import Path

import numpy as np
import soundfile as sf
import torch

ROOT = Path("/data0/xbs66/class_project/SVC/RVC")
os.chdir(ROOT)
import sys
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from infer.vc.modules import VC
from i18n.i18n import I18nAuto


def create_config():
    from configs.config import Config
    old = sys.argv[:]
    sys.argv = [sys.argv[0]]
    try:
        return Config()
    finally:
        sys.argv = old


class CountingIndex:
    def __init__(self, idx, old_ntotal, counter):
        self.idx = idx
        self.old_ntotal = old_ntotal
        self.counter = counter

    def search(self, x, k):
        score, ix = self.idx.search(x, k)
        is_old = ix < self.old_ntotal
        self.counter["queries"] += int(ix.size)
        self.counter["old_hits"] += int(is_old.sum())
        self.counter["new_hits"] += int((~is_old).sum())
        self.counter["rank1_old"] += int(is_old[:, 0].sum()) if ix.ndim == 2 and ix.shape[1] > 0 else 0
        self.counter["rank1_new"] += int((~is_old[:, 0]).sum()) if ix.ndim == 2 and ix.shape[1] > 0 else 0
        self.counter["searches"] += 1
        return score, ix


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--index", required=True)
    ap.add_argument("--input", required=True)
    ap.add_argument("--output", required=True)
    ap.add_argument("--old-ntotal", type=int, required=True)
    ap.add_argument("--index-rate", type=float, default=0.75)
    args = ap.parse_args()

    model_path = Path(args.model).resolve()
    os.environ["weight_root"] = str(model_path.parent)
    os.environ.setdefault("rmvpe_root", str(ROOT / "assets" / "rmvpe"))
    config = create_config()

    i18n = I18nAuto()
    vc = VC(config)
    vc.get_vc(model_path.name)

    counter = {"searches": 0, "queries": 0, "old_hits": 0, "new_hits": 0, "rank1_old": 0, "rank1_new": 0}
    original_vc = vc.pipeline.vc

    def wrapped_vc(model, net_g, sid, audio0, pitch, pitchf, times, index, index_vectors, index_rate, version, protect):
        if index is not None and index_vectors is not None and index_rate != 0:
            index = CountingIndex(index, args.old_ntotal, counter)
        return original_vc(model, net_g, sid, audio0, pitch, pitchf, times, index, index_vectors, index_rate, version, protect)

    vc.pipeline.vc = wrapped_vc

    status, result = vc.vc_single(
        0,
        args.input,
        0,
        "rmvpe",
        args.index,
        args.index_rate,
        0,
        1.0,
        0.33,
    )
    print(status)
    if not result or result[0] is None or result[1] is None:
        raise RuntimeError("conversion failed")

    out = Path(args.output)
    out.parent.mkdir(parents=True, exist_ok=True)
    sf.write(str(out), result[1], result[0])

    summary = {
        "model": str(model_path),
        "index": str(Path(args.index).resolve()),
        "input": str(Path(args.input).resolve()),
        "output": str(out.resolve()),
        "old_ntotal": args.old_ntotal,
        "index_rate": args.index_rate,
        **counter,
    }
    if counter["queries"]:
        summary["new_hit_rate_top8"] = counter["new_hits"] / counter["queries"]
        summary["new_hit_rate_rank1"] = counter["rank1_new"] / max(1, counter["rank1_old"] + counter["rank1_new"])
    else:
        summary["new_hit_rate_top8"] = 0.0
        summary["new_hit_rate_rank1"] = 0.0
    stats_path = out.with_suffix(".hits.json")
    stats_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(summary, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
