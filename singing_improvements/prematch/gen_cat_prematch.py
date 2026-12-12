"""Generate CAT/prematch training views for viola_ts3 with exact convex fusion.

Each output view uses the same ordered ContentVec/F0/harmonic pool, cosine CAT
retrieval, block exclusion and continuation-weight optimization. Fusion is
fused = (1-alpha)*source + alpha*retrieved, where alpha=r on voiced frames and
r*protect on unvoiced frames, matching RVC inference semantics.
"""
import argparse
import json
import os
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from content_key_value.cat_core import build_next_id, optimize_cat_weights, weighted_harmonics


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--prefix", type=Path, default=ROOT / "content_key_value/index/viola_ts3_ordered")
    ap.add_argument("--manifest", type=Path, default=ROOT / "content_key_value/features/viola_ts3_singing/manifest.json")
    ap.add_argument("--out-root", type=Path, default=ROOT / "logs/viola_cat_pm")
    ap.add_argument("--ratios", type=float, nargs="+", default=[0.0, 0.25, 0.5, 0.75, 1.0])
    ap.add_argument("--k", type=int, default=4)
    ap.add_argument("--K", type=int, default=128)
    ap.add_argument("--bonus", type=float, default=0.3)
    ap.add_argument("--protect", type=float, default=0.33)
    ap.add_argument("--weight-steps", type=int, default=1000)
    ap.add_argument("--device", default="cuda:0")
    args = ap.parse_args()

    import faiss
    manifest = json.loads(args.manifest.read_text(encoding="utf-8"))
    meta = json.loads(Path(str(args.prefix) + ".meta.json").read_text(encoding="utf-8"))
    values = np.load(str(args.prefix) + ".values.npy")
    ref_f0 = np.load(str(args.prefix) + ".f0_50hz.npy")
    ref_harm = np.load(str(args.prefix) + ".harmonics_50hz.npy")
    ref_uv = np.load(str(args.prefix) + ".uv_50hz.npy")
    nxt = build_next_id(meta, len(values))
    frame_block = np.empty(len(values), dtype=np.int32)
    block_names = sorted({r["block_group"] for r in manifest})
    block_to_id = {name: i for i, name in enumerate(block_names)}
    for rec, (name, start, length) in zip(manifest, meta["offsets"]):
        assert rec["utt"] == name
        frame_block[start:start + length] = block_to_id[rec["block_group"]]

    norm_values = values.astype(np.float32)
    norm_values /= np.maximum(np.linalg.norm(norm_values, axis=1, keepdims=True), 1e-6)
    index = faiss.IndexIVFFlat(faiss.IndexFlatL2(values.shape[1]), values.shape[1],
                               int(meta["nlist"]), faiss.METRIC_L2)
    index.train(norm_values)
    index.add(norm_values)
    index.nprobe = int(meta["nprobe"])
    voiced_ref = ref_f0[ref_f0 > 0]
    ref_median = float(np.median(np.log2(voiced_ref))) if len(voiced_ref) else 0.0
    args.out_root.mkdir(parents=True, exist_ok=True)
    all_stats = []

    for ratio in args.ratios:
        tag = "r%03d" % int(round(ratio * 100))
        feat_dir = args.out_root / tag / "3_feature768"
        feat_dir.mkdir(parents=True, exist_ok=True)
        for rec in manifest:
            stem = rec["utt"]
            src = np.load(rec["contentvec"]).astype(np.float32)
            f0 = np.load(args.manifest.parent / (stem + ".f0_50hz.npy")).astype(np.float32)
            uv100 = np.load(args.manifest.parent / (stem + ".uv_100hz.npy")).astype(np.bool_)
            uv = uv100[::2]
            src_harm = np.load(args.manifest.parent / (stem + ".harmonics_50hz.npy")).astype(np.float32)
            qnorm = src / np.maximum(np.linalg.norm(src, axis=1, keepdims=True), 1e-6)
            score, ids = index.search(qnorm, args.K)
            my_block = block_to_id[rec["block_group"]]
            allowed = (ids >= 0) & (frame_block[np.maximum(ids, 0)] != my_block)
            score = np.where(allowed, score, np.inf)
            picked = np.empty((len(src), args.k), dtype=np.int64)
            prev = np.empty(0, dtype=np.int64)
            source_step = np.full(len(src), np.inf)
            source_step[1:] = 2.0 * (1.0 - np.sum(qnorm[1:] * qnorm[:-1], axis=1))
            voiced = f0[f0 > 0]
            shift = ref_median - np.median(np.log2(voiced)) if len(voiced) else 0.0
            shifted_f0 = np.where(f0 > 0, np.exp2(np.log2(np.maximum(f0, 1e-5)) + shift), 0.0)
            for t in range(len(src)):
                valid_cols = np.where(np.isfinite(score[t]))[0]
                if len(valid_cols) < args.k:
                    raise RuntimeError("%s frame %d: only %d candidates after block exclusion" %
                                       (stem, t, len(valid_cols)))
                base_cols = valid_cols[np.argsort(score[t, valid_cols], kind="stable")[:args.k]]
                base_ids = ids[t, base_cols]
                if len(prev):
                    extras = sorted({int(nxt[i]) for i in prev
                                     if 0 <= nxt[i] < len(values)
                                     and frame_block[nxt[i]] != my_block} - set(map(int, base_ids)))
                else:
                    extras = []
                cand_ids = np.concatenate([base_ids, np.asarray(extras, dtype=np.int64)])
                cand = norm_values[cand_ids]
                matching = 1.0 - cand @ qnorm[t]
                if len(prev):
                    prev_vec = norm_values[prev]
                    concat = np.median(1.0 - prev_vec @ cand.T, axis=0)
                else:
                    concat = np.zeros(len(cand_ids), dtype=np.float32)
                if source_step[t] < 0.08:
                    concat[concat < 5.0 * source_step[t]] = 0.0
                    total = matching + args.bonus * concat
                else:
                    total = matching
                cand_f0 = ref_f0[cand_ids]
                total += np.abs(np.log2(np.maximum(cand_f0, 1e-5))
                                - np.log2(max(shifted_f0[t], 1e-5)))
                sel = np.argsort(total, kind="stable")[:args.k]
                picked[t] = cand_ids[sel]
                prev = picked[t]
            weights, stats = optimize_cat_weights(
                picked, values, nxt, device=args.device,
                lr=0.1, max_steps=args.weight_steps)
            retrieved = np.sum(values[picked] * weights[..., None], axis=1)
            retrieved_harm = weighted_harmonics(picked, weights, ref_harm)
            alpha = np.where(uv, ratio * args.protect, ratio)[:, None]
            fused = (1.0 - alpha) * src + alpha * retrieved
            fused_harm = (1.0 - alpha) * src_harm + alpha * retrieved_harm
            np.save(feat_dir / (stem + ".npy"), fused.astype(np.float32))
            np.save(feat_dir / (stem + ".harmonics_50hz.npy"), fused_harm.astype(np.float16))
            np.save(feat_dir / (stem + ".uv_100hz.npy"), uv100.astype(np.bool_))
            all_stats.append(stats)
            print("%s %s loss %.6f->%.6f steps %d" % (
                tag, stem, stats["weight_loss_start"], stats["weight_loss_end"],
                stats["weight_steps"]), flush=True)

        exp_dir = args.out_root / tag
        for sub in ("0_gt_wavs", "1_16k_wavs", "2a_f0", "2b-f0nsf"):
            src_dir = ROOT / "logs/viola_ts3" / sub
            dst_dir = exp_dir / sub
            if src_dir.is_dir() and not dst_dir.exists():
                os.symlink(os.path.relpath(src_dir, exp_dir), dst_dir)
        lines = []
        for rec in manifest:
            stem = rec["utt"]
            lines.append("|".join([
                rec["wav"], str(feat_dir / (stem + ".npy")), rec["coarse_f0"],
                rec["continuous_f0"], str(rec["sid"]),
            ]))
        (exp_dir / "filelist.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
        import shutil
        shutil.copy2(ROOT / "logs/viola_ts3/config.json", exp_dir / "config.json")
    print("done", len(all_stats), "views",
          "mean_loss", float(np.mean([s["weight_loss_start"] for s in all_stats])),
          "->", float(np.mean([s["weight_loss_end"] for s in all_stats])))


if __name__ == "__main__":
    main()
