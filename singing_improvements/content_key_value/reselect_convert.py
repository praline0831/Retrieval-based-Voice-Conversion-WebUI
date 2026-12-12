"""RVCv2 候选重选补丁（kNN-SVC 的 concatenation smoothness optimization 思想）。

只改 FAISS 搜索之后、检索特征混合之前那一段：
  原：score, ix = index.search(npy, k=8); weight = (1/score)^2 ...; npy = sum(values[ix]*w)
  新：先 search(K=32)，按连续性奖励重排取回 k=8，权重仍用这 8 个的原始 score。

前人框架：kNN-SVC (Shao et al., ICASSP 2025, arXiv:2504.05686) 的
"autoregressive candidate reselection + weighted candidate combination"。
这里默认搬候选重选（硬 successor bonus）；--soft-concat 使用软拼接成本。
--original-cat 按 kNN-SVC 原版实现余弦 matching、源连续性门控、F0 成本和
自回归重选；--weight-opt 增加原版推理权重优化。完整 CAT 通过
search_weighted 直接返回检索特征，真正使用 --k（论文为 4），不受 pipeline
原有 k=8 硬编码影响。所有模式均不做训练。

索引：必须用 viola_kv_cvfull（34325 帧、99 段、逐帧顺序保留）。
next_id 从 meta.json 的 offsets 精确构造：同段内 id+1，段尾=-1。

用法（100G 闸，GPU 先 nvidia-smi 挑空闲）：
  systemd-run --user --scope -p MemoryMax=100G -p MemorySwapMax=0 --same-dir \
    env CUDA_VISIBLE_DEVICES=2 RVC_SEED=reselect RVC_CUDA_GRAPH=0 \
    /home/xbs66/.conda/envs/rvc/bin/python content_key_value/reselect_convert.py \
      --mode D --bonus 0.3 --input <src> --output <out>

本脚本自行调用 vc_single，绕过了 infer/cli.py 的逐文件种子逻辑，因此在这里
显式复刻同一段 seed 设置。连续性统计对所有臂使用同一把尺子：只在“门控开启
且已有上一帧候选”的帧统计，分母为这些帧的 picked 数。
"""
import argparse
import csv
import hashlib
import json
import os
import random
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from content_key_value.cat_core import (  # noqa: E402
    build_next_id,
    optimize_cat_weights,
    weighted_harmonics,
)

IDX_PREFIX = "content_key_value/index/viola_kv_cvfull"


def parse_args():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--model", default="vola3.pth")
    ap.add_argument("--input", required=True)
    ap.add_argument("--output", required=True)
    ap.add_argument("--index-prefix", default=str(ROOT / IDX_PREFIX))
    ap.add_argument("--mode", choices=["C", "D", "E", "X"], default="D",
                    help="C=奖励0（同一新索引对照）；D=真后继奖励；"
                         "E=随机后继奖励（对照）；X=真后继奖励但全程开启（旧跑法）")
    ap.add_argument("--k", type=int, default=8, help="最终邻居数，保持原管线一致")
    ap.add_argument("--K", type=int, default=32, help="预搜索候选数")
    ap.add_argument("--bonus", type=float, default=0.3, help="连续性奖励 lambda")
    ap.add_argument("--soft-concat", action="store_true",
                    help="D 臂改用原版软拼接成本：top-k + 后继，"
                         "matching min-max 距离 + lambda * 前后候选余弦距离中位数")
    ap.add_argument("--original-cat", action="store_true",
                    help="按 kNN-SVC 原版 CAT：余弦 matching + 源连续性门控 + F0 成本 + 权重优化")
    ap.add_argument("--cosine-baseline", action="store_true",
                    help="使用归一化余弦索引，作为原版 kNN-VC 式基线")
    ap.add_argument("--uniform-weights", action="store_true",
                    help="不做权重优化时使用原版简单平均，而非 RVC 的 1/d² 加权")
    ap.add_argument("--weight-opt", action="store_true",
                    help="推理时优化候选组合权重（原版 CAT 第二步）")
    ap.add_argument("--weight-steps", type=int, default=1000)
    ap.add_argument("--weight-lr", type=float, default=0.1)
    ap.add_argument("--stateful-concat-gate", action="store_true",
                    help="复刻官方代码的状态行为：首次不稳定帧后永久关闭 concat 项")
    ap.add_argument("--ref-f0", default=None,
                    help="参考库 50Hz F0（按 meta offsets 顺序拼接）的 npy 路径")
    ap.add_argument("--f0-mode", choices=["original", "output", "none"], default="original",
                    help="original=平移到目标音域；output=匹配 RVC 实际输出的源 F0；none=关闭 F0 成本")
    ap.add_argument("--eligible-ratio", type=float, default=1.25,
                    help="候选原始距离 <= dmin + ratio*(d_k - dmin) 才有资格")
    ap.add_argument("--gate", choices=["all_on", "f0"], default="f0",
                    help="f0=有声+短窗稳定才开启（默认）；all_on=全程开启（旧跑法）")
    ap.add_argument("--rand-seed", type=int, default=2025,
                    help="E 臂随机后继置换的种子")
    ap.add_argument("--f0-window", type=int, default=11)
    ap.add_argument("--f0-range", type=float, default=0.08,
                    help="短窗内 (max-min)/median < 该值视为音高稳定（换音处关闭）")
    ap.add_argument("--rms-q", type=float, default=0.30,
                    help="帧能量低于全句该分位数视为呼吸/清音，关闭连续性")
    ap.add_argument("--min-run", type=int, default=5,
                    help="稳定段至少连续这么多 50Hz 帧才开启（默认 5=100ms）")
    ap.add_argument("--index-rate", type=float, default=0.75)
    ap.add_argument("--pitch", type=int, default=0)
    ap.add_argument("--f0-method", default="rmvpe")
    ap.add_argument("--rms-mix-rate", type=float, default=1.0)
    ap.add_argument("--protect", type=float, default=0.33)
    ap.add_argument("--speaker-id", type=int, default=0)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--overwrite", action="store_true")
    return ap.parse_args()


def set_file_seed(base_seed, input_name):
    """与 infer/cli.py 保持一致：同文件、同 base_seed 在任何进程顺序下可复现。"""
    if base_seed is None:
        return
    digest = hashlib.sha256(
        ("%s|%s" % (base_seed, input_name)).encode("utf-8")
    ).digest()
    file_seed = int.from_bytes(digest[:8], "little") % (2**31)
    random.seed(file_seed)
    np.random.seed(file_seed)
    import torch
    torch.manual_seed(file_seed)
    torch.cuda.manual_seed_all(file_seed)


def build_random_next(nxt, seed):
    """E 臂：把后继映射整体随机置换，保留 -1/有效值的分布，但破坏真实时间相邻关系。"""
    rng = np.random.default_rng(seed)
    return nxt[rng.permutation(len(nxt))]


def normalize_for_ranking(dist, eps=1e-6):
    """逐帧 min-max：分母 = 本帧 top-K 的距离跨度，bonus 在同一尺度上比较。"""
    dmin = dist.min(axis=1, keepdims=True)
    dmax = dist.max(axis=1, keepdims=True)
    return (dist - dmin) / np.maximum(dmax - dmin, eps)


def stable_gate(pitchf, frame_rms, T, win, rng, rms_q, min_run):
    """稳定长音门控（50Hz）：
    (1) 帧能量 >= 全句 rms_q 分位（滤呼吸/清音/弱起音）；
    (2) 短窗内 F0 相对变化 < rng（滤换音/滑音）；
    (3) 连续稳定 >= min_run 帧才开启（滤零碎抖动）。
    能量用本条音频原始波形算，不用被插值填平的 pitchf。
    """
    f = np.asarray(pitchf.detach().cpu() if hasattr(pitchf, "detach") else pitchf,
                   dtype=np.float64).reshape(-1)
    if len(f) >= 2 * T:
        f = f[: 2 * T : 2]
    elif len(f) != T:
        f = np.interp(np.linspace(0, len(f) - 1, T), np.arange(len(f)), f)
    r = np.asarray(frame_rms, dtype=np.float64).reshape(-1)
    if len(r) != T:
        r = np.interp(np.linspace(0, len(r) - 1, T), np.arange(len(r)), r)
    loud = r >= np.quantile(r, rms_q) if len(r) else np.ones(T, dtype=bool)
    ok = np.zeros(T, dtype=bool)
    half = win // 2
    for t in range(T):
        if not loud[t] or f[t] <= 0:
            continue
        w = f[max(0, t - half) : min(T, t + half + 1)]
        w = w[w > 0]
        if len(w) < max(3, win // 2):
            continue
        med = np.median(w)
        if med > 0 and (w.max() - w.min()) / med < rng:
            ok[t] = True
    # 连续段长度过滤
    gate = np.zeros(T, dtype=bool)
    i = 0
    while i < T:
        if not ok[i]:
            i += 1
            continue
        j = i
        while j < T and ok[j]:
            j += 1
        if j - i >= min_run:
            gate[i:j] = True
        i = j
    return gate


def frame_rms_from_audio(audio0, hop):
    """audio0: 16k 波形 numpy；hop: 10ms 样本数 -> 每 2 个 hop 一帧(50Hz)。"""
    x = np.asarray(audio0, dtype=np.float64).reshape(-1)
    n = len(x) // hop
    if n == 0:
        return np.zeros(1)
    e = x[: n * hop].reshape(n, hop)
    rms = np.sqrt((e ** 2).mean(axis=1))
    return rms[0::2]  # 100Hz -> 50Hz


class ReselectIndex:
    """代理 faiss 索引：search 时做候选重选，reconstruct_n 返回原始值。"""

    def __init__(self, real_index, values, nxt, nxt_bonus, args,
                 ref_f0=None, harmonics=None, device="cpu"):
        self.real = real_index
        self.values = values
        self.harmonics = harmonics
        self.nxt = nxt            # 真后继：所有臂都用它算"命中真后继"统计
        self.nxt_bonus = nxt_bonus  # D/X=真后继，E=随机置换后继
        self.args = args
        self.ref_f0 = ref_f0
        self.device = device
        self.ntotal = real_index.ntotal
        self.d = real_index.d
        self.prev = np.empty(0, dtype=np.int64)
        self.gate = None
        self.query_f0 = np.empty(0, dtype=np.float64)
        self.query_f0_shifted = np.empty(0, dtype=np.float64)
        self.ref_f0_median = float(np.median(np.log2(ref_f0[ref_f0 > 0]))) \
            if ref_f0 is not None and np.any(ref_f0 > 0) else 0.0
        self.stats = {
            "frames": 0, "gated": 0, "compared": 0, "active": 0,
            "successors": 0, "picked": 0, "regret": 0.0, "bonus_hits": 0,
            "weight_loss_start": 0.0, "weight_loss_end": 0.0,
            "weight_steps": 0, "weight_max": 0.0,
        }

    def reconstruct_n(self, start, end):
        return self.values

    def set_segment_state(self, T, pitchf, frame_rms):
        self.prev = np.empty(0, dtype=np.int64)
        f = np.asarray(pitchf.detach().cpu() if hasattr(pitchf, "detach") else pitchf,
                       dtype=np.float64).reshape(-1)
        if len(f) >= 2 * T:
            f = f[: 2 * T : 2]
        elif len(f) != T:
            f = np.interp(np.linspace(0, len(f) - 1, T), np.arange(len(f)), f) if len(f) else np.zeros(T)
        self.query_f0 = f
        if getattr(self.args, "f0_mode", "original") in ("output", "none"):
            self.query_f0_shifted = f.copy()
        else:
            voiced = f[f > 0]
            shift = self.ref_f0_median - np.median(np.log2(voiced)) if len(voiced) else 0.0
            self.query_f0_shifted = np.where(
                f > 0, np.exp2(np.log2(np.maximum(f, 1e-5)) + shift), 0.0)
        if self.args.mode == "X" or self.args.gate == "all_on":
            self.gate = np.ones(T, dtype=bool)
        else:
            self.gate = stable_gate(
                pitchf, frame_rms, T, self.args.f0_window, self.args.f0_range,
                self.args.rms_q, self.args.min_run)

    def search(self, query, k):
        T = query.shape[0]
        qnorm = query / np.maximum(np.linalg.norm(query, axis=1, keepdims=True), 1e-6)
        search_query = qnorm if (getattr(self.args, "original_cat", False)
                                 or getattr(self.args, "cosine_baseline", False)) else query
        score, ix = self.real.search(search_query, self.args.K)
        # IVF nprobe=1 可能返回 -1，过滤掉
        bad = ix < 0
        if bad.any():
            score = np.where(bad, np.inf, score)
        rank_score = normalize_for_ranking(np.where(np.isfinite(score), score, 1e9))
        picked = np.empty((T, k), dtype=np.int64)
        picked_scores = np.empty((T, k), dtype=np.float32)
        bonus_on = self.args.mode in ("D", "E", "X")
        original_on = getattr(self.args, "original_cat", False) and self.args.mode == "D"
        soft_on = (getattr(self.args, "soft_concat", False) or original_on) and self.args.mode == "D"
        source_step = np.full(T, np.inf)
        if T > 1:
            source_step[1:] = 2.0 * (1.0 - np.sum(qnorm[1:] * qnorm[:-1], axis=1))
        concat_enabled = True
        for t in range(T):
            ids_t = ix[t]
            d_t = score[t]
            if original_on:
                # 原版初始近邻是余弦 top-4；这里先在 FAISS L2 召回池内重排。
                valid_cols = np.where(np.isfinite(d_t) & (ids_t >= 0))[0]
                cand = self.values[ids_t[valid_cols]].astype(np.float32)
                cand /= np.maximum(np.linalg.norm(cand, axis=1, keepdims=True), 1e-6)
                cos_dist = 1.0 - cand @ qnorm[t]
                order = valid_cols[np.argsort(cos_dist, kind="stable")[:k]]
            else:
                order = np.argsort(d_t, kind="stable")[:k]
            gated = self.gate is not None and self.gate[t]
            if original_on:
                gated = bool(source_step[t] < 0.08 and self.query_f0[t] > 0)
            has_prev = len(self.prev) > 0
            active = bonus_on and gated and has_prev
            soft = soft_on and has_prev
            distance_by_id = {int(i): float(d) for i, d in zip(ids_t, d_t)
                              if i >= 0 and np.isfinite(d)}
            if soft:
                # 原版 CAT：原始 top-k + 上一帧候选的真后继，联合计算成本。
                base_ids = ids_t[order]
                extras = sorted({int(self.nxt[i]) for i in self.prev
                                 if 0 <= self.nxt[i] < self.ntotal} - set(map(int, base_ids)))
                candidate_ids = np.concatenate([base_ids, np.asarray(extras, dtype=np.int64)])
                base_dist = d_t[order]
                if extras:
                    extra_vec = self.values[extras].astype(np.float32)
                    if original_on:
                        extra_vec = extra_vec / np.maximum(
                            np.linalg.norm(extra_vec, axis=1, keepdims=True), 1e-6)
                        extra_dist = np.sum((extra_vec - qnorm[t]) ** 2, axis=1)
                    else:
                        extra_dist = np.sum((extra_vec - query[t]) ** 2, axis=1)
                    candidate_dist = np.concatenate([base_dist, extra_dist])
                else:
                    candidate_dist = base_dist
                prev_vec = self.values[self.prev].astype(np.float32)
                cand_vec = self.values[candidate_ids].astype(np.float32)
                prev_vec /= np.maximum(np.linalg.norm(prev_vec, axis=1, keepdims=True), 1e-6)
                cand_vec /= np.maximum(np.linalg.norm(cand_vec, axis=1, keepdims=True), 1e-6)
                concat_cost = np.median(1.0 - prev_vec @ cand_vec.T, axis=0)
                if original_on:
                    matching_cost = 1.0 - cand_vec @ qnorm[t]
                    if source_step[t] < 0.08 and (concat_enabled or not getattr(self.args, "stateful_concat_gate", False)):
                        # 官方实现：足够相似的 continuation 不罚；不稳定帧关闭 concat 项。
                        concat_cost[concat_cost < 5.0 * source_step[t]] = 0.0
                        concat_lambda = self.args.bonus
                    else:
                        concat_lambda = 0.0
                        if getattr(self.args, "stateful_concat_gate", False):
                            concat_enabled = False
                    total_cost = matching_cost + concat_lambda * concat_cost
                    if self.ref_f0 is not None and getattr(self.args, "f0_mode", "original") != "none":
                        cand_pitch = self.ref_f0[candidate_ids]
                        pitch_cost = np.abs(
                            np.log2(np.maximum(cand_pitch, 1e-5))
                            - np.log2(max(self.query_f0_shifted[t], 1e-5)))
                        total_cost = total_cost + pitch_cost
                else:
                    lo, hi = candidate_dist.min(), candidate_dist.max()
                    matching_cost = (candidate_dist - lo) / max(float(hi - lo), 1e-6)
                    total_cost = matching_cost + self.args.bonus * concat_cost
                sel = np.argsort(total_cost, kind="stable")[:k]
                picked[t] = candidate_ids[sel]
                picked_scores[t] = candidate_dist[sel]
                distance_by_id.update({int(i): float(d) for i, d in zip(candidate_ids, candidate_dist)})
                succ = set(extras)
            elif active:
                succ = {int(self.nxt_bonus[i]) for i in self.prev
                        if 0 <= self.nxt_bonus[i] < self.ntotal}
                dmin, dk = d_t[order[0]], d_t[order[-1]]
                eligible = d_t <= dmin + self.args.eligible_ratio * (dk - dmin + 1e-9)
                bonus = np.array([1.0 if (int(i) in succ and eligible[j]) else 0.0
                                  for j, i in enumerate(ids_t)])
                r = rank_score[t] - self.args.bonus * bonus
                sel = np.argsort(r, kind="stable")[:k]
                picked[t] = ids_t[sel]
                picked_scores[t] = d_t[sel]
            else:
                sel = order
                picked[t] = ids_t[sel]
                picked_scores[t] = d_t[sel]
            self.stats["frames"] += 1
            if gated:
                self.stats["gated"] += 1
            # 所有臂统一测量：C 也照常统计，不再把 baseline 命中率固定写成 0。
            if gated and has_prev:
                true_succ = {int(self.nxt[i]) for i in self.prev
                             if 0 <= self.nxt[i] < self.ntotal}
                hit = sum(1 for i in picked[t] if int(i) in true_succ)
                orig = set(int(i) for i in ids_t[order])
                self.stats["compared"] += 1
                self.stats["successors"] += hit
                self.stats["picked"] += k
                self.stats["regret"] += sum(
                    distance_by_id[int(i)] - distance_by_id[int(ids_t[order[0]])]
                    for i in picked[t] if int(i) not in orig)
                if active:
                    self.stats["active"] += 1
                    self.stats["bonus_hits"] += sum(
                        1 for i in picked[t] if int(i) in succ)
            # 原版 CAT 在非稳定帧只关闭 concat 项，不清空自回归状态；
            # 旧硬奖励/软成本实验则在门控关闭时清空状态。
            self.prev = picked[t] if (gated or original_on) else np.empty(0, dtype=np.int64)
        return picked_scores, picked

    def _optimize_weights(self, picked):
        """原版 CAT 第二步：softmax 权重，最小化前后 continuation 的 MSE。"""
        weights, stats = optimize_cat_weights(
            picked, self.values, self.nxt, device=self.device,
            lr=self.args.weight_lr, max_steps=self.args.weight_steps)
        self.stats.update(stats)
        return weights

    def search_weighted(self, query):
        """供 pipeline 调用：返回 CAT 检索特征和实际使用的权重。"""
        score, picked = self.search(query, self.args.k)
        if getattr(self.args, "weight_opt", False):
            weights = self._optimize_weights(picked)
        elif getattr(self.args, "uniform_weights", False):
            weights = np.full(picked.shape, 1.0 / picked.shape[1], dtype=np.float32)
        else:
            weights = np.square(1.0 / score)
            weights /= weights.sum(axis=1, keepdims=True)
        retrieved = np.sum(self.values[picked] * weights[..., None], axis=1)
        return retrieved.astype(np.float32), weights

    def search_conditioned(self, query):
        """Return ContentVec, retrieved harmonic amplitudes and CAT weights."""
        score, picked = self.search(query, self.args.k)
        if getattr(self.args, "weight_opt", False):
            weights = self._optimize_weights(picked)
        elif getattr(self.args, "uniform_weights", False):
            weights = np.full(picked.shape, 1.0 / picked.shape[1], dtype=np.float32)
        else:
            weights = np.square(1.0 / score)
            weights /= weights.sum(axis=1, keepdims=True)
        retrieved = np.sum(self.values[picked] * weights[..., None], axis=1)
        harmonics = weighted_harmonics(picked, weights, self.harmonics)
        return retrieved.astype(np.float32), harmonics, weights


def main():
    args = parse_args()
    prefix = Path(args.index_prefix)
    meta = json.loads((prefix.with_suffix(".meta.json")).read_text())
    import faiss
    values = np.load(prefix.with_suffix(".values.npy"))
    harm_path = Path(str(prefix) + ".harmonics_50hz.npy")
    harmonics = np.load(harm_path) if harm_path.is_file() else None
    if harmonics is not None and len(harmonics) != len(values):
        raise ValueError("harmonics length %d != values %d" % (len(harmonics), len(values)))
    real_index = faiss.read_index(str(prefix.with_suffix(".index")))
    if args.original_cat or args.cosine_baseline:
        # 原版初始近邻是余弦 top-32。RVC 原索引是 L2，因此在归一化特征上
        # 建一个内存 IVF 余弦索引，避免把 L2 top-4 误当成余弦 top-4。
        norm_values = values.astype(np.float32)
        norm_values /= np.maximum(np.linalg.norm(norm_values, axis=1, keepdims=True), 1e-6)
        cos_index = faiss.IndexIVFFlat(
            faiss.IndexFlatL2(values.shape[1]), values.shape[1],
            int(meta.get("nlist", 128)), faiss.METRIC_L2)
        cos_index.train(norm_values)
        cos_index.add(norm_values)
        real_index = cos_index
    real_index.nprobe = 16  # 只扩大候选召回；index_rate/混音/生成器不变
    ref_f0 = np.load(args.ref_f0) if args.ref_f0 else None
    if ref_f0 is not None and len(ref_f0) != real_index.ntotal:
        raise ValueError("ref_f0 length %d != index ntotal %d" % (len(ref_f0), real_index.ntotal))
    if args.original_cat and ref_f0 is None:
        raise ValueError("--original-cat 需要 --ref-f0")
    nxt = build_next_id(meta, real_index.ntotal)
    nxt_bonus = build_random_next(nxt, args.rand_seed) if args.mode == "E" else nxt
    print("[reselect] mode=%s original=%s cosine=%s soft=%s weight_opt=%s uniform=%s K=%d k=%d bonus=%.2f gate=%s idx=%d next=%d/%d" %
          (args.mode, bool(getattr(args, "original_cat", False)),
           bool(getattr(args, "original_cat", False) or getattr(args, "cosine_baseline", False)),
           bool(getattr(args, "soft_concat", False)), bool(getattr(args, "weight_opt", False)),
           bool(getattr(args, "uniform_weights", False)), args.K, args.k,
           args.bonus if args.mode in ("D", "E", "X") else 0.0,
           "all_on" if args.mode == "X" else args.gate,
           real_index.ntotal, int((nxt >= 0).sum()), len(nxt)), flush=True)

    import infer.vc.pipeline as pl
    from infer.cli import collect_jobs, create_config, write_audio
    from infer.vc.modules import VC

    config = create_config()
    vc = VC(config)
    vc.get_vc(args.model)
    proxy = ReselectIndex(real_index, values, nxt, nxt_bonus, args,
                          ref_f0=ref_f0, harmonics=harmonics, device=config.device)

    orig_vc = pl.Pipeline.vc

    def patched_vc(self, model, net_g, sid, audio0, pitch, pitchf, *rest, **kw):
        T = int(np.ceil(len(audio0) / self.window / 2)) + 2  # 50Hz 特征帧数上界
        rms = frame_rms_from_audio(audio0, self.window)
        proxy.set_segment_state(
            T, pitchf if pitchf is not None else np.zeros(T), rms)
        return orig_vc(self, model, net_g, sid, audio0, pitch, pitchf, *rest, **kw)

    pl.Pipeline.vc = patched_vc
    real_read_index = pl.faiss.read_index
    pl.faiss.read_index = lambda p: proxy if (isinstance(p, str) and p.startswith("reselect://")) else real_read_index(p)
    real_exists, real_mtime = pl.os.path.exists, pl.os.path.getmtime
    pl.os.path.exists = lambda p: True if (isinstance(p, str) and p.startswith("reselect://")) else real_exists(p)
    pl.os.path.getmtime = lambda p: 0.0 if (isinstance(p, str) and p.startswith("reselect://")) else real_mtime(p)

    jobs = collect_jobs(args.input, args.output, None, False)
    if args.limit:
        jobs = jobs[: args.limit]
    out_root = Path(args.output)
    out_root.mkdir(parents=True, exist_ok=True)
    stat_path = out_root.parent / ("reselect_stats_%s.csv" % out_root.name)
    rows = []
    done = 0
    for src, dst, _ in jobs:
        if dst.exists() and not args.overwrite:
            continue
        dst.parent.mkdir(parents=True, exist_ok=True)
        proxy.stats = {
            "frames": 0, "gated": 0, "compared": 0, "active": 0,
            "successors": 0, "picked": 0, "regret": 0.0, "bonus_hits": 0,
            "weight_loss_start": 0.0, "weight_loss_end": 0.0,
            "weight_steps": 0, "weight_max": 0.0,
        }
        set_file_seed(os.environ.get("RVC_SEED"), src.name)
        status, result = vc.vc_single(
            args.speaker_id, str(src), args.pitch, args.f0_method,
            "reselect://idx", args.index_rate, 0, args.rms_mix_rate, args.protect,
        )
        if not result or result[0] is None or result[1] is None:
            print("[fail] %s | %s" % (src.name, str(status)[:200]), flush=True)
            continue
        write_audio(dst, result[1], result[0], "wav")
        s = proxy.stats
        rows.append([
            src.name, s["frames"], s["gated"], s["compared"], s["active"],
            s["successors"], s["picked"], s["bonus_hits"],
            round(s["regret"] / max(s["compared"], 1), 5),
            round(s["weight_loss_start"], 8), round(s["weight_loss_end"], 8),
            s["weight_steps"], round(s["weight_max"], 5),
        ])
        done += 1
    with open(stat_path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow([
            "utt", "frames", "gated", "compared", "active", "true_successors",
            "picked", "bonus_hits", "regret_per_compared", "weight_loss_start",
            "weight_loss_end", "weight_steps", "weight_max",
        ])
        w.writerows(rows)
    tot = np.sum(np.array([[r[1], r[2], r[3], r[4], r[5], r[6], r[7]]
                           for r in rows], dtype=np.float64), axis=0) \
        if rows else np.zeros(7)
    print("[reselect] 完成 %d 条 | 门控帧=%d/%d 可比帧=%d 奖励帧=%d | "
          "真后继命中=%d/%d 奖励命中=%d/%d | 平均距离退让=%.4f | "
          "权重损失 %.6f->%.6f 平均步数=%.1f 平均最大权重=%.3f | stats->%s" %
          (done, tot[1], tot[0], tot[2], tot[3], tot[4], tot[5],
           tot[6], tot[3] * args.k,
           sum(r[8] for r in rows) / max(len(rows), 1),
           np.mean([r[9] for r in rows]) if rows else 0.0,
           np.mean([r[10] for r in rows]) if rows else 0.0,
           np.mean([r[11] for r in rows]) if rows else 0.0,
           np.mean([r[12] for r in rows]) if rows else 0.0,
           stat_path), flush=True)


if __name__ == "__main__":
    main()
