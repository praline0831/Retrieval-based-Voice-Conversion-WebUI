"""Embedder 消融的统一推理脚本（RVC 原生管线 + 可替换 embedder + 该臂索引）。

- cv   : assets/hubert_base (ContentVec v2) 原生特征
- zh   : /data0/xbs66/models/chinese-hubert-base 的 last_hidden_state (768)
- jpzh : japanese-hubert-base + chinese-hubert-base 拼接 (1536, [jp, zh])
  对 jpzh 模型：加载后把 net_g.enc_p.emb_phone 替换为 Linear(1536, 192) 并灌入权重。
"""
from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

ROOT = Path("/data0/xbs66/class_project/SVC/RVC")
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

ZH_MODEL = "/data0/xbs66/models/chinese-hubert-base"
JP_MODEL = "/data0/xbs66/models/japanese-hubert-base"


def parse_args():
    ap = argparse.ArgumentParser()
    ap.add_argument("--embedder", choices=["cv", "zh", "jp", "jpzh"], required=True)
    ap.add_argument("--model", required=True)
    ap.add_argument("--input", required=True)
    ap.add_argument("--output", required=True)
    ap.add_argument("--index", default=None)
    ap.add_argument("--f0-method", default="rmvpe")
    ap.add_argument("--index-rate", type=float, default=0.75)
    ap.add_argument("--protect", type=float, default=0.33)
    ap.add_argument("--rms-mix-rate", type=float, default=1.0)
    ap.add_argument("--pitch", type=int, default=0)
    ap.add_argument("--speaker-id", type=int, default=0)
    ap.add_argument("--overwrite", action="store_true")
    return ap.parse_args()


class ConcatenatedEmbedder:
    """按训练顺序拼接多个 HuBERT embedder 的 last_hidden_state。"""

    def __init__(self, model_dirs, device, is_half):
        import torch
        from transformers import HubertModel

        self.torch = torch
        dtype = torch.float16 if is_half else torch.float32
        self.models = []
        for d in model_dirs:
            m = HubertModel.from_pretrained(d, local_files_only=True)
            m = m.to(device=device, dtype=dtype).eval()
            self.models.append(m)
        self.is_half = is_half

    def extract_features(self, source, padding_mask=None):
        torch = self.torch
        with torch.no_grad():
            outs = []
            for m in self.models:
                outs.append(m(input_values=source, attention_mask=None, return_dict=True).last_hidden_state)
            return torch.cat(outs, dim=-1)


def main():
    a = parse_args()
    os.chdir(ROOT)
    import torch
    import hashlib
    import random

    import numpy as np
    from infer.cli import create_config, resolve_model, write_audio
    from infer.vc.modules import VC
    import infer.vc.modules as vc_module

    config = create_config()
    device = torch.device(config.device)

    # 可选：用 GPU 做精确 L2 检索，避免大库(20万+帧)时 faiss CPU flat 检索过慢
    if os.environ.get("RVC_GPU_INDEX", "1") != "0" and device.type == "cuda":
        import faiss

        _orig_read_index = faiss.read_index
        _gpu_index_cache = {}

        class _GPUIndex:
            def __init__(self, path, dev):
                idx = _orig_read_index(path)
                self.ntotal = int(idx.ntotal)
                self.d = int(idx.d)
                vec = np.ascontiguousarray(idx.reconstruct_n(0, idx.ntotal), dtype=np.float32)
                self.v = torch.from_numpy(vec).to(dev)
                self.v2 = (self.v * self.v).sum(dim=1)

            def reconstruct_n(self, start, end):
                return self.v[start:end].detach().cpu().numpy()

            def search(self, q, k):
                q = np.ascontiguousarray(np.asarray(q, dtype=np.float32))
                t = q.shape[0]
                outs_d, outs_i = [], []
                for s in range(0, t, 512):
                    qq = torch.from_numpy(q[s:s + 512]).to(self.v.device)
                    qq2 = (qq * qq).sum(dim=1, keepdim=True)
                    dist = qq2 + self.v2.unsqueeze(0) - 2.0 * (qq @ self.v.t())
                    dist = torch.clamp(dist, min=0.0)
                    vals, idx = torch.topk(dist, k, largest=False, dim=1)
                    outs_d.append(vals.cpu().numpy())
                    outs_i.append(idx.cpu().numpy())
                return np.concatenate(outs_d, axis=0), np.concatenate(outs_i, axis=0)

        def _fast_read_index(path):
            key = os.path.abspath(str(path))
            if key not in _gpu_index_cache:
                _gpu_index_cache[key] = _GPUIndex(path, device)
                print(f"[gpu-index] loaded {key}", flush=True)
            return _gpu_index_cache[key]

        faiss.read_index = _fast_read_index

    if a.embedder == "zh":
        emb = ConcatenatedEmbedder([ZH_MODEL], device, config.is_half)
        vc_module.load_hubert = lambda cfg: emb
    elif a.embedder == "jp":
        emb = ConcatenatedEmbedder([JP_MODEL], device, config.is_half)
        vc_module.load_hubert = lambda cfg: emb
    elif a.embedder == "jpzh":
        emb = ConcatenatedEmbedder([JP_MODEL, ZH_MODEL], device, config.is_half)
        vc_module.load_hubert = lambda cfg: emb

    vc = VC(config)
    model_path = resolve_model(a.model)
    model_name = model_path.name
    # get_vc 用 weight_root + model 名拼路径，这里把 weight_root 指到模型所在目录
    os.environ["weight_root"] = str(model_path.parent)
    if a.embedder == "jpzh":
        # get_vc 固定按 768 维构造 emb_phone，strict=False 仍会因 shape 不同报错；
        # 这里临时过滤掉 emb_phone 键，加载后再替换成 1536 维并灌入权重。
        orig_lsd = torch.nn.Module.load_state_dict

        def tolerant_lsd(self, state_dict, strict=True, assign=False):
            if hasattr(self, "enc_p") and hasattr(self.enc_p, "emb_phone"):
                k = "enc_p.emb_phone.weight"
                if k in state_dict and tuple(state_dict[k].shape) != tuple(self.enc_p.emb_phone.weight.shape):
                    sd = {kk: vv for kk, vv in state_dict.items() if not kk.startswith("enc_p.emb_phone.")}
                    return orig_lsd(self, sd, strict=False)
            return orig_lsd(self, state_dict, strict=strict)

        torch.nn.Module.load_state_dict = tolerant_lsd
        try:
            vc.get_vc(model_name)
        finally:
            torch.nn.Module.load_state_dict = orig_lsd
    else:
        vc.get_vc(model_name)

    # jpzh: 模型 emb_phone 输入维度 1536，get_vc 用固定 768 类构造后 strict=False 跳过了该层
    if a.embedder == "jpzh":
        w = vc.cpt["weight"]["enc_p.emb_phone.weight"]
        b = vc.cpt["weight"]["enc_p.emb_phone.bias"]
        dim, hid = w.shape[1], w.shape[0]
        layer = torch.nn.Linear(dim, hid, bias=True)
        layer.weight.data.copy_(w.float())
        layer.bias.data.copy_(b.float())
        layer = layer.to(device=vc.net_g.enc_p.emb_phone.weight.device,
                         dtype=vc.net_g.enc_p.emb_phone.weight.dtype)
        vc.net_g.enc_p.emb_phone = layer
        print(f"[emb] jpzh emb_phone replaced: in={dim}, out={hid}", flush=True)
    else:
        w = vc.cpt["weight"]["enc_p.emb_phone.weight"]
        print(f"[emb] emb_phone dim in={w.shape[1]}", flush=True)

    in_path = Path(a.input)
    out_path = Path(a.output)
    jobs = [(p, out_path / p.name) for p in sorted(in_path.glob("*.wav"))] if in_path.is_dir() else [(in_path, out_path)]
    file_index = a.index or ""
    failed = 0
    for src, dst in jobs:
        if dst.exists() and not a.overwrite:
            continue
        dst.parent.mkdir(parents=True, exist_ok=True)
        seed = int.from_bytes(hashlib.sha256(("ablation|" + src.name).encode()).digest()[:8], "little") % (2**31)
        random.seed(seed); np.random.seed(seed)
        torch.manual_seed(seed); torch.cuda.manual_seed_all(seed)
        status, result = vc.vc_single(
            a.speaker_id, str(src), a.pitch, a.f0_method, file_index,
            a.index_rate, 0, a.rms_mix_rate, a.protect,
        )
        if not result or result[0] is None or result[1] is None:
            failed += 1
            print("[fail]", src, status)
            continue
        write_audio(dst, result[1], result[0], "wav")
    print(f"[done] {a.embedder} jobs={len(jobs)} failed={failed}", flush=True)


if __name__ == "__main__":
    main()
