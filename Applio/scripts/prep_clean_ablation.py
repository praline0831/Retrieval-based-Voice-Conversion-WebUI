"""在已对齐的 official_repro 数据上构建 zh / jpzh 两个消融臂（与 viola_repro_cv 同切片、同配置）。

- 复用 exp_root/viola_repro_cv 的 sliced_audios / 1_16k_wavs / f0 / f0_voiced
- 从干净 16k wavs 提取 chinese-hubert-base (768) 与 japanese-hubert-base (768)，
  jpzh = concat(jp, zh) = 1536
- 133 slices × bs=1 × 130 epochs = 17290 steps，与官方一致
- zh 臂：重置 emb_phone（避免继承 ContentVec 语义）；jpzh 臂：emb_phone 1536 维形状不匹配自动跳过
"""
from __future__ import annotations

import json
import math
import os
import sys
from pathlib import Path

import numpy as np
import soundfile as sf
import torch
from transformers import HubertModel

ROOT = Path("/data0/xbs66/class_project/SVC/RVC")
WORK = ROOT / "Applio/work/official_repro"
EXP_ROOT = WORK / "exp_root"
BASE_ARM = EXP_ROOT / "viola_repro_cv"
ZH_MODEL = "/data0/xbs66/models/chinese-hubert-base"
JP_MODEL = "/data0/xbs66/models/japanese-hubert-base"
ARMS = {
    "viola_repro_zh": {"dim": 768, "embedder": "chinese-hubert-base"},
    "viola_repro_jpzh": {"dim": 1536, "embedder": "japanese-hubert+chinese-hubert"},
}


def extract_features():
    dev = "cuda:0"
    wavs = sorted((BASE_ARM / "1_16k_wavs").glob("*.wav"))
    assert len(wavs) == 133, len(wavs)
    zh_out = EXP_ROOT / "viola_repro_zh/extracted"
    jpzh_out = EXP_ROOT / "viola_repro_jpzh/extracted"
    zh_out.mkdir(parents=True, exist_ok=True)
    jpzh_out.mkdir(parents=True, exist_ok=True)
    m_zh = HubertModel.from_pretrained(ZH_MODEL, local_files_only=True).float().to(dev).eval()
    m_jp = HubertModel.from_pretrained(JP_MODEL, local_files_only=True).float().to(dev).eval()
    for i, w in enumerate(wavs):
        y, sr = sf.read(str(w), dtype="float32")
        assert sr == 16000 and y.ndim == 1
        x = torch.from_numpy(y)[None].to(dev)
        with torch.no_grad():
            hz = m_zh(input_values=x, attention_mask=None, return_dict=True).last_hidden_state[0].float().cpu().numpy()
            hj = m_jp(input_values=x, attention_mask=None, return_dict=True).last_hidden_state[0].float().cpu().numpy()
        assert hz.shape == hj.shape, (w.stem, hz.shape, hj.shape)
        cv = np.load(str(BASE_ARM / "extracted" / (w.stem + ".npy")))
        assert len(cv) == len(hz), (w.stem, len(cv), len(hz))
        np.save(str(zh_out / (w.stem + ".npy")), hz.astype(np.float32))
        np.save(str(jpzh_out / (w.stem + ".npy")), np.concatenate([hj, hz], axis=1).astype(np.float32))
        if (i + 1) % 20 == 0 or i + 1 == len(wavs):
            print(f"[zh/jp] {i + 1}/{len(wavs)} {w.stem} {hz.shape}", flush=True)
    del m_zh, m_jp
    torch.cuda.empty_cache()


def build_arms():
    base_cfg = json.loads((BASE_ARM / "config.json").read_text(encoding="utf-8"))
    wavs = sorted((BASE_ARM / "sliced_audios").glob("viola_*.wav"))
    assert len(wavs) == 133, len(wavs)
    pretrain_dir = WORK / "pretrained"
    pretrain_dir.mkdir(parents=True, exist_ok=True)

    for arm, spec in ARMS.items():
        d = EXP_ROOT / arm
        d.mkdir(parents=True, exist_ok=True)
        for name, target in [
            ("sliced_audios", BASE_ARM / "sliced_audios"),
            ("1_16k_wavs", BASE_ARM / "1_16k_wavs"),
            ("f0", BASE_ARM / "f0"),
            ("f0_voiced", BASE_ARM / "f0_voiced"),
        ]:
            p = d / name
            if p.is_symlink() or p.exists():
                p.unlink() if p.is_symlink() else None
            if not p.exists():
                os.symlink(str(target), str(p))
        # extracted 目录已由 extract_features 写入，不覆盖
        feat_dir = d / "extracted"

        lines = []
        for w in wavs:
            stem = w.stem
            lines.append("|".join([
                str(BASE_ARM / "sliced_audios" / (stem + ".wav")),
                str(feat_dir / (stem + ".npy")),
                str(BASE_ARM / "f0" / (stem + ".wav.npy")),
                str(BASE_ARM / "f0_voiced" / (stem + ".wav.npy")),
                "0",
            ]))
        (d / "filelist.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")

        cfg = json.loads(json.dumps(base_cfg))
        cfg["model"]["text_enc_hidden_dim"] = spec["dim"]
        (d / "config.json").write_text(json.dumps(cfg, indent=4), encoding="utf-8")
        info = json.loads((BASE_ARM / "model_info.json").read_text(encoding="utf-8"))
        info["embedder_model"] = spec["embedder"]
        (d / "model_info.json").write_text(json.dumps(info, ensure_ascii=False, indent=2), encoding="utf-8")
        print("built arm", arm, "dim", spec["dim"], "slices", len(lines))

    # zh 臂：生成随机化 emb_phone 的底模（其余权重继承 f0G48k）
    src = ROOT / "assets/pretrained_v2/f0G48k.pth"
    dst = pretrain_dir / "viola_repro_zh_f0G48k.pth"
    if not dst.exists():
        ck = torch.load(str(src), map_location="cpu", weights_only=True)
        m = ck["model"]
        g = torch.Generator().manual_seed(1234)
        bound = 1.0 / math.sqrt(768)
        w = torch.empty(192, 768, dtype=torch.float32).uniform_(-bound, bound, generator=g).half()
        b = torch.empty(192, dtype=torch.float32).uniform_(-bound, bound, generator=g).half()
        m["enc_p.emb_phone.weight"] = w
        m["enc_p.emb_phone.bias"] = b
        torch.save(ck, str(dst))
        print("saved zh reset-emb pretrain:", dst)


def main():
    extract_features()
    build_arms()
    print("DONE prep clean ablation arms")


if __name__ == "__main__":
    main()
