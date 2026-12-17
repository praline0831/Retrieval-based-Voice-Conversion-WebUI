"""在已对齐的 official_repro 数据上构建 jp（japanese-hubert-base 单路 768）消融臂。"""
from __future__ import annotations

import json
import math
import os
from pathlib import Path

import numpy as np
import soundfile as sf
import torch
from transformers import HubertModel

ROOT = Path("/data0/xbs66/class_project/SVC/RVC")
WORK = ROOT / "Applio/work/official_repro"
EXP_ROOT = WORK / "exp_root"
BASE_ARM = EXP_ROOT / "viola_repro_cv"
JP_MODEL = "/data0/xbs66/models/japanese-hubert-base"
ARM = "viola_repro_jp"


def main():
    dev = "cuda:0"
    wavs = sorted((BASE_ARM / "1_16k_wavs").glob("*.wav"))
    assert len(wavs) == 133, len(wavs)
    d = EXP_ROOT / ARM
    out = d / "extracted"
    out.mkdir(parents=True, exist_ok=True)
    m_jp = HubertModel.from_pretrained(JP_MODEL, local_files_only=True).float().to(dev).eval()
    for i, w in enumerate(wavs):
        y, sr = sf.read(str(w), dtype="float32")
        assert sr == 16000 and y.ndim == 1
        x = torch.from_numpy(y)[None].to(dev)
        with torch.no_grad():
            hj = m_jp(input_values=x, attention_mask=None, return_dict=True).last_hidden_state[0].float().cpu().numpy()
        cv = np.load(str(BASE_ARM / "extracted" / (w.stem + ".npy")))
        assert len(cv) == len(hj), (w.stem, len(cv), len(hj))
        np.save(str(out / (w.stem + ".npy")), hj.astype(np.float32))
        if (i + 1) % 20 == 0 or i + 1 == len(wavs):
            print(f"[jp] {i + 1}/{len(wavs)} {w.stem} {hj.shape}", flush=True)
    del m_jp
    torch.cuda.empty_cache()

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

    lines = []
    for w in wavs:
        stem = w.stem
        lines.append("|".join([
            str(BASE_ARM / "sliced_audios" / (stem + ".wav")),
            str(out / (stem + ".npy")),
            str(BASE_ARM / "f0" / (stem + ".wav.npy")),
            str(BASE_ARM / "f0_voiced" / (stem + ".wav.npy")),
            "0",
        ]))
    (d / "filelist.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")

    cfg = json.loads((BASE_ARM / "config.json").read_text(encoding="utf-8"))
    cfg["model"]["text_enc_hidden_dim"] = 768
    (d / "config.json").write_text(json.dumps(cfg, indent=4), encoding="utf-8")
    info = json.loads((BASE_ARM / "model_info.json").read_text(encoding="utf-8"))
    info["embedder_model"] = "japanese-hubert-base"
    (d / "model_info.json").write_text(json.dumps(info, ensure_ascii=False, indent=2), encoding="utf-8")

    pretrain_dir = WORK / "pretrained"
    pretrain_dir.mkdir(parents=True, exist_ok=True)
    dst = pretrain_dir / "viola_repro_jp_f0G48k.pth"
    if not dst.exists():
        ck = torch.load(str(ROOT / "assets/pretrained_v2/f0G48k.pth"), map_location="cpu", weights_only=True)
        m = ck["model"]
        g = torch.Generator().manual_seed(1234)
        bound = 1.0 / math.sqrt(768)
        m["enc_p.emb_phone.weight"] = torch.empty(192, 768, dtype=torch.float32).uniform_(-bound, bound, generator=g).half()
        m["enc_p.emb_phone.bias"] = torch.empty(192, dtype=torch.float32).uniform_(-bound, bound, generator=g).half()
        torch.save(ck, str(dst))
    print("built arm", ARM, "133 slices; pretrain", dst)


if __name__ == "__main__":
    main()
