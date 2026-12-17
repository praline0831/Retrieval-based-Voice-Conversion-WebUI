"""为 viola 音色 Embedder 消融准备特征、训练臂目录与热启动底模。

三臂（同一 viola 11 分钟数据、同一 f0G48k/f0D48k 底模、同一超参）：
  viola_cv_clean    : ContentVec 768（复用已有特征，底模原样继承）
  viola_zh_clean    : chinese-hubert-base 768（重置 emb_phone，其余继承底模）
  viola_jpzh_clean  : japanese-hubert-base + chinese-hubert-base 拼接 1536
                      （emb_phone 1536 维随机初始化，其余继承底模）

产物：
  Applio/work/features/viola_lib/{cv768,zh768,jp768,jpzh1536}/*.npy
  Applio/work/pretrained/{f0G48k_zh.pth,f0G48k_jpzh.pth}
  Applio/work/arms/<arm>/{sliced_audios,f0,f0_voiced,extracted,filelist.txt,config.json,model_info.json}
"""
from __future__ import annotations

import json
import math
import os
import shutil
import sys
from pathlib import Path

import numpy as np
import soundfile as sf
import torch

ROOT = Path("/data0/xbs66/class_project/SVC/RVC")
APPLIO = ROOT / "content_key_value/tmp/applio_repo"
WORK = ROOT / "Applio/work"
FEAT = WORK / "features/viola_lib"
ARMS = WORK / "arms"
PRETRAINED = WORK / "pretrained"

SRC_EXP = ROOT / "logs/viola_ts3"          # 99 段 48k 切片 + f0 + 16k wav
CV_FEAT = ROOT / "content_key_value/features/viola_lib/cv768"

ZH_MODEL = Path("/data0/xbs66/models/chinese-hubert-base")
JP_MODEL = Path("/data0/xbs66/models/japanese-hubert-base")

ARMS_SPEC = {
    "viola_cv_clean": {"feat": "cv768", "embedder": "contentvec", "dim": 768, "reset_emb": False},
    "viola_zh_clean": {"feat": "zh768", "embedder": "chinese-hubert-base", "dim": 768, "reset_emb": True},
    "viola_jpzh_clean": {"feat": "jpzh1536", "embedder": "japanese-hubert+chinese-hubert", "dim": 1536, "reset_emb": True},
}
TOTAL_DURATION = 688.0


def extract_hubert(model_dir: Path, out_dir: Path):
    from transformers import HubertModel
    if out_dir.is_dir() and len(list(out_dir.glob("*.npy"))) == 99:
        print("skip existing features:", out_dir)
        return
    out_dir.mkdir(parents=True, exist_ok=True)
    dev = "cuda:0" if torch.cuda.is_available() else "cpu"
    model = HubertModel.from_pretrained(str(model_dir)).float().to(dev).eval()
    wavs = sorted((SRC_EXP / "1_16k_wavs").glob("*.wav"))
    assert len(wavs) == 99, len(wavs)
    for i, w in enumerate(wavs):
        dst = out_dir / (w.stem + ".npy")
        if dst.exists():
            continue
        y, sr = sf.read(str(w), dtype="float32")
        assert sr == 16000, (w, sr)
        if y.ndim > 1:
            y = y.mean(axis=1)
        x = torch.from_numpy(y)[None].to(dev)
        with torch.no_grad():
            h = model(x).last_hidden_state[0].float().cpu().numpy()
        np.save(str(dst), h.astype(np.float32))
        if (i + 1) % 20 == 0 or i + 1 == len(wavs):
            print(f"[{model_dir.name}] {i + 1}/{len(wavs)} {w.stem} {h.shape}", flush=True)
    del model
    torch.cuda.empty_cache()


def build_concat():
    out = FEAT / "jpzh1536"
    if out.is_dir() and len(list(out.glob("*.npy"))) == 99:
        print("skip existing features:", out)
        return
    out.mkdir(parents=True, exist_ok=True)
    for p in sorted((FEAT / "jp768").glob("*.npy")):
        zh = np.load(str(FEAT / "zh768" / p.name))
        jp = np.load(str(p))
        assert zh.shape == jp.shape, (p.name, zh.shape, jp.shape)
        np.save(str(out / p.name), np.concatenate([jp, zh], axis=1).astype(np.float32))
    print("built concat jpzh1536")


def fresh_emb_phone(weight_shape, bias_shape, gen):
    # 与 nn.Linear 默认初始化一致（kaiming_uniform + bias uniform）
    w = torch.empty(weight_shape, dtype=torch.float16)
    fan_in = weight_shape[1]
    bound = 1.0 / math.sqrt(fan_in)
    torch.nn.init.uniform_(w.float(), -bound, bound)
    b = torch.empty(bias_shape, dtype=torch.float16)
    torch.nn.init.uniform_(b.float(), -bound, bound)
    return w, b


def build_pretrained():
    PRETRAINED.mkdir(parents=True, exist_ok=True)
    src = ROOT / "assets/pretrained_v2/f0G48k.pth"
    for arm, spec in ARMS_SPEC.items():
        if not spec["reset_emb"]:
            continue
        dst = PRETRAINED / (arm + "_f0G48k.pth")
        if dst.exists():
            print("skip existing pretrained:", dst)
            continue
        ck = torch.load(str(src), map_location="cpu", weights_only=True)
        m = ck["model"]
        g = torch.Generator().manual_seed(1234)
        dim = spec["dim"]
        # 用 fp32 生成再转 fp16
        w = torch.empty(192, dim, dtype=torch.float32).uniform_(-1.0 / math.sqrt(dim), 1.0 / math.sqrt(dim), generator=g)
        b = torch.empty(192, dtype=torch.float32).uniform_(-1.0 / math.sqrt(dim), 1.0 / math.sqrt(dim), generator=g)
        m["enc_p.emb_phone.weight"] = w.half()
        m["enc_p.emb_phone.bias"] = b.half()
        torch.save(ck, str(dst))
        print("saved reset-emb pretrained:", dst)


def build_arms():
    ARMS.mkdir(parents=True, exist_ok=True)
    base_cfg = json.loads((APPLIO / "rvc/configs/48000.json").read_text(encoding="utf-8"))
    wavs = sorted((SRC_EXP / "0_gt_wavs").glob("viola_*.wav"))
    assert len(wavs) == 99, len(wavs)
    for arm, spec in ARMS_SPEC.items():
        d = ARMS / arm
        if d.exists():
            shutil.rmtree(d)
        d.mkdir(parents=True)
        feat_dir = FEAT / spec["feat"]
        # 软链 wav / f0 / 特征目录
        os.symlink(str(SRC_EXP / "0_gt_wavs"), str(d / "sliced_audios"))
        os.symlink(str(SRC_EXP / "2a_f0"), str(d / "f0"))
        os.symlink(str(SRC_EXP / "2b-f0nsf"), str(d / "f0_voiced"))
        os.symlink(str(feat_dir), str(d / "extracted"))

        lines = []
        for w in wavs:
            stem = w.stem
            lines.append("|".join([
                str(SRC_EXP / "0_gt_wavs" / (stem + ".wav")),
                str(feat_dir / (stem + ".npy")),
                str(SRC_EXP / "2a_f0" / (stem + ".wav.npy")),
                str(SRC_EXP / "2b-f0nsf" / (stem + ".wav.npy")),
                "0",
            ]))
        (d / "filelist.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")

        cfg = json.loads(json.dumps(base_cfg))
        cfg["model"]["text_enc_hidden_dim"] = spec["dim"]
        cfg["train"]["seed"] = 1234
        cfg["train"]["log_interval"] = 20
        (d / "config.json").write_text(json.dumps(cfg, indent=4), encoding="utf-8")
        (d / "model_info.json").write_text(json.dumps({
            "embedder_model": spec["embedder"],
            "speakers_id": 1,
            "total_dataset_duration": TOTAL_DURATION,
        }, ensure_ascii=False, indent=2), encoding="utf-8")
        print("built arm:", arm, "dim", spec["dim"], "feat", feat_dir)


def main():
    (WORK / "config").mkdir(parents=True, exist_ok=True)
    (WORK / "config/config.json").write_text(json.dumps({"precision": "fp16"}), encoding="utf-8")
    if not (FEAT / "cv768").exists():
        FEAT.mkdir(parents=True, exist_ok=True)
        os.symlink(str(CV_FEAT), str(FEAT / "cv768"))
    extract_hubert(ZH_MODEL, FEAT / "zh768")
    extract_hubert(JP_MODEL, FEAT / "jp768")
    build_concat()
    build_pretrained()
    build_arms()
    print("DONE prep")


if __name__ == "__main__":
    main()
