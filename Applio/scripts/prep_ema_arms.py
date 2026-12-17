"""在 EMA 数据集上构建与 viola 相同的 5 个消融臂（50 epoch / bs16, dualview bs32），
全部复用 logs/ema 已对齐的 48k wav / 16k wav / f0，并提取 zh/jp/jpzh 特征。

产物：Applio/work/ema_ablation/{features,pretrained,exp_root,config,logs,indexes}
"""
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
EMA = ROOT / "logs/ema"
MUTE = ROOT / "logs/mute"
WORK = ROOT / "Applio/work/ema_ablation"
FEAT = WORK / "features"
EXP_ROOT = WORK / "exp_root"
PRETRAIN = WORK / "pretrained"
TEMPLATE_CFG = ROOT / "Applio/work/official_repro/exp_root/viola_repro_cv/config.json"
ZH_MODEL = "/data0/xbs66/models/chinese-hubert-base"
JP_MODEL = "/data0/xbs66/models/japanese-hubert-base"
ARMS = ["ema_repro_cv", "ema_repro_zh", "ema_repro_jp", "ema_repro_jpzh", "ema_repro_dualview"]
DURATION = 2904.7


def extract_all():
    wavs = sorted((EMA / "1_16k_wavs").glob("*.wav"))
    assert len(wavs) == 1040, len(wavs)
    mute_wav = MUTE / "1_16k_wavs/mute.wav"
    items = [(w, w.stem) for w in wavs] + [(mute_wav, "mute")]
    dirs = {name: FEAT / name for name in ["zh768", "jp768", "jpzh1536"]}
    for d in dirs.values():
        d.mkdir(parents=True, exist_ok=True)
    dev = "cuda:0"
    m_zh = HubertModel.from_pretrained(ZH_MODEL, local_files_only=True).float().to(dev).eval()
    m_jp = HubertModel.from_pretrained(JP_MODEL, local_files_only=True).float().to(dev).eval()
    todo = [(w, stem) for w, stem in items if not (dirs["zh768"] / (stem + ".npy")).exists()
            or not (dirs["jpzh1536"] / (stem + ".npy")).exists()]
    print("features to extract:", len(todo), flush=True)
    for i, (w, stem) in enumerate(todo):
        y, sr = sf.read(str(w), dtype="float32")
        assert sr == 16000 and y.ndim == 1
        x = torch.from_numpy(y)[None].to(dev)
        with torch.no_grad():
            hz = m_zh(input_values=x, attention_mask=None, return_dict=True).last_hidden_state[0].float().cpu().numpy()
            hj = m_jp(input_values=x, attention_mask=None, return_dict=True).last_hidden_state[0].float().cpu().numpy()
        assert hz.shape == hj.shape, (stem, hz.shape, hj.shape)
        np.save(str(dirs["zh768"] / (stem + ".npy")), hz.astype(np.float32))
        np.save(str(dirs["jp768"] / (stem + ".npy")), hj.astype(np.float32))
        np.save(str(dirs["jpzh1536"] / (stem + ".npy")), np.concatenate([hj, hz], axis=1).astype(np.float32))
        if (i + 1) % 50 == 0 or i + 1 == len(todo):
            print(f"[zh/jp] {i+1}/{len(todo)} {stem} {hz.shape}", flush=True)
    del m_zh, m_jp
    torch.cuda.empty_cache()


def reset_pretrain(path: Path, dim: int):
    if path.exists():
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    src = ROOT / "assets/pretrained_v2/f0G48k.pth"
    ck = torch.load(str(src), map_location="cpu", weights_only=True)
    m = ck["model"]
    g = torch.Generator().manual_seed(1234)
    bound = 1.0 / math.sqrt(dim)
    m["enc_p.emb_phone.weight"] = torch.empty(192, dim, dtype=torch.float32).uniform_(-bound, bound, generator=g).half()
    m["enc_p.emb_phone.bias"] = torch.empty(192, dtype=torch.float32).uniform_(-bound, bound, generator=g).half()
    torch.save(ck, str(path))
    print("saved pretrain", path.name)


def symlink(p: Path, target: Path):
    p.parent.mkdir(parents=True, exist_ok=True)
    if p.is_symlink():
        p.unlink()
    elif p.exists():
        return
    os.symlink(str(target), str(p))


def make_cfg(bs: int, text_dim: int):
    cfg = json.loads(TEMPLATE_CFG.read_text(encoding="utf-8"))
    cfg["train"]["batch_size"] = bs
    cfg["train"]["epochs"] = 50
    cfg["train"]["log_interval"] = 50
    cfg["model"]["text_enc_hidden_dim"] = text_dim
    return cfg


def build_arms():
    rows = [l.strip().split("|") for l in (EMA / "filelist.txt").read_text(encoding="utf-8").splitlines() if l.strip()]
    print("base filelist rows", len(rows))
    (WORK / "config").mkdir(parents=True, exist_ok=True)
    (WORK / "config/config.json").write_text(json.dumps({"precision": "fp16"}), encoding="utf-8")

    def feat_path(feature_name: str, orig_feat_path: str, wav_path: str) -> str:
        if "logs/mute" in orig_feat_path or os.path.basename(wav_path) == "mute48k.wav":
            return str(FEAT / feature_name / "mute.npy")
        return str(FEAT / feature_name / (os.path.basename(wav_path)[:-4] + ".npy"))

    # cv arm
    d = EXP_ROOT / "ema_repro_cv"
    d.mkdir(parents=True, exist_ok=True)
    for name, target in [
        ("sliced_audios", EMA / "0_gt_wavs"),
        ("1_16k_wavs", EMA / "1_16k_wavs"),
        ("extracted", EMA / "3_feature768"),
        ("f0", EMA / "2a_f0"),
        ("f0_voiced", EMA / "2b-f0nsf"),
    ]:
        symlink(d / name, target)
    (d / "filelist.txt").write_text((EMA / "filelist.txt").read_text(encoding="utf-8"), encoding="utf-8")
    (d / "config.json").write_text(json.dumps(make_cfg(16, 768), indent=4), encoding="utf-8")
    (d / "model_info.json").write_text(json.dumps({
        "embedder_model": "contentvec", "speakers_id": 109, "total_dataset_duration": DURATION
    }, indent=2), encoding="utf-8")

    # zh / jp / jpzh arms
    for arm, feat_name, text_dim, embedder in [
        ("ema_repro_zh", "zh768", 768, "chinese-hubert-base"),
        ("ema_repro_jp", "jp768", 768, "japanese-hubert-base"),
        ("ema_repro_jpzh", "jpzh1536", 1536, "japanese-hubert+chinese-hubert"),
    ]:
        d = EXP_ROOT / arm
        d.mkdir(parents=True, exist_ok=True)
        for name, target in [
            ("sliced_audios", EMA / "0_gt_wavs"),
            ("1_16k_wavs", EMA / "1_16k_wavs"),
            ("extracted", FEAT / feat_name),
            ("f0", EMA / "2a_f0"),
            ("f0_voiced", EMA / "2b-f0nsf"),
        ]:
            symlink(d / name, target)
        lines = []
        for wav, feat, f0, f0nsf, sid in rows:
            lines.append("|".join([wav, feat_path(feat_name, feat, wav), f0, f0nsf, sid]))
        (d / "filelist.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
        (d / "config.json").write_text(json.dumps(make_cfg(16, text_dim), indent=4), encoding="utf-8")
        (d / "model_info.json").write_text(json.dumps({
            "embedder_model": embedder, "speakers_id": 109, "total_dataset_duration": DURATION
        }, indent=2), encoding="utf-8")
        reset_pretrain(PRETRAIN / f"{arm}_f0G48k.pth", text_dim)

    # dualview: 不拼接，每个样本两行（zh 视图 + jp 视图），bs=32 保持 65 step/epoch
    d = EXP_ROOT / "ema_repro_dualview"
    d.mkdir(parents=True, exist_ok=True)
    for name, target in [
        ("sliced_audios", EMA / "0_gt_wavs"),
        ("1_16k_wavs", EMA / "1_16k_wavs"),
        ("f0", EMA / "2a_f0"),
        ("f0_voiced", EMA / "2b-f0nsf"),
    ]:
        symlink(d / name, target)
    (d / "extracted").mkdir(exist_ok=True)
    lines = []
    for wav, feat, f0, f0nsf, sid in rows:
        lines.append("|".join([wav, feat_path("zh768", feat, wav), f0, f0nsf, sid]))
        lines.append("|".join([wav, feat_path("jp768", feat, wav), f0, f0nsf, sid]))
    (d / "filelist.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
    (d / "config.json").write_text(json.dumps(make_cfg(32, 768), indent=4), encoding="utf-8")
    (d / "model_info.json").write_text(json.dumps({
        "embedder_model": "chinese-hubert+japanese-hubert(dualview)", "speakers_id": 109,
        "total_dataset_duration": DURATION
    }, indent=2), encoding="utf-8")
    reset_pretrain(PRETRAIN / "ema_repro_dualview_f0G48k.pth", 768)
    print("built all 5 EMA arms; dualview rows", len(lines))


if __name__ == "__main__":
    extract_all()
    build_arms()
    print("DONE prep EMA arms")
