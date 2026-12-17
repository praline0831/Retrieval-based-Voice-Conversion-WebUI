"""在 Miku 两阶段数据上构建 4 个 embedder 消融臂（zh/jp/jpzh/dualview）。

Stage1 数据集：logs/miku_official_40k_e50_add（1103 切片，50 epoch，bs8）
Stage2 微调集：logs/miku_official_40k_e50_ft_output_v2（605 切片，续训 20 epoch，bs8）
dualview 在两阶段都把数据复制成 zh/jp 两行，并把 batch_size 翻倍以保持 step/epoch 一致。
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
WORK = ROOT / "Applio/work/miku_ablation"
FEAT = WORK / "features"
EXP_ROOT = WORK / "exp_root"
PRETRAIN = WORK / "pretrained"
TEMPLATE = ROOT / "content_key_value/tmp/applio_repo/rvc/configs/40000.json"
S1 = ROOT / "logs/miku_official_40k_e50_add"
S2 = ROOT / "logs/miku_official_40k_e50_ft_output_v2"
ZH_MODEL = "/data0/xbs66/models/chinese-hubert-base"
JP_MODEL = "/data0/xbs66/models/japanese-hubert-base"
ARMS = ["zh", "jp", "jpzh", "dualview"]


def extract_stage(stage: str, exp: Path):
    dirs = {n: FEAT / stage / n for n in ["zh768", "jp768", "jpzh1536"]}
    for d in dirs.values():
        d.mkdir(parents=True, exist_ok=True)
    wavs = sorted((exp / "1_16k_wavs").glob("*.wav"))
    print(stage, "wavs", len(wavs), flush=True)
    dev = "cuda:0"
    m_zh = HubertModel.from_pretrained(ZH_MODEL, local_files_only=True).float().to(dev).eval()
    m_jp = HubertModel.from_pretrained(JP_MODEL, local_files_only=True).float().to(dev).eval()
    todo = [w for w in wavs if not (dirs["zh768"] / (w.stem + ".npy")).exists()
            or not (dirs["jp768"] / (w.stem + ".npy")).exists()
            or not (dirs["jpzh1536"] / (w.stem + ".npy")).exists()]
    print(stage, "todo", len(todo), flush=True)
    for i, w in enumerate(todo):
        y, sr = sf.read(str(w), dtype="float32")
        assert sr == 16000 and y.ndim == 1
        x = torch.from_numpy(y)[None].to(dev)
        with torch.no_grad():
            hz = m_zh(input_values=x, attention_mask=None, return_dict=True).last_hidden_state[0].float().cpu().numpy()
            hj = m_jp(input_values=x, attention_mask=None, return_dict=True).last_hidden_state[0].float().cpu().numpy()
        assert hz.shape == hj.shape, (w.stem, hz.shape, hj.shape)
        np.save(str(dirs["zh768"] / (w.stem + ".npy")), hz.astype(np.float32))
        np.save(str(dirs["jp768"] / (w.stem + ".npy")), hj.astype(np.float32))
        np.save(str(dirs["jpzh1536"] / (w.stem + ".npy")), np.concatenate([hj, hz], axis=1).astype(np.float32))
        if (i + 1) % 100 == 0 or i + 1 == len(todo):
            print(f"[{stage}] {i+1}/{len(todo)} {w.stem} {hz.shape}", flush=True)
    del m_zh, m_jp
    torch.cuda.empty_cache()


def symlink(p: Path, target: Path):
    p.parent.mkdir(parents=True, exist_ok=True)
    if p.is_symlink():
        p.unlink()
    elif p.exists():
        return
    os.symlink(str(target), str(p))


def make_cfg(stage: str, arm: str):
    cfg = json.loads(TEMPLATE.read_text(encoding="utf-8"))
    cfg["train"]["batch_size"] = 16 if arm == "dualview" else 8
    cfg["train"]["epochs"] = 50 if stage == "s1" else 70
    cfg["train"]["log_interval"] = 100
    cfg["model"]["text_enc_hidden_dim"] = 1536 if arm == "jpzh" else 768
    return cfg


def reset_pretrain(path: Path, dim: int):
    if path.exists():
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    ck = torch.load(str(ROOT / "assets/pretrained_v2/f0G40k.pth"), map_location="cpu", weights_only=True)
    m = ck["model"]
    dtype = m["enc_p.emb_phone.weight"].dtype
    g = torch.Generator().manual_seed(1234)
    bound = 1.0 / math.sqrt(dim)
    m["enc_p.emb_phone.weight"] = torch.empty(192, dim, dtype=torch.float32).uniform_(-bound, bound, generator=g).to(dtype)
    m["enc_p.emb_phone.bias"] = torch.empty(192, dtype=torch.float32).uniform_(-bound, bound, generator=g).to(dtype)
    torch.save(ck, str(path))
    print("saved pretrain", path.name)


def build_arms():
    (WORK / "config").mkdir(parents=True, exist_ok=True)
    (WORK / "config/config.json").write_text(json.dumps({"precision": "fp16"}), encoding="utf-8")
    for arm in ARMS:
        reset_pretrain(PRETRAIN / f"miku_{arm}_f0G40k.pth", 1536 if arm == "jpzh" else 768)

    for stage, src_exp, feat_name in [("s1", S1, None), ("s2", S2, None)]:
        rows = [l.strip().split("|") for l in (src_exp / "filelist.txt").read_text(encoding="utf-8").splitlines() if l.strip()]
        print(stage, "filelist rows", len(rows))
        for arm in ARMS:
            d = EXP_ROOT / f"miku_{arm}_{stage}"
            d.mkdir(parents=True, exist_ok=True)
            for name, target in [
                ("sliced_audios", src_exp / "0_gt_wavs"),
                ("1_16k_wavs", src_exp / "1_16k_wavs"),
                ("f0", src_exp / "2a_f0"),
                ("f0_voiced", src_exp / "2b-f0nsf"),
            ]:
                symlink(d / name, target)

            def fpath(kind: str, wav_path: str) -> str:
                stem = Path(wav_path).stem
                return str(FEAT / stage / kind / (stem + ".npy"))

            lines = []
            if arm == "dualview":
                (d / "extracted").mkdir(exist_ok=True)
                for wav, feat, f0, f0nsf, sid in rows:
                    lines.append("|".join([wav, fpath("zh768", wav), f0, f0nsf, sid]))
                    lines.append("|".join([wav, fpath("jp768", wav), f0, f0nsf, sid]))
            else:
                feat_name = {"zh": "zh768", "jp": "jp768", "jpzh": "jpzh1536"}[arm]
                symlink(d / "extracted", FEAT / stage / feat_name)
                for wav, feat, f0, f0nsf, sid in rows:
                    lines.append("|".join([wav, fpath(feat_name, wav), f0, f0nsf, sid]))
            (d / "filelist.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
            (d / "config.json").write_text(json.dumps(make_cfg(stage, arm), indent=4), encoding="utf-8")
            embedder = {
                "zh": "chinese-hubert-base", "jp": "japanese-hubert-base",
                "jpzh": "japanese-hubert+chinese-hubert",
                "dualview": "chinese-hubert+japanese-hubert(dualview)",
            }[arm]
            (d / "model_info.json").write_text(json.dumps({
                "embedder_model": embedder, "speakers_id": 109,
                "total_dataset_duration": 3260.0 if stage == "s1" else 1800.0,
            }, indent=2), encoding="utf-8")
            print("built", d.name, "rows", len(lines), "bs", 16 if arm == "dualview" else 8)


def main():
    extract_stage("s1", S1)
    extract_stage("s2", S2)
    build_arms()
    print("DONE prep miku arms")


if __name__ == "__main__":
    main()
