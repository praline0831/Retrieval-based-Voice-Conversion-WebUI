"""构建 jp-only 与 dual-view（同一批音频分别用 zh / jp 编码器过两遍、不拼接）两个消融臂。"""
from __future__ import annotations
import json, math, os
from pathlib import Path
import numpy as np, soundfile as sf, torch
from transformers import HubertModel

ROOT = Path("/data0/xbs66/class_project/SVC/RVC")
WORK = ROOT / "Applio/work/official_repro"
EXP_ROOT = WORK / "exp_root"
BASE = EXP_ROOT / "viola_repro_cv"
ZH_FEAT = EXP_ROOT / "viola_repro_zh/extracted"
JP_ARM = EXP_ROOT / "viola_repro_jp"
DUAL_ARM = EXP_ROOT / "viola_repro_dualview"
JP_MODEL = "/data0/xbs66/models/japanese-hubert-base"


def extract_jp():
    out = JP_ARM / "extracted"
    out.mkdir(parents=True, exist_ok=True)
    dev = "cuda:0"
    m_jp = HubertModel.from_pretrained(JP_MODEL, local_files_only=True).float().to(dev).eval()
    wavs = sorted((BASE / "1_16k_wavs").glob("*.wav"))
    assert len(wavs) == 133
    for i, w in enumerate(wavs):
        dst = out / (w.stem + ".npy")
        if dst.exists() and len(list(out.glob("*.npy"))) == 133:
            continue
        y, sr = sf.read(str(w), dtype="float32")
        x = torch.from_numpy(y)[None].to(dev)
        with torch.no_grad():
            hj = m_jp(input_values=x, attention_mask=None, return_dict=True).last_hidden_state[0].float().cpu().numpy()
        cv = np.load(str(BASE / "extracted" / (w.stem + ".npy")))
        assert len(cv) == len(hj), (w.stem, len(cv), len(hj))
        np.save(str(dst), hj.astype(np.float32))
        if (i + 1) % 30 == 0 or i + 1 == len(wavs):
            print(f"[jp] {i+1}/{len(wavs)} {w.stem} {hj.shape}", flush=True)
    del m_jp
    torch.cuda.empty_cache()


def symlink_common(arm_dir: Path):
    arm_dir.mkdir(parents=True, exist_ok=True)
    for name in ["sliced_audios", "1_16k_wavs", "f0", "f0_voiced"]:
        p = arm_dir / name
        if p.is_symlink() or p.exists():
            if p.is_symlink():
                p.unlink()
        if not p.exists():
            os.symlink(str(BASE / name), str(p))


def reset_emb_pretrain(name: str):
    src = ROOT / "assets/pretrained_v2/f0G48k.pth"
    dst = WORK / "pretrained" / name
    dst.parent.mkdir(parents=True, exist_ok=True)
    if dst.exists():
        return dst
    ck = torch.load(str(src), map_location="cpu", weights_only=True)
    m = ck["model"]
    g = torch.Generator().manual_seed(1234)
    bound = 1.0 / math.sqrt(768)
    m["enc_p.emb_phone.weight"] = torch.empty(192, 768, dtype=torch.float32).uniform_(-bound, bound, generator=g).half()
    m["enc_p.emb_phone.bias"] = torch.empty(192, dtype=torch.float32).uniform_(-bound, bound, generator=g).half()
    torch.save(ck, str(dst))
    print("saved pretrain", dst)
    return dst


def filelist_line(feat_path: Path, wav_stem: str) -> str:
    return "|".join([
        str(BASE / "sliced_audios" / (wav_stem + ".wav")),
        str(feat_path),
        str(BASE / "f0" / (wav_stem + ".wav.npy")),
        str(BASE / "f0_voiced" / (wav_stem + ".wav.npy")),
        "0",
    ])


def build_all():
    base_cfg = json.loads((BASE / "config.json").read_text(encoding="utf-8"))
    info = json.loads((BASE / "model_info.json").read_text(encoding="utf-8"))
    wavs = sorted((BASE / "sliced_audios").glob("viola_*.wav"))
    assert len(wavs) == 133

    # jp-only
    d = JP_ARM
    symlink_common(d)
    lines = [filelist_line(d / "extracted" / (w.stem + ".npy"), w.stem) for w in wavs]
    (d / "filelist.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
    cfg = json.loads(json.dumps(base_cfg)); cfg["model"]["text_enc_hidden_dim"] = 768
    (d / "config.json").write_text(json.dumps(cfg, indent=4), encoding="utf-8")
    inf = dict(info); inf["embedder_model"] = "japanese-hubert-base"
    (d / "model_info.json").write_text(json.dumps(inf, ensure_ascii=False, indent=2), encoding="utf-8")
    reset_emb_pretrain("viola_repro_jp_f0G48k.pth")

    # dual-view: 133 slices × 2 views = 266 rows, 不拼接
    d = DUAL_ARM
    symlink_common(d)
    lines = []
    for w in wavs:
        lines.append(filelist_line(ZH_FEAT / (w.stem + ".npy"), w.stem))
        lines.append(filelist_line(JP_ARM / "extracted" / (w.stem + ".npy"), w.stem))
    (d / "filelist.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
    cfg = json.loads(json.dumps(base_cfg)); cfg["model"]["text_enc_hidden_dim"] = 768
    (d / "config.json").write_text(json.dumps(cfg, indent=4), encoding="utf-8")
    inf = dict(info); inf["embedder_model"] = "chinese-hubert+japanese-hubert(dualview)"
    (d / "model_info.json").write_text(json.dumps(inf, ensure_ascii=False, indent=2), encoding="utf-8")
    reset_emb_pretrain("viola_repro_dualview_f0G48k.pth")
    print("built", JP_ARM.name, len(wavs), "rows;", DUAL_ARM.name, len(lines), "rows")


if __name__ == "__main__":
    extract_jp()
    build_all()
    print("DONE prep jp & dualview arms")
