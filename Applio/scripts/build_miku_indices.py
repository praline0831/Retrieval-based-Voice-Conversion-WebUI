"""为 Miku 消融 4 臂构建全帧检索库：stage1 + stage2 特征合并。
  zh/jp/jpzh: concat(s1_feat, s2_feat)
  dualview : concat(s1_zh, s1_jp, s2_zh, s2_jp)（zh/jp 两套一起建库）
"""
from pathlib import Path
import faiss
import numpy as np

ROOT = Path("/data0/xbs66/class_project/SVC/RVC")
WORK = ROOT / "Applio/work/miku_ablation"
FEAT = WORK / "features"
IDX = WORK / "indexes"
IDX.mkdir(parents=True, exist_ok=True)


def load_stage(stage: str, kind: str) -> np.ndarray:
    fs = sorted((FEAT / stage / kind).glob("*.npy"))
    assert len(fs) > 0, (stage, kind)
    arr = np.concatenate([np.load(str(p)).astype(np.float32) for p in fs], axis=0)
    print(stage, kind, len(fs), arr.shape, flush=True)
    return arr


def add_flat(name: str, mat: np.ndarray):
    idx = faiss.IndexFlatL2(mat.shape[1])
    idx.add(mat)
    out = IDX / f"{name}.index"
    faiss.write_index(idx, str(out))
    print(name, mat.shape, "->", out, flush=True)


def main():
    for arm, kind in [("zh", "zh768"), ("jp", "jp768"), ("jpzh", "jpzh1536")]:
        mat = np.concatenate([load_stage("s1", kind), load_stage("s2", kind)], axis=0)
        add_flat(f"miku_{arm}", mat)
    parts = []
    for stage in ["s1", "s2"]:
        for kind in ["zh768", "jp768"]:
            parts.append(load_stage(stage, kind))
    mix = np.concatenate(parts, axis=0)
    add_flat("miku_dualview_mix", mix)


if __name__ == "__main__":
    main()
