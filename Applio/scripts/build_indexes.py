"""为三臂构建全帧精确检索库（faiss IndexFlatL2，key=value=该臂 embedder 特征）。"""
from __future__ import annotations

import json
from pathlib import Path

import faiss
import numpy as np

ROOT = Path("/data0/xbs66/class_project/SVC/RVC")
WORK = ROOT / "Applio/work"
FEAT = WORK / "features/viola_lib"
IDX = WORK / "indexes"

ARMS = {
    "viola_cv_clean": "cv768",
    "viola_zh_clean": "zh768",
    "viola_jpzh_clean": "jpzh1536",
}


def main():
    IDX.mkdir(parents=True, exist_ok=True)
    for arm, feat in ARMS.items():
        files = sorted((FEAT / feat).glob("*.npy"))
        assert len(files) == 99, (arm, len(files))
        arrs = [np.load(str(p)).astype(np.float32) for p in files]
        mat = np.concatenate(arrs, axis=0)
        dim = mat.shape[1]
        index = faiss.IndexFlatL2(dim)
        index.add(mat)
        out = IDX / (arm + ".index")
        faiss.write_index(index, str(out))
        (IDX / (arm + ".meta.json")).write_text(json.dumps({
            "arm": arm, "feat": feat, "dim": int(dim), "ntotal": int(len(mat)),
            "metric": "L2", "index_type": "Flat",
        }, indent=1), encoding="utf-8")
        print(arm, "ntotal", len(mat), "dim", dim, "->", out)


if __name__ == "__main__":
    main()
