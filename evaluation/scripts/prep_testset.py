"""挑选评测用测试集（软链，不占空间）。

- src_tenor   : M4 男声（跨性别转换源）
- src_soprano : M4 女声（同性别跨音色转换源）
- ref_opencpop: 目标歌手 opencpop 真声参考（未参与训练，只用于音色相似度）
"""
import os
import sys
from pathlib import Path

ROOT = Path("/data0/xbs66/class_project/SVC")
DATASETS = ROOT / "datasets"
OUT = ROOT / "eval" / "data"

N_PICK = 25


def pick(src_dir, n):
    files = sorted(p for p in os.listdir(src_dir) if p.endswith(".wav"))
    if len(files) <= n:
        idx = list(range(len(files)))
    else:
        step = len(files) / n
        idx = sorted({int(i * step) for i in range(n)})
    return [files[i] for i in idx]


def link(src_dir, dst_dir, names):
    dst_dir.mkdir(parents=True, exist_ok=True)
    for name in names:
        link_path = dst_dir / name
        if link_path.exists() or link_path.is_symlink():
            link_path.unlink()
        os.symlink(os.path.join(src_dir, name), link_path)


def main():
    plan = [
        ("m4_tenor_1", "src_tenor"),
        ("m4_soprano_1", "src_soprano"),
    ]
    for folder, out_name in plan:
        src_dir = DATASETS / folder
        if not src_dir.is_dir():
            print("skip missing: %s" % src_dir)
            continue
        names = pick(str(src_dir), N_PICK)
        link(str(src_dir), OUT / out_name, names)
        print("%-12s -> %s (%d)" % (out_name, OUT / out_name, len(names)))

    heldout = DATASETS / "opencpop_split" / "heldout"
    names = sorted(p for p in os.listdir(heldout) if p.endswith(".wav"))
    link(str(heldout), OUT / "ref_opencpop", names)
    print("%-12s -> %s (%d)" % ("ref_opencpop", OUT / "ref_opencpop", len(names)))


if __name__ == "__main__":
    main()
