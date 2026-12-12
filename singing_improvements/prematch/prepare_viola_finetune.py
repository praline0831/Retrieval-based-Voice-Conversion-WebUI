"""Prepare a viola finetune stage from a completed source experiment."""
import argparse
import json
import os
import shutil
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def latest(src, pattern):
    files = sorted(src.glob(pattern))
    if not files:
        raise FileNotFoundError("%s: no %s" % (src, pattern))
    return max(files, key=lambda p: p.stat().st_mtime)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", choices=["b1", "b2", "b4"], required=True)
    ap.add_argument("--source", required=True)
    ap.add_argument("--end-epoch", type=int, required=True)
    args = ap.parse_args()
    src = ROOT / "logs" / args.source
    base = ROOT / "logs" / os.environ.get("VIOLA_BASE_EXP", "viola_ts3")
    mv_filelist = Path(os.environ.get(
        "VIOLA_MV_FILELIST", str(ROOT / "logs/viola_ts3_mv/filelist.txt")))
    dst = ROOT / "logs" / (base.name + "_" + args.stage)
    dst.mkdir(parents=True, exist_ok=True)
    for sub in ("0_gt_wavs", "1_16k_wavs", "2a_f0", "2b-f0nsf"):
        target = base / sub
        link = dst / sub
        if target.is_dir() and not link.exists():
            os.symlink(os.path.relpath(target, dst), link)
    shutil.copy2(base / "config.json", dst / "config.json")
    cfg = json.loads((dst / "config.json").read_text(encoding="utf-8"))
    cfg["train"]["epochs"] = int(args.end_epoch)
    (dst / "config.json").write_text(json.dumps(cfg, ensure_ascii=False, indent=1), encoding="utf-8")
    if args.stage == "b4":
        shutil.copy2(mv_filelist, dst / "filelist.txt")
    else:
        shutil.copy2(base / "filelist.txt", dst / "filelist.txt")
    for pattern in ("G_*.pth", "D_*.pth"):
        shutil.copy2(latest(src, pattern), dst / latest(src, pattern).name)
    print("prepared", dst, "from", src,
          "G", latest(dst, "G_*.pth").name, "D", latest(dst, "D_*.pth").name)


if __name__ == "__main__":
    main()
