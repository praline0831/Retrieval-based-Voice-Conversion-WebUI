"""为原版 CAT C/F 生成 ReDimNet2 音色相似度评测的 wav.scp 与配置。"""
import argparse
import json
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parent.parent
SVC = ROOT.parent
CONV = ROOT / "content_key_value/converted_ja_cat_original"
OUT = ROOT / "content_key_value/eval_out"
REF = ROOT / "content_key_value/features/viola_lib/1_16k_wavs"
SRC = SVC / "eval/svcc_ja_v2"
EXP = Path("/data1/xbs66/redimnet2/expB6_v2/-LM")
ARMS = ["C", "F"]
GROUPS = ["tenor", "soprano"]

ap = argparse.ArgumentParser()
ap.add_argument("--conv-dir", type=Path, default=CONV)
ap.add_argument("--arms", nargs="+", default=ARMS)
ap.add_argument("--tag", default="cat_original")
args = ap.parse_args()
CONV = args.conv_dir
ARMS = args.arms
TAG = args.tag

lines = []
for wav in sorted(REF.glob("*.wav")):
    lines.append(json.dumps({"key": "ref_" + wav.stem, "wav": str(wav), "spk": "ref"}))
for grp in GROUPS:
    for wav in sorted((SRC / ("src_" + grp)).glob("*.wav")):
        lines.append(json.dumps({"key": "src_%s_%s" % (grp, wav.stem),
                                 "wav": str(wav), "spk": "src_" + grp}))
    for arm in ARMS:
        for wav in sorted((CONV / arm / ("src_" + grp)).glob("*.wav")):
            lines.append(json.dumps({"key": "%s_%s_%s" % (arm, grp, wav.stem),
                                     "wav": str(wav), "spk": "%s_%s" % (arm, grp)}))
scp = OUT / ("%s_sv_wav.scp" % TAG)
scp.write_text("\n".join(lines) + "\n", encoding="utf-8")
cfg = yaml.safe_load((EXP / "config.yaml").read_text(encoding="utf-8"))
cfg["model_path"] = str(EXP / "models/model_5.pt")
cfg["data_type"] = "raw"
cfg["data_list"] = str(scp)
cfg["embed_ark"] = str(OUT / ("%s_sv_embeds.ark" % TAG))
cfg["batch_size"] = 1
cfg["num_workers"] = 1
cfg["gpus"] = [0]
cfg["exp_dir"] = str(OUT / ("%s_sv_exp" % TAG))
(OUT / ("%s_sv_exp" % TAG)).mkdir(parents=True, exist_ok=True)
cfg_path = OUT / ("%s_sv_extract.yaml" % TAG)
cfg_path.write_text(yaml.safe_dump(cfg, allow_unicode=True, sort_keys=False), encoding="utf-8")
print("scp", len(lines), scp)
print("config", cfg_path)
