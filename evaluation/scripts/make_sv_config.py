"""生成 wespeaker extract.py 所需的 wav.scp 与配置。

配置直接从训练配置 /data1/xbs66/redimnet2/expB6_v2/-LM/config.yaml 派生，
dataset_args（tfmel 前端参数、resample_rate、cmvn）原样保留，只改推理必需字段。
batch_size=1 → whole_utt=True，保证每条音频取整句而不是随机 chunk。
"""
import json
import sys
from pathlib import Path

import yaml

EXP = Path("/data1/xbs66/redimnet2/expB6_v2/-LM")
MODEL = EXP / "models" / "model_5.pt"
EVAL = Path("/data0/xbs66/class_project/SVC/eval")
SCP = EVAL / "results" / "wav.scp"
ARK = EVAL / "results" / "embeds.ark"
CONFIG = EVAL / "scripts" / "sv_extract.yaml"

ABL = EVAL / "converted" / "f0_ablation" / "tenor"
METHODS = ["pm", "rmvpe", "fcpe", "crepe", "harvest", "dio"]

# python make_sv_config.py ablation  -> 生成 F0 消融实验用的 scp / 配置
MODE = sys.argv[1] if len(sys.argv) > 1 else "main"

if MODE == "ablation":
    GROUPS = [("ref_opencpop", EVAL / "data" / "ref_opencpop", "ref")]
    GROUPS += [(m, ABL / m, "conv_tenor_%s" % m) for m in METHODS]
    SCP = EVAL / "results" / "abl_wav.scp"
    ARK = EVAL / "results" / "abl_embeds.ark"
    CONFIG = EVAL / "scripts" / "sv_extract_abl.yaml"
else:
    GROUPS = [
        ("ref_opencpop", EVAL / "data" / "ref_opencpop", "ref"),
        ("src_tenor", EVAL / "data" / "src_tenor", "src_tenor"),
        ("src_soprano", EVAL / "data" / "src_soprano", "src_soprano"),
        ("conv_tenor", EVAL / "converted" / "opencpop_e200" / "src_tenor", "conv_tenor"),
        ("conv_soprano", EVAL / "converted" / "opencpop_e200" / "src_soprano", "conv_soprano"),
    ]


def main():
    # wespeaker 的 data_type='raw' 每行是一条 JSON：{key, wav, spk}
    lines = []
    for _, d, tag in GROUPS:
        if not d.is_dir():
            print("skip missing: %s" % d)
            continue
        for wav in sorted(d.glob("*.wav")):
            lines.append(json.dumps(
                {"key": "%s_%s" % (tag, wav.stem),
                 "wav": str(wav),
                 "spk": tag}, ensure_ascii=False))
    SCP.parent.mkdir(parents=True, exist_ok=True)
    SCP.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("wav.scp: %d utts -> %s" % (len(lines), SCP))

    cfg = yaml.safe_load(open(EXP / "config.yaml", encoding="utf-8"))
    cfg["model_path"] = str(MODEL)
    cfg["data_type"] = "raw"
    cfg["data_list"] = str(SCP)
    cfg["embed_ark"] = str(ARK)
    cfg["batch_size"] = 1  # whole_utt=True
    cfg["num_workers"] = 1
    with open(CONFIG, "w", encoding="utf-8") as f:
        yaml.safe_dump(cfg, f, allow_unicode=True, sort_keys=False)
    print("config  : model=%s frontend=%s -> %s"
          % (cfg["model"], cfg["dataset_args"]["frontend"], CONFIG))


if __name__ == "__main__":
    main()
