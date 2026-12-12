"""用日语专用 ASR（FunASR UniASR-ja）给单个臂生成转写缓存。

与 asr_cache_for_arm.py 输出格式一致，便于用同一套 CER 脚本对比。
模型：iic/speech_UniASR_asr_2pass-ja-16k-common-vocab93-tensorflow1-offline
（日语专用，与 Whisper 完全独立，避免"用 Whisper 评 Whisper"的循环论证）

用法：
  MODELSCOPE_CACHE=/data0/xbs66/.cache_modelscope CUDA_VISIBLE_DEVICES=2 \
  systemd-run --user --scope -p MemoryMax=100G -p MemorySwapMax=0 \
    /home/xbs66/.conda/envs/xbs_wespeaker/bin/python \
    content_key_value/asr_cache_uniasr_ja.py \
    --conv-dir content_key_value/converted_svcc_ja_v2/baseline/src_tenor \
    --arm svcc_ja_v2_uniasr_baseline --group tenor
"""
import argparse
import json
from pathlib import Path

OUT = Path("/data0/xbs66/class_project/SVC/RVC/content_key_value/eval_out")
MODEL = "/data0/xbs66/.cache_modelscope/models/iic/speech_UniASR_asr_2pass-ja-16k-common-vocab93-tensorflow1-offline"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--conv-dir", required=True)
    ap.add_argument("--arm", required=True)
    ap.add_argument("--group", required=True)
    ap.add_argument("--gpu", default="cuda:0")
    a = ap.parse_args()

    from funasr import AutoModel
    model = AutoModel(model=MODEL, device=a.gpu, disable_update=True)

    cache_dir = OUT / ("asr_cache100_%s" % a.arm)
    cache_dir.mkdir(parents=True, exist_ok=True)
    outp = cache_dir / ("asr_uniasrja_src_%s_conv.json" % a.group)
    if outp.is_file():
        print("skip existing", outp, flush=True)
        return
    result = {}
    wavs = sorted(Path(a.conv_dir).glob("*.wav"))
    print("UniASR-ja %s: %d wavs" % (a.group, len(wavs)), flush=True)
    for i, p in enumerate(wavs):
        try:
            r = model.generate(str(p))
            result[p.stem] = r[0]["text"]
        except Exception as e:
            print("  ERR", p.stem, str(e)[:50], flush=True)
            result[p.stem] = ""
        if (i + 1) % 20 == 0:
            print("  %d/%d" % (i + 1, len(wavs)), flush=True)
    outp.write_text(json.dumps(result, ensure_ascii=False, indent=1), encoding="utf-8")
    print("saved", outp, "n=", len(result), flush=True)


if __name__ == "__main__":
    main()
