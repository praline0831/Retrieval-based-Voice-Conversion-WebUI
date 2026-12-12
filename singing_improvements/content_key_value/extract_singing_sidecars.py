"""Extract raw F0/UV and 50-harmonic sidecars for arbitrary singing wavs."""
import argparse
import sys
from pathlib import Path

import librosa
import numpy as np
import soundfile as sf

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from content_key_value.prepare_viola_singing import align_to_length, extract_harmonics


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--wav-dir", type=Path, required=True)
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--n-harmonics", type=int, default=50)
    args = ap.parse_args()
    from infer.rmvpe import RMVPE
    args.out_dir.mkdir(parents=True, exist_ok=True)
    model = RMVPE(str(ROOT / "assets/rmvpe/rmvpe.pt"), is_half=False, device=args.device)
    wavs = sorted(args.wav_dir.glob("*.wav"))
    for i, wav in enumerate(wavs):
        audio, sr = sf.read(wav, dtype="float32")
        if sr != 48000:
            audio = librosa.resample(audio, orig_sr=sr, target_sr=48000)
        if audio.ndim > 1:
            audio = audio.mean(axis=1)
        audio16 = librosa.resample(audio, orig_sr=48000, target_sr=16000)
        raw = np.asarray(model.infer_from_audio(audio16, thred=0.03), dtype=np.float32)
        t50 = len(raw) // 2
        f0_100 = align_to_length(raw, t50 * 2)
        f0_50 = f0_100[::2]
        uv_100 = f0_100 < 80.0
        harm = extract_harmonics(audio16, f0_50, args.n_harmonics)
        stem = wav.stem
        np.save(args.out_dir / (stem + ".f0_100hz.npy"), f0_100.astype(np.float32))
        np.save(args.out_dir / (stem + ".uv_100hz.npy"), uv_100.astype(np.bool_))
        np.save(args.out_dir / (stem + ".f0_50hz.npy"), f0_50.astype(np.float32))
        np.save(args.out_dir / (stem + ".harmonics_50hz.npy"), harm.astype(np.float16))
        if (i + 1) % 20 == 0 or i + 1 == len(wavs):
            print("%d/%d %s" % (i + 1, len(wavs), stem), flush=True)


if __name__ == "__main__":
    main()
