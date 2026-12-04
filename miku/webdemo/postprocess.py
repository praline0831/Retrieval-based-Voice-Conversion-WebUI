"""Drop instrumental-only / silent windows from a separated vocal stem.

Splits the track into 10s windows, keeps a window only if its harmonic ratio
(HPSS harmonic RMS / total RMS) and loudness clear minimal vocal-presence
thresholds, then writes the kept windows back-to-back.
"""

import sys

import librosa
import numpy as np
import soundfile as sf

SR = 16000
WIN = 10.0
MIN_HARM_RATIO = 0.35
MIN_RMS = 0.01


def main(src, dst):
    y, fs = sf.read(src, dtype="float32")
    if y.ndim > 1:
        y = y.mean(axis=1)
    y16 = librosa.resample(y, orig_sr=fs, target_sr=SR)
    hop = int(WIN * SR)
    n = len(y16) // hop
    kept = []
    dropped = 0
    for i in range(n):
        seg = y16[i * hop : (i + 1) * hop]
        rms = float(np.sqrt(np.mean(seg**2)))
        harm, _ = librosa.effects.hpss(seg)
        ratio = float(np.sqrt(np.mean(harm**2))) / (rms + 1e-9)
        if rms >= MIN_RMS and ratio >= MIN_HARM_RATIO:
            kept.append(seg)
        else:
            dropped += 1
    if not kept:
        kept = [y16]
    out = np.concatenate(kept)
    sf.write(dst, out, SR)
    print(f"windows kept={n - dropped} dropped={dropped} total={n}; out_dur={len(out)/SR:.0f}s")


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
