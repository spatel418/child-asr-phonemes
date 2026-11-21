"""Simple, non-ML audio clean-up variants of val clips (no training). Writes <out-root>/<variant>/<corpus>/<clip>.wav.

Variants (all on the plain 16 kHz clip, each clip processed on its own):
  hp      - high-pass at 80 Hz (4th-order Butterworth, zero-phase) + notch at 60/120/180 Hz (Q=30): rumble, bumps, hum
  gate    - noise gate: frames under (10th-pct frame energy + 6 dB) are turned down 10 dB, with 20 ms smoothing;
            speech frames are untouched
  sub25   - gentle background subtraction: noisereduce stationary, prop_decrease=0.25
  sub50   - same, prop_decrease=0.5
No loudness change after processing (the model normalizes each clip itself). Saved as float32 WAV (no clipping).
Child audio: output stays on Quest, folders 700 / files 600.

    python -I scripts/audio_variants.py --items <val_items.jsonl> --out-root <dir> --variant hp [--shard 0 --nshards 8]
"""
import argparse
import json
import os

import numpy as np
import soundfile as sf
from scipy import signal

SR = 16000


def hp(x):
    sos = signal.butter(4, 80, btype="highpass", fs=SR, output="sos")
    y = signal.sosfiltfilt(sos, x)
    for f0 in (60, 120, 180):
        b, a = signal.iirnotch(f0, 30, fs=SR)
        y = signal.filtfilt(b, a, y)
    return y


def gate(x, n=400, h=160):
    if len(x) < n * 2:
        return x
    fr = np.lib.stride_tricks.sliding_window_view(x, n)[::h]
    e = 10 * np.log10(np.mean(fr ** 2, 1) + 1e-12)
    g = np.where(e < np.percentile(e, 10) + 6, 10 ** (-10 / 20), 1.0)
    k = max(1, int(0.02 * SR / h))                       # 20 ms smoothing of the gain
    g = np.convolve(g, np.ones(k) / k, mode="same")
    t = np.arange(len(g)) * h + n // 2
    return x * np.interp(np.arange(len(x)), t, g)


def sub(x, p):
    import noisereduce as nr
    return nr.reduce_noise(y=x, sr=SR, stationary=True, prop_decrease=p)


FUNCS = {"hp": hp, "gate": gate, "sub25": lambda x: sub(x, 0.25), "sub50": lambda x: sub(x, 0.5)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--items", required=True)
    ap.add_argument("--out-root", required=True)
    ap.add_argument("--variant", required=True, choices=sorted(FUNCS))
    ap.add_argument("--shard", type=int, default=0)
    ap.add_argument("--nshards", type=int, default=1)
    a = ap.parse_args()
    os.umask(0o077)
    rows = [json.loads(l) for l in open(a.items, encoding="utf-8")][a.shard::a.nshards]
    f = FUNCS[a.variant]
    done = 0
    for r in rows:
        out = os.path.join(a.out_root, a.variant, r["corpus"], os.path.splitext(os.path.basename(r["path"]))[0] + ".wav")
        if os.path.exists(out):
            continue
        x, sr = sf.read(r["path"], dtype="float32")
        if x.ndim > 1:
            x = x.mean(1)
        if sr != SR:
            raise SystemExit(f"{r['path']}: sample rate {sr}, expected {SR}")
        os.makedirs(os.path.dirname(out), exist_ok=True)
        sf.write(out + ".tmp.wav", np.asarray(f(x.astype(np.float64)), dtype=np.float32), SR, subtype="FLOAT")
        os.replace(out + ".tmp.wav", out)
        done += 1
    print(f"{a.variant} shard {a.shard}/{a.nshards}: wrote {done} of {len(rows)}", flush=True)


if __name__ == "__main__":
    main()
