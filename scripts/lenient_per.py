"""Lenient PER: a SECONDARY phoneme score (2026-11-21). The official PER is unchanged and stays the headline.

Why: listening found many "errors" are near-misses or transcription habits, not clear model mistakes.
Rules (fixed now, applied the same way to every system; both reference and output):
  1. glottal stop ʔ is ignored (transcribers mark it inconsistently)
  2. ɔ and ɑ count as the same sound (cot/caught merger depends on the speaker's dialect)
  3. one leading ə/ʌ in the output is ignored when the reference does not start with one (carrier "a" before
     a named picture, left out of naming labels)
  4. a swap between near-identical VOWELS (one feature apart, phone_distance <= 1/3) costs 0.5; every other
     swap, deletion and insertion costs 1. v2 (default): vowels only. v1 (--near-swap all, retired) also halved
     consonant swaps one feature apart, which forgives the core SSD patterns (k->t fronting, s->t stopping,
     ɹ->w gliding, s->θ lisp): a model that "corrects" a child's real error would be half-forgiven. Not used.
Lenient PER = weighted edit distance / reference length (after rules 1-2). Numbers only to stdout.

    $PY -I scripts/lenient_per.py --drop <drop_phoneme.jsonl> --base SFT=RUNS/sft-... --sys RL=RUNS/grpo-... [--sys pasketti=pasketti]
"""
import argparse
import collections
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import compare_val as C  # noqa: E402
import phone_distance as PD  # noqa: E402
import train_sft as T  # noqa: E402

MERGE = {"ɔ": "ɑ"}
VOWELS = set(PD.VOW) | set(PD.DIPH)
NEAR_SWAP = "vowels"   # v2 default; "all" = retired v1
IGNORE = {"ʔ"}
SCHWA = {"ə", "ʌ"}


def prep(seq):
    return [MERGE.get(p, p) for p in seq if p not in IGNORE]


def lenient_errors(ref, hyp):
    """Weighted edit distance after the rules; ref/hyp are phone-symbol lists. Returns (errors, ref length)."""
    r, h = prep(ref), prep(hyp)
    if h and h[0] in SCHWA and (not r or r[0] not in SCHWA) and len(h) > 1:
        h = h[1:]
    n, m = len(r), len(h)
    d = np.zeros((n + 1, m + 1))
    d[:, 0] = np.arange(n + 1)
    d[0, :] = np.arange(m + 1)
    for i in range(1, n + 1):
        for j in range(1, m + 1):
            if r[i - 1] == h[j - 1]:
                sub = 0.0
            else:
                near = PD.dist(r[i - 1], h[j - 1]) <= 1 / 3 + 1e-9
                ok = NEAR_SWAP == "all" or (r[i - 1] in VOWELS and h[j - 1] in VOWELS)
                sub = 0.5 if (near and ok) else 1.0
            d[i, j] = min(d[i - 1, j] + 1, d[i, j - 1] + 1, d[i - 1, j - 1] + sub)
    return float(d[n, m]), n


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", required=True, help="name=run_dir (or name=pasketti)")
    ap.add_argument("--sys", action="append", default=[])
    ap.add_argument("--drop", required=True, help="drop list: these val clips are left out (clean val)")
    ap.add_argument("--config", default="RUNS/sft-r16-plain-word-s0-prov2/config.json")
    ap.add_argument("--n-boot", type=int, default=2000)
    ap.add_argument("--near-swap", default="vowels", choices=["vowels", "all"], help="vowels = v2 (default); all = retired v1")
    a = ap.parse_args()
    global NEAR_SWAP
    NEAR_SWAP = a.near_swap
    cfg = argparse.Namespace(**json.load(open(a.config)))
    cfg.audio = "plain"
    val = T.load_items(cfg)[0]["val"]
    inv = {v: k for k, v in T.TOK.items()}
    drop = {json.loads(l)["clip_id"] for l in open(a.drop)}
    specs = [a.base] + a.sys
    names = [s.split("=")[0] for s in specs]
    H = {s.split("=")[0]: C.load_hyps(s.split("=")[1]) for s in specs}
    acc = {n: collections.defaultdict(lambda: np.zeros(3)) for n in names}   # key -> child -> [lenient err, official err, n]
    for it in val:
        c = C.cid(it["path"])
        if c in drop:
            continue
        ref = [inv[i] for i in it["labels"]]
        for n in names:
            hyp = list(H[n][c])
            le, nn = lenient_errors(ref, hyp)
            from rapidfuzz.distance import Levenshtein as Lv
            oe = Lv.distance(ref, hyp)
            for key in ("all", f"group:{it['group']}", f"corpus:{it['corpus']}"):
                acc[n][(key, it["child"])] += [le, oe, len(ref)]

    def tot(n, key, col):
        v = sum(x for (k, _), x in acc[n].items() if k == key)
        return v[col] / v[2]

    keys = sorted({k for k, _ in acc[names[0]]}, key=lambda k: (k != "all", k))
    print(f"{'(clean val)':24s}" + "".join(f"{n + ' off/len':>22s}" for n in names))
    for k in keys:
        if k.startswith("group:") and k.split(":")[1] not in ("SSD", "typical"):
            continue
        print(f"{k:24s}" + "".join(f"{tot(n, k, 1):10.4f} {tot(n, k, 0):10.4f} " for n in names))
    kids = sorted(c for (k, c) in acc[names[0]] if k == "all")
    rng = np.random.default_rng(0)
    for n in names[1:]:
        A = np.array([acc[n][("all", c)] for c in kids])
        B = np.array([acc[names[0]][("all", c)] for c in kids])
        for col, lab in ((0, "lenient"), (1, "official")):
            dd = A[:, col].sum() / A[:, 2].sum() - B[:, col].sum() / B[:, 2].sum()
            bs = []
            for _ in range(a.n_boot):
                i = rng.integers(0, len(kids), len(kids))
                bs.append(A[i, col].sum() / A[i, 2].sum() - B[i, col].sum() / B[i, 2].sum())
            lo, hi = np.percentile(bs, [2.5, 97.5])
            print(f"{n} - {names[0]} ({lab}): {dd:+.4f} [{lo:+.4f}, {hi:+.4f}]")


if __name__ == "__main__":
    main()
