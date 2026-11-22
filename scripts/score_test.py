"""Score the test sets once, as pre-set in the research log (2026-11-21 test plan). Numbers only to stdout.

Reads <run>/test/hyps_<split>.jsonl from decode_test.py. Labels come from the manifests (same loader).
  - official PER (edit distance / reference phones), clean test (drop list removed) and all clips
  - lenient ladder (lenient_per.py v2 rules): official -> + habits (ʔ ignored, ɔ=ɑ, leading ə/ʌ) -> + vowel near-miss
  - per-child bootstrap 95% CI (2,000 resamples, seed 0) of sys - base, pooled over children
PRIMARY (pre-set): RL - SFT on clean A+B+C pooled, (1) all children, (2) SSD children. Helps = CI fully below 0.

    $PY -I scripts/score_test.py --drop <drop_phoneme.jsonl> --sys SFT=RUNS/sft-... --sys RL=RUNS/grpo-... \
        --sys DPO=RUNS/dpo-... --sys pasketti=RUNS/pasketti-phonetic
"""
import argparse
import collections
import json
import os
import sys

import numpy as np
from rapidfuzz.distance import Levenshtein as Lv

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import decode_test as DT  # noqa: E402
import lenient_per as LP  # noqa: E402
import train_sft as T  # noqa: E402

COLS = ("official", "habits", "lenient", "n")


def habits_only(ref, hyp):
    v = LP.VOWELS
    LP.VOWELS = set()          # no near-miss discount: rules 1-3 only
    try:
        return LP.lenient_errors(ref, hyp)[0]
    finally:
        LP.VOWELS = v


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sys", action="append", required=True, help="name=run_dir; the first one named SFT is the base")
    ap.add_argument("--drop", required=True)
    ap.add_argument("--n-boot", type=int, default=2000)
    a = ap.parse_args()
    LP.NEAR_SWAP = "vowels"
    inv = {v: k for k, v in T.TOK.items()}
    drop = {json.loads(l)["clip_id"] for l in open(a.drop)}
    specs = [s.split("=", 1) for s in a.sys]
    names = [n for n, _ in specs]
    # acc[name][(view, key, child)] = [official err, habits err, lenient err, ref len]; view = clean | allclips
    acc = {n: collections.defaultdict(lambda: np.zeros(4)) for n in names}
    for split in DT.SPLITS:
        items = DT.load_test_items(split)
        H = {}
        for n, d in specs:
            H[n] = {json.loads(l)["clip_id"]: json.loads(l)["greedy"] for l in open(os.path.join(d, "test", f"hyps_{split}.jsonl"), encoding="utf-8")}
            missing = len({it["clip_id"] for it in items} - set(H[n]))
            if missing:
                raise SystemExit(f"{n} {split}: {missing} clips missing")
        for it in items:
            ref = [inv[i] for i in it["labels"]]
            views = ["allclips"] + ([] if it["clip_id"] in drop else ["clean"])
            keys = ["ABC", f"ABC|group:{it['group']}", split, f"{split}|group:{it['group']}", f"{split}|corpus:{it['corpus']}"]
            for n in names:
                hyp = list(H[n][it["clip_id"]])
                v = np.array([Lv.distance(ref, hyp), habits_only(ref, hyp), LP.lenient_errors(ref, hyp)[0], len(ref)])
                for view in views:
                    for k in keys:
                        acc[n][(view, k, it["child"])] += v

    def table(view):
        keys = sorted({k for (vw, k, _) in acc[names[0]] if vw == view},
                      key=lambda k: (k.split("|")[0] != "ABC", k.split("|")[0], "|" in k, k))
        print(f"\n== {view}: PER official / +habits / lenient   (children)")
        print(f"{'':34s}" + "".join(f"{n:>26s}" for n in names))
        for k in keys:
            if "group:" in k and k.split("group:")[1] not in ("SSD", "typical"):
                continue
            cells, nk = [], 0
            for n in names:
                X = np.array([v for (vw, kk, _), v in acc[n].items() if vw == view and kk == k])
                nk = len(X)
                s = X.sum(0)
                cells.append(f"{s[0]/s[3]:.4f} {s[1]/s[3]:.4f} {s[2]/s[3]:.4f}")
            print(f"{k + f' ({nk})':34s}" + "".join(f"{c:>26s}" for c in cells))

    def ci(sysn, base, view, key, col=0):
        kids = sorted(c for (vw, k, c) in acc[base] if vw == view and k == key)
        A = np.array([acc[sysn][(view, key, c)] for c in kids])
        B = np.array([acc[base][(view, key, c)] for c in kids])
        rng = np.random.default_rng(0)   # same resamples for every comparison
        f = lambda i: A[i, col].sum() / A[i, 3].sum() - B[i, col].sum() / B[i, 3].sum()
        bs = [f(rng.integers(0, len(kids), len(kids))) for _ in range(a.n_boot)]
        better = int(np.sum(A[:, col] / A[:, 3] < B[:, col] / B[:, 3]))
        worse = int(np.sum(A[:, col] / A[:, 3] > B[:, col] / B[:, 3]))
        lo, hi = np.percentile(bs, [2.5, 97.5])
        return f(np.arange(len(kids))), lo, hi, len(kids), better, worse

    table("clean")
    table("allclips")
    print("\n== PRIMARY (pre-set): RL - SFT, official PER, clean A+B+C, per-child bootstrap")
    for key, lab in (("ABC", "(1) all children"), ("ABC|group:SSD", "(2) SSD children")):
        d, lo, hi, nk, b, w = ci("RL", "SFT", "clean", key)
        print(f"  {lab:20s} {d:+.4f} [{lo:+.4f}, {hi:+.4f}]  children {nk} (better {b} / worse {w})  -> {'HELPS' if hi < 0 else 'not shown'}")
    print("\n== Secondary: differences, clean test, official PER (and lenient)")
    pairs = [("RL", "SFT")] + [(n, "RL") for n in names if n not in ("RL", "SFT")]
    keys = ["ABC", "ABC|group:SSD", "ABC|group:typical"] + [f"{s}{g}" for s in DT.SPLITS for g in ("", "|group:SSD", "|group:typical")]
    for s_, b_ in pairs:
        for k in keys:
            if not any(kk == k for (vw, kk, _) in acc[b_] if vw == "clean"):
                continue
            d, lo, hi, nk, b, w = ci(s_, b_, "clean", k)
            dl, lol, hil, *_ = ci(s_, b_, "clean", k, col=2)
            print(f"  {s_}-{b_:4s} {k:22s} official {d:+.4f} [{lo:+.4f}, {hi:+.4f}]  lenient {dl:+.4f} [{lol:+.4f}, {hil:+.4f}]  "
                  f"children {nk} ({b}/{w})")
    print("\nNOTE: pasketti-phonetic was trained on SPROUT, ACAD, PERCEPT-R, PERCEPT-GFTA (may include test children):"
          " its Test A/C numbers are optimistic; Test B is unseen by both.")


if __name__ == "__main__":
    main()
