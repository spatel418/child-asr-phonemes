"""Score audio-filter variants against plain val with the pre-set rules (research log 2026-11-21).
Rule: works if all-val per-child bootstrap CI upper bound of (variant - plain) PER < 0 AND SSD point estimate <= 0.
Also reported (no rule): noisiest-10% clips by noise score, per corpus. Numbers only.

    $PY -I scripts/score_filters.py --noise <val_noise.jsonl> --sys hp=RUNS/filt-hp ...
"""
import argparse
import collections
import json
import os
import sys

import numpy as np
from rapidfuzz.distance import Levenshtein as L

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import compare_val as C  # noqa: E402
import train_sft as T  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", default="RUNS/grpo-m1-prov2")
    ap.add_argument("--sys", action="append", required=True)
    ap.add_argument("--noise", required=True)
    ap.add_argument("--config", default="RUNS/sft-r16-plain-word-s0-prov2/config.json")
    ap.add_argument("--n-boot", type=int, default=2000)
    a = ap.parse_args()
    cfg = argparse.Namespace(**json.load(open(a.config)))
    cfg.audio = "plain"
    val = T.load_items(cfg)[0]["val"]
    inv = {v: k for k, v in T.TOK.items()}
    nz = {r["clip_id"]: r.get("snr_db") for r in map(json.loads, open(a.noise))}
    snrs = np.array([v for v in nz.values() if v is not None])
    noisy_cut = np.percentile(snrs, 10)
    systems = {"plain": C.load_hyps(a.base)}
    for s in a.sys:
        k, v = s.split("=")
        systems[k] = C.load_hyps(v)
    rows = []
    for it in val:
        c = C.cid(it["path"])
        ref = [inv[i] for i in it["labels"]]
        rows.append({"child": it["child"], "group": it["group"], "corpus": it["corpus"], "n": len(ref),
                     "noisy": (nz.get(c) is not None and nz[c] <= noisy_cut),
                     "e": {k: L.distance(ref, list(h[c])) for k, h in systems.items()}})
    rng = np.random.default_rng(0)

    def per(S, k):
        return sum(r["e"][k] for r in S) / max(sum(r["n"] for r in S), 1)

    def boot(S, k):
        by = collections.defaultdict(lambda: np.zeros(3))
        for r in S:
            by[r["child"]] += [r["e"][k], r["e"]["plain"], r["n"]]
        M = np.array(list(by.values()))
        d = []
        for _ in range(a.n_boot):
            s = M[rng.integers(0, len(M), len(M))].sum(0)
            d.append((s[0] - s[1]) / s[2])
        return np.percentile(d, [2.5, 97.5])

    ssd = [r for r in rows if r["group"] == "SSD"]
    noisy = [r for r in rows if r["noisy"]]
    print(f"val clips {len(rows)}; noisiest 10% = SNR <= {noisy_cut:.1f} dB ({len(noisy)} clips)")
    print(f"{'system':7s} {'all':>6s} {'SSD':>6s} {'noisy10':>8s}   all diff [95% CI]          SSD diff   noisy diff  RULE")
    for k in systems:
        line = f"{k:7s} {per(rows, k):6.4f} {per(ssd, k):6.4f} {per(noisy, k):8.4f}"
        if k != "plain":
            lo, hi = boot(rows, k)
            dssd = per(ssd, k) - per(ssd, "plain")
            dn = per(noisy, k) - per(noisy, "plain")
            ok = hi < 0 and dssd <= 0
            line += f"   {per(rows, k) - per(rows, 'plain'):+.4f} [{lo:+.4f}, {hi:+.4f}]   {dssd:+.4f}    {dn:+.4f}   {'PASS' if ok else 'fail'}"
        print(line)
    print("by corpus (PER):")
    for c in sorted({r["corpus"] for r in rows}):
        S = [r for r in rows if r["corpus"] == c]
        print(f"  {c:13s} " + "  ".join(f"{k}={per(S, k):.3f}" for k in systems))


if __name__ == "__main__":
    main()
