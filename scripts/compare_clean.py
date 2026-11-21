"""Cleaned-data rule (research log 2026-11-21): PER on val WITHOUT drop-list clips, per-child bootstrap of sys - base;
guardrails: no corpus worse by > 0.01 on that val, official val (all clips) not worse by > 0.005. Numbers only.

    $PY -I scripts/compare_clean.py --base RUNS/sft-r16-plain-word-s0-prov2 --sys RUNS/sft-r16-plain-word-s0-prov2-clean \
        --drop <drop_phoneme.jsonl>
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
    ap.add_argument("--base", required=True)
    ap.add_argument("--sys", required=True)
    ap.add_argument("--drop", required=True)
    ap.add_argument("--config", default="RUNS/sft-r16-plain-word-s0-prov2/config.json")
    ap.add_argument("--n-boot", type=int, default=2000)
    a = ap.parse_args()
    cfg = argparse.Namespace(**json.load(open(a.config)))
    cfg.audio = "plain"
    val = T.load_items(cfg)[0]["val"]
    inv = {v: k for k, v in T.TOK.items()}
    drop = {json.loads(l)["clip_id"] for l in open(a.drop)}
    hb, hs = C.load_hyps(a.base), C.load_hyps(a.sys)
    rows = []
    for it in val:
        c = C.cid(it["path"])
        ref = [inv[i] for i in it["labels"]]
        rows.append({"child": it["child"], "corpus": it["corpus"], "group": it["group"], "n": len(ref), "drop": c in drop,
                     "b": L.distance(ref, list(hb[c])), "s": L.distance(ref, list(hs[c]))})
    clean = [r for r in rows if not r["drop"]]
    P = lambda S, k: sum(r[k] for r in S) / max(sum(r["n"] for r in S), 1)

    def boot(S):
        by = collections.defaultdict(lambda: np.zeros(3))
        for r in S:
            by[r["child"]] += [r["s"], r["b"], r["n"]]
        M = np.array(list(by.values()))
        rng = np.random.default_rng(0)
        d = [((s := M[rng.integers(0, len(M), len(M))].sum(0))[0] - s[1]) / s[2] for _ in range(a.n_boot)]
        return np.percentile(d, [2.5, 97.5])

    lo, hi = boot(clean)
    d_main = P(clean, "s") - P(clean, "b")
    d_off = P(rows, "s") - P(rows, "b")
    worst = []
    print(f"clips: official {len(rows)}, without drop-list {len(clean)}")
    print(f"MAIN val w/o drop clips: base {P(clean, 'b'):.4f}  sys {P(clean, 's'):.4f}  diff {d_main:+.4f} [{lo:+.4f}, {hi:+.4f}]")
    print(f"official val: base {P(rows, 'b'):.4f}  sys {P(rows, 's'):.4f}  diff {d_off:+.4f}")
    for g in ("SSD", "typical"):
        S = [r for r in clean if r["group"] == g]
        l2, h2 = boot(S)
        print(f"  {g:8s} base {P(S, 'b'):.4f} sys {P(S, 's'):.4f} diff {P(S, 's') - P(S, 'b'):+.4f} [{l2:+.4f}, {h2:+.4f}]")
    for co in sorted({r["corpus"] for r in clean}):
        S = [r for r in clean if r["corpus"] == co]
        dd = P(S, "s") - P(S, "b")
        worst.append(dd)
        print(f"  {co:13s} base {P(S, 'b'):.4f} sys {P(S, 's'):.4f} diff {dd:+.4f}")
    ok = hi < 0 and max(worst) <= 0.01 and d_off <= 0.005
    print(f"RULE: main CI below 0: {hi < 0}; no corpus worse > 0.01: {max(worst) <= 0.01}; official not worse > 0.005: {d_off <= 0.005} -> {'PASS' if ok else 'FAIL'}")


if __name__ == "__main__":
    main()
