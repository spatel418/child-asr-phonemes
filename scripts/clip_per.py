"""Greedy PER per clip for one SFT model on SFT-train clips (optionally only some children). No training.

Used to pick RL data: per-corpus held-out PER (an SFT-80 model on the RL-20 children it never trained on) and
"hard" clips (greedy PER >= a threshold). Output is a private per-clip file (mode 600): clip id, corpus, group,
age, ref length, errors. No phone strings are written.

    $PY -I scripts/clip_per.py --init RUNS/sft-... --out RUNS/clip-per-x/clips.jsonl [--children <list>]
"""
import argparse
import collections
import json
import os
import sys

import torch
from rapidfuzz.distance import Levenshtein

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import train_grpo as G  # noqa: E402
import train_sft as T  # noqa: E402


def clip_id(it):
    return os.path.splitext(os.path.basename(it["path"]))[0]


@torch.no_grad()
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--init", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--children", default=None, help="only these SFT-train children")
    a = ap.parse_args()
    os.makedirs(os.path.dirname(a.out), exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model, _, _, _, sft_cfg, _ = G.load_sft(a.init, device)
    model.eval()
    cfg = argparse.Namespace(**sft_cfg)
    if a.children:
        cfg.train_children = a.children
    items, _ = T.load_items(cfg)
    tr = items["train"]
    ds = T.Clips(tr)
    tot = collections.defaultdict(lambda: [0, 0])
    with open(a.out + ".tmp", "w") as f:
        for b in G.batches_by_seconds(range(len(tr)), tr, 200.0):
            x, mask = G.load_batch(ds, b, device)
            with torch.autocast("cuda", dtype=torch.bfloat16, enabled=device.type == "cuda"):
                logits, n = G.frame_logits(model, x, mask)
            g, _ = T.greedy(logits.float(), n.tolist())
            for k, i in enumerate(b):
                it = tr[i]
                e = Levenshtein.distance(it["labels"], g[k])
                f.write(json.dumps({"clip_id": clip_id(it), "corpus": it["corpus"], "group": it["group"],
                                    "age": it["age"], "n_ref": len(it["labels"]), "err": e}) + "\n")
                tot[it["corpus"]][0] += e
                tot[it["corpus"]][1] += len(it["labels"])
    os.replace(a.out + ".tmp", a.out)
    os.chmod(a.out, 0o600)
    print(json.dumps({c: round(e / max(n, 1), 4) for c, (e, n) in sorted(tot.items())}), flush=True)


if __name__ == "__main__":
    main()
