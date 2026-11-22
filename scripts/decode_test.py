"""Greedy outputs on the TEST sets (phonetic splits v2: testA, testB, testC). Run once, at the end (research log
2026-11-21 test plan). Same model loading and decoding as decode_val.py; same clip filters as val.

    $PY -I scripts/decode_test.py --sft RUNS/sft-... [--rl RUNS/grpo-...] --out RUNS/<run>
    $PY -I scripts/decode_test.py --pasketti --out RUNS/pasketti-phonetic

Writes <out>/test/hyps_<split>.jsonl (mode 600; stays on Quest): path, clip id, child, corpus, group, greedy phones.
Sealed SPROUT children appear only in testC, which is allowed there and nowhere else.
"""
import argparse
import collections
import glob
import json
import os
import sys

import soundfile as sf
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import train_sft as T  # noqa: E402

SPLITS = ("testA", "testB", "testC")


def load_test_items(split, audio="plain", splits="v2"):
    kids = set(open(os.path.join(T.DATA, "splits", "phonetic", splits, f"{split}.txt")).read().split())
    processed = {}
    for p in sorted(os.listdir(os.path.join(T.DATA, "processed", "index"))):
        for line in open(os.path.join(T.DATA, "processed", "index", p)):
            r = json.loads(line)
            processed[r["clip_id"]] = (r[f"{audio}_path"], r["duration"])
    items = []
    for p in sorted(glob.glob(os.path.join(T.MANIFESTS, "phonetic", "*.jsonl"))):
        for line in open(p, encoding="utf-8"):
            r = json.loads(line)
            if r["child_id"] not in kids or set(r["flags"]) - T.INFO_FLAGS or r["clip_id"] not in processed:
                continue
            if r["sip_sealed"] and split != "testC":
                raise RuntimeError("sealed child outside Test C: stop")
            if r["corpus"] == "Providence" and (r["age_months"] or 0) < 36:
                continue
            path, dur = processed[r["clip_id"]]
            items.append({"path": path, "dur": dur, "clip_id": r["clip_id"], "child": r["child_id"],
                          "corpus": r["corpus"], "group": r["group"], "age": r["age_months"],
                          "labels": [T.TOK[x] for x in r["ipa_normalized"].split() if x != "|"]})
    return items


@torch.no_grad()
def decode_ours(a, device):
    import nbest_ceiling  # noqa: F401  (same import chain as decode_val)
    import rl_diagnose as D
    import train_grpo as G
    model, cfg = D.load(a.sft, a.rl, device)
    for split in SPLITS:
        items = load_test_items(split, cfg.get("audio", "plain"), cfg.get("splits", "v2"))
        ds = T.Clips(items)
        out = os.path.join(a.out, "test", f"hyps_{split}.jsonl")
        with open(out, "w") as f:
            for b in G.batches_by_seconds(range(len(items)), items, 200.0):
                x, mask = G.load_batch(ds, b, device)
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    logits, n = G.frame_logits(model, x, mask)
                g, _ = T.greedy(logits.float(), n.tolist())
                for k, i in enumerate(b):
                    f.write(json.dumps(row(items[i], [T.VOCAB[t] for t in g[k]]), ensure_ascii=False) + "\n")
        os.chmod(out, 0o600)
        print(f"{split}: {len(items)} clips -> {out}", flush=True)


@torch.no_grad()
def decode_pasketti(a, device):
    import eval_pasketti as E
    from transformers import Wav2Vec2Processor, WavLMForCTC
    proc = Wav2Vec2Processor.from_pretrained(E.MODEL_ID)
    model = WavLMForCTC.from_pretrained(E.MODEL_ID, torch_dtype=torch.float32).to(device).eval()
    unknown = collections.Counter()
    for split in SPLITS:
        items = load_test_items(split)
        order = sorted(range(len(items)), key=lambda i: items[i]["dur"])
        batches, cur, longest = [], [], 0.0
        for i in order:
            if cur and max(longest, items[i]["dur"]) * (len(cur) + 1) > 200:
                batches.append(cur)
                cur, longest = [], 0.0
            cur.append(i)
            longest = max(longest, items[i]["dur"])
        batches.append(cur)
        out = os.path.join(a.out, "test", f"hyps_{split}.jsonl")
        with open(out, "w") as f:
            for idx in batches:
                wavs = [sf.read(items[i]["path"], dtype="float32")[0] for i in idx]
                inp = proc(wavs, sampling_rate=16000, padding=True, return_tensors="pt").to(device)
                ids = model(**inp).logits.argmax(-1)
                n = model._get_feat_extract_output_lengths(inp["attention_mask"].sum(-1))
                ids[torch.arange(ids.shape[1], device=device) >= n[:, None]] = proc.tokenizer.pad_token_id
                for i, text in zip(idx, proc.batch_decode(ids.cpu())):
                    f.write(json.dumps(row(items[i], [T.VOCAB[t] for t in E.to_tokens(text, unknown)]),
                                       ensure_ascii=False) + "\n")
        os.chmod(out, 0o600)
        print(f"{split}: {len(items)} clips -> {out}", flush=True)
    print("unknown symbols (words dropped):", dict(unknown.most_common(20)))


def row(it, hyp):
    return {"path": it["path"], "clip_id": it["clip_id"], "child": it["child"], "corpus": it["corpus"],
            "group": it["group"], "age": it["age"], "greedy": hyp}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sft")
    ap.add_argument("--rl", default=None)
    ap.add_argument("--pasketti", action="store_true")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    os.umask(0o077)
    os.makedirs(os.path.join(a.out, "test"), exist_ok=True)
    device = torch.device("cuda")
    decode_pasketti(a, device) if a.pasketti else decode_ours(a, device)


if __name__ == "__main__":
    main()
