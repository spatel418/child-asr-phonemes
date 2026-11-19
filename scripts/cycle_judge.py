"""Cycle-consistency judge (after Hori et al. 2019, "Cycle-consistency training for end-to-end ASR").

A text-to-encoder model (TTE) maps a phone string to the frozen SFT model's encoder states (the last WavLM
layer, which the CTC head reads). Judge score of a guess y for clip x = distance between TTE(y, T) and the real
states of x (T = the clip's frame count, so the TTE never predicts length). Lower = the guess fits the audio better.
No audio is synthesized, so voice and age do not enter the comparison (why the TTS judge failed).

TTE: non-autoregressive. Phone encoder (transformer) -> frame decoder (transformer; frame queries cross-attend to
phones) with a soft diagonal prior on cross-attention (frame t/T near phone j/L). Loss = MSE + L1 on per-dimension
standardized states, valid frames only.

Data: SFT train children only. A fixed share of them (--holdout-frac, seeded) is held out of TTE training and used
only for the check. Val and test children are never read for training or checking.

  train:  python -I scripts/cycle_judge.py train --init RUNS/sft-... --out RUNS/cycle-tte-v1
  check:  python -I scripts/cycle_judge.py check --init RUNS/sft-... --out RUNS/cycle-tte-v1 --clips 3000

Check (pre-set rules in RESEARCH_LOG.md, 2026-11-19 cycle judge entry):
  - corrupted-label test: label vs near swap / far swap / deletion (same corruptions as the TTS judge check)
  - real-alternative test: label vs the SFT model's own top-8 beam guesses that differ from the label
  - reranking: PER of the judge's pick among the top-8 beam guesses vs greedy PER (and oracle-of-8 for scale)
  All by age band and SSD/typical, with child-level bootstrap CIs. Per-clip details: private file, mode 600.
"""
import argparse
import json
import math
import os
import random
import sys
import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from rapidfuzz.distance import Levenshtein

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import train_grpo as G  # noqa: E402
import train_sft as T  # noqa: E402
from audio_judge_check import corrupt  # noqa: E402  (same corruptions as the TTS judge check)
from nbest_ceiling import prefix_beam  # noqa: E402

ID2PH = {i: p for p, i in T.TOK.items()}


# ---------------------------------------------------------------- model

def sinus(pos, d):
    """pos [..., N] float -> [..., N, d] sinusoidal features."""
    i = torch.arange(d // 2, device=pos.device, dtype=torch.float32)
    f = torch.exp(-math.log(10000.0) * 2 * i / d)
    a = pos[..., None].float() * f
    return torch.cat([a.sin(), a.cos()], -1)


class TTE(nn.Module):
    def __init__(self, vocab, out_dim, d=384, heads=6, enc_layers=4, dec_layers=4, sigma=0.08):
        super().__init__()
        self.d, self.heads, self.sigma = d, heads, sigma
        self.emb = nn.Embedding(vocab, d)
        self.rel = nn.Linear(1, d)
        el = nn.TransformerEncoderLayer(d, heads, 4 * d, dropout=0.1, batch_first=True, norm_first=True)
        self.enc = nn.TransformerEncoder(el, enc_layers)
        dl = nn.TransformerDecoderLayer(d, heads, 4 * d, dropout=0.1, batch_first=True, norm_first=True)
        self.dec = nn.TransformerDecoder(dl, dec_layers)
        self.q = nn.Linear(1, d)
        self.out = nn.Sequential(nn.LayerNorm(d), nn.Linear(d, out_dim))

    def forward(self, ph, ph_len, n_frames):
        """ph [B, L] ids (0 = pad), ph_len [B], n_frames [B] -> [B, Tmax, out_dim]."""
        B, L = ph.shape
        Tm = int(n_frames.max())
        dev = ph.device
        jpos = torch.arange(L, device=dev)[None].expand(B, L)
        jrel = ((jpos + 0.5) / ph_len.clamp(min=1)[:, None]).float()               # phone center in [0, 1]
        h = self.emb(ph) + sinus(jpos, self.d) + self.rel(jrel[..., None])
        pad = jpos >= ph_len[:, None]
        h = self.enc(h, src_key_padding_mask=pad)
        tpos = torch.arange(Tm, device=dev)[None].expand(B, Tm)
        trel = ((tpos + 0.5) / n_frames[:, None]).float()
        q = sinus(tpos, self.d) + self.q(trel[..., None])
        prior = -((trel[:, :, None] - jrel[:, None, :]) ** 2) / (2 * self.sigma ** 2)   # [B, T, L]
        prior = prior.masked_fill(pad[:, None, :], float("-inf"))
        prior = prior.repeat_interleave(self.heads, 0)                                  # [B*heads, T, L]
        fpad = tpos >= n_frames[:, None]
        y = self.dec(q, h, memory_mask=prior, tgt_key_padding_mask=fpad, memory_key_padding_mask=None)
        return self.out(y)


def pad_phones(seqs, device):
    L = max(1, max(len(s) for s in seqs))
    ph = torch.zeros(len(seqs), L, dtype=torch.long)
    for k, s in enumerate(seqs):
        if len(s):
            ph[k, : len(s)] = torch.tensor(s)
    lens = torch.tensor([max(1, len(s)) for s in seqs])
    return ph.to(device), lens.to(device)


def frame_dist(pred, tgt, n):
    """Mean over valid frames of per-frame MSE (standardized units). pred/tgt [B, T, D] -> [B]."""
    m = G.frame_mask(n, pred.shape[1]).float()
    e = ((pred - tgt) ** 2).mean(-1)
    return (e * m).sum(1) / m.sum(1).clamp(min=1)


@torch.no_grad()
def encoder_states(sft, x, mask):
    base = sft.get_base_model() if hasattr(sft, "get_base_model") else sft
    with torch.autocast("cuda", dtype=torch.bfloat16):
        hid = base.wavlm(input_values=x, attention_mask=mask)[0]
    return hid.float(), base._get_feat_extract_output_lengths(mask.sum(-1))


# ---------------------------------------------------------------- data

def split_children(train, frac, seed):
    kids = sorted({it["child"] for it in train})
    rng = random.Random(seed)
    hold = set(rng.sample(kids, max(1, round(frac * len(kids)))))
    return hold


def age_band(m):
    if m is None:
        return "unk"
    a = m / 12
    return "2-4" if a < 5 else "5-7" if a < 8 else "8+"


# ---------------------------------------------------------------- train

def train(a, device):
    sft, _, _, _, sft_cfg, _ = G.load_sft(a.init, device)
    sft.eval()
    for p in sft.parameters():
        p.requires_grad_(False)
    items, _ = T.load_items(argparse.Namespace(**sft_cfg))
    tr = items["train"]
    hold = split_children(tr, a.holdout_frac, a.seed)
    fit = [i for i, it in enumerate(tr) if it["child"] not in hold]
    hid = [i for i, it in enumerate(tr) if it["child"] in hold]
    ds = T.Clips(tr)
    print(f"TTE train clips {len(fit)} ({len({tr[i]['child'] for i in fit})} children); "
          f"held-out {len(hid)} ({len(hold)} children)", flush=True)

    # per-dimension stats of the target states (first 200 batches)
    rng = random.Random(a.seed)
    sample = rng.sample(fit, min(len(fit), 6000))
    s1 = s2 = None
    cnt = 0
    for b in G.batches_by_seconds(sample, tr, a.batch_seconds)[:200]:
        x, mask = G.load_batch(ds, b, device)
        h, n = encoder_states(sft, x, mask)
        m = G.frame_mask(n, h.shape[1])
        v = h[m]
        s1 = v.sum(0) if s1 is None else s1 + v.sum(0)
        s2 = (v ** 2).sum(0) if s2 is None else s2 + (v ** 2).sum(0)
        cnt += v.shape[0]
    mu = s1 / cnt
    sd = (s2 / cnt - mu ** 2).clamp(min=1e-6).sqrt()

    tte = TTE(len(T.VOCAB), mu.numel(), d=a.d, enc_layers=a.layers, dec_layers=a.layers, sigma=a.sigma).to(device)
    opt = torch.optim.AdamW(tte.parameters(), lr=a.lr, weight_decay=0.01)
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: min(1.0, (s + 1) / a.warmup) * 0.5 * (1 + math.cos(math.pi * min(1.0, s / a.max_steps))))
    print(f"TTE params {sum(p.numel() for p in tte.parameters()) / 1e6:.1f} M", flush=True)
    val_ids = random.Random(a.seed + 1).sample(hid, min(len(hid), 2000))
    log = open(os.path.join(a.out, "train_log.jsonl"), "a")
    best, step, ep, t_end = float("inf"), 0, 0, time.time() + 60 * a.time_limit_min

    def evaluate():
        tte.eval()
        tot = num = 0.0
        with torch.no_grad():
            for b in G.batches_by_seconds(val_ids, tr, a.batch_seconds):
                x, mask = G.load_batch(ds, b, device)
                h, n = encoder_states(sft, x, mask)
                ph, pl = pad_phones([tr[i]["labels"] for i in b], device)
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    pred = tte(ph, pl, n)
                d = frame_dist(pred.float(), (h - mu) / sd, n)
                tot += float(d.sum())
                num += len(b)
        tte.train()
        return tot / max(num, 1)

    while step < a.max_steps and time.time() < t_end:
        order = fit[:]
        random.Random(a.seed + 100 + ep).shuffle(order)
        bs = G.batches_by_seconds(order, tr, a.batch_seconds)
        random.Random(a.seed + 200 + ep).shuffle(bs)
        for b in bs:
            x, mask = G.load_batch(ds, b, device)
            h, n = encoder_states(sft, x, mask)
            tgt = (h - mu) / sd
            ph, pl = pad_phones([tr[i]["labels"] for i in b], device)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                pred = tte(ph, pl, n)
            pred = pred.float()
            m = G.frame_mask(n, pred.shape[1]).float()[..., None]
            loss = (((pred - tgt) ** 2 + (pred - tgt).abs()) * m).sum() / (m.sum() * tgt.shape[-1])
            opt.zero_grad(set_to_none=True)
            loss.backward()
            gn = float(torch.nn.utils.clip_grad_norm_(tte.parameters(), 1.0))
            opt.step()
            sched.step()
            step += 1
            if step % 50 == 0:
                log.write(json.dumps({"step": step, "loss": float(loss), "grad_norm": gn,
                                      "lr": sched.get_last_lr()[0]}) + "\n")
                log.flush()
            if step % a.eval_every == 0 or step == a.max_steps:
                v = evaluate()
                rec = {"step": step, "heldout_dist": v, "best": min(best, v)}
                log.write(json.dumps(rec) + "\n")
                log.flush()
                print(json.dumps(rec), flush=True)
                if v < best:
                    best = v
                    torch.save({"tte": tte.state_dict(), "mu": mu.cpu(), "sd": sd.cpu(), "args": vars(a),
                                "step": step, "holdout_children_n": len(hold)}, os.path.join(a.out, "tte.pt"))
            if step >= a.max_steps or time.time() > t_end:
                break
        ep += 1
    print(f"done: step {step}, best held-out distance {best:.4f}", flush=True)


# ---------------------------------------------------------------- check

def boot_ci(rows, key, n=2000, seed=0):
    """Child-level bootstrap of the mean of rows[key] (rows: list of dicts with 'child')."""
    by = {}
    for r in rows:
        by.setdefault(r["child"], []).append(r[key])
    kids = list(by)
    if not kids:
        return float("nan"), float("nan"), float("nan")
    rng = np.random.default_rng(seed)
    stats = []
    for _ in range(n):
        pick = rng.choice(len(kids), len(kids), replace=True)
        v = [x for k in pick for x in by[kids[k]]]
        stats.append(np.mean(v))
    allv = [x for k in kids for x in by[k]]
    return float(np.mean(allv)), float(np.percentile(stats, 2.5)), float(np.percentile(stats, 97.5))


@torch.no_grad()
def check(a, device):
    ck = torch.load(os.path.join(a.out, "tte.pt"), map_location="cpu", weights_only=False)
    ta = argparse.Namespace(**ck["args"])
    sft, _, _, _, sft_cfg, _ = G.load_sft(a.init, device)
    sft.eval()
    items, _ = T.load_items(argparse.Namespace(**sft_cfg))
    tr = items["train"]
    hold = split_children(tr, ta.holdout_frac, ta.seed)
    assert len(hold) == ck["holdout_children_n"]
    mu, sd = ck["mu"].to(device), ck["sd"].to(device)
    tte = TTE(len(T.VOCAB), mu.numel(), d=ta.d, enc_layers=ta.layers, dec_layers=ta.layers, sigma=ta.sigma).to(device)
    tte.load_state_dict(ck["tte"])
    tte.eval()
    # stratified sample of held-out clips: round-robin over (age band, group) cells
    cells = {}
    for i, it in enumerate(tr):
        if it["child"] in hold and it["labels"]:
            cells.setdefault((age_band(it["age"]), it["group"]), []).append(i)
    rng = random.Random(a.seed)
    for v in cells.values():
        rng.shuffle(v)
    ids, k = [], 0
    while len(ids) < a.clips and any(k < len(v) for v in cells.values()):
        for v in cells.values():
            if k < len(v) and len(ids) < a.clips:
                ids.append(v[k])
        k += 1
    ds = T.Clips(tr)
    rows, rerank = [], []
    for b in G.batches_by_seconds(ids, tr, 100.0):
        x, mask = G.load_batch(ds, b, device)
        h, n = encoder_states(sft, x, mask)
        tgt = (h - mu) / sd
        base = sft.get_base_model() if hasattr(sft, "get_base_model") else sft
        with torch.autocast("cuda", dtype=torch.bfloat16):
            logits = base.lm_head(h.to(torch.bfloat16)).float()
        g, _ = T.greedy(logits, n.tolist())
        lp = torch.log_softmax(logits, -1).cpu().numpy()
        for kk, i in enumerate(b):
            it = tr[i]
            lab = list(it["labels"])
            cands = {"label": lab}
            cor = corrupt([[ID2PH[p] for p in lab]], rng)
            if cor is not None:
                for name in ("near", "far", "del"):
                    cands[name] = [T.TOK[p] for w in cor[0][name] for p in w]
            beam = [hh for hh, _ in prefix_beam(lp[kk, : int(n[kk])], beam=16)][:8]
            alts = [hh for hh in beam if hh != lab]
            for j, hh in enumerate(alts):
                cands[f"alt{j}"] = hh
            names = list(cands)
            seqs = [cands[nm] for nm in names]
            ph, pl = pad_phones(seqs, device)
            nn_ = n[kk: kk + 1].expand(len(seqs))
            with torch.autocast("cuda", dtype=torch.bfloat16):
                pred = tte(ph, pl, nn_)
            d = frame_dist(pred.float(), tgt[kk: kk + 1].expand(len(seqs), -1, -1)[:, : pred.shape[1]], nn_)
            d = dict(zip(names, d.tolist()))
            base_row = {"child": it["child"], "band": age_band(it["age"]), "group": it["group"], "corpus": it["corpus"]}
            for nm in ("near", "far", "del"):
                if nm in d:
                    rows.append({**base_row, "test": nm, "win": float(d["label"] < d[nm])})
            for j in range(len(alts)):
                rows.append({**base_row, "test": "alt", "win": float(d["label"] < d[f"alt{j}"]),
                             "alt_rank": j, "alt_per": Levenshtein.distance(lab, alts[j]) / max(len(lab), 1)})
            # reranking among the top-8 beam guesses (label not included)
            if beam:
                bd = [d[f"alt{alts.index(hh)}"] if hh != lab else d["label"] for hh in beam]
                pick = beam[int(np.argmin(bd))]
                e = [Levenshtein.distance(lab, hh) for hh in beam]
                rerank.append({**base_row, "ref_n": len(lab), "greedy": Levenshtein.distance(lab, g[kk]),
                               "beam1": e[0], "judge": Levenshtein.distance(lab, pick), "oracle8": min(e)})
    out = {"init": a.init, "tte_step": ck["step"], "clips": len(ids), "holdout_children": len(hold), "tests": {}}

    def summarize(sel):
        res = {}
        for test in ("near", "far", "del", "alt"):
            rs = [r for r in sel if r["test"] == test]
            m, lo, hi = boot_ci(rs, "win")
            res[test] = {"win": m, "ci": [lo, hi], "pairs": len(rs), "children": len({r["child"] for r in rs})}
        cor = [r for r in sel if r["test"] in ("near", "far", "del")]
        res["corrupt_all"] = {"win": float(np.mean([r["win"] for r in cor])) if cor else float("nan"), "pairs": len(cor)}
        return res

    out["tests"]["all"] = summarize(rows)
    for band in ("2-4", "5-7", "8+", "unk"):
        for grp in ("SSD", "typical"):
            sel = [r for r in rows if r["band"] == band and r["group"] == grp]
            if sel:
                out["tests"][f"{band}_{grp}"] = summarize(sel)
    # reranking: pooled PER, judge - greedy with child bootstrap
    def pooled(rs, key):
        return sum(r[key] for r in rs) / max(sum(r["ref_n"] for r in rs), 1)
    for r in rerank:
        r["diff"] = (r["judge"] - r["greedy"]) / max(r["ref_n"], 1)
    by = {}
    for r in rerank:
        by.setdefault(r["child"], []).append(r)
    kids = list(by)
    bs = []
    brng = np.random.default_rng(0)
    for _ in range(2000):
        pick = [x for k in brng.choice(len(kids), len(kids), replace=True) for x in by[kids[k]]]
        bs.append(pooled(pick, "judge") - pooled(pick, "greedy"))
    out["rerank"] = {k: pooled(rerank, k) for k in ("greedy", "beam1", "judge", "oracle8")}
    out["rerank"]["judge_minus_greedy_ci"] = [float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))]
    json.dump(out, open(os.path.join(a.out, "check.json"), "w"), indent=1)
    priv = os.path.join(a.out, "check_rows.jsonl")
    with open(priv, "w") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")
    os.chmod(priv, 0o600)
    print(json.dumps(out, indent=1), flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=["train", "check"])
    ap.add_argument("--init", required=True, help="SFT run dir (frozen; its encoder states are the target)")
    ap.add_argument("--out", required=True)
    ap.add_argument("--holdout-frac", type=float, default=0.1, help="share of SFT train children held out for the check")
    ap.add_argument("--d", type=int, default=384)
    ap.add_argument("--layers", type=int, default=4)
    ap.add_argument("--sigma", type=float, default=0.08, help="width of the diagonal cross-attention prior")
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--warmup", type=int, default=1000)
    ap.add_argument("--max-steps", type=int, default=15000)
    ap.add_argument("--batch-seconds", type=float, default=200.0)
    ap.add_argument("--eval-every", type=int, default=1000)
    ap.add_argument("--time-limit-min", type=float, default=400)
    ap.add_argument("--clips", type=int, default=3000, help="check: held-out clips (stratified by age band x group)")
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.manual_seed(a.seed)
    if a.mode == "train":
        json.dump(vars(a), open(os.path.join(a.out, "config.json"), "w"), indent=1)
        train(a, device)
    else:
        check(a, device)


if __name__ == "__main__":
    main()
