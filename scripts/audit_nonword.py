"""Label-only audit: which clips are not real-word speech (sound drills, babble, made-up forms)?

Runs on every manifest (phonetic and orthographic), every split (train, val, testA/B/C), using labels and
metadata only: no audio, no model outputs, no scores. So it does not "open" the test sets.

Flags per clip:
  marker          - CHAT non-word markers in the original transcript: xxx yyy www, @b @o @u @p @c
  mostly_nonwords - under 50% of the transcript's words are real words (MyST/OCSC words seen >= 3 times + CMUdict)
  acad_sound_item - ACAD protocol items whose transcripts are mostly non-words (R4 R6 R10 R12 R16 R20 R21 R30;
                    found from the data, to confirm against Bunton & Story)
  no_words        - a phonetic clip with IPA but no word transcript at all
Also reports clips already left out by existing manifest flags (untranscribed, empty_label, ...).

Output: private per-clip file (mode 600) and a numbers-only table on stdout.
    python -I scripts/audit_nonword.py --out <private.jsonl>
"""
import argparse
import collections
import glob
import json
import os
import re

DATA = "/projects/p32992/simron/data/child_asr"
CMUDICT = "/projects/p32576/simron/models/cmudict/cmudict.dict"
INFO_FLAGS = {"sex_fixed", "group_fixed"}
ACAD_SOUND = {4, 6, 10, 12, 16, 20, 21, 30}
MARK = re.compile(r"\b(xxx|yyy|www)\b|@[bopcu]\b")
WORD = re.compile(r"[a-z']+")


def child_split(kind, version):
    d = os.path.join(DATA, "splits", kind, version)
    out = {}
    for s in ("train", "val", "testA", "testB", "testC"):
        p = os.path.join(d, f"{s}.txt")
        if os.path.exists(p):
            for c in open(p).read().split():
                out[c] = s
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    vocab = collections.Counter()
    for c in ("MyST", "OCSC"):
        for l in open(f"{DATA}/manifests/orthographic/{c}.jsonl", encoding="utf-8"):
            vocab.update(WORD.findall((json.loads(l)["words"] or "").lower()))
    vocab = {w for w, n in vocab.items() if n >= 3}
    vocab |= {l.split()[0].split("(")[0].lower() for l in open(CMUDICT, encoding="utf-8")}
    sp = {"phonetic": child_split("phonetic", "v2"), "orthographic": child_split("orthographic", "v1")}

    table = collections.defaultdict(collections.Counter)
    os.umask(0o077)
    with open(a.out + ".tmp", "w") as fo:
        for p in sorted(glob.glob(f"{DATA}/manifests/*/*.jsonl")):
            kind = p.split("/")[-2]
            if kind == "midtrain":
                continue
            for l in open(p, encoding="utf-8"):
                r = json.loads(l)
                orig = r.get("words_original") or r.get("orthographic") or ""
                text = (r.get("words") or orig or "").lower()
                f = []
                if MARK.search(orig):
                    f.append("marker")
                w = [x for x in WORD.findall(MARK.sub(" ", text)) if x]
                if not w:
                    f.append("no_words")
                elif sum(x in vocab for x in w) / len(w) < 0.5:
                    f.append("mostly_nonwords")
                g = re.search(r"_R(\d+)", r.get("source_path") or "")
                if r["corpus"] == "ACAD" and g and int(g.group(1)) in ACAD_SOUND:
                    f.append("acad_sound_item")
                usable = not (set(r["flags"]) - INFO_FLAGS)
                splits = {k: sp[k].get(r["child_id"], "none") for k in sp}
                fo.write(json.dumps({"clip_id": r["clip_id"], "corpus": r["corpus"], "manifest": kind,
                                     "split_phonetic": splits["phonetic"], "split_orthographic": splits["orthographic"],
                                     "usable": usable, "flags": f}) + "\n")
                for view in ("phonetic", "orthographic"):
                    if view == "phonetic" and kind != "phonetic":
                        continue
                    s = splits[view]
                    t = table[(view, r["corpus"], s)]
                    t["all"] += 1
                    if not usable:
                        t["already_out"] += 1
                        continue
                    t["usable"] += 1
                    t["flagged"] += bool(set(f) - {"no_words"}) if view == "orthographic" else bool(set(f) - {"no_words"})
                    for x in f:
                        t[x] += 1
    os.replace(a.out + ".tmp", a.out)
    os.chmod(a.out, 0o600)
    for view in ("phonetic", "orthographic"):
        print(f"\n== {view} view (splits {'v2' if view == 'phonetic' else 'v1'})")
        print(f"{'corpus':16s} {'split':6s} {'clips':>7s} {'out':>6s} {'usable':>7s} {'flagged':>8s}  marker nonword acad  no_words")
        for k in sorted(k for k in table if k[0] == view):
            t = table[k]
            u = max(t["usable"], 1)
            print(f"{k[1]:16s} {k[2]:6s} {t['all']:7d} {t['already_out']:6d} {t['usable']:7d} {t['flagged']/u:8.3f}"
                  f"  {t['marker']/u:6.3f} {t['mostly_nonwords']/u:7.3f} {t['acad_sound_item']/u:5.3f} {t['no_words']/u:8.3f}")
        for s in ("train", "val", "testA", "testB", "testC"):
            u = sum(t["usable"] for k, t in table.items() if k[0] == view and k[2] == s)
            fl = sum(t["flagged"] for k, t in table.items() if k[0] == view and k[2] == s)
            if u:
                print(f"  {s}: {fl}/{u} usable clips flagged ({fl/u:.3f})")


if __name__ == "__main__":
    main()
