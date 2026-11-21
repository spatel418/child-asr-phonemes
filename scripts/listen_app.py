"""Listening page: hear sampled clips and write what you notice. Runs on Quest; nothing is uploaded.

1) Draw a sample (train + val only, so test sets stay closed; random per corpus):
     python -I scripts/listen_app.py sample --out-dir <private dir> --per-corpus 10 --exclude-children <sealed list>
2) Serve it on this machine only (127.0.0.1, secret token in the URL), then open it through VS Code port forwarding:
     python -I scripts/listen_app.py serve --out-dir <private dir> [--port 8765]

Per clip: free-text note (main input) + optional quick tags. Notes go to <out-dir>/notes.jsonl (mode 600), one line
per save; the latest line per clip wins. Model outputs are hidden unless you click "show model".
"""
import argparse
import glob
import html
import http.server
import json
import os
import random
import secrets
import urllib.parse

DATA = "/projects/p32992/simron/data/child_asr"
INFO_FLAGS = {"sex_fixed", "group_fixed"}
TAGS = ["adult voice", "other child", "static / hiss", "other noise (door, toy...)", "sounds, not words",
        "label wrong", "cut off / bad timing", "can't hear the child", "OK - no issue"]


def child_split(kind, version):
    out = {}
    for s in ("train", "val", "testA", "testB", "testC"):
        p = os.path.join(DATA, "splits", kind, version, f"{s}.txt")
        if os.path.exists(p):
            for c in open(p).read().split():
                out[c] = s
    return out


def sample(a):
    os.umask(0o077)
    os.makedirs(a.out_dir, exist_ok=True)
    paths = {}
    for p in glob.glob(f"{DATA}/processed/index/*.jsonl"):
        for l in open(p):
            r = json.loads(l)
            if r.get("plain_path"):
                paths[r["clip_id"]] = r["plain_path"]
    sp = {"phonetic": child_split("phonetic", "v2"), "orthographic": child_split("orthographic", "v1")}
    sealed = set(open(a.exclude_children).read().split())   # sealed children: never listened to here
    pools = {}
    for p in sorted(glob.glob(f"{DATA}/manifests/*/*.jsonl")):
        kind = p.split("/")[-2]
        if kind == "midtrain":
            continue
        for l in open(p, encoding="utf-8"):
            r = json.loads(l)
            s = sp[kind].get(r["child_id"])
            if s not in ("train", "val") or r["child_id"] in sealed or set(r["flags"]) - INFO_FLAGS:
                continue
            if r["clip_id"] not in paths or not (0.8 <= (r["duration"] or 0) <= 15):
                continue
            pools.setdefault(r["corpus"], []).append({
                "clip_id": r["clip_id"], "corpus": r["corpus"], "split": s, "group": r.get("group"),
                "age_months": r.get("age_months"), "task": r.get("task"), "sec": round(r["duration"], 1),
                "words": r.get("words") or r.get("orthographic") or "", "ipa": r.get("ipa_normalized") or "",
                "path": paths[r["clip_id"]]})
    rng = random.Random(a.seed)
    items = []
    for c in sorted(pools):
        items += rng.sample(pools[c], min(a.per_corpus, len(pools[c])))
    rng.shuffle(items)   # mixed order, so corpora don't come in blocks
    for i, it in enumerate(items):
        it["n"] = i
    out = os.path.join(a.out_dir, "sample.jsonl")
    with open(out, "w", encoding="utf-8") as f:
        for it in items:
            f.write(json.dumps(it, ensure_ascii=False) + "\n")
    os.chmod(out, 0o600)
    print(f"{len(items)} clips from {len(pools)} corpora -> {out}")


PAGE = """<!doctype html><html><head><meta charset="utf-8"><title>Listening</title>
<style>
body{font-family:system-ui,sans-serif;max-width:860px;margin:24px auto;padding:0 16px;background:#fafafa;color:#222}
.meta{color:#555;font-size:14px} .lab{background:#fff;border:1px solid #ddd;border-radius:6px;padding:10px;margin:10px 0;font-size:17px}
.ipa{font-family:'DejaVu Sans Mono',monospace} textarea{width:100%;height:90px;font-size:15px}
.tag{display:inline-block;margin:3px;padding:5px 9px;border:1px solid #888;border-radius:14px;cursor:pointer;font-size:14px;user-select:none}
.tag.on{background:#2b6cb0;color:#fff;border-color:#2b6cb0} button{font-size:15px;padding:6px 14px;margin-right:6px}
#model{display:none;color:#444} .bar{height:6px;background:#ddd;border-radius:3px} .bar>div{height:6px;background:#2b6cb0;border-radius:3px}
</style></head><body>
<div class="bar"><div id="prog"></div></div>
<h3 id="head"></h3><div class="meta" id="meta"></div>
<audio id="aud" controls style="width:100%;margin-top:10px"></audio>
<div class="lab"><div><b>Human words:</b> <span id="w"></span></div><div class="ipa"><b>Human phones:</b> <span id="p"></span></div>
<div class="ipa" id="model"><b>Model phones:</b> <span id="m"></span></div>
<button id="mb" onclick="document.getElementById('model').style.display='block'" style="display:none;margin-top:6px">Show model output</button></div>
<div id="tags"></div>
<p><textarea id="note" placeholder="What do you hear? Anything odd about the audio or the label? (Ctrl+Enter = save and next)"></textarea></p>
<button onclick="go(-1)">&larr; Back</button><button onclick="save(1)"><b>Save &amp; next</b></button>
<button onclick="next0()">Next unrated</button> <span id="st" class="meta"></span>
<p class="meta">Space (outside the text box) = play/pause. Notes save to a private file on Quest.</p>
<script>
const T=new URLSearchParams(location.search).get('t'), TAGS=__TAGS__;
let items=[],notes={},i=0;
async function load(){items=await (await fetch('api/items?t='+T)).json();notes=await (await fetch('api/notes?t='+T)).json();next0();}
function next0(){let k=items.findIndex(x=>!(x.n in notes));show(k<0?0:k);}
function show(k){i=Math.max(0,Math.min(items.length-1,k));const x=items[i],nt=notes[x.n]||{};
 document.getElementById('head').textContent=`Clip ${i+1} of ${items.length}`;
 document.getElementById('meta').textContent=`${x.corpus} | ${x.split} | group: ${x.group} | age: ${x.age_months??'?'} months | task: ${x.task} | ${x.sec} s`;
 document.getElementById('w').textContent=x.words||'(none)';document.getElementById('p').textContent=x.ipa||'(none)';
 document.getElementById('model').style.display='none';document.getElementById('m').textContent=x.model||'';
 document.getElementById('mb').style.display=x.model?'inline-block':'none';
 if(x.band)document.getElementById('meta').textContent+=` | ${x.band}`;
 const a=document.getElementById('aud');a.src='audio/'+x.n+'?t='+T;a.play().catch(()=>{});
 document.getElementById('note').value=nt.note||'';
 document.getElementById('tags').innerHTML=TAGS.map(t=>`<span class="tag ${(nt.tags||[]).includes(t)?'on':''}" onclick="this.classList.toggle('on')">${t}</span>`).join('');
 const done=Object.keys(notes).length;document.getElementById('prog').style.width=(100*done/items.length)+'%';
 document.getElementById('st').textContent=`${done} rated`;}
async function save(step){const x=items[i];const tags=[...document.querySelectorAll('.tag.on')].map(e=>e.textContent);
 const body={n:x.n,clip_id:x.clip_id,note:document.getElementById('note').value,tags};
 const r=await fetch('api/note?t='+T,{method:'POST',body:JSON.stringify(body)});
 if(r.ok){notes[x.n]=body;show(i+step);}else{document.getElementById('st').textContent='SAVE FAILED';}}
function go(s){show(i+s);}
document.addEventListener('keydown',e=>{if(e.ctrlKey&&e.key==='Enter'){save(1);e.preventDefault();}
 else if(e.key===' '&&e.target.tagName!=='TEXTAREA'){const a=document.getElementById('aud');a.paused?a.play():a.pause();e.preventDefault();}});
load();
</script></body></html>"""


def serve(a):
    items = [json.loads(l) for l in open(os.path.join(a.out_dir, "sample.jsonl"), encoding="utf-8")]
    notes_path = os.path.join(a.out_dir, "notes.jsonl")
    token = secrets.token_urlsafe(16)
    tags_file = os.path.join(a.out_dir, "tags.json")   # optional per-session tag list
    tags = json.load(open(tags_file)) if os.path.exists(tags_file) else TAGS
    page = PAGE.replace("__TAGS__", json.dumps(tags))
    public = [{k: v for k, v in it.items() if k != "path"} for it in items]

    def latest():
        out = {}
        if os.path.exists(notes_path):
            for l in open(notes_path, encoding="utf-8"):
                r = json.loads(l)
                out[r["n"]] = r
        return out

    class H(http.server.BaseHTTPRequestHandler):
        def log_message(self, *args):   # no request logging (URLs carry the token)
            pass

        def ok(self):
            q = urllib.parse.parse_qs(urllib.parse.urlparse(self.path).query)
            if q.get("t", [""])[0] != token:
                self.send_error(403)
                return False
            return True

        def send(self, body, ctype):
            b = body if isinstance(body, bytes) else body.encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", ctype)
            self.send_header("Content-Length", str(len(b)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(b)

        def do_GET(self):
            if not self.ok():
                return
            p = urllib.parse.urlparse(self.path).path
            if p in ("/", "/index.html"):
                self.send(page, "text/html; charset=utf-8")
            elif p == "/api/items":
                self.send(json.dumps(public, ensure_ascii=False), "application/json")
            elif p == "/api/notes":
                self.send(json.dumps(latest(), ensure_ascii=False), "application/json")
            elif p.startswith("/audio/"):
                it = items[int(p.split("/")[-1])]
                ext = os.path.splitext(it["path"])[1].lower()
                self.send(open(it["path"], "rb").read(), "audio/flac" if ext == ".flac" else "audio/wav")
            else:
                self.send_error(404)

        def do_POST(self):
            if not self.ok():
                return
            if urllib.parse.urlparse(self.path).path != "/api/note":
                self.send_error(404)
                return
            r = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            rec = {"n": int(r["n"]), "clip_id": str(r["clip_id"]), "note": str(r.get("note", ""))[:5000],
                   "tags": [t for t in r.get("tags", []) if t in tags]}
            os.umask(0o077)
            with open(notes_path, "a", encoding="utf-8") as f:
                f.write(json.dumps(rec, ensure_ascii=False) + "\n")
            os.chmod(notes_path, 0o600)
            self.send("{}", "application/json")

    srv = http.server.ThreadingHTTPServer(("127.0.0.1", a.port), H)
    print(f"Serving {len(items)} clips on this machine only.\nForward port {a.port} in VS Code, then open:\n"
          f"  http://localhost:{a.port}/?t={token}\n(Ctrl+C to stop; notes are saved as you go.)", flush=True)
    srv.serve_forever()


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("sample")
    s.add_argument("--out-dir", required=True)
    s.add_argument("--per-corpus", type=int, default=10)
    s.add_argument("--seed", type=int, default=20261120)
    s.add_argument("--exclude-children", required=True, help="file of child IDs to leave out (the sealed list; path in CLAUDE.local.md)")
    v = sub.add_parser("serve")
    v.add_argument("--out-dir", required=True)
    v.add_argument("--port", type=int, default=8765)
    a = ap.parse_args()
    sample(a) if a.cmd == "sample" else serve(a)


if __name__ == "__main__":
    main()
