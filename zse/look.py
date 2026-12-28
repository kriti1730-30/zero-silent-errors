"""Receipts beside their labels, with a box to write what is really printed. Runs on your own computer, nothing is uploaded.

python -m zse.look data/look/gstins.json

Every answer is saved at once in labels/indian_fixes.jsonl. The last answer for a value counts, and receiptbench.py uses it instead of the label.
"""
import argparse
import html
import json
import urllib.parse
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

from .checks import EITHER, day, gstin_like, gstin_ok, letters, money, norm

SAVED = Path("labels/indian_fixes.jsonl")
CSS = """*{box-sizing:border-box}body{margin:0;font:16px/1.5 system-ui,'Segoe UI',sans-serif;color:#1b1b1b;background:#f4f4f1}
header{max-width:1240px;margin:0 auto;padding:26px 20px 4px}h1{font-size:24px;line-height:1.25;margin:0 0 8px;text-wrap:balance}p{margin:0 0 8px;max-width:68ch}
article{max-width:1240px;margin:18px auto;background:#fff;border:1px solid #dcdcd6;border-radius:10px;display:grid;grid-template-columns:minmax(0,1.5fr) minmax(0,1fr);scroll-margin-top:10px}
.pic{height:82vh;overflow:auto;background:#e4e4de;border-radius:10px 0 0 10px;cursor:zoom-in;position:sticky;top:8px}.pic.big{cursor:zoom-out}.pic img{display:block;width:100%;height:auto}
.lab{padding:16px 20px}h2{font-size:18px;margin:0;overflow-wrap:anywhere}.name{color:#5c5c57;font-size:14px;margin:0 0 10px;overflow-wrap:anywhere}
.row{border-top:1px solid #e6e6e0;padding:12px 0}.k{font-size:14px;color:#5c5c57}.v{font:600 17px/1.4 ui-monospace,Consolas,monospace;overflow-wrap:anywhere}.v.none{font-family:inherit}
label{display:block;font-size:14px;margin:8px 0 3px}input{width:100%;font:17px/1.3 ui-monospace,Consolas,monospace;padding:9px 10px;border:1px solid #8b8b84;border-radius:8px;background:#fff;color:#1b1b1b}
input:focus-visible,button:focus-visible{outline:3px solid #1f6fd1;outline-offset:1px}.r{display:flex;gap:8px;flex-wrap:wrap;margin-top:8px}
button{font:inherit;font-size:15px;min-height:40px;padding:6px 12px;border:1px solid #8b8b84;border-radius:8px;background:#fff;color:#1b1b1b;cursor:pointer}button:hover{background:#f0f0ec}
button[aria-pressed=true]{background:#1f5fae;border-color:#1f5fae;color:#fff}.n{font-size:14px;min-height:1.5em;margin-top:6px}.n.good{color:#1c6b2a}.n.bad{color:#a3231c}
footer{position:sticky;bottom:0;background:#1b1b1b;color:#fff;padding:11px 20px;text-align:center;font-size:16px}
@media(max-width:760px){article{grid-template-columns:minmax(0,1fr);margin:12px 8px}.pic{height:46vh;top:0;z-index:1;border-radius:10px 10px 0 0;border-bottom:1px solid #dcdcd6}.lab{padding:12px 14px}header{padding:18px 14px 2px}}"""
ZOOM = """document.querySelectorAll('.pic').forEach(p=>p.onclick=e=>{const m=p.firstElementChild,q=m.getBoundingClientRect(),x=(e.clientX-q.left)/q.width,y=(e.clientY-q.top)/q.height,big=p.classList.toggle('big');
m.style.width=big?Math.max(m.naturalWidth,p.clientWidth*2.6)+'px':'100%';const w=p.getBoundingClientRect();p.scrollLeft=x*m.offsetWidth-(e.clientX-w.left);p.scrollTop=y*m.offsetHeight-(e.clientY-w.top)});"""
JS = """const box=[...document.querySelectorAll('.row')],bar=document.getElementById('bar');
const count=()=>{const n=box.filter(r=>r.dataset.how).length;bar.textContent=n==box.length?`All ${n} answered and saved. Tell me in the chat that you are done.`:`${n} of ${box.length} answered, saved on your computer`};
function show(r,a){r.dataset.how=a.how||'';r.querySelectorAll('button').forEach(b=>b.setAttribute('aria-pressed',b.dataset.how===a.how));const n=r.querySelector('.n');n.textContent=a.note||'';n.className='n '+(a.fits===true?'good':a.fits===false?'bad':'');count()}
async function save(r,how,value){const n=r.querySelector('.n'),turn=r.turn=(r.turn||0)+1;try{const a=await(await fetch('/save',{method:'POST',body:JSON.stringify({card:+r.dataset.card,field:r.dataset.field,how,value})})).json();if(r.turn===turn)show(r,a)}catch(e){if(r.turn!==turn)return;n.textContent='Not saved yet. Trying again every three seconds. If this stays, say so in the chat.';n.className='n bad';setTimeout(()=>{if(r.turn===turn)save(r,how,value)},3000)}}
box.forEach(r=>{const i=r.querySelector('input');let t;i.oninput=()=>{clearTimeout(t);t=setTimeout(()=>save(r,i.value.trim()?'typed':'',i.value.trim()),350)};
i.onkeydown=e=>{if(e.key==='Enter'){const a=[...document.querySelectorAll('input')],x=a[a.indexOf(i)+1];if(x){x.focus({preventScroll:true});x.closest('article').scrollIntoView({block:'start'})}}};
r.querySelectorAll('button').forEach(b=>b.onclick=()=>{i.value='';save(r,b.dataset.how,'')});show(r,JSON.parse(r.dataset.was))});
document.querySelectorAll('.all').forEach(b=>b.onclick=async()=>{const a=b.closest('article');for(const r of a.querySelectorAll('.row'))if(!r.dataset.how)await save(r,'right','');a.nextElementSibling?.scrollIntoView({block:'start'})});
""" + ZOOM + "count()"


def answers():
    out = {}
    if SAVED.exists():
        for line in open(SAVED, encoding="utf-8"):
            r = json.loads(line)
            out[(r["name"], r["field"])] = r
    return out


ALIKE = "Look once more at signs that look alike: I and 1, O and 0, S and 5, B and 8, Z and 2, G and 6."


def verdict(field, a, label=""):
    """What to say under the box. A GSTIN is tested with its own check digit, also when the label is said to be right."""
    how, g = a.get("how"), letters(a.get("value", ""))
    if how == "right" and field == "tax_no" and gstin_like(label) and not gstin_ok(norm("gstin", label)):
        return {**a, "note": f"Saved: the label is right. But its check digit does not fit, and on a printed GSTIN it nearly always does. {ALIKE}", "fits": False}
    if how == "typed" and field == "tax_no":
        if gstin_like(g) and gstin_ok(norm("gstin", g)):
            return {**a, "note": "Saved. The check digit fits.", "fits": True}
        return {**a, "note": f"Saved. This has {len(g)} characters, a GSTIN has 15." if len(g) != 15 else f"Saved. The check digit does not fit. {ALIKE} If this really is what is printed, leave it.", "fits": False}
    if how == "typed" and field.endswith("date") and not day(a["value"], EITHER):
        return {**a, "note": "Saved, but this is not a full date yet. It needs a day, a month and a year.", "fits": False}
    if how == "typed" and field == "total" and money(a["value"]) is None:
        return {**a, "note": "Saved, but this is not an amount.", "fits": False}
    return {**a, "note": {"typed": "Saved.", "right": "Saved: the label is right.", "absent": "Saved: not on the receipt.", "unreadable": "Saved: cannot be read."}.get(how, "")}


def page(d):
    e, was, out, i = html.escape, answers(), [], 0
    for c, card in enumerate(d["cards"]):
        rows = ""
        for f in card["rows"]:
            a, i = was.get((card["names"][0], f["field"]), {}), i + 1
            typed = a.get("value", "") if a.get("how") == "typed" else ""
            rows += (f'<div class="row" data-card="{c}" data-field="{e(f["field"])}" data-was="{e(json.dumps(verdict(f["field"], a, f["label"] or "")))}"><div class="k">{e(f["name"])}, as labelled</div>'
                     f'<div class="v{"" if f["label"] else " none"}">{e(f["label"] or f.get("empty", "not on the receipt"))}</div>'
                     f'<label for="i{i}">If that is wrong, write what is printed</label><input id="i{i}" value="{e(typed)}" autocomplete="off" spellcheck="false">'
                     f'<div class="r"><button type="button" data-how="right">Label is right</button><button type="button" data-how="absent">Not on the receipt</button>'
                     f'<button type="button" data-how="unreadable">Cannot read it</button></div><div class="n" role="status"></div></div>')
        if len(card["rows"]) > 1:
            rows = '<div class="r"><button type="button" class="all">All labels here are right</button></div><p class="name">Or go through them one by one. What you have already answered stays.</p>' + rows
        out.append(f'<article><div class="pic"><img src="/img/{c}" alt="Receipt {c + 1}" loading="lazy"></div><div class="lab"><h2>{c + 1}. {e(card["title"])}</h2><p class="name">{e(", ".join(card["names"]))}</p>{rows}</div></article>')
    return (f'<!doctype html><html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>{e(d["title"])}</title><style>{CSS}</style>'
            f'<header><h1>{e(d["title"])}</h1>{"".join(f"<p>{e(p)}</p>" for p in d["intro"])}</header><main>{"".join(out)}</main><footer id="bar" role="status"></footer><script>{JS}</script></html>')


def serve(listing, port):
    listing = Path(listing)

    class H(BaseHTTPRequestHandler):
        def log_message(self, *a):
            pass

        def send(self, body, kind):
            self.send_response(200)
            self.send_header("Content-Type", kind)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self):
            d, path = json.loads(listing.read_text(encoding="utf-8")), urllib.parse.urlparse(self.path).path
            if path == "/":
                self.send(page(d).encode(), "text/html; charset=utf-8")
            elif path.startswith("/img/") and path[5:].isdigit() and int(path[5:]) < len(d["cards"]):
                raw = (listing.parent / d["cards"][int(path[5:])]["picture"]).read_bytes()
                self.send(raw, "image/png" if raw[:4] == b"\x89PNG" else "image/jpeg")
            else:
                self.send_error(404)

        def do_POST(self):
            d = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            card = json.loads(listing.read_text(encoding="utf-8"))["cards"][d["card"]]
            a = {"how": d["how"], "value": d["value"]}
            SAVED.parent.mkdir(exist_ok=True)
            with open(SAVED, "a", encoding="utf-8") as fh:
                for n in card["names"]:
                    fh.write(json.dumps({"name": n, "field": d["field"], **a}, ensure_ascii=False) + "\n")
            label = next(f["label"] or "" for f in card["rows"] if f["field"] == d["field"])
            self.send(json.dumps(verdict(d["field"], a, label), ensure_ascii=False).encode(), "application/json")
    return ThreadingHTTPServer(("127.0.0.1", port), H)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("list")
    ap.add_argument("--port", type=int, default=8766)
    a = ap.parse_args()
    print(f"http://127.0.0.1:{a.port}", flush=True)
    serve(a.list, a.port).serve_forever()
