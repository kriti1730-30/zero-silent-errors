"""Hand labelling in the browser, on your own computer. Nothing is uploaded.

python -m zse.label --photos indian_photos            type what is printed on each real bill
python -m zse.label --photos indian_photos --second 20    label 20 of them again without seeing the first answer
python -m zse.label --audit                           judge every place where Patram and a label differ, blind
"""
import argparse
import hashlib
import io
import json
import random
import threading
import urllib.parse
import webbrowser
from difflib import SequenceMatcher
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

from PIL import Image, ImageOps

from .checks import blank, right, rule_states
from .data import ROUNDING, SCHEMAS, habits, load
from .witness import places

STEPS = (1, 1.25, 1.5, 2)  # how many times as many values as now a method would have to accept to let this one through
DECIDES = 1.5

PAGE = r"""<!doctype html><meta charset=utf-8><title>Bills</title><style>
*{box-sizing:border-box}body{margin:0;font:15px/1.45 system-ui,Segoe UI,sans-serif;color:#191919;display:grid;grid-template-columns:1fr 380px;height:100vh}
#v{overflow:auto;background:#d9d9d6;cursor:grab;position:relative}#v.hide{cursor:crosshair}#s{position:relative;transform-origin:0 0}#s img{display:block}
.b{position:absolute;background:#000}.w{position:absolute;outline:3px solid #f08a00;outline-offset:3px;pointer-events:none}#f{padding:18px 20px;overflow:auto;border-left:1px solid #ddd}h1{font-size:17px;margin:0 0 2px}small{color:#666}
label{display:block;margin:12px 0 0;font-weight:600}label small{font-weight:400;display:block}input[type=text]{width:100%;font:16px/1.3 ui-monospace,Consolas,monospace;padding:7px 9px;border:1px solid #bbb;border-radius:6px}
input[type=text]:focus{outline:2px solid #257de0;border-color:#257de0}.n{font-weight:400;font-size:13px;color:#444;margin-top:3px;display:inline-block}
button{font:inherit;padding:8px 13px;border:1px solid #bbb;border-radius:6px;background:#fff;cursor:pointer}button.p{background:#257de0;border-color:#257de0;color:#fff}button.on{background:#191919;color:#fff}
.r{display:flex;gap:8px;flex-wrap:wrap;margin:12px 0}.ok{color:#007a14}.no{color:#c22f30}#m{min-height:1.4em;margin-top:8px}.c{display:block;width:100%;text-align:left;margin:8px 0;font:17px ui-monospace,Consolas,monospace;white-space:normal}.c u{text-decoration:none;background:#ffd9a0}</style>
<div id=v><div id=s></div></div><div id=f></div><script>
let it,z=1,rot=0,hide=false,boxes=[],drag=null;const v=document.getElementById('v'),s=document.getElementById('s'),f=document.getElementById('f');
const esc=t=>String(t??'').replace(/[&<>"]/g,c=>({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;'}[c]));
function draw(){const q=rot%2,W=it.w,H=it.h;s.innerHTML=`<img draggable=false src="/img?k=${encodeURIComponent(it.key)}&t=${rot}" width=${(q?H:W)*z} height=${(q?W:H)*z}>`+[...boxes.map(b=>[b,'b']),...(it.frames||[]).map(b=>[b,'w'])].map(([b,c])=>{const[r0,r1,r2,r3]=turn(b,rot);const w=(q?H:W)*z,h=(q?W:H)*z;return`<div class=${c} style="left:${r0*w}px;top:${r1*h}px;width:${(r2-r0)*w}px;height:${(r3-r1)*h}px"></div>`}).join('')}
function turn(b,k){let[a,c,d,e]=b;for(let i=0;i<k;i++)[a,c,d,e]=[1-e,a,1-c,d];return[a,c,d,e]}
function back(b,k){return turn(b,(4-k)%4)}
v.onwheel=e=>{if(!e.ctrlKey&&!e.altKey&&!hide&&Math.abs(e.deltaY)<4)return;e.preventDefault();const r=v.getBoundingClientRect(),x=e.clientX-r.left+v.scrollLeft,y=e.clientY-r.top+v.scrollTop,k=e.deltaY<0?1.15:1/1.15;z=Math.min(Math.max(z*k,.1),6);draw();v.scrollLeft=x*k-(e.clientX-r.left);v.scrollTop=y*k-(e.clientY-r.top)};
v.onpointerdown=e=>{const r=s.firstChild.getBoundingClientRect();drag={x:e.clientX,y:e.clientY,l:v.scrollLeft,t:v.scrollTop,r};v.setPointerCapture(e.pointerId)};
v.onpointermove=e=>{if(!drag||hide)return;v.scrollLeft=drag.l-(e.clientX-drag.x);v.scrollTop=drag.t-(e.clientY-drag.y)};
v.onpointerup=e=>{if(drag&&hide){const r=drag.r,X=[drag.x,e.clientX].map(x=>Math.min(Math.max((x-r.left)/r.width,0),1)).sort((a,b)=>a-b),Y=[drag.y,e.clientY].map(y=>Math.min(Math.max((y-r.top)/r.height,0),1)).sort((a,b)=>a-b);if(X[1]-X[0]>.004)boxes.push(back([X[0],Y[0],X[1],Y[1]],rot)),draw()}drag=null};
async function next(){it=await(await fetch('/next')).json();boxes=[];hide=false;v.classList.remove('hide');if(it.done){f.innerHTML=`<h1>All done</h1><p>${esc(it.done)}</p>`;s.innerHTML='';return}rot=it.turn||0;z=Math.min((v.clientWidth-4)/(rot%2?it.h:it.w),1);draw();v.scrollTop=0;at=-1;it.mode=='audit'?(judge(),place()):form()}
let at=-1;function place(){const n=(it.frames||[]).length;if(!n)return;at=(at+1)%n;const q=rot%2,W=q?it.h:it.w,H=q?it.w:it.h,[a,b,c,d]=turn(it.frames[at],rot);z=Math.min(Math.max(z,16/((d-b)*H)),1.7*v.clientWidth/W);draw();v.scrollLeft=(a+c)/2*W*z-v.clientWidth/2;v.scrollTop=(b+d)/2*H*z-v.clientHeight/2}
function form(){f.innerHTML=`<h1>${esc(it.name)}</h1><small>${it.left} left. Copy exactly what is printed.</small><div class=r><button onclick="rot=(rot+3)%4;draw()">Turn left</button><button onclick="rot=(rot+1)%4;draw()">Turn right</button><button id=h onclick="hide=!hide;this.classList.toggle('on',hide);v.classList.toggle('hide',hide)">Black out</button><button onclick="boxes.pop();draw()">Undo</button></div><small>Black out bank account, IFSC, PAN, phone numbers and the buyer's details before you save.</small>`+it.fields.map(([k,a],i)=>`<label for=i${i}>${esc(k)}<small>${esc(a)}</small></label><input type=text id=i${i} data-k="${esc(k)}" autocomplete=off spellcheck=false oninput=check()><label class=n><input type=checkbox id=n${i} onchange="i${i}.disabled=this.checked;check()"> not printed on this page</label>`).join('')+`<div id=m></div><div class=r><button class=p onclick=save()>Save and next</button><button onclick=save(1)>Skip this photo</button></div><small>Enter goes to the next box, Ctrl+Enter saves.</small>`;i0.focus()}
const vals=()=>Object.fromEntries(it.fields.map(([k],i)=>[k,document.getElementById('n'+i).checked?null:document.getElementById('i'+i).value.trim()]));
let wait;function check(){clearTimeout(wait);wait=setTimeout(async()=>{if(!it.fields)return;const r=await(await fetch('/check',{method:'POST',body:JSON.stringify(vals())})).json();const m=document.getElementById('m');if(m)m.innerHTML=r.map(([o,t])=>`<div class=${o?'ok':'no'}>${esc(t)}</div>`).join('')},250)}
async function save(skip){const t=vals();if(!skip){const e=it.fields.findIndex(([k])=>t[k]==='');if(e>=0){document.getElementById('i'+e).focus();m.innerHTML='<div class=no>Fill this in, or tick that it is not printed.</div>';return}}await fetch('/save',{method:'POST',body:JSON.stringify({key:it.key,truth:t,hide:boxes,turn:rot,skip:!!skip})});next()}
function marked(i){let o='',p=0;const t=it.pair[i];for(const[a,b]of(it.differ||[[],[]])[i]){o+=esc(t.slice(p,a))+'<u>'+esc(t.slice(a,b))+'</u>';p=b}return o+esc(t.slice(p))}
function judge(){f.innerHTML=`<h1>${esc(it.field)}</h1><small>${esc(it.ask)}<br>${it.first?it.first+' left that decide the main table, ':''}${it.home?it.home+' Indian, ':''}${it.left} in all. Which one is printed on the page as the answer to this?</small><button class=c onclick="say(0)">1&nbsp; ${marked(0)}</button><button class=c onclick="say(1)">2&nbsp; ${marked(1)}</button><div class=r><button onclick="say('same')">3&nbsp; Both are right</button><button onclick="say('neither')">4&nbsp; Both wrong</button><button onclick="say('absent')">5&nbsp; Not on the page at all</button><button onclick="say('unsure')">6&nbsp; I can't tell</button></div><label for=w>Both wrong? Type what is printed<small>Enter saves it</small></label><input type=text id=w autocomplete=off spellcheck=false>${(it.frames||[]).length?`<small>The orange frame shows where one of the two may stand. It can be wrong, so read the print itself.</small>`:''}<div class=r>${(it.frames||[]).length>1?`<button onclick="place()">7&nbsp; Next frame (${it.frames.length})</button>`:''}<button onclick="back()">Go back one</button><button onclick="rot=(rot+1)%4;draw()">Turn the picture</button></div><small>Both are right if both answer the question: a brand and the company behind it, a day with and without its year, a number with and without the word in front of it. You are not told which one is Patram's. The number keys work too. Every answer is saved at once. Hold Ctrl and scroll to zoom.</small>`}
let busy=false;async function say(a,t){if(busy)return;busy=true;try{await fetch('/save',{method:'POST',body:JSON.stringify({key:it.key,answer:a,typed:t||''})});await next()}finally{busy=false}}
async function back(){await fetch('/back',{method:'POST',body:'{}'});next()}
document.onkeydown=e=>{const w=document.getElementById('w');if(it&&it.mode=='audit'&&w&&document.activeElement==w){if(e.key=='Enter'&&w.value.trim())say('neither',w.value.trim());return}if(it&&it.mode=='audit'&&!e.ctrlKey&&!e.repeat&&e.key.length==1&&'1234567'.includes(e.key))e.key==7?place():say([0,1,'same','neither','absent','unsure'][e.key-1]);else if(e.key=='Enter'&&it&&it.mode!='audit'){e.preventDefault();if(e.ctrlKey)save();else{const a=[...f.querySelectorAll('input[type=text]:not(:disabled)')],n=a[a.indexOf(document.activeElement)+1];n?n.focus():save()}}};
next()</script>"""


def lines(p):
    return [json.loads(x) for x in open(p, encoding="utf-8")] if Path(p).exists() else []


def differ(a, b):
    """Which characters are not in the other value, if the two are nearly alike. A person overlooks one digit in a long number."""
    m = SequenceMatcher(None, a, b, autojunk=False)
    odd = [o for o in m.get_opcodes() if o[0] != "equal"] if m.ratio() > 0.6 else []
    return [[o[1:3] for o in odd if o[1] < o[2]], [o[3:5] for o in odd if o[3] < o[4]]]


class Desk:
    """What is still to do, and where the answers go."""

    def __init__(self, a):
        self.a, self.schema, self.past = a, {k: f for k, f in SCHEMAS["indian"].items()}, []
        if a.audit:
            pages = {r["id"]: r for r in load(a.data)}
            self.words = {r["id"]: r["words"] for r in lines(Path(a.data) / "words.jsonl")}  # from witness.py, the page works without it
            self.out = Path(a.out or "labels/audit.jsonl")
            done = {(r["id"], r["field"], str(r["value"])) for r in lines(self.out)}
            self.todo = []
            for r in lines(a.found):
                if (r["id"], r["field"], str(r["value"])) in done or r["id"] not in pages:
                    continue
                label = " or ".join(r["truth"]) if r["truth"] else "(not on the page)"
                flip = int(hashlib.md5(f"{r['id']}{r['field']}".encode()).hexdigest(), 16) % 2
                self.todo.append({**r, "path": Path(a.data) / pages[r["id"]]["image"], "source": pages[r["id"]]["source"], "flip": flip, "order": habits(pages[r["id"]])[0],
                                  "pair": [str(r["value"]), label][:: -1 if flip else 1]})
            pages = list(dict.fromkeys(r["id"] for r in self.todo))
            random.Random(4).shuffle(pages)
            place = {k: i for i, k in enumerate(pages)}
            # The Indian receipts first, they decide the main result. Among them the values that any of the compared methods accepts, then those it comes to next.
            # Inside a step by chance and not by score, so that stopping early helps no method more than another.
            self.todo.sort(key=lambda r: (r["source"] != "receiptbench", sum(r.get("reach", 0) > x for x in STEPS), place[r["id"]]))
        else:
            files = sorted(p for p in Path(a.photos).rglob("*") if p.suffix.lower() in (".jpg", ".jpeg", ".png"))
            first = Path(a.out or "labels/indian.jsonl")
            self.out = first.with_name(first.stem + "_second.jsonl") if a.second else first
            if a.second:
                good = {r["file"] for r in lines(first) if not r.get("skip")}
                files = [p for p in files if self.name(p) in good]
                random.Random(9).shuffle(files)
                files = files[:a.second]
            else:
                random.Random(5).shuffle(files)
            done = {r["file"] for r in lines(self.out)}
            self.todo = [{"path": p} for p in files if self.name(p) not in done]
        self.out.parent.mkdir(parents=True, exist_ok=True)

    def frames(self, it):
        """Where the two answers seem to stand, from the top of the page down, so that nobody can tell which is which."""
        words = [{"t": t, "box": box} for t, *box in self.words.get(it["id"], [])]
        kind = SCHEMAS[it["source"]][it["field"]]["type"]
        return sorted({tuple(b) for v in (it["value"], *it["truth"]) for b in places(kind, v, words, it["order"])}, key=lambda b: (b[1], b[0]))

    def name(self, p):
        return p.relative_to(self.a.photos).as_posix()

    def picture(self, item, turn):
        im = ImageOps.exif_transpose(Image.open(item["path"])).convert("RGB")
        im.thumbnail((3000, 3000))
        item["size"] = im.size
        return im.rotate(-90 * turn, expand=True) if turn else im

    def next(self):
        if not self.todo:
            return {"done": self.report()}
        it = self.todo[0]
        if "size" not in it:
            self.picture(it, 0)
        w, h = it["size"]
        base = {"key": str(len(self.todo)), "w": w, "h": h, "left": len(self.todo)}
        if self.a.audit:
            home = [r for r in self.todo if r["source"] == "receiptbench"]
            base["first"], base["home"] = sum(r.get("reach", 0) <= DECIDES for r in home), len(home)
        if self.a.audit:
            return {**base, "mode": "audit", "field": it["field"], "ask": SCHEMAS[it["source"]][it["field"]]["ask"], "pair": it["pair"], "differ": differ(*it["pair"]), "frames": self.frames(it)}
        return {**base, "mode": "label", "name": self.name(it["path"]), "fields": [[k, f["ask"]] for k, f in self.schema.items()]}

    def save(self, d):
        if d["key"] != str(len(self.todo)):
            return
        it = self.todo.pop(0)
        if self.a.audit:
            ans = d["answer"]
            if ans in (0, 1):
                ans = "label" if (ans == 1) == bool(it["flip"]) else "patram"
            rec = {"id": it["id"], "field": it["field"], "value": it["value"], "truth": it["truth"], "verdict": ans, **({"typed": d["typed"]} if d.get("typed") else {})}
            self.past.append(it)
        else:
            rec = {"file": self.name(it["path"]), "truth": d["truth"], "hide": [[round(x, 5) for x in b] for b in d["hide"]], "turn": d["turn"], "skip": d["skip"]}
        with open(self.out, "a", encoding="utf-8") as fh:
            fh.write(json.dumps(rec, ensure_ascii=False) + "\n")

    def back(self):
        """The last answer is asked again. Both stay in the file, the later one counts."""
        if self.past:
            self.todo.insert(0, self.past.pop())

    def check(self, v):
        v = {k: x or None for k, x in v.items()}
        st, out = rule_states(self.schema, v, slack=ROUNDING["indian"]), []
        if v.get("supplier_gstin"):
            out.append([st["supplier_gstin"] > 0, "GSTIN check digit fits" if st["supplier_gstin"] > 0 else "GSTIN check digit does not fit, look again"])
        if v.get("invoice_date") and st["invoice_date"] < 0:
            out.append([False, "That is not a date"])
        if v.get("total") and st["total"]:
            out.append([st["total"] > 0, "Amounts add up" if st["total"] > 0 else "Amounts do not add up, look again (some bills really do not)"])
        return out

    def report(self):
        if self.a.audit:
            c = [r["verdict"] for r in {(r["id"], r["field"], str(r["value"])): r for r in lines(self.out)}.values()]
            return (f"{len(c)} judged: Patram wrong {c.count('patram')}, label wrong {c.count('label')}, same thing {c.count('same')}, both wrong {c.count('neither')}, "
                    f"not on the page {c.count('absent')}, cannot tell {c.count('unsure')}.")
        if not self.a.second:
            return f"{sum(not r.get('skip') for r in lines(self.out))} bills labelled, saved in {self.out}."
        first = {r["file"]: r["truth"] for r in lines(Path(self.a.out or "labels/indian.jsonl"))}
        n = bad = 0
        for r in lines(self.out):
            for k, x in r["truth"].items():
                if self.schema[k]["scored"] and r["file"] in first and not r.get("skip"):
                    n += 1
                    y = first[r["file"]].get(k)
                    bad += not right(self.schema[k].get("match", self.schema[k]["type"]), x, [] if blank(y) else [y])
        return f"Second pass: {bad} of {n} values differ from the first pass ({1000 * bad / max(n, 1):.0f} per 1,000). That is the human error rate to compare with."


def serve(desk, port, show=True):
    class H(BaseHTTPRequestHandler):
        def log_message(self, *a):
            pass

        def send(self, body, kind="application/json"):
            body = body if isinstance(body, bytes) else json.dumps(body, ensure_ascii=False).encode()
            self.send_response(200)
            self.send_header("Content-Type", kind)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self):
            u = urllib.parse.urlparse(self.path)
            if u.path == "/":
                self.send(PAGE.encode(), "text/html; charset=utf-8")
            elif u.path == "/next":
                self.send(desk.next())
            elif u.path == "/img" and desk.todo:
                buf = io.BytesIO()
                desk.picture(desk.todo[0], int(urllib.parse.parse_qs(u.query)["t"][0]) % 4).save(buf, "JPEG", quality=88)
                self.send(buf.getvalue(), "image/jpeg")
            else:
                self.send_error(404)

        def do_POST(self):
            d = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            if self.path == "/check":
                self.send(desk.check(d))
            elif self.path == "/back":
                desk.back()
                self.send({"ok": 1})
            else:
                desk.save(d)
                self.send({"ok": 1})

    server = ThreadingHTTPServer(("127.0.0.1", port), H)
    if show:
        threading.Timer(0.6, lambda: webbrowser.open(f"http://127.0.0.1:{port}")).start()
        print(f"{len(desk.todo)} to do at http://127.0.0.1:{port} (answers go to {desk.out}). Press Ctrl+C here when you stop.")
    return server


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--photos", default="indian_photos")
    ap.add_argument("--second", type=int, default=0)
    ap.add_argument("--audit", action="store_true")
    ap.add_argument("--data", default="data")
    ap.add_argument("--found", default="results/disagreements.jsonl")
    ap.add_argument("--out")
    ap.add_argument("--port", type=int, default=8765)
    ap.add_argument("--no-browser", action="store_true", help="do not open a window")
    a = ap.parse_args()
    try:
        serve(Desk(a), a.port, not a.no_browser).serve_forever()
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    main()
