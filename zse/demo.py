"""A pile of bills, and only the values a person still has to look at. Opens in the browser, nothing leaves this computer.

python -m zse.demo                                          ten real receipts that Patram has read, no GPU
python -m zse.demo --answers answers --pictures my_bills    your own bills, after python -m zse.decide has read them
python -m zse.demo --gpu                                    the same, and new bills can be added in the browser

The photos are not in this repository. The first start fetches the ten pictures from the public ReceiptBench archive, about 2 MB.
"""
import argparse
import csv
import io
import json
import math
import re
import threading
import time
import urllib.parse
import webbrowser
import zipfile
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

from PIL import Image, ImageDraw, ImageOps

from . import damage
from .decide import MODEL, called, decide, load_model, read_new, status, unfold
from .receiptbench import PICTURES, REPO, VERSION, members, upright
from .trust import readings, table

HERE = Path(__file__).resolve().parent
LIST, SHOTS = Path("demo/pages.json"), Path("demo/pictures")


def fetch_pictures(names, out):
    """Reads single files out of the 5.2 GB archive over the network, without downloading the rest."""
    names = [n for n in names if not (out / f"{n}.png").exists()]
    if not names:
        return
    from huggingface_hub import HfFileSystem
    out.mkdir(parents=True, exist_ok=True)
    print(f"fetching {len(names)} pictures from huggingface.co/datasets/{REPO} ...", flush=True)
    with HfFileSystem().open(f"datasets/{REPO}/{PICTURES}", revision=VERSION, block_size=1 << 20) as f, zipfile.ZipFile(f) as z:
        at = members(z, ".jpg", ".jpeg", ".png")
        for n in names:
            upright(z.read(at[n]))[0].save(out / f"{n}.png")


class Pile:
    """All bills on the desk, and what the person said about them."""

    def __init__(self, model, out, numbers=Path("results/numbers.json")):
        self.model, self.out, self.bills, self.lock = model, Path(out), [], threading.Lock()
        said = json.loads(numbers.read_text(encoding="utf-8"))["budgets"] if numbers.exists() else []
        self.budgets = [{"budget": b, "cut": c, **{k: m[k] for m in said if math.isclose(m["budget"], b) for k in ("coverage", "per_1000", "accepted", "wrong")}}
                        for b, c in sorted(model["cuts"].items()) if math.isfinite(c)]
        self.out.mkdir(parents=True, exist_ok=True)
        self.log = self.out / "checked.jsonl"
        self.checked = {}
        for line in open(self.log, encoding="utf-8") if self.log.exists() else ():
            r = json.loads(line)
            self.checked[(r["bill"], r["field"])] = r

    def values(self, rec, frames, labelled):
        row = {r["field"]: r for r in table([rec]).to_dict("records")} if labelled else {}
        out = []
        for v in decide([rec], self.model)[rec["id"]]:
            say = {str(b["budget"]): status(v["chance"], v["read"] is not None, b["cut"]) for b in self.budgets}
            more = {"label": rec["truth"][v["field"]], "right": bool(row[v["field"]]["right"])} if v["field"] in row else {}
            out.append({**{k: v[k] for k in ("field", "name", "read", "chance", "why")}, "status": say, "frames": frames.get(v["field"], []), **more})
        return out

    def add_saved(self, page, found):
        """A page of the demo list, with all the ways it was read: as it is, and with a damage made on purpose."""
        cases = []
        for c in page["cases"]:
            rec = found[(c["folder"], page["id"], c["damage"], c["level"])]
            cases.append({"name": c["name"], "damage": c["damage"], "level": c["level"], "seconds": round(sum(rec["seconds"].values()), 1), "values": self.values(rec, c["frames"], True)})
        self.bills.append({"id": page["id"], "title": page["title"], "cases": cases, "page": page})

    def add_new(self, rec, picture):
        with self.lock:
            self.bills = [b for b in self.bills if b["id"] != rec["id"]]
            self.bills.insert(0, {"id": rec["id"], "title": rec.get("file", rec["id"]), "picture": str(picture),
                                  "cases": [{"name": "As it is", "damage": None, "level": 0, "seconds": round(sum(rec["seconds"].values()), 1), "values": self.values(rec, rec.get("frames", {}), False)}]})

    def picture(self, bill, case):
        b = next(b for b in self.bills if b["id"] == bill)
        if "page" not in b:
            im = ImageOps.exif_transpose(Image.open(b["picture"])).convert("RGB")
        else:
            page, c = b["page"], b["cases"][case]
            im = Image.open(SHOTS / f"{page['id'].removeprefix('receiptbench_')}.png").convert("RGB")
            pen = ImageDraw.Draw(im)
            for box in page["hide"]:
                pen.rectangle(box, fill="black")
            im = damage.apply(im, {"id": page["id"], "truth": {"total": ["x"]}, "boxes": page["boxes"]}, c["damage"], c["level"])[0]
        im.thumbnail((2000, 2000))
        buf = io.BytesIO()
        im.save(buf, "JPEG", quality=88)
        return buf.getvalue()

    def answer(self, d):
        """What a person confirmed, corrected or found missing. The last answer counts."""
        r = {"bill": str(d["bill"]), "field": str(d["field"]), "value": d.get("value") or None, "how": str(d["how"]), "time": time.strftime("%Y-%m-%d %H:%M:%S")}
        with self.lock:
            if r["how"] == "open":
                self.checked.pop((r["bill"], r["field"]), None)
            else:
                self.checked[(r["bill"], r["field"])] = r
            with open(self.log, "a", encoding="utf-8") as fh:
                fh.write(json.dumps(r, ensure_ascii=False) + "\n")

    def state(self):
        return {"budgets": self.budgets, "start": self.model["budget"], "gpu": False,
                "bills": [{k: b[k] for k in ("id", "title", "cases")} for b in self.bills],
                "checked": [{k: r[k] for k in ("bill", "field", "value", "how")} for r in self.checked.values()]}

    def count(self):
        """What the demo shows, for results/demo.json: how many values pass at each budget, and the values themselves."""
        plain = [v for b in self.bills for v in b["cases"][0]["values"]]
        return {"values": len(plain), "passed": {str(b["budget"]): sum(v["status"][str(b["budget"])] == "accept" for v in plain) for b in self.budgets},
                "bills": [{"bill": b["id"], "title": b["title"], "page": c["name"], "seconds": c["seconds"],
                           "values": [{k: v.get(k) for k in ("field", "read", "label", "right", "chance", "status")} for v in c["values"]]} for b in self.bills for c in b["cases"]]}

    def sheet(self, budget):
        """The finished table for the accounts: every value, and who stands for it."""
        cut, buf = next(b["cut"] for b in self.budgets if math.isclose(b["budget"], budget)), io.StringIO()
        w = csv.writer(buf)
        w.writerow(["bill", "field", "value", "decided by", "chance"])
        for b in self.bills:
            for v in b["cases"][0]["values"]:
                said = self.checked.get((b["id"], v["field"]))
                passed = status(v["chance"], v["read"] is not None, cut) == "accept"
                w.writerow([b["title"], v["name"], (said["value"] if said else v["read"] if passed else None) or "", "person" if said else "system" if passed else "still open", f"{v['chance']:.3f}"])
        return buf.getvalue().encode("utf-8-sig")


def serve(pile, port, reader=None):
    page = (HERE / "demo.html").read_bytes()

    class H(BaseHTTPRequestHandler):
        def log_message(self, *a):
            pass

        def send(self, body, kind="application/json", code=200, **more):
            body = body if isinstance(body, bytes) else json.dumps(body, ensure_ascii=False).encode()
            self.send_response(code)
            for k, v in {"Content-Type": kind, "Content-Length": str(len(body)), "Cache-Control": "no-store", **more}.items():
                self.send_header(k, v)
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self):
            u = urllib.parse.urlparse(self.path)
            q = {k: v[0] for k, v in urllib.parse.parse_qs(u.query).items()}
            if u.path == "/":
                self.send(page, "text/html; charset=utf-8")
            elif u.path == "/pile":
                self.send({**pile.state(), "gpu": reader is not None})
            elif u.path == "/picture" and q.get("bill") in {b["id"] for b in pile.bills}:
                self.send(pile.picture(q["bill"], int(q.get("case", 0))), "image/jpeg")
            elif u.path == "/table.csv":
                self.send(pile.sheet(float(q["budget"])), "text/csv; charset=utf-8", **{"Content-Disposition": "attachment; filename=bills.csv"})
            else:
                self.send_error(404)

        def do_POST(self):
            size = int(self.headers["Content-Length"])
            if self.path == "/answer":
                pile.answer(json.loads(self.rfile.read(size)))
                self.send({"ok": 1})
            elif self.path.startswith("/new?") and reader is not None and size < 40_000_000:
                name = re.sub(r"[^\w. -]", "_", urllib.parse.parse_qs(urllib.parse.urlparse(self.path).query)["name"][0])[-80:]
                shot = pile.out / "pictures" / name
                shot.parent.mkdir(parents=True, exist_ok=True)
                shot.write_bytes(self.rfile.read(size))
                try:
                    pages = unfold([shot], pile.out)
                    for p in pages:
                        Image.open(p).verify()
                    records, failed = read_new(pages, pile.out, reader)
                except Exception as e:
                    return self.send({"error": f"This file could not be read ({type(e).__name__})."}, code=400)
                found = [(r, p) for p in reversed(pages) for r in records if r["id"] == called(p)]
                if not found:
                    return self.send({"error": "Patram gave no usable answer for this page. A person has to read it: " + "; ".join(failed.values())}, code=422)
                for rec, p in found:  # the last one added is the first page, and it opens
                    pile.add_new(rec, p)
                self.send({"id": rec["id"]})
            else:
                self.send({"error": "Reading a new bill needs a graphics card. Start with --gpu, or read it with python -m zse.decide on Kaggle."}, code=409)
    return ThreadingHTTPServer(("127.0.0.1", port), H)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--answers", help="folder that python -m zse.decide has written")
    ap.add_argument("--pictures", help="folder with the pictures of those bills")
    ap.add_argument("--gpu", action="store_true", help="load Patram, so that new bills can be read from the browser")
    ap.add_argument("--model", default=str(MODEL))
    ap.add_argument("--out", default="demo/answers", help="where the person's answers are kept")
    ap.add_argument("--port", type=int, default=8780)
    ap.add_argument("--no-browser", action="store_true")
    ap.add_argument("--count", action="store_true", help="only write what the demo shows to results/demo.json")
    a = ap.parse_args()
    pile, reader = Pile(load_model(a.model), a.out), None
    if a.answers:
        at = {called(p): p for d in (Path(a.pictures or "."), Path(a.answers) / "pages") if d.is_dir() for p in d.iterdir()}
        for rec in readings(a.answers, audit=None):
            if rec["id"] in at:
                pile.add_new(rec, at[rec["id"]])
    else:
        pages = json.loads(LIST.read_text(encoding="utf-8"))
        if not a.count:
            fetch_pictures([p["id"].removeprefix("receiptbench_") for p in pages], SHOTS)
        folders = {c["folder"] for p in pages for c in p["cases"]}
        found = {(Path(r["folder"]).as_posix(), r["id"], r["damage"], r["level"]): r for r in readings(*sorted(folders))}
        for p in pages:
            pile.add_saved(p, found)
    if a.count:
        Path("results/demo.json").write_text(json.dumps(pile.count(), indent=1, ensure_ascii=False), encoding="utf-8", newline="\n")
        return print({k: v for k, v in pile.count().items() if k != "bills"})
    if a.gpu:
        from .reader import Reader
        reader = Reader.load()
    server = serve(pile, a.port, reader)
    print(f"{len(pile.bills)} bills at http://127.0.0.1:{a.port}. Press Ctrl+C here to stop.", flush=True)
    if not a.no_browser:
        threading.Timer(0.6, lambda: webbrowser.open(f"http://127.0.0.1:{a.port}")).start()
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    main()
