import argparse
import gzip
import hashlib
import io
import json
import random
import subprocess
from collections import defaultdict
from pathlib import Path

from PIL import Image, ImageDraw, ImageOps

from .checks import blank, day, money, norm

MONEY = lambda role, ask, scored=True: {"type": "money", "role": role, "ask": ask, "scored": scored}
SCHEMAS = {
    "receiptbench": {
        "seller": {"type": "text", "match": "shop", "ask": "name of the business that issued this receipt", "scored": True},
        "trip_date": {"type": "date", "name": "day the trip or stay starts", "scored": True, "or": "date",
                      "ask": "for a taxi, bus, train, flight or hotel the date it starts: pick-up, departure or check-in. It can be the same as date. Null for shops and restaurants"},
        "date": {"type": "date", "ask": "date the receipt was issued or the booking was made", "scored": True},
        "invoice_no": {"type": "id", "name": "invoice, bill, receipt, ticket or booking number", "scored": True,
                       "ask": "invoice number, or the bill, receipt, ticket or booking number if there is no invoice number"},
        "tax_no": {"type": "id", "rule": "gstin", "name": "tax registration number of the business", "ask": "tax registration number of the business, for example its GSTIN", "scored": True},
        "total": {**MONEY("total", "final amount of the whole bill with taxes and fees, not the balance that is left to pay"), "name": "final amount of the whole bill"},
        "item_amounts": {"type": "list", "ask": "list of all line amounts that add up to the total, with taxes, fees and discounts, top to bottom", "scored": False}},
    "sroie": {
        "company": {"type": "text", "ask": "name of the shop or company that issued the receipt", "scored": True},
        "date": {"type": "date", "ask": "date of the receipt", "scored": True},
        "address": {"type": "text", "ask": "address of the shop", "scored": True},
        "total": MONEY("total", "final amount to pay, after rounding"),
        "subtotal": MONEY("subtotal", "amount before tax and rounding", False),
        "tax": MONEY("tax", "GST or other tax amount", False),
        "rounding": MONEY("rounding", "rounding adjustment", False),
        "cash": MONEY("cash", "cash handed over by the customer", False),
        "change": MONEY("change", "change given back", False)},
    "cord": {
        "subtotal": MONEY("subtotal", "sum of the items before tax and service"),
        "tax": MONEY("tax", "tax amount"),
        "service": MONEY("service", "service charge"),
        "discount": MONEY("discount", "discount on the whole bill"),
        "total": MONEY("total", "final amount to pay"),
        "cash": MONEY("cash", "cash handed over by the customer"),
        "change": MONEY("change", "change given back"),
        "item_amounts": {"type": "list", "ask": "list of the line amounts of all items, top to bottom", "scored": False}},
    "vrdu": {
        "advertiser": {"type": "text", "name": "advertiser", "ask": "advertiser, the party buying the ads", "scored": True},
        "agency": {"type": "text", "ask": "advertising agency", "scored": True},
        "product": {"type": "text", "ask": "product being advertised", "scored": True},
        "property": {"type": "text", "ask": "TV or radio station selling the time", "scored": True},
        "contract_num": {"type": "id", "ask": "contract or order number", "scored": True},
        "flight_from": {"type": "date", "role": "from", "ask": "first date of the flight or contract period", "scored": True},
        "flight_to": {"type": "date", "role": "to", "ask": "last date of the flight or contract period", "scored": True},
        "gross_amount": MONEY("total", "total gross amount of the contract")},
    "indian": {
        "supplier_name": {"type": "text", "match": "shop", "ask": "name of the seller printed at the top", "scored": True},
        "supplier_gstin": {"type": "gstin", "name": "GSTIN of the seller", "ask": "GSTIN of the seller, not of the buyer", "scored": True},
        "invoice_no": {"type": "id", "ask": "invoice number", "scored": True},
        "invoice_date": {"type": "date", "ask": "invoice date", "scored": True},
        "taxable_value": MONEY("subtotal", "total taxable value before GST"),
        "cgst": MONEY("cgst", "total CGST amount"),
        "sgst": MONEY("sgst", "total SGST amount"),
        "rounding": MONEY("rounding", "round-off", False),
        "total": MONEY("total", "final bill amount to pay")},
}
MONTH_FIRST = {"vrdu"}
ROUNDING = {"receiptbench": 1.0, "sroie": 0.051, "cord": 1.0, "vrdu": 0.01, "indian": 1.0}
CORD_KEYS = {"sub_total.subtotal_price": "subtotal", "sub_total.tax_price": "tax", "sub_total.service_price": "service",
             "sub_total.discount_price": "discount", "total.total_price": "total", "total.cashprice": "cash",
             "total.changeprice": "change"}


def hf_rows(repo, split):
    import pandas as pd
    from huggingface_hub import HfApi, hf_hub_download
    names = [f for f in HfApi().list_repo_files(repo, repo_type="dataset")
             if f.endswith(".parquet") and Path(f).name.startswith(split)]
    if not names:
        raise SystemExit(f"no {split} parquet files in {repo}")
    for f in sorted(names):
        yield from pd.read_parquet(hf_hub_download(repo, f, repo_type="dataset")).to_dict("records")


def habits(r):
    """(does this page print the month first, how far a sum may be off). ReceiptBench has paper from everywhere, so its pages say it themselves."""
    return r.get("order", int(r["source"] in MONTH_FIRST)), r.get("slack", ROUNDING[r["source"]])


def pick(rows, n, seed=7):
    """n = None keeps them all."""
    rows = list(rows)
    if n is not None and len(rows) > n:
        rows = [rows[i] for i in sorted(random.Random(seed).sample(range(len(rows)), n))]
    return rows


def sroie(n):
    many = n["fit"] + n["calibrate"] + n["train"]
    own = pick(hf_rows("jsdnrs/ICDAR2019-SROIE", "train"), many) if many else []
    order = list(range(len(own)))
    random.Random(1).shuffle(order)
    part = {i: "fit" if j < n["fit"] else "calibrate" if j < n["fit"] + n["calibrate"] else "train" for j, i in enumerate(order)}
    test = pick(hf_rows("jsdnrs/ICDAR2019-SROIE", "test"), n["test"])
    for i, r in enumerate(own + test):
        split = part.get(i, "test")
        ent = {k: v for k, v in dict(r["entities"]).items() if not blank(v)}
        if "total" in ent and money(ent["total"]) is None:
            ent.pop("total")
        fields, boxes = {k: [v] for k, v in ent.items()}, defaultdict(list)
        for w, b in zip(r["words"], r["bboxes"]):
            for k, kind in (("total", "money"), ("date", "date")):
                if k in ent and norm(kind, w) is not None and norm(kind, w) == norm(kind, ent[k]):
                    boxes[k].append([int(x) for x in b])
        yield {"key": str(r["key"]), "split": split, "group": norm("text", ent.get("company")) or "?", "truth": fields,
               "boxes": dict(boxes)}, r["image"]["bytes"]


def cord_labels(gt):
    truth = {k: [] for k, f in SCHEMAS["cord"].items() if f["scored"]}
    boxes, items = defaultdict(list), []
    for line in gt["valid_line"]:
        words = [w for w in line["words"] if not w.get("is_key")]
        text = " ".join(w["text"] for w in words)
        if money(text) is None:
            continue
        if line["category"] == "menu.price":
            items.append(text)
        if k := CORD_KEYS.get(line["category"]):
            truth[k].append(text)
    for line in gt["valid_line"]:  # every place the same amount is printed, so that erasing it leaves nothing to copy from
        words = [w for w in line["words"] if not w.get("is_key")]
        value = money(" ".join(w["text"] for w in words)) if words else None
        for k, printed in truth.items():
            if value is not None and value in [money(p) for p in printed]:
                xs = [w["quad"][f"x{i}"] for w in words for i in range(1, 5)]
                ys = [w["quad"][f"y{i}"] for w in words for i in range(1, 5)]
                boxes[k].append([min(xs), min(ys), max(xs), max(ys)])
    return truth, dict(boxes), items


def cord(n):
    for split, part in (("fit", "train"), ("calibrate", "validation"), ("test", "test")):
        many = n["fit"] + n["train"] if split == "fit" else n[split]
        for i, r in enumerate(pick(hf_rows("naver-clova-ix/cord-v2", part), many) if many != 0 else []):
            if split == "fit" and i >= n["fit"]:
                split = "train"
            gt = json.loads(r["ground_truth"])
            truth, boxes, items = cord_labels(gt)
            yield {"key": f"{part}_{gt['meta']['image_id']}", "split": split, "group": "?", "truth": truth, "boxes": boxes,
                   "items": items}, r["image"]["bytes"]


def mend_date(text, span, s):
    """Some date labels were cut at a token edge ('/25/20'). The full date is still in the page text around the span."""
    import re
    if day(s, True):
        return s
    a, b = span
    around = text[max(0, a - 8):b + 8]
    for m in re.finditer(r"\d{1,2}\s*/\s*\d{1,2}\s*/\s*\d{2,4}", around):
        if m.start() <= min(a, 8) + (b - a) and m.end() >= min(a, 8) and day(m.group(), True):
            return m.group()
    return None


def vrdu_page(d):
    """(page number, its labels) of the page of a document with the most labels, or None if no page has four."""
    pages = defaultdict(lambda: defaultdict(list))
    for field, hits in d["annotations"]:
        if isinstance(field, list) or field not in SCHEMAS["vrdu"]:
            continue
        for text, (page, *box), spans in hits:
            text = " ".join(text.split())
            if field.startswith("flight"):
                text = mend_date(d["ocr"]["text"], spans[0], text)
            if text and (field != "gross_amount" or money(text) is not None):
                pages[page][field].append((text, box))
    page = max(pages, key=lambda p: ("gross_amount" in pages[p], len(pages[p]), -p), default=None)
    return (page, pages[page]) if page is not None and len(pages[page]) >= 4 else None


def vrdu(n, cache):
    import pypdfium2 as pdfium
    repo = cache / "vrdu"
    if not repo.exists():
        subprocess.run(["git", "clone", "-q", "--depth", "1", "--filter=blob:none", "--sparse",
                        "https://github.com/google-research-datasets/vrdu.git", str(repo)], check=True)
        subprocess.run(["git", "-C", str(repo), "sparse-checkout", "set", "ad-buy-form"], check=True)
    base = repo / "ad-buy-form"
    parts = json.loads((base / "few_shot-splits/DeepForm-unk_template-train_200-test_159-valid_100-SD_0.json").read_text())
    docs = {json.loads(line)["filename"]: json.loads(line) for line in gzip.open(base / "main/dataset.jsonl.gz", "rt")}
    best = {name: vrdu_page(d) for name, d in docs.items()}
    for split, part in (("fit", "train"), ("calibrate", "valid"), ("test", "test")):
        for i, name in enumerate(pick([x for x in sorted(parts[part]) if best[x]], n["fit"] + n["train"] if split == "fit" else n[split])):
            if split == "fit" and i >= n["fit"]:
                split = "train"
            page, found = best[name]
            pdf = pdfium.PdfDocument(str(base / "main/pdfs" / name))
            im = pdf[page].render(scale=150 / 72).to_pil().convert("RGB")
            buf = io.BytesIO()
            im.save(buf, "JPEG", quality=92)
            w, h = im.size
            truth = {k: list(dict.fromkeys(t for t, _ in v)) for k, v in found.items()}
            boxes = {k: [[b[0] * w, b[1] * h, b[2] * w, b[3] * h] for _, b in v] for k, v in found.items()}
            yield {"key": name[:-4], "split": split, "group": "?", "truth": truth, "boxes": boxes}, buf.getvalue()


def indian(photos, labels):
    """Photos of real bills, labelled by hand with label.py. Always test data."""
    for line in open(labels, encoding="utf-8"):
        r = json.loads(line)
        if r.get("skip"):
            continue
        im = ImageOps.exif_transpose(Image.open(Path(photos) / r["file"])).convert("RGB")
        d = ImageDraw.Draw(im)
        for x0, y0, x1, y1 in r.get("hide", []):
            d.rectangle([x0 * im.width, y0 * im.height, x1 * im.width, y1 * im.height], fill="black")
        buf = io.BytesIO()
        im.save(buf, "JPEG", quality=92)
        truth = {k: [] if blank(v) else [v] for k, v in r["truth"].items() if k in SCHEMAS["indian"]}
        yield {"key": Path(r["file"]).stem, "split": "test", "group": norm("text", (truth.get("supplier_name") or ["?"])[0]) or "?",
               "truth": truth, "boxes": {}, "turn": r.get("turn", 0)}, buf.getvalue()


def receiptbench(n):
    from . import receiptbench as rb
    return rb.pages({"fit", "calibrate", "test"}, n["train"])


def fingerprint(r):
    """Same shop, same amounts, same items: the same receipt photographed or scanned twice."""
    vals = tuple((k, tuple(v)) for k, v in sorted(r["truth"].items()) if v)
    return (r["source"], vals, tuple(r.get("items", ()))) if len(vals) + len(r.get("items", ())) >= 3 else None


def drop_twins(rows):
    """Public receipt sets repeat pages, also across their official splits. Keep one copy, in the test split if there is one."""
    order, seen, kept, gone = {"test": 0, "calibrate": 1, "fit": 2, "train": 3}, {}, [], defaultdict(int)
    for r in sorted(rows, key=lambda r: order[r["split"]]):
        keys = {r["sha"], fingerprint(r)} - {None}
        if hit := next((seen[k] for k in keys if k in seen), None):
            gone[(r["source"], r["split"], hit)] += 1
            continue
        seen.update({k: r["split"] for k in keys})
        kept.append(r)
    for (src, a, b), c in sorted(gone.items()):
        print(f"{src}: left out {c} {a} pages that repeat a {b} page")
    return kept


def build(out, sources, n, photos=None, labels=None):
    out = Path(out)
    (out / "images").mkdir(parents=True, exist_ok=True)
    rows = []
    for src in sources:
        many = {**n, "train": n["train"] if src == sources[0] else 0}
        it = {"receiptbench": lambda: receiptbench(many), "sroie": lambda: sroie(many), "cord": lambda: cord(many), "vrdu": lambda: vrdu(many, out / "raw"),
              "indian": lambda: indian(photos, labels)}[src]()
        for r, raw in it:
            r = {"id": f"{src}_{r['key']}", "source": src, "sha": hashlib.sha1(raw).hexdigest(), **r}
            ext = "png" if raw[:4] == b"\x89PNG" else "jpg"
            r["image"] = f"images/{r['id']}.{ext}"
            (out / r["image"]).write_bytes(raw)
            rows.append(r)
            if len(rows) % 200 == 0:
                print(len(rows), "pages", flush=True)
    rows = drop_twins(rows)
    with open(out / "manifest.jsonl", "w", encoding="utf-8") as fh:
        for r in rows:
            fh.write(json.dumps(r, ensure_ascii=False) + "\n")
    count = defaultdict(lambda: [0, 0])
    for r in rows:
        count[(r["source"], r["split"])][0] += 1
        count[(r["source"], r["split"])][1] += len(r["truth"])
    for (s, p), (a, b) in sorted(count.items()):
        print(f"{s:<14}{p:<11}{a:>5} pages {b:>6} fields")
    return rows


def listed(rows):
    """The frozen list has the last word: a page that was taken out of it later is left out, here and in readings that were made before."""
    from .receiptbench import SPLIT
    if not Path(SPLIT).exists():
        return rows
    place = {r["name"]: r["split"] for r in map(json.loads, open(SPLIT, encoding="utf-8"))}
    kept = [r for r in rows if r["source"] != "receiptbench" or r["split"] == "new" or place.get(r["id"].removeprefix("receiptbench_")) == r["split"]]
    if len(kept) < len(rows):
        print(f"left out {len(rows) - len(kept)} pages that are not in {SPLIT} any more")
    return kept


def load(root):
    """The pages that were built."""
    return listed([json.loads(line) for line in open(Path(root) / "manifest.jsonl", encoding="utf-8")])


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="data")
    ap.add_argument("--sources", nargs="+", default=["sroie", "cord", "vrdu"], choices=list(SCHEMAS))
    ap.add_argument("--train", type=int, default=0, help="extra pages for finetune.py, from the first source only")
    ap.add_argument("--fit", type=int, default=100, help="ReceiptBench does not listen to this and the next two, its pages are fixed in labels/receiptbench_split.jsonl")
    ap.add_argument("--calibrate", type=int, default=100)
    ap.add_argument("--test", type=int, help="leave out to keep the whole official test split")
    ap.add_argument("--photos", default="indian_photos")
    ap.add_argument("--labels", default="labels/indian.jsonl")
    a = ap.parse_args()
    build(a.out, a.sources, {"train": a.train, "fit": a.fit, "calibrate": a.calibrate, "test": a.test}, a.photos, a.labels)
