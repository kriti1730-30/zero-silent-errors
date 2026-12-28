"""ReceiptBench: 10,630 real receipts from many countries, MIT licence, huggingface.co/datasets/T0rl/ReceiptBench.

Cleans the labels, takes out repeated receipts and decides which page goes into which split. It never sees a model's answer.

python -m zse.receiptbench looks     what every picture looks like, to find repeats (downloads 5.2 GB, no GPU)
python -m zse.receiptbench split     decides the splits and writes labels/receiptbench_split.jsonl
python -m zse.receiptbench faults    counts what is wrong with the labels, results/receiptbench_labels.json
"""
import argparse
import hashlib
import io
import json
import os
import random
import re
import zipfile
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageOps

from .checks import EITHER, day, gstin_like, gstin_ok, letters, money, near, norm, one_shop, right

REPO, VERSION = "T0rl/ReceiptBench", "2e20fb6c4a482f1b61d68cf250be297c49f196b5"
PAN = re.compile(r"(?<![A-Z0-9])(?<!\d\d )[A-Z]{5}\d{4}[A-Z](?![A-Z0-9])")  # standing alone, not the middle of a GSTIN
LABELS, PICTURES, SPLIT = "ReceiptBench_json_v1.zip", "ReceiptBench_image_v1.zip", "labels/receiptbench_split.jsonl"
FIXES = "labels/indian_fixes.jsonl"  # what a person read on the receipt, written by look.py
KINDS = {"taxi": ("TaxiTicket", "Taxi"), "flight": ("FlightItinerary", "FlightTicket", "AirTicket"), "hotel": ("HotelBill", "HotelTicket"),
         "train, bus or ship": ("TrainTicket", "BusTicket", "CarBusTicket", "ShipTicket", "SubwayTicket", "Subway"),
         "shop or restaurant": ("PurchaseTicket", "DiningTicket", "DiningPurchaseTicket"),
         "fuel, toll or parking": ("FuelFee", "TollFee", "PassTollFee", "ParkingFee", "Parking", "CarRentalTicket"),
         "medical": ("Medical",)}
KIND = {name: kind for kind, names in KINDS.items() for name in names}
MONTH_FIRST = {"USD", "CAD"}
COINS = {"USD", "CAD", "GBP", "AUD", "NZD", "SGD", "MYR", "PHP", "AED", "QAR", "HKD", "ZAR", "GHS"}  # bills there add up to the cent
# Countries where receipts are normally printed in English, which is what Patram was made to read.
ENGLISH = COINS | {"KES", "NGN", "UGX", "TZS", "BDT", "PKR", "LKR", "NPR"}
# Firms whose legal name looks nothing like the name people know. The key is how the legal name starts.
ALIAS = {"ANITECHNOLOGIES": "OLA", "ANLTECHNOLOGIES": "OLA", "ROPPEN": "RAPIDO", "INTERGLOBEAVIATION": "INDIGO", "ONE97": "PAYTM",
         "INDIANRAILWAY": "IRCTC", "IBIBO": "GOIBIBO", "INDSYSTEMS": "INDRIVE"}


def fetch(name):
    from huggingface_hub import hf_hub_download
    return hf_hub_download(REPO, name, repo_type="dataset", revision=VERSION)


def members(z, *endings):
    """The zips were made on a Mac and carry a shadow file for every real one."""
    return {Path(n).stem: n for n in z.namelist() if n.lower().endswith(endings) and not n.startswith("__MACOSX") and "/._" not in n}


def read_labels(path):
    with zipfile.ZipFile(path) as z:
        return {k: json.loads(z.read(n).decode("utf-8-sig")) for k, n in members(z, ".json").items()}


def kind_of(name):
    return KIND.get(re.sub(r"^\d+_(ML)?|_\d+$", "", name), "other service")


def indian(r):
    """Whole word only: 'Indiana' and 'Indianapolis' are not India. The place wins over the seller's address when both are given."""
    where = r["place"].strip() or " ".join(r["seller_address"])
    return r["std_curr"].strip().upper() in ("INR", "IND") or gstin_like(r["tax_number"]) or bool(re.search(r"\bindia\b", where, re.I))


def habits(r):
    """How dates are printed and how far a sum may be off. Rupee bills are rounded to the rupee."""
    cur = r["std_curr"].strip().upper()
    return EITHER + (cur in MONTH_FIRST and not indian(r)), 0.051 if cur in COINS and not indian(r) else 1.0


def names_of(r):
    """One label can hold several names, joined by a Chinese comma. A list of two is one name that was cut at its '&'."""
    whole = [" ".join(r["seller_name"])] if len(r["seller_name"]) > 1 else r["seller_name"]
    return [p.strip() for s in whole for p in re.split("[，、；]", s) if letters(p)]


def several(s):
    return [p.strip() for p in re.split("[，、；]", s) if letters(p)]


TRAVEL = {"taxi", "flight", "train, bus or ship", "hotel"}


def label(r, kind=""):
    """Returns (truth, items). A field with an empty list is not on the receipt. A field that is missing cannot be scored.

    Which empty labels can be believed was measured on 384 pictures that two people labelled: see docs/DATA.md.
    """
    truth = {}
    if names := names_of(r):
        truth["seller"] = names
    issued, began = r["orig_invoice_time"].strip(), r["orig_start_time"].strip()
    if kind in TRAVEL and day(began, EITHER):
        truth["trip_date"] = [began]
    if not issued and not began:
        truth["date"] = []
    elif issued or kind not in TRAVEL:  # a ticket without this label often prints a date of booking all the same
        if day(issued or began, EITHER):
            truth["date"] = [issued or began]
    if r["invoice_number"].strip():
        truth["invoice_no"] = several(r["invoice_number"])
    if not any(PAN.fullmatch(letters(t)) for t in several(r["tax_number"])):
        truth["tax_no"] = several(r["tax_number"])
    if money(r["orig_total"]) is not None:
        truth["total"] = [r["orig_total"].strip()]
    elif not r["orig_total"].strip() and not money(r["std_total"]):
        truth["total"] = []
    return {k: v for k, v in truth.items() if v or k in ("date", "tax_no", "total")}, [d["amount"] for d in r["detail"] if str(d["amount"]).strip()]


def fixes(path=None):
    """page -> field -> what a person said after looking at the receipt. The last answer for a value counts."""
    said = defaultdict(dict)
    for line in open(path or FIXES, encoding="utf-8") if Path(path or FIXES).exists() else ():
        r = json.loads(line)
        said[r["name"]][r["field"]] = r
    return said


def mend(truth, said):
    """Puts what a person read in place of the label."""
    truth = dict(truth)
    for f, r in said.items():
        if r["how"] == "typed":
            truth[f] = several(r["value"])
        elif r["how"] == "absent":
            truth[f] = []
        elif r["how"] == "unreadable":
            truth.pop(f, None)
    return truth


class Bunch:
    """Puts things that belong together into one group."""

    def __init__(self):
        self.up = {}

    def top(self, x):
        while self.up.setdefault(x, x) != x:
            self.up[x] = self.up[self.up[x]]
            x = self.up[x]
        return x

    def join(self, a, b):
        self.up[self.top(a)] = self.top(b)


def sellers(labels):
    """page -> the set of sellers on it. Spellings, legal names and one-letter slips of the same seller are joined."""
    on = {k: [letters(p) for p in names_of(r)] for k, r in labels.items()}
    count, b = Counter(n for v in on.values() for n in set(v)), Bunch()
    names, slips = sorted(count), defaultdict(list)
    for i, a in enumerate(names):
        for start, known in ALIAS.items():
            if a.startswith(start):
                b.join(a, known)
        if count[a] >= 3 and len(a) >= 5 or count[a] >= 50:
            for longer in names[i + 1:]:
                if not longer.startswith(a):
                    break
                b.join(longer, a)
        if len(a) >= 6:
            for j in range(len(a) + 1):
                slips[a[:j] + a[j + 1:]].append(a)
    for alike in slips.values():
        for a in alike[1:]:
            b.join(a, alike[0])
    pages, together = Counter(), Counter()
    for v in on.values():
        s = {b.top(n) for n in v}
        pages.update(s)
        together.update((x, y) for x in s for y in s if x < y)
    for (x, y), n in sorted(together.items()):  # a brand and its firm are one seller, an agent and the airlines it sells are not
        if n > 0.5 * min(pages[x], pages[y]):
            b.join(x, y)
    title = {}
    for n in sorted(names, key=lambda n: (count[n], n)):
        title[b.top(n)] = n
    return {k: {title[b.top(n)] for n in v} or {f"?{k}"} for k, v in on.items()}


def same_label(r):
    """Same date, total, currency and line amounts. Needs a total and one more thing, or empty pages would all look alike."""
    amounts = tuple(money(d["amount"]) for d in r["detail"])
    when = r["orig_invoice_time"].strip() or r["orig_start_time"].strip()
    return (when, money(r["orig_total"]), r["std_curr"].strip(), amounts) if money(r["orig_total"]) and (when or len(amounts) > 1) else None


def filled(r):
    return sum(bool(str(r[f]).strip(" []'")) for f in ("orig_invoice_time", "orig_total", "invoice_number", "tax_number", "seller_name"))


def without_repeats(labels, pairs=()):
    """One copy of every receipt: same label, or named as the same picture in pairs. The copy with the most labels filled in stays.

    A receipt that is also in SROIE or CORD goes out with all its copies.
    """
    b, first = Bunch(), {}
    for k, r in labels.items():
        if (s := same_label(r)) is not None:
            b.join(k, first.setdefault(s, k))
    for x, y in pairs:
        b.join(x, y)
    elsewhere, groups = {b.top(x) for pair in pairs for x in pair if x not in labels}, defaultdict(list)
    for k in sorted(labels):
        groups[b.top(k)].append(k)
    return {max(v, key=lambda k: (filled(labels[k]), -v.index(k))) for top, v in groups.items() if top not in elsewhere}


def upright(raw):
    """(picture, bytes), turned the way the camera says and laid on white. A file that needs neither is passed on untouched."""
    im = Image.open(io.BytesIO(raw))
    if im.format in ("JPEG", "PNG") and im.mode in ("RGB", "L") and im.getexif().get(274, 1) == 1 and "transparency" not in im.info:
        return im.convert("RGB"), raw
    png, im = im.format == "PNG", on_white(ImageOps.exif_transpose(im))
    return im, packed(im, png)


def on_white(im):
    if "A" in im.getbands() or "transparency" in im.info:
        im = im.convert("RGBA")
        im = Image.alpha_composite(Image.new("RGBA", im.size, "white"), im)
    return im.convert("RGB")


def packed(im, png):
    buf = io.BytesIO()
    im.save(buf, "PNG") if png else im.save(buf, "JPEG", quality=95)
    return buf.getvalue()


def look(raw):
    """512 bits: does it get lighter to the right, and downwards, at each point of a 16 x 16 grid? Scaling and saving again hardly change it."""
    im = Image.open(io.BytesIO(raw))
    w, h = im.size
    im.draft("L", (272, 272))
    g = np.asarray(on_white(ImageOps.exif_transpose(im)).convert("L").resize((17, 17), Image.Resampling.BOX), np.int16)
    bits = np.concatenate([(g[:16, 1:] > g[:16, :-1] + 1).ravel(), (g[1:, :16] > g[:-1, :16] + 1).ravel()])
    return {"sha": hashlib.sha1(raw).hexdigest(), "w": w, "h": h, "look": np.packbits(bits).tobytes().hex()}


def cord_total(r):
    t = json.loads(r["ground_truth"])["gt_parse"].get("total")
    return t.get("total_price") if isinstance(t, dict) else None


def looks(out):
    """One line for every picture of ReceiptBench, SROIE and CORD."""
    from .data import hf_rows

    def line(name, raw, **more):
        try:
            return {"name": name, **look(raw), **more}
        except Exception as e:  # whatever is wrong with the file, it cannot be used
            return {"name": name, "broken": str(e)[:80]}
    with ThreadPoolExecutor(os.cpu_count()) as pool, zipfile.ZipFile(fetch(PICTURES)) as z:
        rows = list(pool.map(lambda x: line(x[0], z.read(x[1])), members(z, ".jpg", ".jpeg", ".png").items()))
        for part in ("train", "test"):
            rows += pool.map(lambda r: line(f"sroie/{r['key']}", r["image"]["bytes"], total=dict(r["entities"]).get("total"), date=dict(r["entities"]).get("date")),
                             hf_rows("jsdnrs/ICDAR2019-SROIE", part))
        for part in ("train", "validation", "test"):
            rows += pool.map(lambda r: line(f"cord/{part}/{json.loads(r['ground_truth'])['meta']['image_id']}", r["image"]["bytes"],
                                            total=cord_total(r)), hf_rows("naver-clova-ix/cord-v2", part))
    Path(out).parent.mkdir(parents=True, exist_ok=True)
    with open(out, "w", encoding="utf-8") as fh:
        for r in rows:
            fh.write(json.dumps(r, default=str) + "\n")
    print(f"{len(rows)} pictures, {sum('broken' in r for r in rows)} of them cannot be opened")


def apart(a, b=None):
    """How many of the 512 bits differ, for every picture in a against every picture in b."""
    b = a if b is None else b
    return np.bitwise_count(a[:, None] ^ b[None]).sum(-1, dtype=np.int16)


def same_pictures(rows, labels, sure=60, likely=130):
    """Pairs of pictures that show one receipt. Two rides in one app look alike too, so the totals and dates must not contradict each other."""
    rows = [r for r in rows if "look" in r]
    bits = np.frombuffer(bytes.fromhex("".join(r["look"] for r in rows)), np.uint64).reshape(len(rows), 8)

    def facts(r):
        d = labels.get(r["name"])
        total, when = (d["orig_total"], d["orig_invoice_time"] or d["orig_start_time"]) if d else (r.get("total"), r.get("date"))
        return money(total or "") or None, {day(when or "", 0), day(when or "", 1)} - {None}
    said, out = [facts(r) for r in rows], []
    for i in range(0, len(rows), 128):
        d = apart(bits[i:i + 128], bits)
        for a, b in zip(*np.nonzero(d <= likely)):
            x, y = i + int(a), int(b)
            if x >= y:
                continue
            (t1, d1), (t2, d2) = said[x], said[y]
            abroad = (rows[x]["name"] in labels) != (rows[y]["name"] in labels)
            if rows[x]["sha"] == rows[y]["sha"] or abroad and d[a, b] <= 15:  # a slip in one label must not save a page that is also in SROIE
                out.append((rows[x]["name"], rows[y]["name"], int(d[a, b])))
            elif t1 and t2 and t1 != t2 or d1 and d2 and not d1 & d2:
                continue
            elif d[a, b] <= (likely if t1 and t2 and d1 and d2 else sure if t1 and t2 or d1 and d2 else -1):
                out.append((rows[x]["name"], rows[y]["name"], int(d[a, b])))
    return out


CODES = [re.compile(p) for p in (r"\b[A-Z]{4}[0O](?=[A-Z]*\d)[A-Z0-9]{6}\b", r"\S+@(?=[\w.-]*[A-Z]{2})\S+")]  # IFSC, e-mail and UPI addresses, but not CGST@2.5%
DIGITS = [re.compile(p) for p in (r"(?<!\d)\d{4}[ -]\d{4}[ -]\d{4}(?:[ -]\d{4})?(?!\d)", r"(?<![\dA-Z])(?<!\d{3}-)(?:\+?\s?91[ -]?|0)?[6-9]\d{4}[ -]?\d{5}(?!\d)",
                                  r"(?<!\d)0\d{2,4}[ -]\d{6,8}(?!\d)")]  # card and Aadhaar numbers, mobile phones but not e-tickets such as 098-9043210987, landlines
ACCOUNT = re.compile(r"(?<![\dA-Z])\d{9,18}(?!\d)")
PASSPORT = re.compile(r"\b[A-Z] ?\d{7}\b")
TITLE = "(?:M[Rr]|M[Rr][Ss]|M[Ss]|MISS|Miss|MSTR|Mstr)"  # with a capital, so that "if you miss the flight" is no name
PETROL = "(?i:QUANTITY|QTY|RATE|PRICE|PETROL|VOLUME|VOL|DENSITY|AMOUNT|SALE|LTR|LITRE|LITER)"  # on fuel bills MS is motor spirit
N = "[A-Z][A-Za-z.]"
NEXT = r"(?!(?i:room|date|bill|invoice|inv|no|phone|mobile|mob|tel|address|arrival|departure|check|gst|gstin|folio|pax|adults?|nationality|company|state|city|time|table|age|gender|sex|seat|status|type|pnr|ticket|booking|order|email|id|mr|mrs|ms)\b)"  # what follows a name on a form
NAMES = [re.compile(p) for p in (rf"\b{TITLE}\b\.? *(?!{PETROL})(?:[A-Z]\.? )?(?:{N}+ ?){{1,3}}", rf"\b[A-Z]{{2,}} ?/ ?[A-Z]{{2,}}(?: [A-Z]{{2,}})? ?{TITLE}\b",  # Mr Rahul Sharma, SHARMA/RAHUL MR
                                 rf"\b(?:{N}* ){{1,4}}(?=\(?(?i:(?:fe)?male)\b)", rf"^\W*\d{{1,2}}\W* (?:{N}* ){{1,4}}(?=\d{{1,3}},? ?[MF]\b)",  # lists of passengers with sex or age
                                 r"\b(?:[A-Za-z][A-Za-z.]+ ){1,3}(?=[<(\[]\S*@\S)",  # rahul sharma <name@example.com>, the head of a printed e-mail
                                 rf"\b(?i:(?:guest|customer|passenger|travell?er|rider|buyer)(?:'?s)? name)\b[ .:-]*(?:{NEXT}{N}* ?){{1,4}}",
                                 rf"\b(?:Hi|Hello|Dear|DEAR|(?i:thanks for (?:riding|choosing \w+|travell?ing(?: with \w+)?)),?) (?!(?i:customer|guest|sir|madam|passenger|travell?er|user|valued|all|team|member)\b)(?:{N}+ ?){{1,2}}")]
NO_NAME = re.compile(rf"\b(?:{TITLE}\b\.?|(?i:guest|customer|passenger|travell?er|rider|buyer)(?:'?s)? (?i:name)\b[ .:-]*|Hi|Hello|(?i:dear)|(?i:thanks for (?:riding|choosing \w+|travell?ing(?: with \w+)?)),?)")  # the words that tell of a name, not the name
CALLED = re.compile(r"\b(?:ORDER|ORD|INVOICE|INV|BILL|TICKET|TKT|PNR|BOOKING|RESERVATION|CONFIRMATION|RECEIPT|RCPT|TOKEN|TRIP|RIDE|CRN|TRANSACTION|TXN|VOUCHER|FOLIO|KOT|CHECK|CHK|REFERENCE|REF|SERIAL|TIN|VAT|CST|GSTIN|GST|TAX|REGISTRATION|REGN|REG|LICENCE|LICENSE|LIC|FSSAI)\b"
                    r"[ .:#/-]*(?:(?:REFERENCE|REF|NUMBER|NO|ID|CODE|TIN)\b[ .:#/-]*){0,2}(?:\d+ ){0,2}$")  # the engine may cut one number in two


def side_by_side(words):
    """The rows of the page, also where the OCR engine cut them into columns."""
    out = []
    for w in sorted(words, key=lambda w: w["box"][1] + w["box"][3]):
        for r in reversed(out[-5:]):
            if level(r[-1]["box"], w["box"]):
                r.append(w)
                break
        else:
            out.append([w])
    return [sorted(r, key=lambda w: w["box"][0]) for r in out]


def level(a, b):
    return min(a[3], b[3]) - max(a[1], b[1]) > 0.5 * min(a[3] - a[1], b[3] - b[1])


def called(boxes, lines):
    """Does the page itself call this number an order, ticket, bill or tax number? That stands left of it or above it, as the head of a column."""
    box = x0, y0, x1, y1 = [f(b[i] for b in boxes) for i, f in enumerate((min, min, max, max))]
    says = lambda ws: bool(CALLED.search(" ".join(w["t"] for w in ws).upper()))
    if any(says([w for w in ws if w["box"][2] <= x0 + 0.2 * (y1 - y0) and level(w["box"], box)]) for ws in lines):
        return True
    over = [w for ws in lines for w in ws if w["box"][0] < x1 and w["box"][2] > x0 and -0.3 * (y1 - y0) <= y0 - w["box"][3] < 3 * (y1 - y0)]
    low = max((w["box"][3] for w in over), default=0)
    return says(sorted((w for w in over if w["box"][3] > low - 0.5 * (y1 - y0)), key=lambda w: w["box"][0]))


def private(words, keep=()):
    """Boxes of the words that must not be shown to anyone. keep holds the labelled values, which are never hidden, unless it is a PAN.

    A number that the page itself calls an order, ticket, bill or tax number stays. Without it the right one would be easier to find than in real life.
    """
    says = lambda what: any(re.search(what, w["t"].upper()) for w in words)
    lines, boxes, people = defaultdict(list), [], set()
    digits, keep = DIGITS + [ACCOUNT] * says(r"\bBANK|IFSC|\bA/C|ACCOUNT"), [letters(k) for k in keep if letters(k)]
    labelled = lambda hit: any(hit in k or len(k) > 5 and k in hit or near(hit, k) > 0.8 for k in keep)
    for w in words:
        lines[tuple(w["line"])].append(w)
    lines, every = list(lines.values()), [PAN] + CODES + NAMES + digits + [PASSPORT] * says("PASSPORT")
    for ws, patterns in [(ws, every) for ws in lines] + [(ws, NAMES) for ws in side_by_side(words)]:
        text, at = "", []
        for w in ws:
            at.append((len(text), len(text) + len(w["t"]), w["box"]))
            text += w["t"] + " "
        for p in patterns:
            for m in p.finditer(text if p in NAMES else text.upper()):
                found = NO_NAME.sub(lambda x: " " * len(x.group()), m.group()) if p in NAMES else m.group()
                spans = [(m.start() + x.start(), m.start() + x.end()) for x in re.finditer(r"\S+", found)]
                hit = [box for a, b, box in at if any(a < y and b > x for x, y in spans)]
                if not hit or p is not PAN and labelled(letters(found)) or p in digits and (CALLED.search(text[:m.start()].upper()) or called(hit, lines)):
                    continue
                if "@" in p.pattern and p in NAMES and any(len(n) > 2 and letters(n) in k for n in found.split() for k in keep):  # the shop itself wrote this mail
                    continue
                boxes += hit
                if p in NAMES:
                    people |= {n.upper() for n in re.findall("[A-Za-z]{2,}", found)}
    for ws in lines:  # the same name again, where nothing tells that it is one
        run = []
        for w in ws + [None]:
            if w and letters(w["t"]) in people:
                run.append(w)
                continue
            if len(run) > 1 and not labelled(letters(" ".join(x["t"] for x in run))):
                boxes += [x["box"] for x in run]
            run = []
    return [list(b) for b in dict.fromkeys(map(tuple, boxes))]


def places(words, truth):
    """Every place where the total is printed, as far as the OCR engine sees it. The honesty test paints them out."""
    amounts = {money(v) for v in truth.get("total", [])} - {None}
    found = [[int(x) for x in w["box"]] for w in words if re.search(r"\d", w["t"]) and money(w["t"]) in amounts]
    return {"total": found} if found else {}


def pages(want, train=0, split=SPLIT):
    """Rows and pictures for data.py. On Indian bills PAN, bank, card and phone numbers and e-mail addresses are blacked out first."""
    from .witness import page_words
    chosen = [json.loads(x) for x in open(split, encoding="utf-8")]
    extra = [c for c in chosen if c["split"] == "train"][:train]
    chosen, labels, said = [c for c in chosen if c["split"] in want and c["split"] != "train"] + extra, read_labels(fetch(LABELS)), fixes()
    with zipfile.ZipFile(fetch(PICTURES)) as z, ThreadPoolExecutor(os.cpu_count()) as pool:
        at = members(z, ".jpg", ".jpeg", ".png")

        def one(c):
            r = labels[c["name"]]
            (truth, items), (order, slack), (im, raw) = label(r, kind_of(c["name"])), habits(r), upright(z.read(at[c["name"]]))
            truth = mend(truth, said.get(c["name"], {}))
            words = page_words(im) if indian(r) else []
            gone = private(words, [v for vs in truth.values() for v in vs])
            if gone:
                pen = ImageDraw.Draw(im)
                for x0, y0, x1, y1 in gone:
                    pen.rectangle([x0 - 2, y0 - 2, x1 + 2, y1 + 2], fill="black")
                raw = packed(im, raw[:4] == b"\x89PNG")
            return {"key": c["name"], "split": c["split"], "group": c["group"], "kind": kind_of(c["name"]), "truth": truth, "boxes": places(words, truth), "items": items,
                    "order": order, "slack": slack, "hidden": len(gone)}, raw
        yield from pool.map(one, chosen)


def dice(seed, x):
    """A random order that does not change for the others when one page is taken out."""
    return hashlib.md5(f"{seed} {x}".encode()).hexdigest()


def share_out(labels, keep, test=500, fit=400, train=3000, most=15, seed=7):
    """page -> split. A seller is in one split only, and each kind of paper is shared evenly between test and calibrate.

    `most` counts receipts under one printed name. Ola and its firm ANI Technologies print different papers and count apart,
    but always end up in the same split.
    """
    keep = {k for k in keep if kind_of(k) != "medical" and len(label(labels[k], kind_of(k))[0]) >= 3}
    on, taken = sellers(labels), Counter()
    rows = []
    for k in sorted(keep, key=lambda k: (not indian(labels[k]), dice(seed, k))):
        name = letters(" ".join(labels[k]["seller_name"])) or k
        if taken[name] < most:
            taken[name] += 1
            rows.append(k)
    home = {s for k in keep if indian(labels[k]) for s in on[k]}
    ours = [k for k in rows if indian(labels[k])]
    side = {}

    def deal(pages, need):
        """Largest sellers first, each to the split that still needs the most."""
        by = defaultdict(list)
        for k in pages:
            by[min(on[k])].append(k)
        for s in sorted(by, key=lambda s: (-len(by[s]), dice(seed, s))):
            if s not in side:
                side[s] = max(need, key=need.get)
            need[side[s]] -= len(by[s])

    main = {s: Counter(kind_of(k) for k in ours if s in on[k]).most_common(1)[0][0] for s in {s for k in ours for s in on[k]}}
    for kind in sorted(set(main.values())):
        pages = [k for k in ours if main[min(on[k])] == kind]
        deal(pages, {"test": len(pages) * test / len(ours), "calibrate": len(pages) * (1 - test / len(ours))})
    where = lambda k: {side[s] for s in on[k] if s in side}
    out = {k: next(iter(where(k))) for k in ours if len(where(k)) == 1}
    alone = [s for s, n in Counter(s for k in out for s in on[k]).items() if n == 1]
    single = sorted((k for k in out if len(on[k]) == 1 and min(on[k]) in alone), key=lambda k: dice(seed + 1, k))
    extra = sum(v == "test" for v in out.values()) - test
    for k in [k for k in single if out[k] == ("test" if extra > 0 else "calibrate")][:abs(extra)]:
        out[k] = "calibrate" if extra > 0 else "test"

    mix = Counter(kind_of(k) for k, v in out.items() if v == "calibrate")
    away = [k for k in rows if not indian(labels[k]) and not on[k] & home and labels[k]["std_curr"].strip().upper() in ENGLISH]
    want = {kind: fit * n / sum(mix.values()) for kind, n in mix.items()}
    side.clear()
    for k in away:  # rows are already in random order
        s, kind = on[k], kind_of(k)
        if not any(x in side for x in s):
            side.update(dict.fromkeys(s, "fit" if want.get(kind, 0) > 0 else "train"))
        if where(k) == {"fit"} and want.get(kind, 0) > 0 and sum(v == "fit" for v in out.values()) < fit:
            want[kind] -= 1
            out[k] = "fit"
        elif where(k) == {"train"}:
            out[k] = "train"
    for k in [k for k, v in out.items() if v == "train"][train:]:
        del out[k]

    held = set()
    for part in ("test", "calibrate", "fit", "train"):  # HOTEL IRIS PARK and IRIS PARK are one hotel: the split further down gives its page up
        names = {k: names_of(labels[k]) for k, v in out.items() if v == part}
        for k in [k for k, v in names.items() if any(one_shop(a, b) for a in v for b in held)]:
            del out[k], names[k]
        held |= {n for v in names.values() for n in v}
    return out, on


def faults(labels, shas=()):
    """Everything docs/DATA.md says about these labels, counted again. shas: (name, file hash), to compare two people labelling one picture."""
    ours, both, turned = {k: r for k, r in labels.items() if indian(r)}, [], []
    for k, r in ours.items():
        a, b = day(r["orig_invoice_time"], 0), day(r["orig_invoice_time"], 1)
        if a and b and a != b:
            both.append(k)
            turned += [k] * (r["std_invoice_time"][:10] == b)
    shaped = {k: letters(r["tax_number"]) for k, r in labels.items() if re.fullmatch(r"\d{2}[A-Z]{5}\d{4}[A-Z][0-9A-Z]Z[0-9A-Z]", letters(r["tax_number"]))}
    alike, twins = defaultdict(list), defaultdict(list)
    for k, r in labels.items():
        if (s := same_label(r)) is not None:
            alike[s].append(k)
    alike = [v for v in alike.values() if len(v) > 1]
    for k, sha in shas:
        twins[sha].append(k)
    twins = [v[:2] for v in twins.values() if len(v) > 1]
    when = lambda *names: lambda r: next((day(r[f], EITHER) or letters(r[f]) for f in names if r[f].strip()), None)
    fields = {"total": lambda r: money(r["orig_total"]), "tax number": lambda r: letters(r["tax_number"]), "invoice number": lambda r: letters(r["invoice_number"]),
              "invoice date": when("orig_invoice_time"), "invoice, trip or stay date": when("orig_invoice_time", "orig_start_time"),
              "seller": lambda r: letters(" ".join(r["seller_name"])), "day the trip or stay starts": when("orig_start_time")}
    people = {}
    for f, get in fields.items():
        said = [(get(labels[a]) or None, get(labels[b]) or None) for a, b in twins if f != "day the trip or stay starts" or kind_of(a) in TRAVEL]
        people[f] = {"agree": sum(a == b for a, b in said), "of": len(said), "left empty": sum((a is None) + (b is None) for a, b in said),
                     "but the other person found a value": sum((a is None) != (b is None) for a, b in said),
                     "both wrote one": sum(a is not None and b is not None for a, b in said), "and it is the same": sum(a is not None and a == b for a, b in said)}
    both_named = [(x, y) for x, y in ((names_of(labels[a]), names_of(labels[b])) for a, b in twins) if x and y]
    people["seller"]["the same if words left out or added are forgiven"] = sum(any(right("shop", p, y) for p in x) for x, y in both_named)
    on, rng = sellers(labels), random.Random(0)
    names = [(n, on[k]) for k in sorted(labels) for n in names_of(labels[k])]
    strangers = [(a, b) for (a, x), (b, y) in ((rng.choice(names), rng.choice(names)) for _ in range(400000)) if not x & y]
    undated = [r for r in ours.values() if not r["orig_invoice_time"].strip()]
    zero = [r for r in labels.values() if money(r["std_total"]) == 0]
    flights = [[day(r[f], EITHER) for f in ("orig_invoice_time", "orig_start_time")] for k, r in ours.items() if kind_of(k) == "flight"]
    booked = Counter("before the flight" if a < b else "same day" if a == b else "after it" for a, b in flights if a and b)
    return {"receipts": len(labels), "Indian": len(ours), "Indian by kind": dict(Counter(kind_of(k) for k in ours).most_common()),
            "std_total is zero": len(zero), "of these, a real amount in orig_total": sum(bool(money(r["orig_total"])) for r in zero),
            "orig_total empty although std_total has an amount": sum(not r["orig_total"].strip() and bool(money(r["std_total"])) for r in labels.values()),
            "Indian dates that can be read two ways": len(both), "of these, turned month first in std_invoice_time": len(turned),
            "tax numbers shaped like a GSTIN": len(shaped), "of these, check digit does not fit": sorted(k for k, g in shaped.items() if not gstin_ok(g)),
            "one or two characters away from the shape": sorted(k for k, r in labels.items() if gstin_like(r["tax_number"]) and k not in shaped),
            "only O and 0 or I and 1 mixed up": sorted(k for k, r in labels.items() if gstin_like(r["tax_number"]) and not gstin_ok(letters(r["tax_number"])) and gstin_ok(norm("gstin", r["tax_number"]))),
            "groups with the same date, total, currency and line amounts": len(alike), "pages in these groups": sum(map(len, alike)),
            "Indian receipts without an invoice date": len(undated), "of these, with the day of a trip or stay": sum(bool(r["orig_start_time"].strip()) for r in undated),
            "Indian flight tickets with both dates, issued": dict(booked),
            "labels that hold several names": sum(bool(re.search("[，、；]", " ".join(r["seller_name"]))) for r in labels.values()),
            "pictures that are in the set twice, byte for byte": len(twins), "two people labelling one picture": people,
            "names of different sellers, drawn by chance": {"pairs": len(strangers), "taken for one shop": sum(one_shop(a, b) for a, b in strangers)}}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("job", choices=["looks", "split", "faults", "blackout"])
    ap.add_argument("--looks", default="data/receiptbench_looks.jsonl")
    ap.add_argument("--labels", help="the zip with the labels, if it is already here")
    ap.add_argument("--pages", default="data/pages", help="the pages that were built, to count what was blacked out")
    ap.add_argument("--out")
    a = ap.parse_args()
    if a.job == "looks":
        return looks(a.looks)
    if a.job == "blackout":
        rows = [json.loads(x) for x in open(Path(a.pages) / "manifest.jsonl", encoding="utf-8")]
        words = [r["hidden"] for r in rows if r["source"] == "receiptbench" and r["split"] in ("test", "calibrate")]
        found = {"Indian pages": len(words), "pages with something hidden": sum(n > 0 for n in words), "words hidden": sum(words)}
        Path(a.out or "results/blackout.json").write_text(json.dumps(found, indent=1), encoding="utf-8")
        return print(found)
    labels, rows = read_labels(a.labels or fetch(LABELS)), [json.loads(x) for x in open(a.looks, encoding="utf-8")]
    out = Path(a.out or (SPLIT if a.job == "split" else "results/receiptbench_labels.json"))
    out.parent.mkdir(parents=True, exist_ok=True)
    small = {r["name"] for r in rows if "broken" in r or min(r["w"], r["h"]) < 150}
    pairs = [p[:2] for p in same_pictures(rows, labels)]
    kept = without_repeats(labels, pairs)
    also = {src: sorted({x for p in pairs for x in p if x in labels and any(y.startswith(src) for y in p)}) for src in ("sroie", "cord")}
    facts = {"receipts": len(labels), "pictures that cannot be opened": len(small), "pairs of pictures that show the same receipt": sum(x in labels and y in labels for x, y in pairs),
             "receipts that are also in SROIE": len(also["sroie"]), "receipts that are also in CORD": len(also["cord"]), "receipts left without repeats": len(kept),
             "of these, with a picture that can be opened": len(kept - small), "of these, Indian": sum(indian(labels[k]) for k in kept - small)}
    print(json.dumps(facts, indent=1))
    if a.job == "faults":
        found = {**faults(labels, [(r["name"], r["sha"]) for r in rows if r["name"] in labels and "sha" in r]), "repeats": facts, "splits": {}}
        chosen = [json.loads(x) for x in open(SPLIT, encoding="utf-8")]
        for part in ("test", "calibrate", "fit", "train"):
            cs = [c for c in chosen if c["split"] == part]
            truth = [label(labels[c["name"]], kind_of(c["name"]))[0] for c in cs]
            found["splits"][part] = {"pages": len(cs), "sellers": len({c["group"] for c in cs}), "kinds": dict(Counter(kind_of(c["name"]) for c in cs).most_common()),
                                     "values": dict(Counter(f for t in truth for f in t)), "of these, not on the page": dict(Counter(f for t in truth for f, v in t.items() if not v))}
        out.write_text(json.dumps(found, indent=1), encoding="utf-8")
        return print(json.dumps(found, indent=1))
    side, on = share_out(labels, kept - small)
    with open(out, "w", encoding="utf-8", newline="\n") as fh:
        for k in sorted(side, key=lambda k: (side[k], dice(0, k))):
            fh.write(json.dumps({"name": k, "split": side[k], "group": dice("seller", min(on[k]))[:10]}) + "\n")
    for part in ("test", "calibrate", "fit", "train"):
        ks = [k for k in side if side[k] == part]
        kinds = Counter(kind_of(k) for k in ks)
        print(f"{part:<10}{len(ks):>5} pages from {len({min(on[k]) for k in ks})} sellers: " + ", ".join(f"{a} {b}" for a, b in kinds.most_common()))


if __name__ == "__main__":
    main()
