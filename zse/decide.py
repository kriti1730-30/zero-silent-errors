"""What happens to every value of a page: accept, review or abstain. This is the part an office would use.

python -m zse.decide bill.jpg another.png --out answers      reads new pages with Patram, needs a GPU
python -m zse.decide --saved runs/base --out answers         decides again on pages that were read before, no GPU

accept    the evidence is strong enough for the promise. Nobody has to look.
review    Patram read a value, but the evidence is too weak. A person compares it with the page.
abstain   no value is offered: Patram found none, or what it read is more likely wrong than right. A person looks at the page itself.
"""
import argparse
import csv
import json
import math
import re
import time
from pathlib import Path

from .checks import EITHER
from .data import SCHEMAS
from .show import PLAIN, signs
from .trust import readings, table

MODEL = Path("results/trust.joblib")
EVEN = 0.5  # below this a value is more likely wrong than right, and a wrong suggestion misleads the person who checks it
HAIR = 1e-9  # the cut-off is the score of a calibration value, saved and loaded again it may differ in the last digit


def load_model(path=MODEL):
    import joblib
    return joblib.load(path)


def cut_for(model, budget=None):
    """The cut-off that belongs to a budget. Only budgets whose cut-off was set on the calibration pages are offered."""
    if budget is None:
        return model["cut"]
    known = model.get("cuts", {model["budget"]: model["cut"]})
    for b, c in known.items():
        if math.isclose(b, budget):
            return c
    raise SystemExit(f"no cut-off for a budget of {budget:.1%}. There is one for " + ", ".join(f"{b:.1%}" for b in known))


def status(chance, read, cut):
    if read and chance >= cut - HAIR:
        return "accept"
    return "review" if read and chance >= EVEN else "abstain"


def score(records, model):
    """The table of all values, each with its chance to be right. A new page has no labels, so every field we know how to judge is listed."""
    full = [{**r, "truth": r["truth"] or {k: [] for k, f in SCHEMAS[r["source"]].items() if f["scored"]}} for r in records]
    t = table(full)
    t["chance"] = model["trust"].score(t)
    return t


def decide(records, model, budget=None):
    """page -> list of values with status, chance and the reasons in words."""
    cut, by_page = cut_for(model, budget), {(r["folder"], r["id"], r["setting"], r["damage"] or "none", r["level"]): r for r in records}
    out = {}
    for row in score(records, model).to_dict("records"):
        r = by_page[(row["folder"], row["id"], row["setting"], row["damage"], row["level"])]
        k, chance = row["field"], float(row["chance"])
        say = status(chance, row["read"], cut)
        why = signs(r, k, row) if row["read"] else ["Patram does not find it on the page"]
        if row["read"] and row["wit"] == row["wit"]:
            why.append("the OCR check sees it in print" if row["wit"] >= 0.8 else "the OCR check does not see it in print")
        out.setdefault(row["id"], []).append({
            "field": k, "name": PLAIN.get(k, k.replace("_", " ")), "status": say, "value": row["value"] if say != "abstain" else None,
            "read": row["value"] if row["read"] else None, "chance": round(max(chance, 0.0), 4), "why": "; ".join(why)})
    return out


def called(path):
    return "new_" + re.sub(r"[^A-Za-z0-9-]+", "-", Path(path).stem)


def unfold(paths, out):
    """Every page of a PDF becomes a picture of its own in out/pages, as sharp as the PDF pages in our tests. Pictures stay where they are."""
    got = []
    for p in map(Path, paths):
        if p.suffix.lower() != ".pdf":
            got.append(p)
            continue
        import pypdfium2
        (out / "pages").mkdir(parents=True, exist_ok=True)
        with pypdfium2.PdfDocument(p) as pdf:
            for i in range(len(pdf)):
                got.append(out / "pages" / f"{p.stem}{f'-page-{i + 1}' if len(pdf) > 1 else ''}.png")
                pdf[i].render(scale=150 / 72).to_pil().convert("RGB").save(got[-1])
    return got


def read_new(paths, out, reader=None, source="receiptbench", setting="settings/base.json", month_first=False):
    """Reads pages that nobody labelled, with the settings of the main run. Finished pages are kept."""
    from PIL import Image, ImageOps

    from . import witness
    from .run import DEFAULT, look, measure
    s = {**DEFAULT, **json.loads(Path(setting).read_text(encoding="utf-8"))["runs"][0]}
    (out / "hidden").mkdir(parents=True, exist_ok=True)
    log, done, failed = out / "readings-new.jsonl", {r["id"] for r in readings(out, audit=None)}, {}
    for p in map(Path, paths):
        name = called(p)
        if name in done:
            continue
        if reader is None:
            from .reader import Reader
            reader = Reader.load()
        im = ImageOps.exif_transpose(Image.open(p)).convert("RGB")
        try:
            words = witness.page_words(im)
        except Exception as e:  # the check is one signal of many, a computer without the OCR engine can go on
            print(f"{p.name}: no OCR check ({type(e).__name__})")
            words = []
        page = {"id": name, "source": source, "split": "new", "group": "?", "order": EITHER + month_first, "slack": 1.0}  # rupee bills are rounded to the rupee
        blank_truth = {k: [] for k, f in SCHEMAS[source].items() if f["scored"]}
        keep = out / "hidden" / f"{name}__{s['name']}_{s['damage']}_{s['level']}.npz"
        try:
            rec = measure(reader, page, s, im, blank_truth, {}, words, look(im), keep)
        except ValueError as e:  # a probability that is not a number: nothing on this page can be trusted
            failed[name] = str(e)
            continue
        shares = [{**w, "box": [w["box"][0] / im.width, w["box"][1] / im.height, w["box"][2] / im.width, w["box"][3] / im.height]} for w in words]
        frames = {k: witness.places(SCHEMAS[source][k]["type"], x["v"], shares, month_first, most=1) for k, x in rec["a"].items() if k in blank_truth and x.get("v") is not None}
        frames = {k: [[round(x, 4) for x in box] for box in found] for k, found in frames.items() if found}  # only to show a person where to look
        with open(log, "a", encoding="utf-8") as fh:
            fh.write(json.dumps({**rec, "file": p.name, "frames": frames}, ensure_ascii=False) + "\n")
        print(f"{p.name}: read in {sum(rec['seconds'].values()):.0f} s", flush=True)
    return readings(out, audit=None), failed


def write(decisions, out):
    """One file for programs, one for a spreadsheet."""
    out.mkdir(parents=True, exist_ok=True)
    (out / "decisions.json").write_text(json.dumps(decisions, ensure_ascii=False, indent=1), encoding="utf-8")
    with open(out / "decisions.csv", "w", encoding="utf-8-sig", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["page", "field", "status", "value", "chance", "why"])
        for page, values in decisions.items():
            for v in values:
                w.writerow([page, v["field"], v["status"], v["value"] or "", v["chance"], v["why"]])


def show(decisions, few=20):
    for page, values in list(decisions.items())[:few]:
        print(f"\n{page}")
        for v in values:
            print(f"  {v['status']:<8}{v['name']:<16}{str(v['value'] or '-'):<34}{v['chance']:>6.1%}  {v['why']}")
    said = [v["status"] for values in decisions.values() for v in values]
    print(f"\n{len(decisions)} pages, {len(said)} values: " + ", ".join(f"{s} {said.count(s)}" for s in ("accept", "review", "abstain")))


def main(argv=None, reader=None):
    ap = argparse.ArgumentParser(description="Accept, review or abstain, for every value of a bill.")
    ap.add_argument("pages", nargs="*", help="pictures or PDFs of bills or receipts, for example bill.jpg")
    ap.add_argument("--saved", help="a folder with readings, for example runs/base")
    ap.add_argument("--split", default="test", help="with --saved: which pages")
    ap.add_argument("--budget", type=float, help="share of a page's values that may be silently wrong: 0.005, 0.01, 0.02, 0.03 or 0.05. Left out: 0.01")
    ap.add_argument("--month-first", action="store_true", help="for bills from the United States and Canada: 10/03/2021 is the 3rd of October")
    ap.add_argument("--model", default=str(MODEL))
    ap.add_argument("--out", default="answers")
    a = ap.parse_args(argv)
    if bool(a.pages) == bool(a.saved):
        ap.error("give pictures, or --saved with a folder of readings")
    model, out, failed, t0 = load_model(a.model), Path(a.out), {}, time.time()
    if a.saved:
        records = [r for r in readings(a.saved) if r["split"] == a.split and not r["damage"]]
    else:
        pages = unfold(a.pages, out)
        records, failed = read_new(pages, out, reader, month_first=a.month_first)
        wanted = {called(p) for p in pages}
        records = [r for r in records if r["id"] in wanted]
    decisions = decide(records, model, a.budget) if records else {}
    for name, why in failed.items():
        decisions[name] = [{"field": k, "name": PLAIN.get(k, k), "status": "abstain", "value": None, "read": None, "chance": 0.0, "why": why} for k, f in SCHEMAS["receiptbench"].items() if f["scored"]]
    write(decisions, out)
    show(decisions)
    print(f"written to {out / 'decisions.csv'} and {out / 'decisions.json'}, {time.time() - t0:.0f} s")
    return decisions


if __name__ == "__main__":
    main()
