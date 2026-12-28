"""A second pair of eyes that shares nothing with Patram: a plain OCR engine that only says whether a value is printed on the page.

It never supplies an answer. Patram does all the reading.
"""
import argparse
import json
import os
import re
import time
from difflib import SequenceMatcher
from multiprocessing import Pool
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageOps

from .checks import day, gstin_like, letters, money, norm
from .checks import words as whole  # with Private for Pvt

os.environ.setdefault("OMP_THREAD_LIMIT", "1")


def page_words(im):
    """Even out the light first and look for loose words: on phone photos that doubles what the engine can confirm."""
    import pytesseract
    g = cv2.cvtColor(np.array(im.convert("RGB")), cv2.COLOR_RGB2GRAY)
    small = cv2.resize(g, None, fx=0.25, fy=0.25, interpolation=cv2.INTER_AREA)
    paper = cv2.medianBlur(small, min(max(g.shape) // 25 | 1, 31))
    g = cv2.divide(g, cv2.resize(paper, (g.shape[1], g.shape[0]), interpolation=cv2.INTER_LINEAR), scale=255)
    s = 1550 / min(g.shape)
    if max(g.shape) * s > 5000:
        s = 5000 / max(g.shape)
    g = cv2.resize(g, None, fx=s, fy=s, interpolation=cv2.INTER_CUBIC if s > 1 else cv2.INTER_AREA)
    d = pytesseract.image_to_data(g, config="--psm 11", output_type=pytesseract.Output.DICT)
    return [{"t": t, "c": float(c), "line": (b, p, n), "box": [x / s, y / s, (x + w) / s, (y + h) / s]}
            for t, c, b, p, n, x, y, w, h in zip(d["text"], d["conf"], d["block_num"], d["par_num"], d["line_num"],
                                                 d["left"], d["top"], d["width"], d["height"]) if t.strip()]


def index(words, month_first=False):
    """Everything on the page that a value could be compared with."""
    lines = {}
    for w in words:
        lines.setdefault(tuple(w["line"]), []).append(w["t"])
    text = "\n".join(" ".join(v) for v in lines.values())
    amounts, dates = set(), set()
    for m in re.finditer(r"\d[\d.,]*\d|\d", text):
        v = money(m.group())
        if v is not None:
            amounts.add(v)
    for m in re.finditer(r"\d[\d.,]*[.,]\s\d{2}(?!\d)", text):
        amounts.add(money(m.group()))
    for m in re.finditer(r"\d{1,4}\s*[-/. ,']+\s*(?:\d{1,2}|[A-Za-z]{3,9})\s*[-/. ,']+\s*\d{2,4}|[A-Za-z]{3,9}\.?\s*\d{1,2}\s*,?\s*\d{2,4}|\d{1,2}\s?[A-Za-z]{3}\s?\d{2,4}|\b\d{8}\b", text):
        if d := day(m.group(), month_first):
            dates.add(d)
    return {"amounts": amounts, "dates": dates, "flat": re.sub(r"[^A-Z0-9]", "", text.upper())}


def best_ratio(needle, hay):
    """How well a string fits its best place in the page text, from 0 to 1."""
    if not needle or not hay:
        return 0.0
    if needle in hay:
        return 1.0
    n, best = len(needle), 0.0
    blocks = SequenceMatcher(None, hay, needle, autojunk=False).get_matching_blocks()
    for b in sorted(blocks, key=lambda b: -b.size)[:4]:
        if b.size:
            a = max(b.a - b.b - 2, 0)
            best = max(best, SequenceMatcher(None, hay[a:a + n + 4], needle, autojunk=False).ratio())
    return best


def support(kind, value, idx, month_first=False):
    v = norm(kind, value, month_first)
    if v is None:
        return 0.0
    if kind == "money":
        return float(v in idx["amounts"])
    if kind == "date":
        return float(v in idx["dates"])
    if kind in ("id", "gstin"):
        fold = str.maketrans("OI", "01")
        return float(v in idx["flat"] or gstin_like(v) and v.translate(fold) in idx["flat"].translate(fold))
    return best_ratio(str(v), idx["flat"])


def places(kind, value, words, month_first=False, most=3):
    """Boxes where a value seems to stand, the best first. They are only shown to a person who checks it, nothing is decided by them.

    A date or a name is cut into several words, so runs of neighbours are compared too.
    """
    from .receiptbench import side_by_side
    v, found = norm(kind, value, month_first), []
    look = lambda s: (whole(s).replace(" ", "") if kind == "text" else letters(s)).translate(str.maketrans("OIL", "011"))
    want = look(value) if v is not None else ""
    if not want:
        return []
    for n, row in enumerate(side_by_side(words)):
        for i in range(len(row)):
            for j in range(i, min(i + (1 if kind == "money" else 8), len(row))):
                run = " ".join(w["t"] for w in row[i:j + 1])
                got = look(run)
                if kind not in ("money", "date"):
                    fit = 0.0 if len(got) < 0.7 * len(want) else SequenceMatcher(None, got, want, autojunk=False).ratio()
                elif got:
                    fit = float(norm(kind, run, month_first) == v)
                else:
                    fit = 0.0
                if fit >= 0.8:
                    found.append((-fit, j - i, n, i, j, [f(w["box"][k] for w in row[i:j + 1]) for k, f in enumerate((min, min, max, max))]))
                if len(got) > 1.4 * len(want) + 8:
                    break
    best = []
    for x in sorted(found):
        if len(best) < most and not any(x[2] == y[2] and x[3] <= y[4] and y[3] <= x[4] for y in best):
            best.append(x)
    return [x[5] for x in best]


def words_of(job):
    page, path = job
    im = ImageOps.exif_transpose(Image.open(path))
    w, h = im.size
    return {"id": page, "words": [[x["t"], *(round(v, 5) for v in (x["box"][0] / w, x["box"][1] / h, x["box"][2] / w, x["box"][3] / h))] for x in page_words(im)]}


def main():
    ap = argparse.ArgumentParser(description="Where every word stands on the pages, so that label.py --audit can show a person the place.")
    ap.add_argument("--data", default="data/pages")
    ap.add_argument("--out", default="data/pages/words.jsonl")
    ap.add_argument("--splits", nargs="+", default=["test", "calibrate", "fit"])
    a = ap.parse_args()
    from .data import load
    jobs, t0 = [(r["id"], Path(a.data) / r["image"]) for r in load(a.data) if r["split"] in a.splits], time.time()
    with Pool() as pool, open(a.out, "w", encoding="utf-8") as fh:
        for n, r in enumerate(pool.imap(words_of, jobs, 4), 1):
            fh.write(json.dumps(r, ensure_ascii=False) + "\n")
            if n % 200 == 0 or n == len(jobs):
                print(f"{n}/{len(jobs)} pages, {time.time() - t0:.0f} s", flush=True)


if __name__ == "__main__":
    main()
