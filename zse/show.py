"""What Patram read beside the label, with its raw answers. Makes one page that stays on your own computer.

python -m zse.show runs/smoke --data data/pages --out data/look/smoke
python -m zse.show runs/smoke --data data/pages --out data/look/smoke --numbers results/smoke.json      also: how many pages fit in the hours we have
"""
import argparse
import html
import json
import math
import shutil
from collections import Counter
from pathlib import Path

import numpy as np

from .checks import money
from .data import SCHEMAS, load
from .look import CSS, ZOOM
from .run import jobs_for
from .trust import readings, table

MORE = """table{width:100%;border-collapse:collapse;font-size:15px}th{text-align:left;font-size:13px;color:#5c5c57;padding:6px 10px 6px 0}td{border-top:1px solid #e6e6e0;padding:8px 10px 8px 0;vertical-align:top;overflow-wrap:anywhere}
td.w{font-family:ui-monospace,Consolas,monospace}tr.d td{background:#fbeceb}tr.d td:last-child{color:#a3231c;font-weight:600}tr.s td:last-child{color:#1c6b2a}tr.u td{color:#5c5c57}
pre{white-space:pre-wrap;overflow-wrap:anywhere;font:13px/1.45 ui-monospace,Consolas,monospace;background:#f4f4f1;padding:10px;border-radius:8px;margin:4px 0 12px}summary{cursor:pointer;padding:6px 0;font-size:15px}
.t{background:#fff;border:1px solid #dcdcd6;border-radius:10px;padding:6px 16px 10px;margin:12px 0}.t a{color:#1f5fae}article{grid-template-columns:minmax(0,1fr) minmax(0,1.15fr)}small{color:#5c5c57;display:block}"""
PLAIN = {"seller": "Shop", "date": "Date of issue", "trip_date": "Day of the trip", "invoice_no": "Bill number", "tax_no": "Tax number", "total": "Total", "item_amounts": "Amounts of the items"}
ASKED = {"a": "First reading, the one that counts", "b": "Second reading, asked the other way round", "c": "Third reading, with its own confidence"}


def verdict(row):
    if row["right"]:
        return "s", "same" if row["read"] else "same: not there"
    if not row["printed"]:
        return "d", "label says not on the receipt"
    return "d", "differs" if row["read"] else "Patram says not there"


RULES = {"money": ("the amounts add up to it", "the amounts do not add up to it"), "id": ("check digit fits", "check digit does not fit"), "date": ("", "not a possible date")}


def signs(r, k, row=None):
    """What the checks say about one value, a list of short remarks."""
    a, b, kind, out = r["a"].get(k, {}), r.get("b", {}).get(k, {}), SCHEMAS[r["source"]][k]["type"], []
    if "lo" in a:
        out.append(f"own probability {math.exp(a['lo']):.0%}")
    if "from" in a:
        out.append("the only date it read, so it counts for both")
    if r.get("c", {}).get(k, {}).get("conf"):
        out.append(f"says its confidence is {r['c'][k]['conf']}" if r["c"][k]["conf"] in ("high", "medium", "low") else f"says it is {r['c'][k]['conf']} sure")
    if k in r.get("yes", {}):
        out.append(f"asked if it is right: yes {r['yes'][k]:.0%}")
    if (w := r.get("twin", {}).get(k)) and w["yes"] >= r["yes"][k]:
        out.append(f"the lookalike {w['v']} sounds just as good to it")
    if row and row["b_same"] < 1:
        out.append(f"second reading says {b.get('v') or 'not there'}")
    if b.get("mark"):
        out.append("marked as unclear")
    if row and kind in RULES and (row["rule_ok"] or row["rule_bad"]):
        out.append("a total of zero" if kind == "money" and money(a["v"]) == 0 else RULES[kind][int(row["rule_bad"])])
    return [x for x in out if x]


def page(runs, pictures):
    e, cards, differ, all_values, wrong = html.escape, [], [], 0, 0
    remarks = lambda *x: e(", ".join(signs(*x)))
    for i, r in enumerate(runs, 1):
        t, rows = {x["field"]: x for x in table([r]).to_dict("records")}, ""
        for k, f in SCHEMAS[r["source"]].items():
            v = r["a"].get(k, {}).get("v")
            v = ", ".join(map(str, v)) if isinstance(v, list) else v
            if k in t:
                kind, say = verdict(t[k])
                label, all_values, wrong = " or ".join(r["truth"][k]) or "not on the receipt", all_values + 1, wrong + (kind == "d")
                if kind == "d":
                    differ.append(f'<tr><td><a href="#p{i}">{i}. {e(PLAIN.get(k, k))}</a></td><td class="w">{e(label)}</td><td class="w">{e(v or "not there")}</td><td>{remarks(r, k, t[k])}</td></tr>')
            else:
                kind, say, label = "u", "not scored", "no label"
            rows += f'<tr class="{kind}"><td>{e(PLAIN.get(k, k))}<small>{remarks(r, k, t.get(k))}</small></td><td class="w">{e(label)}</td><td class="w">{e(v or "not there")}</td><td>{e(say)}</td></tr>'
        raw = "".join(f'<details{" open" if n == "a" else ""}><summary>{ASKED[n]}, {r.get(f"tokens_{n}", "?")} tokens{", CUT OFF" if n in r.get("cut", []) else ""}</summary><pre>{e(r[f"raw_{n}"])}</pre></details>' for n in "abc" if f"raw_{n}" in r)
        s = r["seconds"]
        cards.append(f'<article id="p{i}"><div class="pic"><img src="{e(pictures[r["id"]])}" alt="Receipt {i}" loading="lazy"></div><div class="lab"><h2>{i}. {e(r["id"].split("_", 1)[1])}</h2>'
                     f'<p class="name">{e(r.get("kind", ""))}, {e(r["split"])} page, {r["page"]["tokens"]:,} picture tokens, print scaled to {r["page"]["shrink"]:.0%}<br>{sum(s.values()):.0f} seconds: '
                     f'{", ".join(f"{k} {v:.0f}" for k, v in s.items() if v)}</p><table><tr><th>Value</th><th>Label</th><th>Patram</th><th></th></tr>{rows}</table>{raw}</div></article>')
    took = [sum(r["seconds"].values()) for r in runs]
    head = (f"<h1>{len(runs)} receipts as Patram read them</h1><p>{all_values} values have a label. On {wrong} of them Patram and the label differ. That does not say who is right.</p>"
            f"<p>{sum(took) / len(took):.0f} seconds a page on average, from {min(took):.0f} to {max(took):.0f}.</p>")
    top = f'<div class="t"><table><tr><th>Every value that differs</th><th>Label</th><th>Patram</th><th>What the checks say</th></tr>{"".join(differ)}</table></div>' if differ else ""
    return (f'<!doctype html><html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>What Patram read</title><style>{CSS}{MORE}</style>'
            f'<header>{head}{top}</header><main>{"".join(cards)}</main><script>{ZOOM}</script></html>')


CUTS = [("everything", {}), ("SROIE, CORD and VRDU 50 each", {"others": 50}), ("also fit 250", {"others": 50, "fit": 250}), ("also test 400 and calibrate 300", {"others": 50, "fit": 250, "test": 400, "calibrate": 300})]


def numbers(runs, rows, hours=20, start=0.0, notebooks=2):
    """Seconds a page, and what fits in the hours. The cuts come in the order that was decided before the test.

    start is the minutes a notebook needs before its first page. They cost hours too.
    """
    t, rng = table(runs), np.random.default_rng(0)
    took = np.array([sum(r["seconds"].values()) for r in runs])
    if runs[0].get("hands", 1) > 1:  # the times of pages read side by side overlap, so only the clock on the wall counts
        a_page = low = high = max(r["done"] for r in runs) / len(runs)
    else:
        a_page, (low, high) = took.mean(), np.percentile([rng.choice(took, len(took)).mean() for _ in range(4000)], [2.5, 97.5])
    first = notebooks * start / 60
    many, plans = Counter((r["source"] if r["source"] != "receiptbench" else r["split"]) for r in rows if r["split"] != "train"), {}
    for name, cut in CUTS:
        pages = {k: min(n, cut.get(k if k in ("test", "calibrate", "fit") else "others", n)) for k, n in many.items()}
        n = sum(pages.values())
        plans[name] = {"pages": n, **pages, "hours": round(first + n * a_page / 3600, 1), "hours, 95% range": [round(first + n * x / 3600, 1) for x in (low, high)], "fits": bool(first + n * high / 3600 <= hours)}
    return {"pages": len(runs), "pages read side by side": runs[0].get("hands", 1), "values with a label": len(t), "differ from the label": int((~t.right.astype(bool)).sum()),
            "seconds a page": {"mean": round(float(a_page), 1), "95% range of the mean": [round(float(low), 1), round(float(high), 1)], "quickest": round(float(took.min()), 1), "slowest": round(float(took.max()), 1)},
            "seconds for each part": {k: round(float(np.mean([r["seconds"].get(k, 0) for r in runs])), 1) for k in runs[0]["seconds"]},
            "longest answer in tokens": max(r[k] for r in runs for k in r if k.startswith("tokens_")), "answers cut off": sum(len(r.get("cut", [])) for r in runs), "minutes before the first page": start, "notebooks": notebooks, "hours we have": hours, "what fits": plans}


LATER = ["honesty", "damage", "resolution", "samples", "repair", "strength"]


def later(runs, rows):
    """Hours for the plans that come after the base run, from the seconds each part took here. More or fewer tiles are not allowed for."""
    part = {k: float(np.mean([r["seconds"].get(k, 0) for r in runs])) for k in ("open", "reads", "yes", "halves")}
    question, out = part["reads"] / sum(f"raw_{n}" in runs[0] for n in "abc"), {}
    for p in LATER:
        jobs = jobs_for(json.loads(Path(f"settings/{p}.json").read_text(encoding="utf-8")), rows)
        took = sum(part["open"] + question * (len(j["reads"]) + j["samples"]) + part["yes"] * bool(j["verify"]) + part["halves"] * bool(j["halves"]) for _, j in jobs)
        out[p] = {"pages": len({r["id"] for r, _ in jobs}), "readings": len(jobs), "hours": round(took / 3600, 1)}
    return {**out, "together": round(sum(x["hours"] for x in out.values()), 1)}


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("runs", nargs="+")
    ap.add_argument("--data", required=True)
    ap.add_argument("--out", default="data/look/readings")
    ap.add_argument("--numbers", help="save seconds a page and what fits here")
    ap.add_argument("--start", type=float, default=0.0, help="minutes a notebook needs before its first page")
    a = ap.parse_args()
    rows = load(a.data)
    out, runs, at = Path(a.out), readings(*a.runs), {r["id"]: r["image"] for r in rows}
    (out / "pics").mkdir(parents=True, exist_ok=True)
    for r in runs:
        shutil.copy(Path(a.data) / at[r["id"]], out / "pics")
    (out / "index.html").write_text(page(runs, {k: f"pics/{Path(v).name}" for k, v in at.items()}), encoding="utf-8")
    print(f"wrote {out / 'index.html'}, {len(runs)} pages")
    if a.numbers:
        found = {**numbers(runs, rows, start=a.start), "the later tests": later(runs, rows)}
        Path(a.numbers).write_text(json.dumps(found, indent=1))
        print(json.dumps(found, indent=1))
