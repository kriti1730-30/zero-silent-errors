"""Reads pages with Patram under one or more settings and writes down every measurement. Can be stopped and started again.

python -m zse.run settings/base.json --data data --out runs/base --shard 0/4
"""
import argparse
import json
import multiprocessing
import random
import sys
import time
import traceback
import zlib
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

from . import damage, prompts, witness
from .checks import blank, decoy, money, norm, rule_states
from .data import SCHEMAS, habits, load

DEFAULT = {"name": "base", "max_crops": 24, "reads": ["a", "b", "c"], "verify": True, "hidden": True, "halves": False,
           "samples": 0, "temperature": 0.7, "damage": None, "level": 0, "dial": None, "witness": True, "restore": None}
TILE, MARGIN = 266, 112


def shrink(w, h, max_crops):
    """How much the page is scaled when it is laid over at most max_crops tiles. Below 1 the print gets smaller."""
    best_up, best_down = None, 0
    for r in range(1, max_crops + 1):
        for c in range(1, max_crops // r + 1):
            s = min(r * TILE / max(h - MARGIN, 1), c * TILE / max(w - MARGIN, 1))
            if s >= 1:
                best_up = s if best_up is None else min(best_up, s)
            else:
                best_down = max(best_down, s)
    return best_up or best_down


def look(im):
    g = cv2.cvtColor(np.array(im), cv2.COLOR_RGB2GRAY)
    s = 1000 / g.shape[1]
    small = cv2.resize(g, None, fx=s, fy=s, interpolation=cv2.INTER_AREA if s < 1 else cv2.INTER_LINEAR)
    lo, hi = np.percentile(small, [2, 90])
    return {"w": im.width, "h": im.height, "sharp": round(float(np.log1p(cv2.Laplacian(small, cv2.CV_32F).var())), 4),
            "contrast": round(float(hi - lo), 2), "light": round(float(np.median(small)), 2)}


def clean_up(im, how):
    """Plain repairs that never invent strokes: even out the light, stretch the contrast, sharpen a little."""
    if not how:
        return im
    a = np.array(im)
    paper = cv2.blur(cv2.resize(a, None, fx=0.125, fy=0.125, interpolation=cv2.INTER_AREA), (15, 15))
    a = cv2.divide(a, cv2.resize(paper, (a.shape[1], a.shape[0]), interpolation=cv2.INTER_LINEAR), scale=235)
    if how == "sharpen":
        a = cv2.addWeighted(a, 1.6, cv2.GaussianBlur(a, (0, 0), 1.4), -0.6, 0)
    return Image.fromarray(a)


def prepare(job):
    root, page, s = job
    im = Image.open(Path(root) / page["image"]).convert("RGB")
    im, truth, extra = damage.apply(im, page, s["damage"], s["level"])
    im = clean_up(im, s["restore"])
    words = witness.page_words(im) if s["witness"] else []
    return page, s, im, truth, extra, words, look(im)


def halves(reader, im, schema, max_crops):
    """Two overlapping halves read at full size, for pages whose print would otherwise be shrunk."""
    if im.height >= im.width:
        parts = [im.crop((0, 0, im.width, int(im.height * 0.58))), im.crop((0, int(im.height * 0.42), im.width, im.height))]
    else:
        parts = [im.crop((0, 0, int(im.width * 0.58), im.height)), im.crop((int(im.width * 0.42), 0, im.width, im.height))]
    best = {k: {"v": None} for k in schema}
    for p in parts:
        a = reader.ask(reader.open(p, max_crops), [prompts.read_part(schema)])[0]
        for k, f in prompts.parse(a.text, schema).items():
            c = prompts.confidence(a, f["span"])
            if f["v"] is not None and c and (best[k]["v"] is None or c["mean"] > best[k]["mean"]):
                best[k] = {"v": f["v"], **c}
    return prompts.one_date(best, schema)


def measure(reader, page, s, im, truth, extra, words, seen, keep):
    schema, (mf, slack) = SCHEMAS[page["source"]], habits(page)
    t0 = time.time()
    view = reader.open(im, s["max_crops"])
    t1 = time.time()
    rec = {"id": page["id"], "source": page["source"], "split": page["split"], "group": page["group"], "setting": s["name"],
           "damage": s["damage"], "level": s["level"], "truth": truth, **extra, **{k: page[k] for k in ("kind", "order", "slack") if k in page},
           "page": {**seen, "shrink": round(shrink(im.width, im.height, s["max_crops"]), 3), "tokens": view.tokens}}
    answers = reader.ask(view, [prompts.READS[r](schema) for r in s["reads"]], max_new=420, hidden=s["hidden"])
    t2 = time.time()
    first, vectors = None, {}
    for name, a in zip(s["reads"], answers):
        if not np.isfinite(a.logp).all():
            raise ValueError(f"reading {name} has a probability that is not a number")  # happens when a half precision card overflows
        got = prompts.one_date(prompts.parse(a.text, schema), schema)
        first = first or got
        rec[name] = {k: {"v": f["v"], **{x: f[x] for x in ("mark", "conf", "from") if f.get(x)},
                         **(prompts.confidence(a, f["span"]) or {})} for k, f in got.items()}
        rec[f"raw_{name}"], rec[f"tokens_{name}"] = a.text, len(a.ids)
        rec[f"each_{name}"] = {"logp": [round(x, 3) for x in a.logp], "gap": [round(x, 2) for x in a.margin], "ends": a.ends}  # enough to parse the answer anew later
        if a.cut:
            rec.setdefault("cut", []).append(name)
        if s["hidden"] and name == s["reads"][0]:
            for k, f in got.items():
                if pos := prompts.tokens_of(a, f["span"]):
                    vectors[k] = a.hidden[pos].float().mean(0).numpy().astype(np.float16)
    asked = [k for k, f in schema.items() if f["scored"] and first[k]["v"] is not None and k in truth]
    if s["verify"] and asked:
        # the same question about a lookalike with one character changed: if that sounds as good to Patram, its yes is worth little
        twins = {k: decoy(schema[k]["type"], first[k]["v"], prompts.doubts(answers[0], first[k]["span"]), mf) for k in asked}
        pairs = [(k, first[k]["v"]) for k in asked] + [(k, w) for k, w in twins.items() if w]
        said = [round(p, 5) for p in reader.yes(view, [prompts.check(schema[k].get("name", schema[k]["ask"]), v) for k, v in pairs])]
        rec["yes"] = dict(zip(asked, said))
        rec["twin"] = {k: {"v": w, "yes": p} for (k, w), p in zip(pairs[len(asked):], said[len(asked):])}
    t3 = time.time()
    if s["samples"]:
        more = reader.ask(view, [prompts.read_a(schema)] * s["samples"], max_new=420, temperature=s["temperature"], seed=11)
        rec["samples"] = [{k: f["v"] for k, f in prompts.one_date(prompts.parse(a.text, schema), schema).items()} for a in more]
    t4 = time.time()
    if s["halves"] and rec["page"]["shrink"] < 0.9:
        rec["d"] = halves(reader, im, schema, s["max_crops"])
    t5 = time.time()
    if words:
        idx = witness.index(words, mf)
        rec["witness"] = {k: round(witness.support(schema[k]["type"], first[k]["v"], idx, mf), 3) for k in asked}
    items = first.get("item_amounts", {}).get("v") or []
    rec["rule"] = rule_states(schema, {k: f["v"] for k, f in first.items() if not isinstance(f["v"], list)},
                              items if isinstance(items, list) else [], mf, slack)
    rec["seconds"] = {"open": round(t1 - t0, 2), "reads": round(t2 - t1, 2), "yes": round(t3 - t2, 2),
                      "samples": round(t4 - t3, 2), "halves": round(t5 - t4, 2)}
    if keep and vectors:
        np.savez_compressed(keep, feature=np.asarray(view.feature, np.float16), **vectors)
    return rec


def jobs_for(plan, rows):
    want = plan.get("pages", {})
    rows = [r for r in rows if r["source"] in want.get("sources", list(SCHEMAS)) and r["split"] in want.get("splits", ["fit", "calibrate", "test"])]
    if want.get("with_box"):
        rows = [r for r in rows if r["boxes"].get("total") or r["boxes"].get("gross_amount")]
    if n := want.get("per_source"):
        picked = []
        for src in dict.fromkeys(r["source"] for r in rows):
            some = sorted((r for r in rows if r["source"] == src), key=lambda r: r["id"])
            random.Random(want.get("seed", 3)).shuffle(some)
            picked += some[:n]
        rows = picked
    return [(r, {**DEFAULT, **s}) for s in plan["runs"] for r in rows]


def main(argv=None, reader=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("plan")
    ap.add_argument("--data", default="data")
    ap.add_argument("--out", required=True)
    ap.add_argument("--shard", default="0/1")
    ap.add_argument("--adapter")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--backwards", action="store_true", help="begin with the last page, for a second machine that works on the same plan")
    ap.add_argument("--minutes", type=float, default=0, help="stop cleanly after this long")
    ap.add_argument("--stop-at", type=float, default=0, help="stop cleanly at this moment, in seconds since 1970. For several plans that share one time limit")
    ap.add_argument("--hands", type=int, default=1, help="pages read side by side, 2 is for a model that is spread over two cards")
    a = ap.parse_args(argv)
    shard, shards = map(int, a.shard.split("/"))
    out = Path(a.out)
    (out / "hidden").mkdir(parents=True, exist_ok=True)
    log = out / f"readings-{shard}of{shards}.jsonl"
    done = set()
    for f in out.glob("readings-*.jsonl"):
        for line in open(f, encoding="utf-8"):
            try:
                r = json.loads(line)
                done.add((r["id"], r["setting"], r["damage"], r["level"]))
            except json.JSONDecodeError:
                pass  # a line that was being written when the machine stopped
    jobs = jobs_for(json.loads(Path(a.plan).read_text()), load(a.data))
    jobs.sort(key=lambda j: zlib.crc32(j[0]["id"].encode()))  # mixed, so that a run that ends early still has pages of every set
    jobs = [j for i, j in enumerate(jobs) if i % shards == shard and (j[0]["id"], j[1]["name"], j[1]["damage"], j[1]["level"]) not in done]
    jobs = jobs[::-1] if a.backwards else jobs
    jobs = jobs[:a.limit] if a.limit else jobs
    print(f"{len(done)} readings on file, {len(jobs)} to go in this shard", flush=True)
    if not jobs or (a.stop_at and time.time() > a.stop_at):
        return
    if reader is None:
        from .reader import Reader
        t0 = time.time()
        reader = Reader.load(a.adapter)
        facts = {"seconds to load": round(time.time() - t0), **reader.machine()}
        (out / f"machine-{shard}of{shards}.json").write_text(json.dumps(facts, indent=1))
        print(facts, flush=True)
    if len({s["dial"] for _, s in jobs}) > 1:
        a.hands = 1  # the dial turns the whole model
    reader.hands = a.hands
    if a.hands > 1:
        sys.setswitchinterval(1e-5)  # threads hand over after every step on the card. With the usual 5 ms each of these would be a wait

    def read(soon):
        page, s, im, truth, extra, words, seen = soon.result()
        if s["dial"] is not None:
            reader.dial(s["dial"])
        keep = out / "hidden" / f"{page['id']}__{s['name']}_{s['damage']}_{s['level']}.npz" if s["hidden"] else None
        return {**measure(reader, page, s, im, truth, extra, words, seen, keep), "hands": a.hands, "done": round(time.time() - t0, 1)}

    t0 = time.time()
    fresh = multiprocessing.get_context("spawn")  # a fork would inherit the GPU
    with ProcessPoolExecutor(2, mp_context=fresh) as pool, ThreadPoolExecutor(a.hands) as hands, open(log, "a", encoding="utf-8") as fh:
        ahead, todo, failed = [], iter(jobs), []
        for i in range(1, len(jobs) + 1):
            while len(ahead) < 3 + a.hands and (j := next(todo, None)):
                ahead.append((j[0]["id"], hands.submit(read, pool.submit(prepare, (a.data, *j)))))
            name, soon = ahead.pop(0)
            try:
                fh.write(json.dumps(soon.result(), ensure_ascii=False) + "\n")
                fh.flush()
            except Exception:  # one bad page must not end a night of work, many of them must
                traceback.print_exc()
                failed.append(name)
                if len(failed) > 3 and len(failed) > 0.05 * i:
                    raise
            spent = time.time() - t0
            if i in (1, 2, 5, len(jobs)) or i % 20 == 0:
                print(f"{i}/{len(jobs)}  {spent / i:.1f}s a page  about {spent / i * (len(jobs) - i) / 60:.0f} min left", flush=True)
            if (a.minutes and spent > a.minutes * 60) or (a.stop_at and time.time() > a.stop_at):
                print("time is up, run the same command again to go on")
                for _, f in ahead:
                    f.cancel()
                break
        if failed:
            print(f"{len(failed)} pages failed and are not in the results: {', '.join(failed)}")


if __name__ == "__main__":
    main()
