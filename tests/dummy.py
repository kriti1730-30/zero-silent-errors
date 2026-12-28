"""Made-up readings for testing the code paths. They say nothing about Patram and must never be reported."""
import json
import random
from pathlib import Path

import numpy as np

from zse.audit import misread
from zse.checks import rule_states
from zse.data import SCHEMAS, habits


def dummy(rows, out, setting="base", damage=None, level=0, seed=0, doubt=0.35, skill=1.0, also=None):
    out = Path(out)
    (out / "hidden").mkdir(parents=True, exist_ok=True)
    with open(out / "readings-0of1.jsonl", "a", encoding="utf-8") as fh:
        for r in rows:
            rng = random.Random(f"{r['id']}{setting}{damage}{level}{seed}")
            nrng, schema = np.random.default_rng(rng.randrange(1 << 30)), SCHEMAS[r["source"]]
            hard = {"money": 0.09, "date": 0.08, "id": 0.1, "gstin": 0.1, "text": 0.15}
            truth = r["truth"]
            rec = {"id": r["id"], "source": r["source"], "split": r["split"], "group": r["group"], "setting": setting, "damage": damage, "level": level,
                   "truth": truth, **{k: r[k] for k in ("kind", "order", "slack") if k in r}, "page": {"sharp": rng.uniform(4, 8), "contrast": rng.uniform(40, 200), "shrink": 1.0, "tokens": 1500},
                   "a": {}, "b": {}, "c": {}, "yes": {}, "twin": {}, "witness": {}, "rule": {}, "seconds": {"open": 2.0, "reads": 4.0}}
            vec = {}
            for k, v in truth.items():
                if not schema[k]["scored"]:
                    continue
                kind = schema[k]["type"]
                p = min(hard[kind] / skill * (1 + 0.9 * level), 0.9)
                bad = rng.random() < p
                if v:
                    a = misread(v[0], rng) or v[0][:-2] + "XQ" if bad else v[0]
                else:
                    a, bad = ("12.00", True) if rng.random() < 0.08 else (None, False)
                if a is None:
                    rec["a"][k] = rec["b"][k] = rec["c"][k] = {"v": None}
                    continue
                sure = bad and rng.random() > 1 - doubt * 0.4
                lo = -abs(rng.gauss(1.0, 0.7)) if bad and not sure else -abs(rng.gauss(0.05, 0.12))
                again = a if (rng.random() < (0.45 if bad else 0.97)) else (v[0] if v else None)
                rec["a"][k] = {"v": a, "lo": lo, "mean": lo / 4, "gap": max(0.05, 3 + 2 * lo), "n": 5}
                rec["b"][k] = {"v": again, "lo": lo * 1.1, "mark": "slight" if bad and rng.random() < 0.3 else ""}
                rec["c"][k] = {"v": a, "conf": "medium" if bad and rng.random() < 0.3 else "high"}
                rec["yes"][k] = min(max(rng.gauss(0.75 if bad else 0.95, 0.1), 0), 1)
                rec["twin"][k] = {"v": "x", "yes": min(max(rec["yes"][k] - rng.gauss(0.1 if bad else 0.5, 0.2), 0), 1)}
                rec["witness"][k] = float(rng.random() < (0.05 if bad else 0.6))
                vec[k] = (nrng.normal(0, 1, (2, 32)) + (0.8 if bad else 0) * np.linspace(-1, 1, 32)).astype(np.float16)
            rec["rule"] = rule_states(schema, {k: x.get("v") for k, x in rec["a"].items()}, r.get("items", ()), *habits(r))
            np.savez_compressed(out / "hidden" / f"{r['id']}__{setting}_{damage}_{level}.npz",
                                feature=nrng.normal(0, 1, 24).astype(np.float16), **vec)
            fh.write(json.dumps({**rec, **(also(rec, rng) if also else {})}) + "\n")
