"""What the page's own rules can and cannot catch, measured on the true labels. Needs no GPU.

For every field: how often the rule has something to say, how often it complains about a correct value,
and how often it notices when one digit of that value is misread.
"""
import argparse
import json
import random
from collections import defaultdict

from .checks import gstin_digit, gstin_ok, rule_states
from .data import SCHEMAS, habits, load

LOOKALIKE = {"0": "689", "1": "74", "2": "7", "3": "85", "4": "91", "5": "63", "6": "850", "7": "12", "8": "360", "9": "407"}


def misread(s, rng):
    spots = [i for i, c in enumerate(s) if c.isdigit()]
    if not spots:
        return None
    i = rng.choice(spots)
    return s[:i] + rng.choice(LOOKALIKE[s[i]]) + s[i + 1:]


def measure(rows, tries=5, seed=0, slack=None, unit=0):
    rng = random.Random(seed)
    t = defaultdict(lambda: dict(n=0, backed=0, alarm=0, tried=0, caught=0))
    for r in rows:
        schema = SCHEMAS[r["source"]]
        mf, tol = habits(r)
        tol = tol if slack is None else slack
        val = {k: (r["truth"].get(k) or [None])[0] for k in schema}
        base = rule_states(schema, val, r.get("items", ()), mf, tol, unit)
        for k, f in schema.items():
            if val[k] is None:
                continue
            c = t[(r["source"], k, f["type"])]
            c["n"] += 1
            c["backed"] += base[k] > 0
            c["alarm"] += base[k] < 0
            if base[k] < 0:
                continue
            for _ in range(tries):
                bad = misread(str(val[k]), rng)
                if bad is None:
                    break
                c["tried"] += 1
                c["caught"] += rule_states(schema, {**val, k: bad}, r.get("items", ()), mf, tol, unit)[k] < 0
    return t


def gstin_power(n=20000, seed=0):
    rng, caught, tried = random.Random(seed), 0, 0
    abc = "ABCDEFGHIJKLMNOPQRSTUVWXYZ"
    alike = {**LOOKALIKE, "B": "8", "S": "5", "Z": "2", "O": "0", "I": "1", "G": "6", "D": "0", "T": "7"}
    for _ in range(n):
        g = f"{rng.randint(1, 37):02d}" + "".join(rng.choice(abc) for _ in range(5)) + f"{rng.randint(0, 9999):04d}" + rng.choice(abc) + "1Z"
        g += gstin_digit(g)
        i = rng.choice([i for i, c in enumerate(g) if c in alike])
        tried += 1
        caught += not gstin_ok(g[:i] + rng.choice(alike[g[i]]) + g[i + 1:])
    return caught, tried


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data")
    ap.add_argument("--out", default="results/rule_power.json")
    a = ap.parse_args()
    t = measure(load(a.data))
    print(f"{'source':<8}{'field':<15}{'type':<7}{'values':>7}{'rule confirms':>15}{'false alarm':>13}{'misreads caught':>17}")
    out = []
    for (s, k, ty), c in t.items():
        row = dict(source=s, field=k, type=ty, **c)
        out.append(row)
        caught = f"{c['caught'] / c['tried']:.1%}" if c["tried"] else "no digits"
        print(f"{s:<8}{k:<15}{ty:<7}{c['n']:>7}{c['backed'] / c['n']:>15.1%}{c['alarm'] / c['n']:>13.1%}{caught:>17}")
    amounts = [r for r in load(a.data) if r["source"] == "cord"]
    sweep = []
    if amounts:
        print("\nHow much rounding to forgive in the sum check (CORD amounts):")
        print(f"{'forgive up to':>14}{'false alarm':>13}{'misreads caught':>17}")
        for tol, unit in [(t, 0) for t in (0, 1, 10, 50, 100, 500, 1000, 5000)] + [(1, 100), (1, 500), (1, 1000)]:
            m = [c for (_, _, ty), c in measure(amounts, slack=tol, unit=unit).items() if ty == "money"]
            row = dict(slack=tol, unit=unit, false_alarm=sum(c["alarm"] for c in m) / sum(c["n"] for c in m),
                       caught=sum(c["caught"] for c in m) / sum(c["tried"] for c in m))
            sweep.append(row)
            print(f"{f'{tol} or to {unit}s' if unit else tol:>14}{row['false_alarm']:>13.1%}{row['caught']:>17.1%}")
    g = gstin_power()
    print(f"\nGSTIN check digit, one look-alike character swapped: {g[0]} of {g[1]} caught")
    from pathlib import Path
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps({"fields": out, "rounding_sweep": sweep, "gstin": g}, indent=1))


if __name__ == "__main__":
    main()
