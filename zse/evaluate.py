"""One command, all the numbers: python -m zse.evaluate runs/base --budget 0.01"""
import argparse
import json
import math
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd

from . import charts
from .decide import status
from .trust import AUDIT, SIGNALS, Trust, area, cutoff, judged, pages_needed, readings, table, units


def outcome(t, accept):
    accept = np.asarray(accept, bool) & t.read.to_numpy()
    wrong = accept & ~t.right.to_numpy()
    printed = t.printed.to_numpy()
    page = pd.factorize(t.id)[0]
    n = int(accept.sum())
    return {"fields": len(t), "printed": int(printed.sum()), "accepted": n, "wrong": int(wrong.sum()),
            "coverage": float((accept & printed).sum() / max(printed.sum(), 1)), "per_1000": 1000 * wrong.sum() / n if n else 0.0,
            "silent_share": float(np.mean(np.bincount(page, wrong) / np.bincount(page))) if len(t) else 0.0, "not printed": int((~printed).sum()), "invented": int((accept & ~printed).sum())}


def spread(t, accept, n=1000, seed=0):
    """95% range, resampling whole sellers."""
    accept = np.asarray(accept, bool) & t.read.to_numpy()
    code, k = units(t)
    tot = lambda m: np.bincount(code, m.astype(float), k)
    wrong, page = accept & ~t.right.to_numpy(), pd.factorize(t.id)[0]
    size = np.bincount(page)[page]
    a, w, share, pages = tot(accept), tot(wrong), tot(wrong / size), tot(1 / size)
    ap, p = tot(accept & t.printed.to_numpy()), tot(t.printed.to_numpy())
    i = np.random.default_rng(seed).integers(0, k, (n, k))
    cov, err = ap[i].sum(1) / np.maximum(p[i].sum(1), 1), 1000 * w[i].sum(1) / np.maximum(a[i].sum(1), 1)
    return {"coverage": np.percentile(cov, [2.5, 97.5]).tolist(), "per_1000": np.percentile(err, [2.5, 97.5]).tolist(),
            "silent_share": np.percentile(share[i].sum(1) / np.maximum(pages[i].sum(1), 1), [2.5, 97.5]).tolist()}


MAIN = ("Token probability", "Patram's stated confidence", "Two reads agree", "Yes, against a lookalike", "Everything together")
TOKENS = {"lo": "of its least certain token", "mean": "of its tokens on average", "gap": "seen as the lead over the next best token"}


def policies(t, token="lo"):
    tie = 0.001 * np.exp(t["mean"].to_numpy())
    col = lambda c: t[c].fillna(0).to_numpy(float)
    out = {"Token probability": col(token), "Sums and formats": col("rule_ok") - col("rule_bad") + tie}
    for name, c in (("Patram's stated confidence", "c_conf"), ("Asking it yes or no", "yes"), ("Yes, against a lookalike", "twin"), ("Two reads agree", "b_same"),
                    ("OCR witness", "wit"), ("Half-page read agrees", "d_same"), ("Repeated samples agree", "s_share")):
        if t[c].notna().any():
            out[name] = col(c) + tie
    return out


def curve(t, score):
    s, r, p = np.where(t.read, score, -np.inf), t.right.to_numpy(), t.printed.to_numpy()
    o = np.argsort(-s, kind="stable")
    o = o[np.isfinite(s[o])]
    acc, wrong = np.arange(1, len(o) + 1), np.cumsum(~r[o])
    x, y = np.cumsum(p[o]) / max(p.sum(), 1), 1000 * wrong / acc
    s = s[o]
    end = np.r_[s[1:] != s[:-1], True] if len(s) else np.array([], bool)
    return x[end], y[end]


def same_number(t, scores, ours, shares=(0.5, 0.7, 0.8, 0.9), n=1000, seed=0):
    """Wrong values when every method accepts the same number, the ones it is surest of. The cut-offs play no part in it.

    For every other method also how many more wrong ones it lets through than ours, with a 95% range from resampling whole sellers.
    """
    read = t.read.to_numpy()
    code, k = units(t[read])
    wrong = ~t.right.to_numpy()[read]
    times = np.vstack([np.ones(k), [np.bincount(c, minlength=k) for c in np.random.default_rng(seed).integers(0, k, (n, k))]])  # first row: the sellers as they are

    def through(score):
        o = np.argsort(-np.asarray(score, float)[read], kind="stable")
        w, bad = times[:, code[o]], wrong[o]
        taken, missed = np.cumsum(w, 1), np.cumsum(w * bad, 1)
        at = [np.minimum((taken < s * taken[:, -1:] - 1e-9).sum(1), len(o) - 1) for s in shares]
        return np.stack([missed[np.arange(len(w)), i] for i in at], 1)
    own, out = through(scores[ours]), {}
    for name, score in scores.items():
        m = through(score)
        more = np.percentile((m - own)[1:], [2.5, 97.5], axis=0).T
        out[name] = {str(s): {"accepted": math.ceil(s * read.sum() - 1e-9), "wrong": int(m[0, i]), "more than ours": int(m[0, i] - own[0, i]), "95% range": more[i].tolist()}
                     for i, s in enumerate(shares)}
    return out


def reach(t, scores, cuts, names=MAIN):
    """How many times as many values as now a method would have to accept to let this one through, for the method that comes to it first.

    Up to 1 the value is accepted by at least one of them today. Whoever judges the values in this order decides the table first and helps no method more than another.
    """
    best = np.full(len(t), np.inf)
    for name in names:
        if name in scores:
            s = np.where(t.read, scores[name], -np.inf)
            best = np.minimum(best, pd.Series(s).rank(ascending=False, method="max").to_numpy() / max((s >= cuts[name]).sum() if math.isfinite(cuts[name]) else 0, 1))
    return best


def by_status(t, score, cut):
    """The three ways a value can leave the system, the same rule as in decide.py."""
    say = np.array([status(c, r, cut) for c, r in zip(score, t.read)])
    here = lambda *m: int(np.logical_and.reduce([np.asarray(x, bool) for x in m]).sum())
    read, right, printed, passed, sent, none = t.read, t.right, t.printed, say == "accept", say == "review", say == "abstain"
    return {"accept": {"values": here(passed), "right": here(passed, right), "wrong": here(passed, ~right)},
            "review": {"values": here(sent), "right": here(sent, right), "wrong": here(sent, ~right)},
            "abstain": {"values": here(none), "really not on the page": here(none, ~read, ~printed), "on the page but not found": here(none, ~read, printed),
                        "read wrong and held back": here(none, read, ~right), "read right and held back": here(none, read, right)}}


def split(t):
    return (t[t.split == s] for s in ("fit", "calibrate", "test"))


def show(rows, head):
    print(f"\n{head}")
    print(f"{'':<30}{'accepted':>9}{'95% range':>16}{'wrong':>7}{'per 1,000':>11}{'95% range':>16}")
    for name, m in rows:
        c, e = m["range"]["coverage"], m["range"]["per_1000"]
        print(f"{name:<30}{m['coverage']:>9.1%}{f'{c[0]:.0%} to {c[1]:.0%}':>16}{m['wrong']:>7}{m['per_1000']:>11.1f}{f'{e[0]:.1f} to {e[1]:.1f}':>16}")


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("folder", nargs="+")
    ap.add_argument("--budget", type=float, default=0.01, help="share of a page's fields that may be silently wrong")
    ap.add_argument("--setting", default="base")
    ap.add_argument("--audit", default=AUDIT, help="what a person said about the values that differ from their label")
    ap.add_argument("--out", default="results")
    ap.add_argument("--quick", action="store_true", help="skip the leave-one-out tables")
    a = ap.parse_args(argv)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    t = table(readings(*a.folder, audit=a.audit))
    t = t[(t.setting == a.setting) & (t.damage == "none")].reset_index(drop=True)
    eyes = Counter(r["verdict"] for i, page in judged(a.audit).items() if i in set(t.id) for r in page.values())
    if eyes:
        print(f"checked by eye: {sum(eyes.values())} values. Patram wrong {eyes['patram'] + eyes['neither'] + eyes['absent']}, label wrong {eyes['label']}, same thing {eyes['same']}, cannot tell {eyes['unsure']}")
    home = t.source.isin(set(t[t.split == "calibrate"].source))  # the promise is only made for papers like the ones the cut-off is set on
    others, (fit, cal, test) = t[~home & (t.split == "test")], split(t[home])
    if min(map(len, (fit, cal, test))) == 0:
        raise SystemExit("Pages from all three splits are needed: fit, calibrate and test.")
    if cal.id.nunique() < pages_needed(a.budget):
        print(f"note: a {a.budget:.1%} budget needs at least {pages_needed(a.budget)} calibration pages, there are {cal.id.nunique()}")
    res = {"budget": a.budget, "checked by eye": dict(eyes), "pages": {s: int(x.id.nunique()) for s, x in (("fit", fit), ("calibrate", cal), ("test", test))}}

    model = Trust().fit(fit)
    print(f"{len(t)} field readings on {t.id.nunique()} pages. Trust model: {model.name} (lower is better: "
          + ", ".join(f"{k} {v:.4f}" for k, v in model.report.items()) + ")")
    s_cal, s_test = model.score(cal), model.score(test)
    cut = cutoff(s_cal, cal, a.budget)

    rows, curves = [], {}
    m = outcome(test, test.read)
    rows.append(("Patram alone, accept all", {**m, "range": spread(test, test.read)}))
    if test.c_conf.notna().any():
        high = (test.c_conf == 1).to_numpy()
        rows.append(("Patram alone, if it says high", {**outcome(test, high), "range": spread(test, high)}))
    f = fit[fit.read]
    ways = {c: area(f[c], ~f.right) for c in TOKENS}
    token = min(ways, key=ways.get)
    res["token probability"] = {"used": token, "area on the fit pages": ways}
    print(f"Token probability of a value: the probability {TOKENS[token]}. The fit pages say this is the best of three ways (" + ", ".join(f"{k} {v:.4f}" for k, v in ways.items()) + ")")
    p_cal, p_test, cuts = policies(cal, token), policies(test, token), {"Everything together": cut}
    for name in p_test:
        cuts[name] = c = cutoff(np.where(cal.read, p_cal[name], -np.inf), cal, a.budget)
        ok = p_test[name] >= c
        rows.append((name, {**outcome(test, ok), "cut": None if math.isinf(c) else c, "range": spread(test, ok)}))
    ok = s_test >= cut
    rows.append(("Everything together", {**outcome(test, ok), "cut": None if math.isinf(cut) else cut, "range": spread(test, ok)}))
    show(rows, f"Test pages, cut-offs set on the calibration pages for a {a.budget:.1%} error budget")
    res["policies"] = dict(rows)
    empty = rows[0][1]["not printed"]
    print(f"\n{empty} of the values asked for are not on the page. Given anyway: " + ", ".join(f"{name} {m['invented']}" for name, m in rows))

    res["same_number"] = level = same_number(test, {**p_test, "Everything together": s_test}, "Everything together")
    some = list(level["Everything together"])
    print(f"\nWrong values when every method accepts the same number\n{'':<30}" + "".join(f"{f'best {float(s):.0%}':>12}" for s in some) + f"{'more than ours at 80%':>28}")
    for name, m in level.items():
        lo, hi = m["0.8"]["95% range"]
        print(f"{name:<30}" + "".join(f"{m[s]['wrong']:>12}" for s in some) + ("" if name == "Everything together" else f"{m['0.8']['more than ours']:>12}, {lo:.0f} to {hi:.0f}"))
    print(f"{'values accepted':<30}" + "".join(f"{level['Everything together'][s]['accepted']:>12}" for s in some))
    kept = lambda m: f"{m['silent_share']:.2%} (95% range {m['range']['silent_share'][0]:.2%} to {m['range']['silent_share'][1]:.2%})"
    print(f"\nPromise: at most {a.budget:.1%} of a page's fields silently wrong. Measured on the test pages: {kept(rows[-1][1])}")
    strict = s_test >= cutoff(s_cal, cal, a.budget, sellers=True)
    res["every seller counts once"] = m = {**outcome(test, strict), "range": spread(test, strict)}
    print(f"The same with a cut-off for which every calibration seller counts once, because its receipts are not independent: {m['coverage']:.1%} accepted, measured {kept(m)}")

    res["status"] = three = by_status(test, s_test, cut)
    print("\nWhat happens to the values of the test pages")
    for name, m in three.items():
        print(f"  {name:<9}{m['values']:>6}   " + ", ".join(f"{k} {v}" for k, v in m.items() if k != "values"))

    def parts(x, good, what, head):
        rows = [(k, {**outcome(g, good[(x[what] == k).to_numpy()]), "range": spread(g, good[(x[what] == k).to_numpy()]), "patram_right": float(g.right.mean())})
                for k, g in x.groupby(what)]
        show(rows, head)
        return dict(rows)
    for what in ("source", "kind", "type", "field"):
        res[f"by_{what}"] = parts(test, ok, what, f"By {what}")
    if len(others):
        res["other_papers"] = parts(others, model.score(others) >= cut, "source", "Other papers, read with the same trust model and cut-off")

    curves["Everything together"] = curve(test, s_test)
    for name in ("Token probability", "Two reads agree", "Patram's stated confidence"):
        if name in p_test:
            curves[name] = curve(test, p_test[name])
    final = rows[-1][1]
    charts.tradeoff(curves, (final["coverage"], final["per_1000"]) if final["accepted"] else None, out / "tradeoff.png",
                    "More accepted, more wrong: the trade-off on real pages")
    res["area"] = {k: area(np.where(test.read, v, -np.inf)[test.read], ~test.right[test.read]) for k, v in {**p_test, "Everything together": s_test}.items()}
    grid = [0.002, 0.005, 0.01, 0.02, 0.03, 0.05]
    print("\nWhat a stricter or looser promise costs")
    res["budgets"], for_budget = [], {}
    for b in grid:
        for_budget[b] = c = cutoff(s_cal, cal, b)
        m = outcome(test, s_test >= c)
        res["budgets"].append({"budget": b, **m, "range": spread(test, s_test >= c)})
        print(f"  budget {b:>5.1%}   accepted {m['coverage']:>6.1%}   wrong per 1,000 {m['per_1000']:>6.1f}   measured silent share {m['silent_share']:.2%}")

    if not a.quick:
        worth = []
        for name in SIGNALS:
            if name == "value type" or not any(t[c].notna().any() for c in SIGNALS[name] if c in t) and name not in ("hidden states", "page familiarity"):
                continue
            less = Trust([s for s in SIGNALS if s != name], model.name if model.m is not None else None).fit(fit)
            only = Trust([name, "value type"], "logistic").fit(fit)
            get = lambda m: outcome(test, m.score(test) >= cutoff(m.score(cal), cal, a.budget))["coverage"]
            worth.append({"signal": name, "without": get(less), "alone": get(only)})
        print(f"\nWhat each signal is worth ({final['coverage']:.1%} accepted with all of them)\n{'':<22}{'accepted without it':>21}{'accepted with it alone':>24}")
        for w in worth:
            print(f"{w['signal']:<22}{w['without']:>21.1%}{w['alone']:>24.1%}")
        res["signals"] = worth
        away, what = [], "source" if cal.source.nunique() > 1 else "kind"
        for src in sorted(test[what].unique()):
            f, c, g = fit[fit[what] != src], cal[cal[what] != src], test[test[what] == src]
            if len(f) and len(c) and len(g):
                m = Trust(model=model.name if model.m is not None else None).fit(f)
                ok2 = m.score(g) >= cutoff(m.score(c), c, a.budget)
                away.append((src, {**outcome(g, ok2), "range": spread(g, ok2)}))
        show(away, f"Kept honest on papers it was never set up for (each {what}, with trust model and cut-off from the others only)")
        res[f"unseen_{what}"] = dict(away)

    import joblib
    joblib.dump({"trust": model.bare(), "cut": cut, "budget": a.budget, "token": token, "cuts": {**for_budget, a.budget: cut}}, out / "trust.joblib")
    both = pd.concat([test, cal, others])  # a wrong label on a calibration page moves the cut-off, so those are judged too
    s_others = model.score(others) if len(others) else np.array([])
    both["score"] = np.concatenate([s_test, s_cal, s_others])
    both["reach"] = np.concatenate([reach(x, {**policies(x, token), "Everything together": s}, cuts) if len(x) else [] for x, s in ((test, s_test), (cal, s_cal), (others, s_others))])
    both["accepted"] = both.score >= cut
    bad = both[both.read & ~both.right]
    with open(out / "disagreements.jsonl", "w", encoding="utf-8") as fh:
        for r in bad.sort_values("score", ascending=False).itertuples():
            fh.write(json.dumps({"id": r.id, "field": r.field, "value": r.value, "truth": r.truth, "score": round(float(r.score), 4),
                                 "accepted": bool(r.accepted), "reach": round(float(r.reach), 3)}, ensure_ascii=False) + "\n")
    print(f"\n{len(bad)} places on calibration and test pages where Patram and the label differ, {int(bad.accepted.sum())} of them accepted. Check them by eye: python -m zse.label --audit")
    (out / "numbers.json").write_text(json.dumps(res, indent=1, default=float))
    return res


if __name__ == "__main__":
    main()
