"""Turns Patram's measurements into one number per value, the chance that it is right, and finds the cut-off that keeps a promise."""
import copy
import json
import math
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.special import expit
from sklearn.decomposition import PCA
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GroupKFold
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from .checks import gstin_like, near, norm, right, same
from .data import SCHEMAS, habits, listed
from .receiptbench import fixes, mend

warnings.filterwarnings("ignore", category=FutureWarning, module="sklearn")
AUDIT = Path("labels/audit.jsonl")
TYPES = ["money", "date", "id", "gstin", "text"]
SIGNALS = {
    "token probability": ["lo", "mean", "gap", "len"],
    "second read": ["b_same", "b_lo", "b_mark"],
    "stated confidence": ["c_same", "c_conf"],
    "yes or no check": ["yes"],
    "lookalike check": ["twin"],
    "sums and formats": ["rule_ok", "rule_bad", "lent"],
    "OCR witness": ["wit"],
    "half-page read": ["d_same", "d_none"],
    "repeated samples": ["s_share"],
    "hidden states": ["probe"],
    "page familiarity": ["far"],
    "picture quality": ["sharp", "contrast", "shrink"],
    "value type": ["t_" + t for t in TYPES],
}


def judged(path=AUDIT):
    """page -> field -> what a person said who compared Patram's value and the label with the picture (label.py --audit). The last answer counts."""
    said = {}
    for line in open(path, encoding="utf-8") if path and Path(path).exists() else ():
        r = json.loads(line)
        said.setdefault(r["id"], {})[r["field"]] = r
    return said


def corrected(truth, said):
    """The label as it should have been."""
    truth = dict(truth)
    for f, r in said.items():
        if f not in truth:
            continue
        if r["verdict"] == "label":
            truth[f] = [r["value"]]
        elif r["verdict"] == "same":
            truth[f] = truth[f] + [r["value"]]
        elif r["verdict"] == "neither" and r.get("typed"):
            truth[f] = [r["typed"]]
        elif r["verdict"] == "absent":
            truth[f] = []
    return truth


def readings(*folders, audit=AUDIT):
    out = []
    for d in folders:
        for f in sorted(Path(d).glob("readings-*.jsonl")):
            for line in open(f, encoding="utf-8"):
                try:
                    out.append({**json.loads(line), "folder": str(d)})
                except json.JSONDecodeError:
                    pass
    seen, said, seen_by_eye = {}, fixes(), judged(audit)
    for r in listed(out):
        if r["source"] == "receiptbench" and not r["damage"]:  # corrections may be younger than the reading
            r["truth"] = mend(r["truth"], said.get(r["id"].removeprefix("receiptbench_"), {}))
        if not r.get("erased"):  # a value that was painted out stays out
            r["truth"] = corrected(r["truth"], seen_by_eye.get(r["id"], {}))
        seen[(r["folder"], r["id"], r["setting"], r["damage"], r["level"])] = r
    return list(seen.values())


def alike(kind, a, b, mf):
    if norm(kind, a, mf) is None and norm(kind, b, mf) is None:
        return 1.0
    if same(kind, a, b, mf):
        return 1.0
    return near(a, b) ** 4 if kind == "text" and a and b else 0.0


def odds(p):
    p = min(max(p, 1e-4), 1 - 1e-4)
    return math.log(p / (1 - p))


def stated(conf):
    """What Patram says about its own certainty as a number from 0 to 1. It may answer with a word or with a number up to 100."""
    if conf in ("high", "medium", "low"):
        return {"high": 1.0, "medium": 0.5, "low": 0.0}[conf]
    try:
        n = float(conf)
        return min(max(n / 100 if n > 1 else n, 0.0), 1.0)
    except (TypeError, ValueError):
        return 0.5


def table(records, base="a"):
    rows = []
    for r in records:
        schema, mf = SCHEMAS[r["source"]], habits(r)[0]
        for k, truth in r["truth"].items():
            f = schema.get(k)
            if not f or not f["scored"] or k not in r[base]:
                continue
            a, kind = r[base][k], f["type"]
            v = a.get("v")
            if f.get("rule") == "gstin" and gstin_like(v):  # judged by what was read, never by the label
                kind = "gstin"
            look = lambda name: r.get(name, {}).get(k, {})
            sample = [alike(kind, v, s.get(k), mf) for s in r.get("samples", [])]
            rule = r.get("rule", {}).get(k, 0)
            row = {
                "folder": r.get("folder", ""), "id": r["id"], "source": r["source"], "split": r["split"], "group": r["group"],
                "kind": r.get("kind", r["source"]), "order": mf, "setting": r["setting"], "damage": r["damage"] or "none", "level": r["level"], "field": k, "type": kind,
                "value": v, "truth": truth, "printed": bool(truth), "right": bool(v is not None and v in truth or right(f.get("match", kind), v, truth, mf)),
                "planted": r.get("planted"), "erased": r.get("erased"),
                "lo": max(a.get("lo", -9.0), -9.0), "mean": max(a.get("mean", -5.0), -5.0), "gap": a.get("gap", 0.0), "len": math.log1p(a.get("n", 0)),
                "yes": r.get("yes", {}).get(k, np.nan), "twin": odds(r["yes"][k]) - odds(r["twin"][k]["yes"]) if k in r.get("twin", {}) else np.nan, "rule_ok": float(rule > 0), "rule_bad": float(rule < 0), "lent": float("from" in a),
                "wit": r.get("witness", {}).get(k, np.nan),
                "s_share": float(np.mean(sample)) if sample else np.nan,
                "sharp": r["page"]["sharp"], "contrast": r["page"]["contrast"], "shrink": min(r["page"]["shrink"], 1.0),
                "seconds": sum(r["seconds"].values()), "seconds_open": r["seconds"]["open"], "tokens": r["page"]["tokens"]}
            for name in ("b", "c", "d"):
                row[f"{name}_same"] = alike(kind, v, look(name).get("v"), mf) if name in r else np.nan
            row["b_lo"] = max(look("b").get("lo", -9.0), -9.0) if "b" in r else np.nan
            row["b_mark"] = {"slight": 0.5, "heavy": 1.0}.get(look("b").get("mark"), 0.0)
            row["c_conf"] = stated(look("c").get("conf")) if "c" in r else np.nan
            row["d_none"] = float("d" in r and look("d").get("v") is None)
            row.update({"t_" + t: float(kind == t) for t in TYPES})
            rows.append(row)
    t = pd.DataFrame(rows)
    t["read"] = t["value"].notna()
    return t


def units(t):
    """What is drawn again for a 95% range: whole sellers, because their receipts look alike and fail together. Whole pages where the seller is not known."""
    code, names = pd.factorize(np.where(t.group == "?", t.id, t.group))
    return code, len(names)


def hidden(t):
    """Patram's own inner state while it wrote each value, if it was saved."""
    out, cache = [None] * len(t), {}
    for i, (d, page, s, dam, lev, k) in enumerate(zip(t.folder, t.id, t.setting, t.damage, t.level, t.field)):
        f = Path(d) / "hidden" / f"{page}__{s}_{None if dam == 'none' else dam}_{lev}.npz"
        if f not in cache:
            cache = {f: dict(np.load(f)) if f.exists() else {}}
        if k in cache[f]:
            out[i] = cache[f][k].astype(np.float32).ravel()
    return out


class Plain:
    """A fitted scaler, PCA and logistic regression as bare numbers. The library's own objects only open with the version that saved them."""

    PARTS = {StandardScaler: ("scale", "mean_", "scale_"), PCA: ("turn", "mean_", "components_"), LogisticRegression: ("weigh", "intercept_", "coef_")}

    def __init__(self, steps):
        self.steps = steps

    @classmethod
    def of(cls, m):
        """The same thing as numbers, or m itself where that does not work, for example with trees."""
        steps = [s for _, s in getattr(m, "steps", [])]
        if not steps or any(type(s) not in cls.PARTS for s in steps):
            return m
        return cls([(cls.PARTS[type(s)][0], *(np.array(getattr(s, a)) for a in cls.PARTS[type(s)][1:])) for s in steps])

    def transform(self, x):
        for kind, a, b in self.steps:
            x = (x - a.astype(x.dtype)) / b.astype(x.dtype) if kind == "scale" else x @ b.T - a.reshape(1, -1) @ b.T if kind == "turn" else x @ b.T + a
        return x

    def decision_function(self, x):
        return self.transform(x).ravel()

    def predict_proba(self, x):
        p = expit(self.decision_function(x))
        return np.column_stack([1 - p, p])


def page_features(t):
    """One picture vector per page, taken from Patram's own picture side."""
    out = {}
    for d, page, s, dam, lev in t[["folder", "id", "setting", "damage", "level"]].drop_duplicates().itertuples(index=False):
        f = Path(d) / "hidden" / f"{page}__{s}_{None if dam == 'none' else dam}_{lev}.npz"
        if f.exists():
            with np.load(f) as z:
                if "feature" in z:
                    out[(page, s, dam, lev)] = z["feature"].astype(np.float32)
    return out


class Known:
    """How far a page lies from the pages this was set up on: mean distance to its five nearest.

    With about a thousand pages the exact index answers in microseconds. Cells, graphs and hashing only start to pay
    at a hundred times that many (measured in docs/METHODS.md).
    """

    def __init__(self, dims=32, k=5):
        self.dims, self.k = dims, k

    def _near(self, x, k):
        try:
            import faiss
            index = faiss.IndexFlatL2(self.x.shape[1])
            index.add(self.x)
            d, i = index.search(x, k)
        except ImportError:
            d = ((x[:, None] - self.x[None]) ** 2).sum(-1)
            i = np.argsort(d, 1, kind="stable")[:, :k]
            d = np.take_along_axis(d, i, 1)
        return np.sqrt(np.maximum(d, 0)), i

    def fit(self, feats, who):
        """who: page to seller. The distance of a known page is taken to the pages of other sellers, because a new page has no page of its own seller here either."""
        keys, x = list(feats), np.stack(list(feats.values()))
        self.m = make_pipeline(StandardScaler(), PCA(min(self.dims, len(x) // 3, x.shape[1]), random_state=0)).fit(x)
        self.x = np.ascontiguousarray(self.m.transform(x), np.float32)
        g = np.unique([who[k] for k in keys], return_inverse=True)[1]
        d, i = self._near(self.x, min(self.k + int(np.bincount(g).max()), len(x)))
        own = np.array([row[other][:self.k].mean() for row, other in zip(d, g[i] != g[:, None])])
        self.mid = float(np.median(own))
        return dict(zip(keys, own / self.mid))

    def score(self, feats):
        if not feats:
            return {}
        x = np.ascontiguousarray(self.m.transform(np.stack(list(feats.values()))), np.float32)
        return dict(zip(feats, self._near(x, self.k)[0].mean(1) / self.mid))


def spread_out(t, far):
    return np.array([far.get(k, np.nan) for k in zip(t.id, t.setting, t.damage, t.level)], float)


class Probe:
    """A linear look at the hidden states: does Patram carry a trace of doubt that its words do not show?"""

    def __init__(self, dims=48, c=0.05):
        self.dims, self.c, self.m = dims, c, None

    def _fit(self, x, y):
        return make_pipeline(StandardScaler(), PCA(min(self.dims, len(x) - 1), random_state=0),
                             LogisticRegression(C=self.c, max_iter=2000, class_weight="balanced")).fit(x, y)

    def fit_transform(self, vecs, y, who):
        ok = np.array([v is not None for v in vecs])
        out = np.full(len(vecs), np.nan)
        if ok.sum() < 200 or len(set(y[ok])) < 2:
            return out
        x, yy, g = np.stack([v for v in vecs if v is not None]), y[ok], who[ok]
        part = np.zeros(len(x))
        for a, b in GroupKFold(5).split(x, yy, g):  # scores for training rows must come from a probe that never saw their seller
            part[b] = self._fit(x[a], yy[a]).decision_function(x[b]) if len(set(yy[a])) > 1 else 0.0
        out[ok] = part
        self.m = self._fit(x, yy)
        return out

    def transform(self, vecs):
        out, ok = np.full(len(vecs), np.nan), [i for i, v in enumerate(vecs) if v is not None]
        if self.m is not None and ok:
            out[ok] = self.m.decision_function(np.stack([vecs[i] for i in ok]))
        return out


MODELS = {
    "logistic": lambda: make_pipeline(StandardScaler(), LogisticRegression(C=0.3, max_iter=3000)),
    "boosted trees": lambda: HistGradientBoostingClassifier(max_depth=3, learning_rate=0.05, max_iter=150, min_samples_leaf=25, l2_regularization=1.0, random_state=0),
    "small network": lambda: make_pipeline(StandardScaler(), MLPClassifier((16,), alpha=0.05, learning_rate_init=0.01, max_iter=400, random_state=0)),
}


def area(score, wrong):
    """Area under the curve of wrong share against accepted share. Lower is better, 0 is perfect."""
    o = np.argsort(-np.asarray(score, float), kind="stable")
    w = np.asarray(wrong, float)[o]
    return float(np.mean(np.cumsum(w) / np.arange(1, len(w) + 1))) if len(w) else 0.0


class Trust:
    def __init__(self, signals=None, model=None):
        self.signals = list(signals or SIGNALS)
        self.want, self.probe, self.known, self.fill = model, Probe(), None, {}

    def _x(self, t):
        x = pd.DataFrame({c: t[c] if c in t else np.nan for s in self.signals for c in SIGNALS[s]}, index=t.index).astype(float)
        return x[self.cols].fillna(self.fill).to_numpy() if hasattr(self, "cols") else x

    def fit(self, t):
        t = t[t.read].copy()
        y, who = t.right.to_numpy(), units(t)[0]  # receipts of one seller stay on one side of every inner test
        if "hidden states" in self.signals:
            t["probe"] = self.probe.fit_transform(hidden(t), y, who)
        if "page familiarity" in self.signals and len(f := page_features(t)) > 30:
            self.known = Known()
            t["far"] = spread_out(t, self.known.fit(f, dict(zip(zip(t.id, t.setting, t.damage, t.level), who))))
        x = self._x(t)
        self.fill = x.median().fillna(0).to_dict()
        self.cols = [c for c in x if x[c].notna().any() and x[c].nunique() > 1]
        x = self._x(t)
        self.report = {}
        if len(set(y)) < 2:
            self.name, self.m = "token probability", None
            return self
        for name, make in MODELS.items():
            if self.want and name != self.want:
                continue
            oof = np.zeros(len(y))
            for a, b in GroupKFold(5).split(x, y, who):
                oof[b] = make().fit(x[a], y[a]).predict_proba(x[b])[:, 1] if len(set(y[a])) > 1 else 0.5
            self.report[name] = area(oof, ~y)
        self.name = min(self.report, key=self.report.get)
        self.m = MODELS[self.name]().fit(x, y)
        return self

    def bare(self):
        """A copy to save, with numbers in the place of the library's objects."""
        out = copy.deepcopy(self)
        out.m, out.probe.m = Plain.of(out.m), Plain.of(out.probe.m)
        if out.known is not None:
            out.known.m = Plain.of(out.known.m)
        return out

    def score(self, t):
        t = t.copy()
        if "hidden states" in self.signals:
            t["probe"] = self.probe.transform(hidden(t))
        if self.known is not None:
            t["far"] = spread_out(t, self.known.score(page_features(t)))
        s = self.m.predict_proba(self._x(t))[:, 1] if self.m is not None else np.exp(t["lo"].to_numpy(float))
        return np.where(t.read, s, -1.0)


def cutoff(score, t, budget, sellers=False):
    """Lowest cut-off that keeps the expected share of silent errors on a new page within budget (conformal risk control).

    The loss of a page is the share of its fields that would be accepted and wrong. It can only grow as the cut-off drops,
    so walking down the scores until the corrected average reaches the budget is enough.
    With sellers every seller counts once, whatever the number of its receipts, and the promise is about a page of a new seller.
    """
    fields = t.groupby("id")["field"].transform("size").to_numpy()
    n = t["id"].nunique()
    if sellers:
        who, n = units(t)
        fields = fields * t.groupby(who)["id"].transform("nunique").to_numpy()
    ok = t.read.to_numpy()
    s, loss = np.asarray(score, float)[ok], (~t.right.to_numpy()[ok]) / fields[ok]
    o = np.argsort(-s, kind="stable")
    s, total = s[o], np.cumsum(loss[o])
    fine = (total + 1) / (n + 1) <= budget
    last = np.r_[s[1:] != s[:-1], True] if len(s) else np.array([], bool)  # only cut between different scores
    good = np.where(fine & last)[0]
    return float(s[good[-1]]) if len(good) else math.inf


def pages_needed(budget):
    return math.ceil(1 / budget) - 1
