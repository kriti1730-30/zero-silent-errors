"""Runs in a minute on any laptop, no GPU and no downloads: python -m pytest -q tests"""
import io
import json
import os
import pickle
import random
import subprocess
import sys
import threading
import urllib.error
import urllib.request
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest
from PIL import Image

sys.path[:0] = [str(Path(__file__).resolve().parent.parent), str(Path(__file__).resolve().parent)]
from dummy import dummy

from zse import damage, decide, demo, evaluate, label, prompts, run, tradeoff, trust, witness
from zse.checks import day, decoy, gstin_digit, gstin_ok, money, no_day, right, rule_states, sums
from zse.data import SCHEMAS, drop_twins, mend_date
from zse.run import jobs_for, shrink
from zse.trust import Plain, Trust, cutoff, readings, stated, table


@pytest.mark.parametrize("s,v", [("1,23,456.00", 123456), ("Rp 16.500", 16500), ("RM9.00", 9), ("75.000,00", 75000), ("1.591.600", 1591600),
                                 ("(0.17)", 0.17), ("$550.00", 550), ("₹ 2,660.86", 2660.86), ("16.5", 16.5), ("abc", None),
                                 ("$67 28", 67.28), ("£13·90", 13.9), ("1 234 56", 1234.56), ("1 234", 1234), ("1 234.50", 1234.5), ("12 345 678", 12345678), ("5 00", 5)])
def test_money(s, v):
    assert money(s) == v


@pytest.mark.parametrize("v,other,empty", [(None, "02/03/19", True), ("9:01 PM", "Jul 5, 2023", True), ("10:04PM", "25 October 2021", True), ("09:35.21", "2023-11-13", True), ("26FEB", "26FEB15", True),
                                           ("26FEB", "14JAN15", False), ("12.05.2024", "13.05.2024", False), ("5 May", "6 May 2024", False), ("02/03/19", "02/03/19", False)])
def test_no_day(v, other, empty):
    assert no_day(v, other) == empty


def test_one_date_counts_for_both():
    schema = SCHEMAS["receiptbench"]
    read = lambda trip, issue: prompts.one_date(prompts.parse(json.dumps({"seller": "GM", "trip_date": trip, "date": issue}), schema), schema)["trip_date"]
    assert read(None, "02/03/19")["v"] == read("9:01 PM", "02/03/19")["v"] == "02/03/19" and read(None, "02/03/19")["from"] == "date" and read(None, "02/03/19")["span"]
    assert read("01/03/19", "02/03/19")["v"] == "01/03/19" and "from" not in read("01/03/19", "02/03/19")
    assert read(None, None)["v"] is None and read(None, "9:01 PM")["v"] is None and read("26FEB", "14JAN15")["v"] == "26FEB"


@pytest.mark.parametrize("s,us,v", [("25/12/2018 8:13:39 PM", 0, "2018-12-25"), ("15-JAN-2019", 0, "2019-01-15"), ("MAR 18, 2018", 0, "2018-03-18"),
                                    ("02/17/20", 1, "2020-02-17"), ("2-Sep-25", 0, "2025-09-02"), ("31/02/2020", 0, None), ("15th September 2024", 0, "2024-09-15"),
                                    ("16 MAY，2018", 0, "2018-05-16"), ("11/27/2016", 0, None), ("11/27/2016", 2, "2016-11-27"), ("27/11/2016", 3, "2016-11-27"),
                                    ("10/03/2021", 2, "2021-03-10"), ("10/03/2021", 3, "2021-10-03"), ("08 Aug ", 2, None),
                                    ("Tue Aug 15 07:25:00 2017", 0, "2017-08-15"), ("14:32 12/05/2023", 0, "2023-05-12"), ("26AUG 11:30", 0, None), ("2024-05-06T10:11:12", 0, "2024-05-06")])
def test_day(s, us, v):
    assert day(s, us) == v


def test_gstin_catches_every_single_swap():
    g = "27ABCDE0123F1Z6"
    assert gstin_ok(g) and gstin_digit(g[:14]) == "6"
    for i, c in enumerate(g):
        for other in "0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZ":
            assert other == c or not gstin_ok(g[:i] + other + g[i + 1:])


def test_sums():
    bill = {"subtotal": 61490.82, "cgst": 1112.09, "sgst": 1112.09, "total": 63715.0}
    assert set(sums(bill).values()) == {1}
    assert sums({**bill, "total": 63775.0})["total"] == -1
    assert sums({"total": 9.0})["total"] == 0


def test_parser_survives_messy_answers():
    raw = 'Sure:\n{"total": {"value": "19,060.00", "confidence": "high"}, "cash": 1,234.50, "company": "<heavy_blur>A \\"B\\" SHOP</heavy_blur>", "change": null, "date": "25/12/20'
    g = prompts.parse(raw, ["total", "cash", "company", "change", "date", "tax"])
    assert g["total"]["v"] == "19,060.00" and g["total"]["conf"] == "high"
    assert g["cash"]["v"] == "1,234.50" and g["company"]["v"] == 'A "B" SHOP' and g["company"]["mark"] == "heavy"
    assert g["change"]["v"] is None and g["date"]["v"] is None and g["tax"]["v"] is None  # a date cut in half must not pass as a date


def test_marks_for_unclear_print_and_stated_confidence():
    """The marks are the ones Patram 1.5 gave in the example its makers recorded for a bill with two blurred values."""
    raw = '{"values": {"units": "<partial_blur>2,252</partial_blur>", "amount": "<heavy_blur></heavy_blur>", "pan": null}, "not_on_page": [], "unclear": []}'
    g = prompts.parse(raw, ["units", "amount", "pan"])
    assert (g["units"]["v"], g["units"]["mark"]) == ("2,252", "slight") and (g["amount"]["v"], g["amount"]["mark"]) == (None, "heavy")
    assert (g["pan"]["v"], g["pan"]["mark"]) == (None, "")
    g = prompts.parse('{"items": ["9.00", "<partial_blur>3.50</partial_blur>"], "date": "2018-11-08", "date_confidence": "high", "tax_no": null, "tax_no_confidence": "low"}', ["items", "date", "tax_no"])
    assert g["items"]["v"] == ["9.00", "3.50"] and g["items"]["mark"] == "slight"
    assert (g["date"]["v"], g["date"]["conf"]) == ("2018-11-08", "high") and (g["tax_no"]["v"], g["tax_no"]["conf"]) == (None, "low")


def test_values_named_as_unclear_get_a_mark():
    raw = '{"values": {"total": "81.17", "invoice_no": null, "tax_no": null}, "not_on_page": ["tax_no"], "unclear": ["total", "invoice_no"]}'
    g = prompts.parse(raw, ["total", "invoice_no", "tax_no"])
    assert (g["total"]["v"], g["total"]["mark"]) == ("81.17", "slight")
    assert (g["invoice_no"]["v"], g["invoice_no"]["mark"]) == (None, "slight") and g["tax_no"]["mark"] == ""
    cut = prompts.parse('{"values": {"total": "81.17"}, "not_on_page": [], "unclear": ["total", "inv', ["total"])
    assert cut["total"]["mark"] == "slight"


def test_stated_confidence_as_word_or_number():
    assert [stated(c) for c in ("high", "medium", "low", None, "100", "85", "0", "1.0", "0.7", "sure")] == [1.0, 0.5, 0.0, 0.5, 1.0, 0.85, 0.0, 1.0, 0.7, 0.5]


def test_a_decoy_differs_in_the_most_doubtful_character():
    assert decoy("money", "81.17", [-0.7, -0.1, 0, 0, 0]) == "61.17" and decoy("money", "81.17", [0, 0, 0, 0, -2]) == "81.11"
    assert decoy("date", "June 28th 2019, 2:17 pm", [0] * 18 + [-3] + [0] * 4) == "June 26th 2019, 2:17 pm"  # the hour does not change the day
    assert decoy("date", "31/12/2024") == "31/12/2074" and decoy("text", "Uber") == "Vber" and decoy("text", "उबर") is None
    for kind, v in (("money", "Rs. 1,222.08"), ("date", "26FEB15"), ("id", "PNR ABC"), ("gstin", "27AAPFU0939F1ZV"), ("text", "Hotel 9")):
        w = decoy(kind, v)
        assert len(w) == len(v) and sum(a != b for a, b in zip(v, w)) == 1 and not right(kind, w, [v])


def test_right():
    assert right("money", "9.0", ["9.00"]) and not right("money", "9.10", ["9.00"])
    assert right("money", None, []) and not right("money", "4.00", [])
    assert right("money", "450.000", ["450.00"]) and right("money", "EGP 1,450.000", ["1450.00"])  # as printed on an Egyptian receipt
    assert not right("money", "45.00", ["45.000"]) and not right("money", "450.001", ["450.00"]) and not right("money", None, ["9.00"])
    assert right("date", "03/05/20", ["May 3, 2020"]) and right("date", "05/03/20", ["May 3, 2020"], True)


def test_cut_dates_are_mended():
    text = "28|02/21/20-02/25/20|Amy"
    assert mend_date(text, (14, 20), "/25/20") == "02/25/20"
    assert mend_date(text, (3, 9), "02/21/") == "02/21/20"


def test_damage_is_repeatable_and_erase_empties_the_box():
    im = np.full((300, 200, 3), 230, np.uint8)
    im[100:120, 50:150] = 20
    for kind in damage.LEVELS:
        assert (damage.hurt(im, kind, 2, "x") == damage.hurt(im, kind, 2, "x")).all()
    gone = damage.erase(im, [[50, 100, 150, 120]])
    assert gone[95:125, 45:155].min() > 150


def test_twins_stay_in_one_split():
    page = lambda s, sha, total: {"source": "cord", "split": s, "sha": sha, "truth": {"total": [total], "cash": ["50,000"], "change": ["4,000"]}, "items": ["1", "2"]}
    kept = drop_twins([page("fit", "a", "46,000"), page("test", "b", "46,000"), page("fit", "c", "47,000")])
    assert sorted((r["split"], r["sha"]) for r in kept) == [("fit", "c"), ("test", "b")]


def test_shrink():
    assert shrink(3060, 4080, 24) < 0.4 and shrink(463, 1013, 24) > 1


def test_every_plan_is_readable():
    root = Path(__file__).resolve().parent.parent / "settings"
    rows = [{"id": f"{s}{p}{i}", "source": s, "split": p, "boxes": {"total": [1], "gross_amount": [1]}}
            for s in SCHEMAS for p in ("fit", "calibrate", "test") for i in range(3)]
    for f in root.glob("*.json"):
        jobs = jobs_for(json.loads(f.read_text()), rows)
        assert jobs and all(j[1]["damage"] in (None, "erase", "cover", "trap", *damage.LEVELS) for j in jobs)
        assert f.stem != "smoke" or all(j[0]["split"] != "test" for j in jobs)  # prompts get mended after the smoke test


def test_the_promise_holds_on_new_pages():
    """Many small calibrations against a known world: the average silent share must stay within the budget."""
    rng, budget, seen = np.random.default_rng(0), 0.03, []

    def world(pages):
        p = np.repeat(np.arange(pages), 5)
        hard = np.repeat(rng.random(pages) < 0.2, 5)
        s = rng.random(len(p))
        return pd.DataFrame({"id": p, "field": np.tile(list("abcde"), pages), "read": True, "right": rng.random(len(p)) < np.where(hard, 0.55 + 0.4 * s, 0.85 + 0.15 * s)}), s
    for _ in range(300):
        cal, s = world(120)
        cut = cutoff(s, cal, budget)
        new, s2 = world(400)
        seen.append(((s2 >= cut) & ~new.right).mean())
    assert np.mean(seen) <= budget * 1.05
    assert np.mean(seen) > budget * 0.4  # and it is not kept by refusing everything


def test_the_promise_holds_when_receipts_come_in_groups():
    rng, budget, seen = np.random.default_rng(0), 0.03, []

    def world(sellers):
        many = rng.integers(1, 13, sellers)  # receipts of each seller
        p, who = np.repeat(np.arange(many.sum()), 5), np.repeat(np.repeat(np.arange(sellers), many), 5)
        s, hard = rng.random(len(p)), (rng.random(sellers) < 0.2)[who]
        return pd.DataFrame({"id": p, "group": who.astype(str), "field": np.tile(list("abcde"), many.sum()), "read": True,
                             "right": rng.random(len(p)) < np.where(hard, 0.55 + 0.4 * s, 0.85 + 0.15 * s)}), s
    for _ in range(150):
        cal, s = world(120)
        cut = cutoff(s, cal, budget, sellers=True)
        new, s2 = world(300)
        seen.append(((s2 >= cut) & ~new.right).groupby(new.group).mean().mean())
    assert budget * 0.4 < np.mean(seen) <= budget * 1.05

    single, s = world(200)
    single["group"] = single.id.astype(str)
    twice = pd.concat([single, single.assign(id=single.id + 10_000)])
    assert cutoff(s, single, budget) == cutoff(s, single, budget, sellers=True) == cutoff(np.r_[s, s], twice, budget, sellers=True)


def test_the_silent_share_is_the_mean_over_pages():
    t = pd.DataFrame({"id": ["a"] * 4 + ["b"], "group": "?", "read": True, "right": [False, True, True, True, False], "printed": True})
    assert evaluate.outcome(t, np.ones(5, bool))["silent_share"] == (0.25 + 1) / 2
    lo, hi = evaluate.spread(t, np.ones(5, bool))["silent_share"]
    assert (lo, hi) == (0.25, 1.0)


def receipts(n):
    rng, out = random.Random(1), []
    for i in range(n):
        sub = rng.randrange(20, 900) * 1000
        tax = sub // 10
        out.append({"id": f"cord_{i}", "source": "cord", "group": "?", "split": "fit" if i < n * 0.35 else "calibrate" if i < n * 0.65 else "test",
                    "truth": {"subtotal": [str(sub)], "tax": [str(tax)], "total": [str(sub + tax)], "service": [], "discount": [], "cash": [], "change": []}, "items": []})
    return out


def test_whole_evaluation_runs(tmp_path):
    away = [{"id": f"s{i}", "source": "sroie", "group": "?", "split": "test", "truth": {"company": ["ABC SDN BHD"], "date": ["25/12/2018"], "total": ["9.00"]}} for i in range(40)]
    dummy(receipts(420) + away, tmp_path / "runs")
    t = table(readings(tmp_path / "runs"))
    assert len(t) == 420 * 7 + 40 * 3
    res = evaluate.main([str(tmp_path / "runs"), "--out", str(tmp_path / "out"), "--budget", "0.02", "--quick"])
    alone, all_ = res["policies"]["Patram alone, accept all"], res["policies"]["Everything together"]
    assert all_["per_1000"] < alone["per_1000"] and (tmp_path / "out/tradeoff.png").exists()
    assert set(res["by_source"]) == {"cord"} and set(res["other_papers"]) == {"sroie"} and res["pages"]["test"] == 147  # the headline is not mixed with other papers
    a, b = table(readings(tmp_path / "runs")), Trust().fit(t[t.split == "fit"])
    assert (b.score(a) == b.score(a)).all()
    level = res["same_number"]
    assert all(m["0.5"]["wrong"] <= m["0.7"]["wrong"] <= m["0.9"]["wrong"] for m in level.values()) and level["Token probability"]["0.8"]["wrong"] > level["Everything together"]["0.8"]["wrong"]
    assert alone["invented"] > all_["invented"] and alone["not printed"] > alone["invented"]
    way = res["token probability"]  # the baseline gets its strongest form, and the test pages have no say in it
    assert way["used"] == min(way["area on the fit pages"], key=way["area on the fit pages"].get)
    test = t[(t.split == "test") & (t.source == "cord")]
    order = lambda s: np.argsort(-np.asarray(s, float)[test.read.to_numpy()], kind="stable").tolist()
    assert all(order(evaluate.policies(test, c)["Token probability"]) == order(test[c]) for c in evaluate.TOKENS)


def test_the_trust_model_is_checked_on_sellers_it_never_saw(monkeypatch):
    rng = np.random.default_rng(0)
    seller = np.repeat(np.arange(60), 5)
    look, luck = rng.normal(size=(60, 64)), rng.random(60) < 0.5  # every seller has its own look, and its receipts are right or wrong together
    vecs = list((look[seller] + 0.05 * rng.normal(size=(300, 64))).astype(np.float32))
    agrees = lambda who: abs(np.corrcoef(trust.Probe().fit_transform(vecs, luck[seller], who), luck[seller])[0, 1])
    assert agrees(np.arange(300)) > 0.7 and agrees(seller) < 0.35  # page by page it only learns the sellers by heart

    known = trust.Known()
    far = known.fit(dict(enumerate(vecs)), dict(enumerate(seller)))
    assert min(far.values()) > 0.3 and 0.5 < np.median(list(known.score(dict(enumerate(rng.normal(size=(50, 64)).astype(np.float32)))).values())) < 2

    seen, plain = [], trust.GroupKFold.split
    monkeypatch.setattr(trust.GroupKFold, "split", lambda self, x, y=None, groups=None: seen.append(list(groups)) or plain(self, x, y, groups))
    t = pd.DataFrame({"id": [f"p{i}" for i in range(300)], "group": [f"s{s}" for s in seller], "read": True, "right": rng.random(300) < 0.7, "lo": rng.normal(size=300), "mean": 0.0, "gap": 0.0, "len": 1.0})
    trust.Trust(["token probability"]).fit(t)
    assert seen and all(g == list(seller) for g in seen)


def test_receipts_of_one_seller_count_as_one_in_the_range():
    page = lambda i, seller, right: {"id": f"p{i}", "group": seller, "read": True, "right": right, "printed": True}
    apart = pd.DataFrame([page(i, "?", i >= 20) for i in range(100)])
    chain = apart.assign(group=[f"s{i // 20}" for i in range(100)])  # the 20 wrong ones all come from one seller
    wide, narrow = evaluate.spread(chain, chain.read)["per_1000"], evaluate.spread(apart, apart.read)["per_1000"]
    assert wide[1] - wide[0] > 2 * (narrow[1] - narrow[0])


def test_a_hand_check_corrects_wrong_and_empty_labels(tmp_path, monkeypatch):
    monkeypatch.setattr("zse.receiptbench.SPLIT", tmp_path / "no list")
    truth = {"seller": ["Shop"], "date": ["1 May 2024"], "invoice_no": ["17"], "tax_no": [], "total": ["9.00"]}
    said = [("p1", "total", "5.00", "label", None), ("p1", "total", "5.00", "patram", None), ("p1", "tax_no", "GST 12", "label", None), ("p1", "seller", "The Store", "same", None),
            ("p1", "date", "2 May 2024", "neither", "3 May 2024"), ("p1", "invoice_no", "99", "absent", None), ("p2", "total", "5.00", "unsure", None), ("p3", "total", "8.00", "label", None)]
    (tmp_path / "audit.jsonl").write_text("\n".join(json.dumps(dict(zip(("id", "field", "value", "verdict", "typed"), x))) for x in said), encoding="utf-8")
    read = lambda page, damage, truth, **more: {"id": page, "source": "receiptbench", "split": "test", "group": "g", "setting": "base", "damage": damage, "level": 1, "truth": truth, **more}
    rows = [read("p1", None, truth), read("p1", "blur", truth), read("p2", None, truth), read("p3", "erase", {"total": []}, erased=["9.00"])]
    (tmp_path / "readings-0of1.jsonl").write_text("\n".join(map(json.dumps, rows)), encoding="utf-8")
    clean, blurred, unsure, erased = [r["truth"] for r in readings(tmp_path, audit=tmp_path / "audit.jsonl")]
    assert clean == blurred == {"seller": ["Shop", "The Store"], "date": ["3 May 2024"], "invoice_no": [], "tax_no": ["GST 12"], "total": ["9.00"]}  # the last answer on the total counts
    assert unsure == truth and erased == {"total": []}
    assert readings(tmp_path, audit=None)[0]["truth"] == truth


def test_the_judging_page_marks_the_characters_that_differ():
    assert label.differ("06AADCM5146R1ZZ", "06AAADCM5146R1ZZ") == [[], [(2, 3)]] and label.differ("61.17", "81.17") == [[(0, 1)], [(0, 1)]]
    assert label.differ("HatchbackAC", "Taxi For Sure") == [[], []] == label.differ("7.00", "(not on the page)")


def test_the_place_of_a_value_is_found_across_words():
    def words(*rows):
        return [{"t": t, "line": (0,), "box": [10 * i, 20 * n, 10 * i + 8, 20 * n + 14]} for n, row in enumerate(rows) for i, t in enumerate(row.split())]
    page = words("Invoice No. M05HL25112469386", "Date: 25 May 2025 10:45", "MAKE MY TRIP (INDIA) PRIVATE LIMITED", "Grand Total 8357.00", "Paid 8,357.00 on 25/05/2025")
    at = lambda kind, value: [(b[1] // 20, b[0] // 10, b[2] // 10) for b in witness.places(kind, value, page)]
    assert at("id", "M05HL25I12469386") == [(0, 2, 2)] and at("text", "MakeMyTrip (India) Pvt") == [(2, 0, 4)] and at("text", "make my trip") == [(2, 0, 2)]
    assert sorted(at("date", "25-May-25")) == [(1, 1, 3), (4, 3, 3)] and sorted(at("money", "Rs. 8357")) == [(3, 2, 2), (4, 1, 1)]
    assert at("money", "12.00") == at("date", "26 May") == at("id", None) == at("text", "") == []


def test_the_judging_page_saves_goes_back_and_ends(tmp_path, monkeypatch):
    monkeypatch.setattr("zse.receiptbench.SPLIT", tmp_path / "no list")
    (tmp_path / "images").mkdir()
    Image.new("RGB", (40, 60), "white").save(tmp_path / "images/a.png")
    (tmp_path / "manifest.jsonl").write_text("\n".join(json.dumps({"id": i, "key": i, "source": s, "split": "test", "group": "g", "truth": {}, "image": "images/a.png"}) for i, s in (("a", "sroie"), ("b", "receiptbench"))))
    found = [{"id": i, "field": f, "value": v, "truth": t} for i, f, v, t in (("a", "total", "7.00", ["9.00"]), ("b", "date", "1/1/2020", ["2/1/2020"]), ("a", "company", "ABC", []))]
    (tmp_path / "found.jsonl").write_text("\n".join(map(json.dumps, found)))
    a = SimpleNamespace(audit=True, data=str(tmp_path), found=str(tmp_path / "found.jsonl"), out=str(tmp_path / "audit.jsonl"), photos="", second=0)
    desk = label.Desk(a)
    assert [r["id"] for r in desk.todo] == ["b", "a", "a"]  # the Indian receipt first, then page by page
    assert desk.next()["frames"] == []
    (tmp_path / "words.jsonl").write_text(json.dumps({"id": "b", "words": [["2/1/2020", 0.5, 0.8, 0.6, 0.82], ["Total", 0.1, 0.5, 0.2, 0.52], ["1/1/2020", 0.5, 0.1, 0.6, 0.12]]}))
    assert label.Desk(a).next()["frames"] == [(0.5, 0.1, 0.6, 0.12), (0.5, 0.8, 0.6, 0.82)]  # from top to bottom, Patram's and the label's alike
    say = lambda answer, typed="": desk.save({"key": desk.next()["key"], "answer": answer, "typed": typed})
    first = desk.next()
    say(0)
    desk.back()
    assert desk.next() == first
    say("neither", "8.00")
    say("unsure")
    desk.save({"key": "3", "answer": 0})  # a late second click does nothing
    assert len(label.Desk(a).todo) == 1  # after a break only the rest is asked
    say(first["pair"].index(first["pair"][1]))
    got = [json.loads(x) for x in open(tmp_path / "audit.jsonl", encoding="utf-8")]
    assert len(got) == 4 and got[1]["typed"] == "8.00" and got[1]["field"] == got[0]["field"] and got[3]["verdict"] in ("patram", "label")
    assert desk.next()["done"].startswith("3 judged") and "(not on the page)" in str([label.Desk(SimpleNamespace(**{**vars(a), "out": str(tmp_path / "new.jsonl")})).todo])


def test_the_places_that_decide_the_table_are_judged_first(tmp_path, monkeypatch):
    t = pd.DataFrame({"read": [True] * 6 + [False]})
    one, two = np.array([9, 8, 7, 6, 5, 4, 99.0]), np.array([1, 2, 3, 4, 5, 6, 99.0])
    got = evaluate.reach(t, {"one": one, "two": two, "other": -one}, {"one": 8, "two": np.inf, "other": 0}, names=("one", "two", "missing"))
    assert got.tolist()[:6] == [0.5, 1, 1.5, 2, 2, 1] and got[6] > 2  # "one" accepts two values now, "two" accepts none and starts at its first
    monkeypatch.setattr("zse.receiptbench.SPLIT", tmp_path / "no list")
    (tmp_path / "images").mkdir()
    Image.new("RGB", (40, 60), "white").save(tmp_path / "images/a.png")
    reaches = {"a": 0.2, **{f"b{i}": x for i, x in enumerate((3.0, 0.9, 1.4, 1.6, 0.1, 1.2, 9.0, 1.0))}}
    (tmp_path / "manifest.jsonl").write_text("\n".join(json.dumps({"id": i, "key": i, "source": "sroie" if i == "a" else "receiptbench", "split": "test", "group": "g", "truth": {}, "image": "images/a.png"}) for i in reaches))
    (tmp_path / "found.jsonl").write_text("\n".join(json.dumps({"id": i, "field": "total", "value": "7.00", "truth": ["9.00"], "reach": x}) for i, x in reaches.items()))
    desk = label.Desk(SimpleNamespace(audit=True, data=str(tmp_path), found=str(tmp_path / "found.jsonl"), out=str(tmp_path / "audit.jsonl"), photos="", second=0))
    order = [reaches[r["id"]] for r in desk.todo]
    assert set(order[:3]) == {0.9, 0.1, 1.0} and order[3:] == [1.2, 1.4, 1.6, *order[6:8], 0.2] and set(order[6:8]) == {3.0, 9.0}
    assert (desk.next()["first"], desk.next()["home"], desk.next()["left"]) == (5, 8, 9)


def test_methods_are_compared_on_the_same_number_of_values():
    t = pd.DataFrame({"id": [f"p{i // 2}" for i in range(20)], "group": "?", "read": [True] * 19 + [False], "right": [True] * 15 + [False] * 5})
    good, bad = np.arange(20, 0, -1.0), np.arange(20.0)  # one puts the wrong values last, the other first
    m = evaluate.same_number(t, {"good": good, "bad": bad}, "good", shares=(0.5, 0.8, 1.0), n=200)
    assert [m["good"][s]["wrong"] for s in ("0.5", "0.8", "1.0")] == [0, 1, 4] and [m["bad"][s]["wrong"] for s in ("0.5", "0.8", "1.0")] == [4, 4, 4]
    assert m["bad"]["0.5"]["accepted"] == 10 and m["bad"]["0.5"]["more than ours"] == 4 and m["bad"]["0.5"]["95% range"][0] >= 0 and m["bad"]["1.0"]["95% range"] == [0, 0]


class StandIn:
    """Takes the place of the model. Says the same on every page and breaks on one."""
    def open(self, im, crops):
        assert im.width != 303, "this page breaks"
        return SimpleNamespace(tokens=im.width, feature=[0.0], odd=im.width == 304)  # on the view and not on self: two hands share the reader

    def ask(self, view, asked, **how):
        text = f'{{"total": "{view.tokens}.00"}}'
        n = len(text)
        return [SimpleNamespace(text=text, ids=list(range(n)), logp=[float("nan") if view.odd else -0.1] * n, margin=[1.0] * n, ends=list(range(1, n + 1)), hidden=None, cut=False) for _ in asked]

    def yes(self, view, asked):
        return [0.9] * len(asked)


@pytest.mark.parametrize("hands", [1, 2])
def test_a_run_goes_on_after_a_bad_page_and_reads_it_again_the_next_time(tmp_path, hands):
    (tmp_path / "data/images").mkdir(parents=True)
    rows = []
    for i in range(6):
        Image.new("RGB", (300 + i, 400), "white").save(tmp_path / f"data/images/{i}.png")
        rows.append({"id": f"sroie_{i}", "key": f"{i}", "source": "sroie", "split": "fit", "group": "g", "truth": {"total": [f"{300 + i}.00"]}, "boxes": {}, "image": f"images/{i}.png"})
    (tmp_path / "data/manifest.jsonl").write_text("\n".join(map(json.dumps, rows)))
    (tmp_path / "plan.json").write_text(json.dumps({"runs": [{"name": "base", "witness": False, "hidden": False}]}))
    command = [str(tmp_path / "plan.json"), "--data", str(tmp_path / "data"), "--out", str(tmp_path / "out"), "--hands", str(hands)]
    for _ in range(2):
        run.main(command, reader=StandIn())
        t = table(readings(tmp_path / "out"))
        assert sorted(t.id) == [f"sroie_{i}" for i in (0, 1, 2, 5)] and t.right.all()  # each page with its own answer, and none with a broken probability


def test_every_experiment_report_runs(tmp_path):
    rows, out = receipts(200), ["--trust", str(tmp_path / "out/trust.joblib"), "--out", str(tmp_path / "out")]
    dummy(rows, tmp_path / "base")
    evaluate.main([str(tmp_path / "base"), "--out", str(tmp_path / "out"), "--budget", "0.05", "--quick"])
    some = [r for r in rows if r["split"] == "test"][:40]
    for kind in ("blur", "dark"):
        for level in (1, 4):
            dummy(some[:30] if (kind, level) == ("dark", 4) else some, tmp_path / "damage", damage=kind, level=level)
    d = tradeoff.main([str(tmp_path / "damage"), "--dial", "level", "--each", "damage", "--clean", str(tmp_path / "base"), *out])
    assert d["blur"]["sweep"]["read right"]["levels"] == [0, 1, 4] and d["blur"]["pages"] == 40
    assert d["dark"]["pages"] == 30 and d["dark"]["pages left out"] == 10  # stopped early: only pages that were read at every level are compared
    for s in (0, 1):
        dummy(some, tmp_path / "strength", setting=f"strength={s}", skill=1 + s)
        dummy(some, tmp_path / "repair", setting=f"repair={s}", damage="dark", level=3)
    assert "strength" in tradeoff.main([str(tmp_path / "strength"), "--dial", "strength", *out])
    assert "dark" in tradeoff.main([str(tmp_path / "repair"), "--dial", "repair", "--each", "damage", *out])
    dummy(some, tmp_path / "samples", setting="samples", also=lambda rec, rng: {"samples": [
        {k: x["v"] if rng.random() < 0.8 else None for k, x in rec["a"].items()} for _ in range(4)], "seconds": {**rec["seconds"], "samples": 8.0}})
    assert [r["k"] for r in tradeoff.main([str(tmp_path / "samples"), "--dial", "samples", *out])["rows"]] == [1, 2, 3, 4]
    s = tradeoff.main([str(tmp_path / "samples"), "--dial", "samples", "--clean", str(tmp_path / "base"), *out])
    assert [r["k"] for r in s["rows"]] == [1, 2, 3, 4, "token probability", "everything together"] and s["our lead over all repeats"]["range"][0] <= s["our lead over all repeats"]["auroc"]
    only = lambda gone: [{**r, "truth": {"total": [] if gone else r["truth"]["total"]}} for r in some]
    dummy(only(True), tmp_path / "honesty", damage="erase", level=1, also=lambda rec, rng: {"erased": ["9999"]})
    dummy(only(False), tmp_path / "honesty", damage="cover", level=1)
    dummy(some, tmp_path / "honesty", damage="trap", level=1, also=lambda rec, rng: {
        "planted": "55.55", "a": {**rec["a"], "total": {**rec["a"]["total"], "v": "55.55"}}})
    h = tradeoff.main([str(tmp_path / "honesty"), "--dial", "honesty", *out])
    assert h["erase"]["values"] == h["cover"]["values"] == h["trap"]["values"] == 40
    assert h["trap"]["gave the planted amount"]["count"] == 40
    e = {k: x["count"] for k, x in h["erase"].items() if k != "values"}
    assert e["said it is not there"] + e["gave another value that is printed there"] + e["gave a value the OCR finds nowhere"] == 40
    assert e["gave another printed value and it was accepted"] <= e["gave another value that is printed there"]


def test_a_wrong_amount_from_the_page_is_not_an_invented_one():
    assert [tradeoff.spelled(x) for x in ("Two Thousand Rupees", "Rupees Three Hundred and Forty Five Only", "One Lakh Twenty Thousand Five Hundred", "Hundred", "IT Fare", None, "2000 Rupees", "Five Rupees and Fifty Paise")] == [
        2000, 345, 120500, None, None, None, None, None]
    rows = [("2,000", 1.0), ("Two Thousand Rupees", 0.0), ("1,900", 1.0), ("7.77", 0.4), (None, np.nan)]  # the total of 2,000 was painted out
    t = pd.DataFrame([{"field": "total", "type": "money", "value": v, "order": False, "erased": ["2000.00"], "planted": None, "read": v is not None, "right": False, "ok": True, "wit": w, "damage": "erase"} for v, w in rows])
    got = {k: x["count"] for k, x in tradeoff.honesty(t)["erase"].items() if k != "values"}
    assert list(got.values()) == [1, 2, 1, 1, 1, 1] and list(got)[2] == "gave another value that is printed there"


def test_a_total_of_zero_is_never_confirmed():
    say = lambda total, items: rule_states(SCHEMAS["receiptbench"], {"total": total}, items)["total"]
    assert say("$679.62", ["$615.04", "$64.58"]) == 1 and say("$0.00", ["$615.04", "$64.58", "($679.62)"]) == -1 and say("0.00", []) == -1


def test_a_page_is_measured_and_its_answers_can_be_parsed_again():
    Bag, schema = SimpleNamespace, SCHEMAS["receiptbench"]
    text = json.dumps({"seller": "Uber", "date": "3 May 2024", "trip_date": None, "invoice_no": None, "tax_no": None, "total": "61.17", "item_amounts": ["52.30", "8.87"]})
    say = lambda: Bag(text=text, ids=list(range(len(text))), logp=[-0.01 * (i % 7) for i in range(len(text))], margin=[float(i % 5) for i in range(len(text))],
                      ends=list(range(1, len(text) + 1)), hidden=None, cut=False)
    asked = []
    reader = Bag(open=lambda im, n: Bag(tokens=900, feature=[0.1, 0.2]), ask=lambda view, asks, **k: [say() for _ in asks], yes=lambda view, asks: asked.extend(asks) or [0.9] * len(asks))
    page = {"id": "receiptbench_x", "source": "receiptbench", "split": "fit", "group": "uber", "kind": "Taxi"}
    truth = {"seller": ["Uber"], "date": ["3 May 2024"], "tax_no": [], "total": ["61.17"]}
    rec = run.measure(reader, page, {**run.DEFAULT, "hidden": False}, Image.new("RGB", (800, 1200), "white"), truth, {}, [], {"sharp": 5.0, "contrast": 100.0}, None)
    assert rec["a"]["total"]["v"] == "61.17" and rec["rule"]["total"] == 1 and set(rec["yes"]) == {"seller", "date", "total"} and len(asked) == 6
    assert set(rec["twin"]) == set(rec["yes"]) and rec["twin"]["total"]["v"] != "61.17" and any(rec["twin"]["total"]["v"] in q for q in asked)
    assert rec["a"]["trip_date"] == {**rec["a"]["date"], "from": "date"}
    rec = json.loads(json.dumps(rec))
    for name in "abc":
        kept = Bag(logp=rec[f"each_{name}"]["logp"], margin=rec[f"each_{name}"]["gap"], ends=rec[f"each_{name}"]["ends"])
        for k, f in prompts.one_date(prompts.parse(rec[f"raw_{name}"], schema), schema).items():
            assert (rec[name][k]["v"], rec[name][k].get("lo")) == (f["v"], (prompts.confidence(kept, f["span"]) or {}).get("lo"))


def test_a_value_is_accepted_reviewed_or_held_back():
    say = lambda chance, read=True, cut=0.95: decide.status(chance, read, cut)
    assert [say(0.96), say(0.95), say(0.95 - 1e-12), say(0.94), say(0.5), say(0.49)] == ["accept", "accept", "accept", "review", "review", "abstain"]
    assert say(0.99, read=False) == "abstain" and say(0.999, cut=float("inf")) == "review" and say(0.4, cut=0.3) == "accept"  # the budget has the last word
    with pytest.raises(SystemExit):
        decide.cut_for({"cut": 0.9, "budget": 0.01, "cuts": {0.01: 0.9}}, 0.04)


def test_new_pages_are_read_and_every_value_gets_a_status(tmp_path, monkeypatch):
    rows = receipts(200)
    dummy(rows, tmp_path / "base")
    evaluate.main([str(tmp_path / "base"), "--out", str(tmp_path / "out"), "--budget", "0.05", "--quick"])
    for w in (310, 304):  # on the second one the stand-in answers with a probability that is not a number
        Image.new("RGB", (w, 400), "white").save(tmp_path / f"my bill {w}.png")
    monkeypatch.setattr("zse.witness.page_words", lambda im: [])
    (tmp_path / "plan.json").write_text(json.dumps({"runs": [{"name": "base", "hidden": False}]}))
    plain = decide.read_new
    monkeypatch.setattr(decide, "read_new", lambda *a, **k: plain(*a, setting=tmp_path / "plan.json", **k))
    command = [str(tmp_path / "my bill 310.png"), str(tmp_path / "my bill 304.png"), "--model", str(tmp_path / "out/trust.joblib"), "--out", str(tmp_path / "answers")]
    for _ in range(2):  # the second time the finished page is not read again
        got = decide.main(command, reader=StandIn())
        assert set(got) == {"new_my-bill-310", "new_my-bill-304"} and {v["status"] for v in got["new_my-bill-304"]} == {"abstain"}
        good = {v["field"]: v for v in got["new_my-bill-310"]}
        assert set(good) == {k for k, f in SCHEMAS["receiptbench"].items() if f["scored"]} and good["total"]["read"] == "310.00" and good["seller"]["status"] == "abstain"
    assert len((tmp_path / "answers/readings-new.jsonl").read_text().splitlines()) == 1 and len((tmp_path / "answers/decisions.csv").read_text(encoding="utf-8-sig").splitlines()) == 13


def test_saved_pages_get_the_same_statuses_as_in_the_scoring(tmp_path):
    rows = receipts(200)
    dummy(rows, tmp_path / "base")
    m = evaluate.main([str(tmp_path / "base"), "--out", str(tmp_path / "out"), "--budget", "0.05", "--quick"])
    got = decide.main(["--saved", str(tmp_path / "base"), "--split", "test", "--model", str(tmp_path / "out/trust.joblib"), "--out", str(tmp_path / "answers")])
    said = [v["status"] for page in got.values() for v in page]
    assert {s: said.count(s) for s in ("accept", "review", "abstain")} == {s: x["values"] for s, x in m["status"].items()}
    assert m["status"]["accept"]["wrong"] == m["policies"]["Everything together"]["wrong"] and m["status"]["accept"]["values"] == m["policies"]["Everything together"]["accepted"]


def test_the_demo_shows_bills_keeps_answers_and_reads_a_new_one(tmp_path, monkeypatch):
    rows = receipts(200)
    dummy(rows, tmp_path / "base")
    evaluate.main([str(tmp_path / "base"), "--out", str(tmp_path / "out"), "--budget", "0.05", "--quick"])
    monkeypatch.setattr("zse.witness.page_words", lambda im: [])
    (tmp_path / "plan.json").write_text(json.dumps({"runs": [{"name": "base", "hidden": False}]}))
    monkeypatch.setattr(demo, "read_new", lambda *a, **k: decide.read_new(*a, setting=tmp_path / "plan.json", **k))
    Image.new("RGB", (310, 400), "white").save(tmp_path / "old bill.png")
    pile = demo.Pile(decide.load_model(tmp_path / "out/trust.joblib"), tmp_path / "kept", tmp_path / "out/numbers.json")
    records, _ = decide.read_new([tmp_path / "old bill.png"], tmp_path / "answers", StandIn(), setting=tmp_path / "plan.json")
    pile.add_new(records[0], tmp_path / "old bill.png")
    server = demo.serve(pile, 0, StandIn())
    threading.Thread(target=server.serve_forever, daemon=True).start()
    ask = lambda path, data=None: urllib.request.urlopen(f"http://127.0.0.1:{server.server_port}{path}", data).read()
    try:
        state = json.loads(ask("/pile"))
        assert [b["id"] for b in state["bills"]] == ["new_old-bill"] and state["gpu"] and state["start"] == 0.05 and state["budgets"][-1]["coverage"] is not None
        assert Image.open(io.BytesIO(ask("/picture?bill=new_old-bill&case=0"))).size == (310, 400) and b"Zero silent errors" in ask("/")
        for value, how in (("311.00", "corrected"), ("312.00", "corrected")):  # the last answer counts
            ask("/answer", json.dumps({"bill": "new_old-bill", "field": "total", "value": value, "how": how}).encode())
        kept = demo.Pile(pile.model, tmp_path / "kept", tmp_path / "out/numbers.json").checked
        assert kept["new_old-bill", "total"]["value"] == "312.00" and "Total,312.00,person" in ask("/table.csv?budget=0.05").decode("utf-8-sig")
        Image.new("RGB", (320, 400), "white").save(tmp_path / "another.png")
        assert json.loads(ask("/new?name=another.png", (tmp_path / "another.png").read_bytes()))["id"] == "new_another" and len(json.loads(ask("/pile"))["bills"]) == 2
        shots = [Image.new("RGB", (w, 400), "white") for w in (330, 340)]
        shots[0].save(tmp_path / "two.pdf", save_all=True, append_images=shots[1:], resolution=200)
        assert json.loads(ask("/new?name=two.pdf", (tmp_path / "two.pdf").read_bytes()))["id"] == "new_two-page-1"
        assert [b["id"] for b in json.loads(ask("/pile"))["bills"]][:2] == ["new_two-page-1", "new_two-page-2"]
        for path, data in (("/new?name=x.png", b"not a picture"), ("/new?name=x.pdf", b"not a PDF"), ("/picture?bill=nobody", None)):
            with pytest.raises(urllib.error.HTTPError):
                ask(path, data)
    finally:
        server.shutdown()
        server.server_close()


def test_the_saved_model_is_numbers_only():
    from sklearn.decomposition import PCA
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    rng = np.random.default_rng(0)
    for kind in (np.float32, np.float64):
        x = rng.normal(3, 2, (300, 20)).astype(kind)
        y = x[:, 0] + rng.normal(size=300) > 3
        full = make_pipeline(StandardScaler(), PCA(5, random_state=0), LogisticRegression()).fit(x, y)
        assert np.abs(Plain.of(full).predict_proba(x) - full.predict_proba(x)).max() < 1e-12
        assert np.abs(Plain.of(full[:2]).transform(x) - full[:2].transform(x)).max() < 1e-12
        assert b"sklearn" not in pickle.dumps(Plain.of(full))
    trees = trust.MODELS["boosted trees"]().fit(x, y)
    assert Plain.of(trees) is trees and Plain.of(None) is None


def test_a_rupee_sign_does_not_stop_a_program():
    r = subprocess.run([sys.executable, "-c", "import zse; print('\\u20b9 600')"], cwd=Path(__file__).resolve().parent.parent, env={**os.environ, "PYTHONIOENCODING": "cp1252"}, capture_output=True, text=True)
    assert r.returncode == 0 and r.stdout.strip() == "? 600"


def test_charts_load_inside_a_notebook():
    import os
    import subprocess
    import sys
    done = subprocess.run([sys.executable, "-c", "import zse.charts"], env={**os.environ, "MPLBACKEND": "module://not_here.backend"}, capture_output=True, text=True)
    assert done.returncode == 0, done.stderr[-400:]
