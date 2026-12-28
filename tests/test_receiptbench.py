"""The ReceiptBench loader: label rules, repeats, splits and the blackout. No download needed."""
import io
import itertools
import json
import sys
import threading
import urllib.request
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

ROOT = Path(__file__).resolve().parent.parent
sys.path[:0] = [str(ROOT), str(ROOT / "tests")]
from dummy import dummy

from zse import data, look, show, witness
from zse import receiptbench as rb
from zse.checks import gstin_digit, gstin_like, gstin_ok, norm, one_shop, right, rule_states
from zse.data import SCHEMAS, habits, vrdu_page
from zse.trust import readings, table

BLANK = {"std_start_time": "", "orig_start_time": "", "std_end_time": "", "orig_end_time": "", "std_invoice_time": "", "orig_invoice_time": "", "place": "",
         "departure": "", "arrival": "", "std_curr": "", "orig_curr": [], "std_total": "0.00", "orig_total": "", "seller_name": [], "seller_address": [],
         "invoice_number": "", "tax_number": "", "detail": []}
bill = lambda **k: {**BLANK, **k}
truth = lambda kind="", **k: rb.label(bill(**k), kind)[0]


def test_an_empty_label_means_not_there_only_where_it_can_be_believed():
    t = truth(seller_name=["Uber"], orig_invoice_time="Sep 02, 2019")
    assert t == {"seller": ["Uber"], "date": ["Sep 02, 2019"], "tax_no": [], "total": []}  # the empty invoice number is left out, not scored
    assert truth()["date"] == [] and "seller" not in truth()
    assert "date" not in truth(orig_invoice_time="08 Aug ")  # no year, so nothing to compare with


def test_day_of_the_trip_is_not_the_day_of_booking():
    both = {"orig_invoice_time": "09 SEP, 2016", "orig_start_time": "23 SEP, 2016"}
    assert (t := truth("flight", **both))["date"] == ["09 SEP, 2016"] and t["trip_date"] == ["23 SEP, 2016"]
    alone = truth("flight", orig_start_time="23 SEP, 2016")  # the date of booking may be printed without a label, so it is not scored
    assert "date" not in alone and alone["trip_date"] == ["23 SEP, 2016"]
    assert truth("flight")["date"] == [] and "trip_date" not in truth("hotel", orig_start_time="08 Aug ")
    shop = truth("shop or restaurant", orig_start_time="23/09/2016")
    assert shop["date"] == ["23/09/2016"] and "trip_date" not in shop


def test_std_total_is_never_an_answer():
    assert truth(std_total="0.00", orig_total="1,250.00")["total"] == ["1,250.00"]
    assert "total" not in truth(std_total="99.00", orig_total="")  # there is an amount, we only do not know how it is printed


def test_several_names_in_one_label():
    t = truth(seller_name=["MAKEMYTRIP (INDIA) PRIVATE LIMITED，goibibo"])
    assert right("text", "Goibibo", t["seller"]) and right("text", "MakeMyTrip (India) Private Limited", t["seller"])
    assert right("text", "CAFE DALI", ["Café Dali"]) and right("text", "Uber", ["Ｕｂｅｒ"])
    assert truth(seller_name=["AT", "T"])["seller"] == ["AT T"] and right("text", "AT&T", ["AT T"])


def test_a_shop_name_may_be_longer_or_shorter_but_not_different():
    same = [("THE KATHMANDU\nNEPALI INDIAN RESTAURANT & TAKE AWAY", "The Kathmandu"), ("HOTEL IRIS PARK", "Iris Park"), ("IKEA", "IKEA MILTON KEYNES"),
            ("DEL FRISCO'S", "Del Friscos #8620"), ("Taj", "TAJ"), ("BluSmart", "BLU SMART MOBILITY"), ("Unifly Travels Pvt. Ltd.", "UNIFLY TRAVELS PRIVATE LIMITED"),
            ("KFC", "KFC, Devyani International Ltd."), ("Bros and Sons", "Bros & Sons Co.")]
    other = [("The Ritz Lonoon", "The Ritz London"), ("IndiGo", "iGo"), ("Hotel", "Hotel Iris Park"), ("THAI", "Thai Tuk Tuk Restaurant"), ("Iris", "Grand Budapest Hotel Iris"),
             ("SHRI", "Shri Krishna Travels"), ("One Stop Shop", "Stop & Shop"), ("", "Uber"), ("Falcon Tours", "Falcons Tours"), ("mytrip", "make my trip"), ("Uber", "Ubereats Ltd"), ("AB", "AB Cars"),
             ("Inc", "International Inc")]
    assert all(one_shop(a, b) and one_shop(b, a) for a, b in same) and not any(one_shop(a, b) or one_shop(b, a) for a, b in other)
    assert right("shop", "The Kathmandu", ["THE KATHMANDU NEPALI INDIAN RESTAURANT"]) and not right("shop", None, ["Uber"]) and not right("shop", "n/a", ["Uber"])
    assert right("shop", None, []) and not right("shop", "Uber", [])


def test_what_a_person_read_replaces_the_label(tmp_path, monkeypatch):
    listing = tmp_path / "list.json"
    Image.new("RGB", (30, 30)).save(tmp_path / "p.jpg")
    listing.write_text(json.dumps({"title": "t", "intro": [], "cards": [{"names": ["a", "b"], "picture": "p.jpg", "title": "<Shop>", "rows": [
        {"field": "tax_no", "name": "GSTIN", "label": "27ABCDE8123F1Z6"}, {"field": "total", "name": "Total", "label": None}]}]}))
    monkeypatch.setattr(look, "SAVED", tmp_path / "fixes.jsonl")
    server = look.serve(listing, 0)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    url = f"http://127.0.0.1:{server.server_port}"
    say = lambda **d: json.loads(urllib.request.urlopen(urllib.request.Request(url + "/save", json.dumps({"card": 0, **d}).encode())).read())
    try:
        assert say(field="tax_no", how="typed", value="27ABCDE0123F1ZF")["fits"] is False and say(field="tax_no", how="typed", value="27 ABCDE0123F1Z6")["fits"] is True
        assert say(field="tax_no", how="right", value="")["fits"] is False  # the label has an 8 where a 0 belongs
        assert say(field="total", how="typed", value="n/a")["fits"] is False and "fits" not in say(field="total", how="typed", value="1,250.00")
        say(field="tax_no", how="typed", value="27 ABCDE0123F1Z6"), say(field="total", how="unreadable", value="")
        page = urllib.request.urlopen(url).read().decode()
        assert "27 ABCDE0123F1Z6" in page and "&lt;Shop&gt;" in page and urllib.request.urlopen(url + "/img/0").status == 200
    finally:
        server.shutdown()
    said = rb.fixes(tmp_path / "fixes.jsonl")
    fixed = rb.mend({"tax_no": ["27ABCDEO123F1Z6"], "total": [], "date": []}, said["b"])
    assert right("id", "27ABCDE0123F1Z6", fixed["tax_no"]) and "total" not in fixed and fixed["date"] == []
    assert set(said) == {"a", "b"} and rb.mend({"tax_no": ["1"]}, {}) == {"tax_no": ["1"]} and rb.fixes(tmp_path / "none.jsonl") == {}
    monkeypatch.setattr(rb, "FIXES", tmp_path / "fixes.jsonl")
    monkeypatch.setattr(rb, "SPLIT", tmp_path / "no list")
    line = lambda damage: json.dumps({"id": "receiptbench_a", "source": "receiptbench", "setting": "base", "damage": damage, "level": 0, "truth": {"tax_no": ["1"]}})
    (tmp_path / "readings-0of1.jsonl").write_text(line(None) + "\n" + line("erase"))
    assert [r["truth"]["tax_no"] for r in readings(tmp_path)] == [["27 ABCDE0123F1Z6"], ["1"]]


def test_a_typed_date_needs_a_year():
    assert look.verdict("trip_date", {"how": "typed", "value": "08 Aug"})["fits"] is False
    assert "fits" not in look.verdict("date", {"how": "typed", "value": "08 Aug 2025"})


def test_indiana_is_not_india():
    assert not rb.indian(bill(place="United States-Indiana-Gary", std_curr="USD")) and not rb.indian(bill(seller_address=["12 Main St, Indianapolis"]))
    assert rb.indian(bill(place="India-Delhi")) and rb.indian(bill(std_curr="IND")) and rb.indian(bill(tax_number="27ABCDE0123F1Z6"))
    assert not rb.indian(bill(place="Indonesia-Jakarta", seller_address=["Air India House"], std_curr="IDR"))


def test_date_order_and_rounding_come_from_the_page():
    assert rb.habits(bill(std_curr="USD")) == (3, 0.051) and rb.habits(bill(std_curr="INR")) == (2, 1.0) and rb.habits(bill(std_curr="GBP")) == (2, 0.051)
    assert habits({"source": "receiptbench", "order": 3, "slack": 0.051}) == (3, 0.051) and habits({"source": "vrdu"}) == (1, 0.01)


def test_letters_and_digits_that_look_alike_are_told_apart_by_the_pattern_of_a_gstin():
    g = "27ABOIE0113F1Z"
    g += gstin_digit(g)
    for typed in ("27AB0IE0113F1Z", "27ABO1EO113F1Z", "27ABOIE01I3FIZ", "27ABOIEOI13FIZ"):
        assert right("id", typed + g[14], [g]) and gstin_ok(norm("id", typed + g[14]))
    assert not right("id", g.replace("E", "F"), [g]) and not right("id", g[:9] + "7" + g[10:], [g])  # any other mistake stays one
    assert not right("id", "INO7-001", ["IN07-001"])  # an invoice number has no pattern to tell
    fields = {"tax_no": {"type": "id", "rule": "gstin"}}
    assert rule_states(fields, {"tax_no": "27AB01E0113FIZ" + g[14]})["tax_no"] == 1 and rule_states(fields, {"tax_no": g[:9] + "7" + g[10:]})["tax_no"] == -1
    seen = witness.index([{"t": "GSTIN", "line": (0,)}, {"t": g.replace("1", "I"), "line": (0,)}])
    assert witness.support("id", g, seen) == 1 and witness.support("id", g[:9] + "7" + g[10:], seen) == 0


def test_a_word_in_front_of_a_number_is_not_part_of_it():
    g = "27ABCDE1234F1Z"
    g += gstin_digit(g)
    assert right("id", "GSTIN " + g, [g]) and right("id", "GST No.: " + g, [g]) and gstin_like("GSTIN: " + g)
    assert rule_states({"tax_no": {"type": "id", "rule": "gstin"}}, {"tax_no": "GSTIN " + g})["tax_no"] == 1
    assert right("id", "Invoice No. A-12/34", ["A-12/34"]) and right("id", "Order ID 8800921308", ["8800921308"])
    assert right("id", "BILL0045", ["Bill 0045"]) and not right("id", "0045", ["BILL-0045"]) and not right("id", "GSTIN " + g[:-1], [g])
    assert right("id", g + " (MAHARASHTRA)", [g]) and gstin_like(g + " (MAHARASHTRA)")
    assert not right("id", g + "/33" + g[2:], [g]) and not right("id", g + "/001", [g + "/002"])
    assert right("id", "TKT#67", ["67"]) and right("id", "ETKT0142103901362", ["0142103901362"]) and right("id", "G.S.T. #866344302 RT 0001", ["866344302 RT 0001"])
    assert not right("id", "TB#43", ["43"]) and not right("id", "TKT#67", ["68"])


def test_tax_number_is_checked_as_a_gstin_only_when_it_looks_like_one():
    rule = lambda v: rule_states(SCHEMAS["receiptbench"], {"tax_no": v})["tax_no"]
    assert rule("27ABCDE0123F1Z6") == 1 and rule("27ABCDE0123F1ZF") == -1 and rule("27ABCDE8123F1Z6") == -1 and rule("27ABCDEO123FIZ6") == 1
    assert rule("GB 123 4567 89") == 0 and not gstin_like("ABCDE1234FSD001") and not gstin_like(None)


def test_line_amounts_back_the_total_with_discounts():
    rule = lambda total: rule_states(SCHEMAS["receiptbench"], {"total": total}, ["700.44", "1.31", "-101.28"])["total"]
    assert rule("600.47") == 1 and rule("680.47") == -1


def test_the_type_of_a_tax_number_follows_what_was_read(tmp_path, monkeypatch):
    monkeypatch.setattr(rb, "SPLIT", tmp_path / "no list")
    page = lambda i, n: {"id": i, "source": "receiptbench", "group": "?", "split": "fit", "order": 2, "slack": 1.0, "kind": "taxi", "truth": {"tax_no": [n]}}
    dummy([page(f"a{i}", "27ABCDE0123F1Z6") for i in range(30)] + [page(f"b{i}", "123456789") for i in range(30)], tmp_path)
    t = table(readings(tmp_path))
    assert set(t[t.id.str.startswith("b")].type) == {"id"} and "gstin" in set(t[t.id.str.startswith("a")].type) and set(t.order) == {2} and set(t.kind) == {"taxi"}


def test_repeats_go_and_so_does_everything_that_is_also_in_sroie():
    a = bill(orig_invoice_time="1/2/2020", orig_total="10.00", std_curr="MYR", seller_name=["A"])
    labels = {"1": a, "2": {**a, "tax_number": "77"}, "3": {**a, "orig_total": "11.00"}, "4": {**a, "orig_total": "12.00"}, "5": bill(), "6": bill()}
    assert rb.without_repeats(labels) == {"2", "3", "4", "5", "6"}  # the copy with more labels stays, two empty labels are no repeat
    assert rb.without_repeats(labels, [("3", "4"), ("1", "sroie/X1")]) == {"3", "5", "6"}


def test_fingerprint_survives_saving_again_and_needs_labels_that_agree():
    rng = np.random.default_rng(0)
    im = Image.fromarray(rng.integers(0, 255, (24, 16), np.uint8)).resize((640, 960), Image.Resampling.BICUBIC).convert("RGB")
    other = Image.fromarray(rng.integers(0, 255, (24, 16), np.uint8)).resize((640, 960), Image.Resampling.BICUBIC).convert("RGB")

    def raw(im, size=None, q=90):
        buf = io.BytesIO()
        (im.resize(size) if size else im).save(buf, "JPEG", quality=q)
        return buf.getvalue()
    rows = [{"name": n, **rb.look(b)} for n, b in (("a", raw(im)), ("b", raw(im, (320, 480), 50)), ("c", raw(im, (500, 750))), ("d", raw(other)))]
    labels = {"a": bill(orig_total="5.00"), "b": bill(orig_total="5.00"), "c": bill(orig_total="7.00"), "d": bill(orig_total="5.00")}
    assert [p[:2] for p in rb.same_pictures(rows, labels)] == [("a", "b")]


def test_see_through_pictures_get_a_white_page():
    im = Image.new("RGBA", (40, 40), (0, 0, 0, 0))
    buf = io.BytesIO()
    im.save(buf, "PNG")
    page, raw = rb.upright(buf.getvalue())
    assert page.getpixel((5, 5)) == (255, 255, 255) == Image.open(io.BytesIO(raw)).getpixel((5, 5))


def test_training_pages_come_from_the_first_set_only(tmp_path, monkeypatch):
    asked = {}
    for name in ("sroie", "cord"):
        monkeypatch.setattr(data, name, lambda n, name=name: asked.update({name: (n["test"], n["train"])}) or [])
    data.build(tmp_path, ["sroie", "cord"], {"fit": 0, "calibrate": 0, "test": 5, "train": 9})
    assert asked == {"sroie": (5, 9), "cord": (5, 0)}


def test_vrdu_page_with_the_most_labels_is_used():
    hit = lambda text, page: [text, [page, 0.1, 0.1, 0.2, 0.2], [[0, len(text)]]]
    doc = {"ocr": {"text": ""}, "annotations": [["advertiser", [hit("A", 0), hit("A", 1)]], ["agency", [hit("B", 1)]], ["product", [hit("C", 1)]], ["gross_amount", [hit("$5.00", 1), hit("n/a", 0)]]]}
    page, found = vrdu_page(doc)
    assert page == 1 and set(found) == {"advertiser", "agency", "product", "gross_amount"} and found["gross_amount"][0][0] == "$5.00"
    assert vrdu_page({**doc, "annotations": doc["annotations"][:3]}) is None and vrdu_page({**doc, "annotations": []}) is None


def test_blackout_hides_what_is_private_and_nothing_that_is_labelled():
    def words(*lines):
        return [{"t": t, "line": (i,), "box": [j, i, j + 1, i + 1]} for i, line in enumerate(lines) for j, t in enumerate(line.split())]
    page = words("PAN No. ABCDE1234F", "GSTIN 27ABCDE0123F1Z6", "Bank A/c. No. 111122223333444", "IFSC Code ABCD0123456", "Ph: +91 98765 43210", "mail shop@example.com",
                 "Bill No 9876501234", "Total 7,700.00 18-10-2021")
    hidden = lambda keep: {(y, x) for x, y, *_ in rb.private(page, keep)}
    everything = {(0, 2), (2, 3), (3, 2), (4, 1), (4, 2), (4, 3), (5, 1)}
    assert hidden(["9876501234", "27ABCDE0123F1Z6", "7,700.00"]) == everything
    assert hidden(["27ABCDE0123F1Z6"]) == everything  # ten digits like a phone number, but the page calls it a bill number
    spots = lambda *lines, keep=(): {(y, x) for x, y, *_ in rb.private(words(*lines), keep)}
    assert spots("PNR Order Mobile", "8123456789 9123456789 7123456789") == {(1, 2)}  # the head of the column tells
    assert spots("CGST@2.5% 77.00", "VAT@.625% 22.05", "Service Charge@10% 5.00", "a@okaxis 98@ybl", "info@1mg.com") == {(3, 0), (3, 1), (4, 0)}
    assert spots("VAT TIN No. : 07350012345", "TIN 07350012345", "098-9043210987 K2XLWA", "Ph 07350012345", "+91-9043210987") == {(3, 1), (4, 0)}
    assert spots("For booking call 9876501234", "ORD No 9876501234", "Booking ID: 9876501234", "Cell 9876501234") == {(0, 3), (3, 1)}
    own = ["27ABCDE0123F1Z6"]
    assert rb.private(words("GSTIN 27 ABCDE0123F 1Z6"), own) == [] and len(rb.private(words("PAN ABCDE0123F"), own)) == 1
    ticket = words("Ms. LALY EXAMPLE, KANNUR", "PASSPORT: H1234567", "Flight A7654321")
    assert {(y, x) for x, y, *_ in rb.private(ticket)} == {(0, 1), (0, 2), (1, 1), (2, 1)} and rb.private(words("Order H1234567", "MS Example Foods"), ["MS Example Foods"]) == []
    assert rb.private(words("solely responsible for RADIOACTIVE goods", "DISCOUNTING PHOTOGRAPHY", "Total 1,234,567.00", "Bus A/C Sleeper", "12-05-2024 10:45")) == []
    assert "tax_no" not in truth(tax_number="ABCDE0123F") and truth(tax_number="ABCDE0123FST001")["tax_no"] == ["ABCDE0123FST001"]


def test_page_with_the_raw_answers_marks_every_difference(tmp_path, monkeypatch):
    monkeypatch.setattr(rb, "SPLIT", tmp_path / "no list")
    page = {"id": "receiptbench_x", "source": "receiptbench", "split": "fit", "group": "g", "kind": "taxi", "order": 0, "slack": 1.0,
            "truth": {"seller": ["Uber"], "trip_date": ["3 May 2024"], "tax_no": [], "total": ["738.00"]}}
    dummy([page], tmp_path, skill=1e9)
    r = readings(tmp_path)[0]
    value = lambda v: {"v": v, "lo": -0.1, "mean": -0.1, "gap": 1.0, "n": 3}
    r["a"] = {"seller": value("Uber India"), "trip_date": value("3/5/24"), "tax_no": value("<b>9</b>"), "total": value("783.00"), "date": value("4 May 2024")}
    r["raw_a"], r["cut"] = '{"seller": "<i>Uber India"', ["a"]
    text = show.page([r], {"receiptbench_x": "pics/x.jpg"})
    assert "4 values have a label. On 2 of them" in text and text.count('class="d"') == 2  # an invented tax number and a wrong total
    assert "label says not on the receipt" in text and "CUT OFF" in text and "&lt;i&gt;Uber" in text and "<b>9" not in text


def test_what_fits_in_the_hours():
    truth = {"seller": ["Uber"], "tax_no": [], "total": ["738.00"]}
    rows = [{"id": f"{src}_{split}_{i}", "source": src, "split": split, "group": "g", "truth": truth} for src, split, n in (("receiptbench", "test", 500), ("receiptbench", "calibrate", 306),
            ("receiptbench", "fit", 400), ("receiptbench", "train", 900), ("sroie", "test", 100), ("cord", "test", 100), ("vrdu", "test", 100)) for i in range(n)]
    runs = [{**r, "a": {"seller": {"v": "Uber"}, "tax_no": {"v": None}, "total": {"v": "5"}}, "seconds": {"open": 10 + i % 3, "reads": 40}, "tokens_a": 9,
             "setting": "base", "damage": None, "level": 0, "page": {"sharp": 5, "contrast": 90, "shrink": 1.0, "tokens": 900}} for i, r in enumerate(rows[:12])]
    found = show.numbers(runs, rows)
    assert found["values with a label"] == 36 and found["differ from the label"] == 12 and found["seconds a page"]["mean"] == 51.0
    assert [(p["pages"], p["fits"]) for p in found["what fits"].values()] == [(1506, False), (1356, True), (1206, True), (1100, True)]
    side_by_side = [{**r, "hands": 2, "done": 30.0 * (i + 1)} for i, r in enumerate(runs)]
    assert show.numbers(side_by_side, rows)["seconds a page"]["mean"] == 30.0 and show.numbers(side_by_side, rows)["what fits"]["everything"]["hours"] == 12.6
    assert show.numbers(side_by_side, rows, start=15)["what fits"]["everything"]["hours"] == 13.1  # two notebooks, a quarter of an hour each


def test_every_place_of_the_total_is_found():
    page = [{"t": t, "line": (0,), "box": [i, 0, i + 0.9, 1]} for i, t in enumerate("Fare 1,798.00 Total Rs. 1798 Seat 17 Paid ₹1798.00 1799".split())]
    assert rb.places(page, {"total": ["1798"]}) == {"total": [[1, 0, 1, 1], [4, 0, 4, 1], [8, 0, 8, 1]]}
    assert rb.places(page, {"total": []}) == rb.places(page, {"total": ["5"]}) == {}


def test_a_name_is_hidden_wherever_it_stands():
    def spots(*lines, keep=()):
        page = [{"t": t, "line": (i,), "box": [j, 5 * i, j + 1, 5 * i + 1]} for i, line in enumerate(lines) for j, t in enumerate(line.split())]
        return {(y // 5, x) for x, y, *_ in rb.private(page, keep)}
    assert spots("RAVI MOHAN EXAMPLE", "MR RAVI MOHAN EXAMPLE Adult", "Mohan Road 5") == {(0, 0), (0, 1), (0, 2), (1, 1), (1, 2), (1, 3)}
    assert spots("1. Laly Example Male Seat No: 5U", "EXAMPLE/RAVI MR", "2 LALY K EXAMPLE 34 F CNF") >= {(0, 1), (0, 2), (1, 0), (2, 1), (2, 2), (2, 3)}
    assert spots("Dear Mr. K. Example, thank you", "Dear Customer, thank you", "Hi Laly,", "Thanks for choosing Uber, Laly") == {(0, 2), (0, 3), (2, 1), (3, 4)}
    assert spots("if you miss any connecting train or bus", "FSSAI NO: 1001 8051004253", "Name of the hotel") == set()
    assert spots("laly example <laly@example.com>", "Uber Receipts <a@uber.example>", "Guest Name : Laly Example Room 5", keep=["Uber"]) == {(0, 0), (0, 1), (0, 2), (1, 2), (2, 3), (2, 4)}
    word = lambda t, line, x, y, tall=14: {"t": t, "line": (line,), "box": [x, y, x + 9 * len(t), y + tall]}
    columns = [word("1.", 0, 48, 100), word("Laly", 0, 66, 100), word("Example", 0, 110, 100), word("2.", 1, 48, 132), word("Ravi", 1, 66, 132), word("Test", 1, 110, 132),
               word("Male", 2, 324, 101), word("Female", 3, 315, 133), word("Seat", 4, 540, 100), word("No:", 4, 580, 100)]  # the OCR engine reads such a list column by column
    assert {tuple(b[:2]) for b in rb.private(columns)} == {(66, 100), (110, 100), (66, 132), (110, 132)}
    tilted = [word("Inv", 0, 135, 260), word("ORD", 0, 367, 262), word("No", 0, 410, 263), word("POS", 1, 388, 285), word("No.", 1, 435, 285), word("9876501234", 2, 460, 240, 50)]
    assert rb.private(tilted) == [] and len(rb.private([w for w in tilted if w["t"] not in ("ORD", "Inv")])) == 1  # a crooked line, so the number has a line of its own
    assert spots("Check-in: 25 Kgs per Adult", "Base Fare (Adult) 500", "Total 34 M", "Terminal 3 MUMBAI", "1 x 15.00", "2 COKE 500 ML", "PRODUCT:MS QUANTITY:13.390") == set()
    assert spots("Mr Example Foods", "Example Foods, Pune", keep=["Example Foods"]) == set()


def some_labels():
    rng, out = np.random.default_rng(3), {}
    shop = lambda i: "".join(chr(65 + c) for c in np.random.default_rng(i).integers(0, 26, 9))
    for i in range(2600):
        ours = i < 1200
        name = shop(rng.integers(0, 260) + 1000 * ours) if rng.random() < 0.8 else ("Uber" if ours else "Walmart")
        kind = ["TaxiTicket", "PurchaseTicket", "HotelBill", "Medical"][rng.choice(4, p=[0.4, 0.4, 0.18, 0.02])]
        out[f"1_{kind}_{i}"] = bill(orig_invoice_time="1/2/2020", orig_total=f"{i + 1}.00", std_curr="INR" if ours else "USD", seller_name=[name])
    return out


def test_splits_keep_every_seller_in_one_place():
    labels = some_labels()
    side, on = rb.share_out(labels, set(labels), test=500, fit=100, train=300)
    where, names = defaultdict(set), Counter()
    for k, s in side.items():
        names[labels[k]["seller_name"][0]] += 1
        for x in on[k]:
            where[x].add(s)
    many = Counter(side.values())
    assert max(map(len, where.values())) == 1 and max(names.values()) <= 15
    assert many["test"] == 500 and many["calibrate"] > 100 and many["fit"] == 100 and many["train"] == 300
    assert all(rb.indian(labels[k]) == (s in ("test", "calibrate")) for k, s in side.items()) and not any("Medical" in k for k in side)
    share = lambda s: sum("Taxi" in k for k, v in side.items() if v == s) / many[s]
    assert abs(share("test") - share("calibrate")) < 0.1
    assert rb.share_out(labels, set(labels), test=500, fit=100, train=300)[0] == side


def test_a_longer_and_a_shorter_name_of_one_shop_never_sit_in_two_splits():
    labels = {k: {**r, "seller_name": ["Hotel " + r["seller_name"][0]]} if i % 5 == 0 and len(r["seller_name"][0]) == 9 else r for i, (k, r) in enumerate(some_labels().items())}
    side, _ = rb.share_out(labels, set(labels), test=500, fit=100, train=300)
    names = defaultdict(set)
    for k, s in side.items():
        names[s].add(labels[k]["seller_name"][0])
    assert Counter(side.values())["test"] == 500 and len(names) == 4
    assert not any(one_shop(a, b) for s, t in itertools.combinations(names, 2) for a in names[s] for b in names[t])


def test_a_page_taken_out_of_the_frozen_list_is_not_read_and_not_scored(tmp_path, monkeypatch):
    page = lambda source, key, split: {"id": f"{source}_{key}", "source": source, "key": key, "split": split, "setting": "base", "damage": None, "level": 0, "truth": {}}
    rows = [page("receiptbench", "a", "test"), page("receiptbench", "b", "calibrate"), page("sroie", "a", "test")]
    (tmp_path / "manifest.jsonl").write_text("\n".join(map(json.dumps, rows)))
    monkeypatch.setattr(rb, "SPLIT", str(tmp_path / "split.jsonl"))
    assert data.load(tmp_path) == rows
    (tmp_path / "split.jsonl").write_text(json.dumps({"name": "a", "split": "test", "group": "x"}))
    assert data.load(tmp_path) == [rows[0], rows[2]]
    (tmp_path / "readings-0of1.jsonl").write_text("\n".join(map(json.dumps, rows)))  # read before the page was taken out
    assert [r["id"] for r in readings(tmp_path)] == ["receiptbench_a", "sroie_a"]


@pytest.mark.skipif(not (ROOT / rb.SPLIT).exists(), reason="the split is not made yet")
def test_the_frozen_split():
    rows = [json.loads(x) for x in open(ROOT / rb.SPLIT, encoding="utf-8")]
    many, where = Counter(r["split"] for r in rows), defaultdict(set)
    for r in rows:
        where[r["group"]].add(r["split"])
    assert len({r["name"] for r in rows}) == len(rows) and max(map(len, where.values())) == 1
    assert many["test"] == 500 and many["calibrate"] >= 300 and many["fit"] == 400 and many["train"] <= 3000
