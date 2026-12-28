import re
import unicodedata
from datetime import date, datetime
from difflib import SequenceMatcher
from functools import lru_cache
from itertools import accumulate

B36 = "0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZ"
EMPTY = {"", "null", "none", "n/a", "na", "nil", "-", "unclear", "unreadable", "illegible", "not found",
         "not printed", "not visible", "not provided", "i don't know", "i don’t know", "source_unreadable"}
MONTHS = "JAN FEB MAR APR MAY JUN JUL AUG SEP OCT NOV DEC".split()
EITHER = 2  # added to month_first for sets that print both 25/12 and 12/25: the other order is tried when the first gives no date


def plain(s):
    """Full-width letters, digits and commas, as typed on Asian keyboards, become ordinary ones, and accents come off: Café is Cafe."""
    return re.sub("[\u0300-\u036f]", "", unicodedata.normalize("NFKD", str(s)))


def letters(s):
    return re.sub(r"[^A-Z0-9]", "", plain(s).upper())


IN_FRONT = re.compile(r"^\s*(?:(?:GSTIN|GSTN|GST|G\.S\.T|VAT|TIN|TAX|INVOICE|BILL|RECEIPT|ORDER|BOOKING|(?:E-?\s?)?TICKET|(?:E-?\s?)?TKT|TRIP|PNR|REGISTRATION|REG|REFERENCE|REF|NUMBER|NO|ID)"
                      r"(?:\s*[.:#]+\s*|\s+(?:[-–]\s+)?|(?<=TKT)(?=\d)))+(?=.*\d)", re.I)


GSTIN = re.compile(r"(?<![A-Z0-9])\d{2}[A-Z]{5}\d{4}[A-Z][0-9A-Z]Z[0-9A-Z](?![A-Z0-9])")


def number(s):
    """Letters and digits of a printed number, without the words in front of it: 'GSTIN 27AB...' and 'Bill No. 17'. For a GSTIN also without words behind it."""
    t = plain(s).upper()
    if (m := GSTIN.search(t)) and not re.search(r"\d", t[:m.start()] + t[m.end():]):
        return m.group()
    return letters(IN_FRONT.sub("", t))


def blank(v):
    return v is None or str(v).strip().lower() in EMPTY


def money(s):
    """'1,23,456.00', 'Rp 16.500', 'RM9.00' and '75.000,00' all parse. Three digits after the last mark means thousands.

    '$67 28' is 67.28: the point was too faint to see, and thousands never come in groups of two at the end.
    """
    m = re.search(r"\d(?:[\d.,\s']*\d)?", plain(s).replace("·", "."))  # British tickets print £13·90
    if not m:
        return None
    d = re.sub(r"^([\d\s]*\d) (\d\d)$", r"\1.\2", m.group())
    d = re.sub(r"[\s']", "", d)
    tail = re.search(r"[.,](\d{1,2})$", d)
    whole = re.sub(r"[.,]", "", d[:tail.start()] if tail else d)
    cents = tail.group(1) if tail else ""
    return round(int(whole or 0) + (int(cents) / 10 ** len(cents) if cents else 0), 2)


def signed(s):
    """A discount is printed as -50.00 or (50.00)."""
    v = money(s)
    return -v if v and re.search(r"[-−–(]\s*\D{0,4}\d", plain(s)) else v


def day(s, month_first=False):
    t = re.sub(r"(?<![\d:])\d{1,2}:\d{2}(?::\d{2})?(?![\d:])", " ", plain(s).upper().replace("\n", " "))  # a clock before or inside the date: 'Aug 15 07:25:00 2017'
    y = m = d = None
    if w := re.search(r"(\d{1,2})(?:ST|ND|RD|TH)?\s*[-/. ,']*\s*([A-Z]{3})[A-Z]*\s*[-/. ,']*\s*(\d{4}|\d{2})(?!\d)", t):
        d, m, y = int(w[1]), w[2], int(w[3])
    elif w := re.search(r"([A-Z]{3})[A-Z]*\s*[-/. ,]*\s*(\d{1,2})(?:ST|ND|RD|TH)?\s*[-/. ,']+\s*(\d{4}|\d{2})(?!\d)", t):
        m, d, y = w[1], int(w[2]), int(w[3])
    elif w := re.search(r"(?<!\d)(\d{4})\s*[-/.]\s*(\d{1,2})\s*[-/.]\s*(\d{1,2})(?!\d)", t):
        y, m, d = int(w[1]), int(w[2]), int(w[3])
    elif w := re.search(r"(?<!\d)(\d{1,2})\s*[-/. ]\s*(\d{1,2})\s*[-/. ]\s*(\d{4}|\d{2})(?!\d)", t):
        a, b, y = int(w[1]), int(w[2]), int(w[3])
        d, m = (b, a) if month_first & 1 else (a, b)
        if month_first & EITHER and m > 12 >= d:
            d, m = m, d
    elif w := re.search(r"(?<!\d)(\d{4})(\d{2})(\d{2})(?!\d)", t):
        y, m, d = int(w[1]), int(w[2]), int(w[3])
    else:
        return None
    if isinstance(m, str):
        if m not in MONTHS:
            return None
        m = MONTHS.index(m) + 1
    if y < 100:
        y += 2000
    try:
        return date(y, m, d).isoformat()
    except ValueError:
        return None


def gstin_digit(first14):
    s = 0
    for i, c in enumerate(first14):
        p = B36.index(c) * (2 if i % 2 else 1)
        s += p // 36 + p % 36
    return B36[(36 - s % 36) % 36]


def gstin_ok(g):
    return bool(re.fullmatch(r"\d{2}[A-Z]{5}\d{4}[A-Z][0-9A-Z]Z[0-9A-Z]", g)) and gstin_digit(g[:14]) == g[14]


def gstin_like(s):
    """Fifteen characters that fit the pattern of a GSTIN in at least 13 places. One misread letter must not hide one."""
    g = number(s)
    fits = {"9": str.isdigit, "A": str.isalpha, "X": str.isalnum, "Z": lambda c: c == "Z"}
    return len(g) == 15 and sum(fits[p](c) for p, c in zip("99AAAAA9999AXZX", g)) >= 13


ALIKE = {"O": "0", "0": "O", "I": "1", "1": "I"}


def gstin_tidy(g):
    """O and 0, I and 1 look the same in print. The pattern of a GSTIN says which it must be, and at the two free places its check digit does."""
    g = "".join(ALIKE[c] if c in ALIKE and (p == "9" and c.isalpha() or p == "A" and c.isdigit()) else c for p, c in zip("99AAAAA9999AXZX", g))
    either = lambda c: (c, ALIKE.get(c, c))
    return next((x for a in either(g[12]) for b in either(g[14]) if gstin_ok(x := g[:12] + a + g[13] + b)), g)


def norm(kind, v, month_first=False):
    """Comparable form of a printed value. None means the field was left empty."""
    if blank(v):
        return None
    if kind == "money":
        return money(v)
    if kind == "date":
        return day(v, month_first) or "?" + re.sub(r"\W", "", plain(v).upper())
    if kind == "count":
        n = re.search(r"\d+", str(v))
        return int(n.group()) if n else None
    if kind in ("id", "gstin"):
        return (gstin_tidy(number(v)) if gstin_like(v) else number(v)) or None
    return letters(v) or None


def same(kind, a, b, month_first=False):
    x, y = norm(kind, a, month_first), norm(kind, b, month_first)
    return x is not None and (x == y or kind in ("id", "gstin") and letters(a) == letters(b))


def near(a, b):
    a, b = norm("text", a) or "", norm("text", b) or ""
    return SequenceMatcher(None, a, b, autojunk=False).ratio()


LOOKS_LIKE = str.maketrans("0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz",
                           "8778968164REGOFECNLIXINMQROPZIVUVKVSoheactqblixinmaqgnzfvuvkgs")


def decoy(kind, v, doubt=(), month_first=False):
    """The value with one character changed into one that looks like it, the most doubtful one first. None if nothing can be changed.

    doubt has one number per character, the lowest is the most doubtful.
    """
    v, wanted = str(v), str.isalpha if kind == "text" else str.isdigit
    for i in sorted(range(len(v)), key=lambda i: (not wanted(v[i]), doubt[i] if len(doubt) == len(v) else 0)):
        w = v[:i] + v[i].translate(LOOKS_LIKE) + v[i + 1:]
        if w != v and norm(kind, w, month_first) != norm(kind, v, month_first) and (kind != "date" or (day(w, month_first) or "")[:2] in ("19", "20")):
            return w


PLAIN_WORDS = set("THE A AN AND OF BY AT FOR IN HOTEL HOTELS RESTAURANT RESTAURANTS CAFE BAR KITCHEN STORE STORES SHOP STOP MART MALL FOOD FOODS SERVICE SERVICES STATION TRANSPORT TRAVEL TRAVELS "
                  "TOURS TAXI CAB CABS BUS RAILWAY RAILWAYS AIR AIRPORT AIRWAYS AIRLINE AIRLINES EXPRESS PARKING PETROL PUMP CITY GRAND ROYAL NEW CENTRAL PLAZA PRIVATE PVT LIMITED LTD LLP LLC INC PTE CO COMPANY "
                  "CORP CORPORATION INDIA INDIAN THAI CHINESE ITALIAN MEXICAN JAPANESE MALAYSIA UNIT TAX INVOICE BILL CASH RECEIPT TICKET ELECTRONIC RESERVATION SLIP INCORPORATED INTERNATIONAL "
                  "SRI SHRI SHREE SREE SAI JAI MAA OM".split())


WHOLE = {"PVT": "PRIVATE", "LTD": "LIMITED", "CO": "COMPANY", "CORP": "CORPORATION", "INC": "INCORPORATED", "INTL": "INTERNATIONAL", "AND": ""}


@lru_cache(200000)
def words(s):
    return " ".join(WHOLE.get(w, w) for w in re.findall("[A-Z0-9]+", re.sub("['’]", "", plain(s).upper()))).strip()


def one_shop(a, b):
    """'THE KATHMANDU' and 'THE KATHMANDU NEPALI INDIAN RESTAURANT' are one shop: words were left out or added, none were changed.

    So are 'BluSmart' and 'BLU SMART MOBILITY'. The shorter name has to be more than words any shop could have.
    Unless the longer one starts with it, it has to be at least half of it.
    """
    a, b = sorted((words(a).split(), words(b).split()), key=lambda w: len("".join(w)))
    x, y = "".join(a), "".join(b)
    if x == y:
        return bool(x)
    if len(x) < 3 or all(w in PLAIN_WORDS or w.isdigit() for w in a):
        return False
    return x in accumulate(b) or len(x) > 3 and 2 * len(x) >= len(y) and f" {' '.join(a)} " in f" {' '.join(b)} "


def right(kind, value, truth, month_first=False):
    """truth is the list of printed forms that count as correct. An empty list means the field is not on the page."""
    if not truth:
        return norm(kind, value, month_first) is None
    if kind == "shop":
        return not blank(value) and any(one_shop(value, t) for t in truth)
    if kind == "money" and all(re.search(r"\.\d\d\D*$", str(t)) for t in truth):
        value = re.sub(r"(\.\d\d)0(?=\D*$)", r"\1", str(value))  # Egypt and Kuwait print 450.000. Only next to a label with two decimals: in Indonesia it means thousands
    return any(same(kind, value, t, month_first) for t in truth)


def sums(v, items=(), slack=1.0, unit=0):
    """Which amounts are backed by arithmetic on the page: 1 backed, -1 contradicted, 0 nothing to add up.

    v maps a role to a number or None: subtotal, tax, cgst, sgst, igst, service, discount, rounding, total, cash, change.
    slack: difference that is always forgiven (0.05 in Malaysia, 1 rupee in India).
    unit: also forgive a total that was rounded to the nearest unit, but only if the printed total is a multiple of it.
    """
    n = lambda k: abs(v.get(k) or 0)
    has = lambda *ks: all(v.get(k) is not None for k in ks)
    fits = lambda x, total: abs(x - total) <= slack or bool(unit) and total % unit == 0 and abs(x - total) <= unit / 2
    votes = []
    if has("subtotal", "total"):
        extra = [k for k in ("tax", "cgst", "sgst", "igst", "service", "discount", "rounding") if v.get(k)]
        base = n("subtotal") + n("tax") + n("cgst") + n("sgst") + n("igst") + n("service") - n("discount")
        ok = any(fits(base + r, n("total")) for r in (0, n("rounding"), -n("rounding")))
        inclusive = fits(n("subtotal") - n("discount") + n("service"), n("total"))
        if extra and (ok or not inclusive):
            votes.append((["subtotal", "total"] + extra, ok))
        elif not extra and not inclusive:
            votes.append((["subtotal", "total"], False))
    if has("cash", "change", "total"):
        votes.append((["cash", "change", "total"], fits(n("cash") - n("change"), n("total"))))
    items = [i for i in items if i is not None]
    if len(items) > 1:
        s = sum(items)
        for k in ("subtotal", "total"):
            if has(k):
                hit = fits(s, n(k))
                if hit or k == "subtotal" or not has("subtotal"):
                    votes.append(([k], hit))
                if hit:
                    break
    if has("cgst", "sgst"):
        votes.append((["cgst", "sgst"], abs(n("cgst") - n("sgst")) <= 0.021))
    out = {k: 0 for k in v}
    for keys, ok in votes:
        for k in keys:
            if k in out:
                out[k] = 1 if ok or out[k] == 1 else -1
    return out


CLOCK = re.compile(r"\W*\d{1,2}\s*(?::\s*\d{2}(?:\s*[:.]\s*\d{2})?\s*(?:[ap]\.?\s?m\.?)?|(?:\.\d{2})?\s*[ap]\.?\s?m\.?)\W*", re.I)


def no_day(v, other):
    """True when v says no day of its own: it is empty, a time, or a piece of the other date, like 26FEB beside 26FEB15."""
    return blank(v) or day(v) is None and bool(CLOCK.fullmatch(str(v)) or len(letters(v)) > 2 and letters(v) in letters(other))


def rule_states(fields, values, items=(), month_first=False, slack=1.0, unit=0):
    """fields: name -> {'type', 'role'}. values: name -> value as read. Returns name -> 1, 0 or -1."""
    v = {k: norm(f["type"], values.get(k), month_first) for k, f in fields.items()}
    out = {k: 0 for k in fields}
    amounts = {f["role"]: v[k] for k, f in fields.items() if f["type"] == "money" and f.get("role")}
    names = {f["role"]: k for k, f in fields.items() if f["type"] == "money" and f.get("role")}
    for role, s in sums(amounts, [signed(i) for i in items if not blank(i)], slack, unit).items():
        out[names[role]] = s
    for k, f in fields.items():
        if v[k] is None:
            continue
        if f["type"] == "gstin" or f.get("rule") == "gstin" and gstin_like(v[k]):
            out[k] = 1 if gstin_ok(v[k]) else -1
        elif f.get("role") == "total" and v[k] == 0:  # a paid hotel bill ends with a balance of 0.00, and that is not its total
            out[k] = -1
        elif f["type"] == "date" and (v[k].startswith("?") or not "1990" <= v[k][:4] <= str(date.today().year + 1)):
            out[k] = -1
    lo = [k for k, f in fields.items() if f.get("role") == "from"]
    hi = [k for k, f in fields.items() if f.get("role") == "to"]
    if lo and hi and v[lo[0]] and v[hi[0]] and out[lo[0]] == out[hi[0]] == 0 and v[lo[0]] > v[hi[0]]:
        out[lo[0]] = out[hi[0]] = -1
    return out
