import json
import re
import unicodedata

AMOUNTS = {"count", "price", "subtotal", "tax", "total", "cash", "change"}


def leaves(v, path=""):
    """(path, value) for every leaf, a.b[0].c style."""
    if isinstance(v, dict):
        for k, x in v.items():
            yield from leaves(x, f"{path}.{k}" if path else k)
    elif isinstance(v, list):
        for i, x in enumerate(v):
            yield from leaves(x, f"{path}[{i}]")
    else:
        yield path, v


def clean(s):
    s = " ".join(unicodedata.normalize("NFKC", s).casefold().split())
    return s.strip(" .,;:!?'\"()[]")


def number(v):
    if isinstance(v, bool):
        return None
    if isinstance(v, (int, float)):
        return float(v)
    try:
        return float(v.replace(",", ""))
    except (ValueError, AttributeError):
        return None


def same(gold, got, amount=False):
    if gold is None or got is None:
        return gold is got
    if isinstance(gold, bool) or isinstance(got, bool):
        return str(gold).lower() == str(got).lower()
    if amount:
        a, b = (re.sub(r"\D", "", str(x)) for x in (gold, got))
        return a == b if a or b else clean(gold) == clean(str(got))
    if isinstance(gold, (int, float)):
        x = number(got)
        return x is not None and abs(x - gold) < 1e-9
    return clean(gold) == clean(str(got))


def scored(gold):
    return not (isinstance(gold, str) and len(gold) > 60)


def fields(doc, got):
    """{path: right?} for each scored gold field. got is the parsed answer, or None if it did not parse."""
    amounts = doc["set"] == "cord"
    have = dict(leaves(got)) if isinstance(got, (dict, list)) else {}
    out = {}
    for path, v in leaves(doc["gold"]):
        if scored(v):
            amount = amounts and re.split(r"[.\]]", path)[-1] in AMOUNTS
            out[path] = got is not None and same(v, have.get(path), amount)
    return out


def parse_json(text):
    """The first JSON object in the text, so a code fence or a preamble is forgiven."""
    dec = json.JSONDecoder()
    for m in re.finditer(r"\{", text):
        try:
            return dec.raw_decode(text, m.start())[0]
        except ValueError:
            continue
    return None


def parse_lines(text):
    """`a.b[0].c = value` lines as a flat {path: value}."""
    out = {}
    for line in text.splitlines():
        m = re.match(r"\s*[-*]?\s*`?([\w$ -]+(?:\[\d+\])?(?:\.[\w$ -]+(?:\[\d+\])?)*)`?\s*=\s*(.*)$", line)
        if m:
            v = m[2].strip().strip('`"')
            out[m[1].strip()] = None if v.lower() in ("null", "none", "") else v
    return out or None


def parse(text, arm):
    """Small models often answer in JSON when asked for lines, and that is accepted."""
    return parse_lines(text) or parse_json(text) if arm == "lines" else parse_json(text)
