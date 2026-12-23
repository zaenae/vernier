import json

from jsonschema import Draft202012Validator

from .nfa import Nfa


class Unsupported(ValueError):
    pass


# keywords that change what is valid but that I can't turn into states
UNSUPPORTED = {
    "any": ["not", "if", "$dynamicRef", "$recursiveRef"],
    "object": ["patternProperties", "propertyNames", "minProperties", "maxProperties", "dependencies",
               "dependentRequired", "dependentSchemas", "unevaluatedProperties"],
    "array": ["prefixItems", "contains", "uniqueItems", "unevaluatedItems"],
    "string": ["pattern"],
    "number": ["multipleOf"],
    "integer": ["multipleOf"],
}
HINTS = {
    "object": ["properties", "required", "additionalProperties"],
    "array": ["items", "minItems", "maxItems"],
    "string": ["minLength", "maxLength", "format", "pattern"],
    "number": ["minimum", "maximum", "exclusiveMinimum", "exclusiveMaximum"],
}
NOTES = {"title", "description", "default", "examples", "example", "$comment", "$id", "id", "$schema", "$defs",
         "definitions", "deprecated", "readOnly", "writeOnly"}
MAX_REPEAT = 1000


def types(s):
    t = s.get("type")
    if t is None:
        if "enum" in s or "const" in s:
            t = [json_type(v) for v in s.get("enum", [s.get("const")])]
        else:
            t = [k for k, words in HINTS.items() if any(w in s for w in words)]
    return [t] if isinstance(t, str) else list(dict.fromkeys(t))


def json_type(v):
    names = {bool: "boolean", int: "integer", float: "number", str: "string", list: "array", dict: "object"}
    return names.get(type(v), "null")


def merge(a, b):
    """A schema that accepts what both a and b accept."""
    out = dict(a)
    for k, v in b.items():
        if k not in out or out[k] == v or k in NOTES:
            out[k] = v
        elif k == "required":
            out[k] = list(dict.fromkeys(out[k] + v))
        elif k == "properties":
            out[k] = {**out[k], **{p: merge(out[k][p], s) if p in out[k] else s for p, s in v.items()}}
        elif k == "type":
            both = [t for t in types(a) if t in types(b)]
            if not both:
                raise Unsupported("types that exclude each other")
            out[k] = both
        else:
            raise Unsupported(f"combining two values of {k}")
    for x, y in [(a, b), (b, a)]:
        extra = set(y.get("properties", {})) - set(x.get("properties", {}))
        if extra and x.get("additionalProperties", True) is not True:
            raise Unsupported("additionalProperties inside a combined schema")
    return out


def disjoint(a, b):
    """True only if no value can match both."""
    ta, tb = types(a), types(b)
    if not ta or not tb:
        return False
    numbers = {"integer", "number"}
    if not set(ta) & set(tb) and not (numbers & set(ta) and numbers & set(tb)):
        return True
    va, vb = (s.get("enum", [s["const"]] if "const" in s else None) for s in (a, b))
    if va is not None and vb is not None:
        return not any(x == y for x in va for y in vb)
    if ta == tb == ["object"]:
        shared = set(a.get("required", [])) & set(b.get("required", []))
        return any(disjoint(a["properties"][p], b["properties"][p]) for p in shared
                   if isinstance(a.get("properties", {}).get(p), dict)
                   and isinstance(b.get("properties", {}).get(p), dict))
    return False


class Builder:
    def __init__(self, root, sep, indent, limit):
        self.root = root
        self.comma, self.colon = sep
        self.indent = indent
        self.depth = 0
        self.nfa = Nfa(limit)
        self.refs = []

    def resolve(self, ref):
        if not ref.startswith("#"):
            raise Unsupported(f"$ref to another document: {ref}")
        node = self.root
        for part in ref[1:].split("/")[1:]:
            part = part.replace("~1", "/").replace("~0", "~")
            node = node[int(part)] if isinstance(node, list) else node.get(part)
            if node is None:
                raise Unsupported(f"$ref not found: {ref}")
        return node

    def line(self):
        """What json.dumps puts before an item: nothing, or a line break when indenting."""
        return "" if self.indent is None else "\n" + " " * (self.indent * self.depth)

    def value(self, a, s):
        if s is True or s == {}:
            raise Unsupported("a value of any type")
        if s is False:
            raise Unsupported("a schema that allows nothing")
        rest = dict(s)
        if "$ref" in s:
            ref = rest.pop("$ref")
            if ref in self.refs:
                raise Unsupported("recursive $ref")
            target = self.resolve(ref)
            if not isinstance(target, dict):
                raise Unsupported("$ref to a boolean schema")
            self.refs.append(ref)
            b = self.value(a, merge(target, rest))
            self.refs.pop()
            return b
        if "allOf" in s:
            rest.pop("allOf")
            for part in s["allOf"]:
                if "$ref" in part and len(s["allOf"]) + len(set(rest) - NOTES) > 1:
                    raise Unsupported("$ref inside allOf")
                rest = merge(rest, part)
            return self.value(a, rest)
        for word in ("anyOf", "oneOf"):
            if word in s:
                rest.pop(word)
                parts = s[word]
                if any(not isinstance(p, dict) for p in parts):
                    raise Unsupported(f"boolean schema in {word}")
                if word == "oneOf" and not all(
                    disjoint(p, q) for i, p in enumerate(parts) for q in parts[:i]
                ):
                    raise Unsupported("oneOf with branches that may overlap")
                if any("$ref" in p for p in parts) and set(rest) - NOTES:
                    raise Unsupported(f"$ref in {word} next to other keywords")
                return self.nfa.join([self.value(a, merge(rest, p)) for p in parts])

        for word in UNSUPPORTED["any"]:
            if word in s:
                raise Unsupported(word)
        if "enum" in s or "const" in s:
            values = s["enum"] if "enum" in s else [s["const"]]
            check = Draft202012Validator(s)
            values = [v for v in values if check.is_valid(v)]
            if not values:
                raise Unsupported("enum with no valid value")
            if self.indent is not None and any(isinstance(v, (dict, list)) and v for v in values):
                raise Unsupported("enum of objects or arrays when indenting")
            sep = (self.comma, self.colon)
            return self.nfa.join([
                self.nfa.lit(a, json.dumps(v, ensure_ascii=False, separators=sep)) for v in values
            ])
        ts = types(s)
        if not ts:
            raise Unsupported("a value of any type")
        ends = []
        for t in ts:
            for word in UNSUPPORTED.get(t, []):
                if word in s and s[word] is not False:
                    raise Unsupported(word)
            ends.append(getattr(self, t)(a, s))
        return self.nfa.join(ends)

    def null(self, a, s):
        return self.nfa.lit(a, "null")

    def boolean(self, a, s):
        return self.nfa.join([self.nfa.lit(a, "true"), self.nfa.lit(a, "false")])

    def object(self, a, s):
        """Declared keys only, in schema order. That is narrower than the schema when extra keys are allowed."""
        nfa = self.nfa
        props = s.get("properties", {})
        extra = s.get("additionalProperties", True)
        need = s.get("required", [])
        for k in need:
            if k not in props:
                raise Unsupported(f"required key with no schema: {k}")
        a = nfa.lit(a, "{")
        if not props:
            if extra is False:
                return nfa.lit(a, "}")
            if extra is True:
                raise Unsupported("object with no declared keys")
            return self.repeat(a, lambda x: self.pair(x, extra), 0, None, "}")
        # `empty` has written no key yet, `some` has and needs a comma
        empty, some = a, None
        self.depth += 1
        for k, sub in props.items():
            if sub is False and k not in need:
                continue
            key = self.line() + json.dumps(k, ensure_ascii=False) + self.colon
            starts = []
            if empty is not None:
                starts.append(nfa.lit(empty, key))
            if some is not None:
                starts.append(nfa.lit(some, self.comma + key))
            end = self.value(nfa.join(starts), sub)
            if k in need:
                empty, some = None, end
            else:
                some = end if some is None else nfa.join([some, end])
        self.depth -= 1
        ends = [] if empty is None else [nfa.lit(empty, "}")]
        if some is not None:
            ends.append(nfa.lit(some, self.line() + "}"))
        return nfa.join(ends)

    def pair(self, a, s):
        return self.value(self.nfa.lit(self.string(a, {}), self.colon), s)

    def array(self, a, s):
        if not isinstance(s.get("items", True), dict):
            if s.get("maxItems") == 0:
                return self.nfa.lit(a, "[]")
            raise Unsupported("array items with no schema")
        a = self.nfa.lit(a, "[")
        return self.repeat(a, lambda x: self.value(x, s["items"]), s.get("minItems", 0), s.get("maxItems"), "]")

    def repeat(self, a, item, lo, hi, close):
        """lo to hi items with commas between, no upper limit if hi is None, then the closing bracket."""
        if max(lo, hi or 0) > MAX_REPEAT:
            raise Unsupported(f"more than {MAX_REPEAT} repeats")
        if hi is not None and hi < lo:
            raise Unsupported("a schema that allows nothing")
        nfa = self.nfa
        done = [nfa.lit(a, close)] if lo == 0 else []
        if hi == 0:
            return done[0]
        self.depth += 1
        ends = []
        b = item(nfa.lit(a, self.line()))
        for i in range(1, hi or max(lo, 1)):
            if i >= lo:
                ends.append(b)
            b = item(nfa.lit(b, self.comma + self.line()))
        if hi is None:
            loop = nfa.join([b])
            nfa.eps.append((item(nfa.lit(loop, self.comma + self.line())), loop))
            b = loop
        self.depth -= 1
        return nfa.join([*done, nfa.lit(nfa.join([*ends, b]), self.line() + close)])

    def string(self, a, s):
        nfa = self.nfa
        lo, hi = s.get("minLength", 0), s.get("maxLength")
        if "format" in s:
            if lo or hi is not None:
                raise Unsupported("format together with a length")
            if s["format"] not in ("date", "time", "date-time", "uuid"):
                raise Unsupported(f"format {s['format']}")
            return nfa.lit(self.format(nfa.lit(a, '"'), s["format"]), '"')
        if max(lo, hi or 0) > MAX_REPEAT:
            raise Unsupported(f"string length over {MAX_REPEAT}")
        a = nfa.lit(a, '"')
        ends = [a] if lo == 0 else []
        for i in range(1, (lo if hi is None else hi) + 1):
            b = nfa.new()
            nfa.char(a, b)
            a = b
            if i >= lo:
                ends.append(a)
        if hi is None:
            a = nfa.join([a])
            nfa.char(a, a)
            ends = [a]
        return nfa.lit(nfa.join(ends), '"')

    def format(self, a, name):
        nfa = self.nfa
        if name == "uuid":
            for i, n in enumerate([8, 4, 4, 4, 12]):
                a = nfa.hex(nfa.lit(a, "-") if i else a, n)
            return a
        if name == "date":
            return self.date(a)
        if name == "date-time":
            a = nfa.lit(self.date(a), "T")
        a = self.clock(a, ":")
        a = nfa.lit(a, ":")
        a = nfa.digits(nfa.oneof(a, "012345"), 1)
        a = nfa.join([a, nfa.digit_loop(nfa.digits(nfa.lit(a, "."), 1))])
        return nfa.join([nfa.lit(a, "Z"), self.clock(nfa.oneof(a, "+-"), ":")])

    def clock(self, a, sep):
        nfa = self.nfa
        hour = nfa.join([nfa.digits(nfa.oneof(a, "01"), 1), nfa.oneof(nfa.lit(a, "2"), "0123")])
        return nfa.digits(nfa.oneof(nfa.lit(hour, sep), "012345"), 1)

    def date(self, a):
        nfa = self.nfa
        year = nfa.join([
            nfa.digits(nfa.oneof(nfa.lit(a, "0" * i), "123456789"), 3 - i) for i in range(4)
        ])
        dash = nfa.lit(year, "-")
        ends = []
        for m in range(1, 13):
            days = 28 if m == 2 else 30 if m in (4, 6, 9, 11) else 31
            b = nfa.lit(dash, f"{m:02}-")
            ends += [nfa.lit(b, f"{d:02}") for d in range(1, days + 1)]
        leap = [nfa.lit(nfa.digits(a, 2), f"{y:02}") for y in range(4, 100, 4)]
        leap += [nfa.lit(a, f"{c:02}00") for c in range(4, 100, 4)]
        ends.append(nfa.lit(nfa.join(leap), "-02-29"))
        return nfa.join(ends)

    def bounds(self, s):
        lo, hi = s.get("minimum"), s.get("maximum")
        for word in ("exclusiveMinimum", "exclusiveMaximum"):
            if isinstance(s.get(word), bool):
                raise Unsupported(f"boolean {word}")
        for x in (lo, hi):
            if x is not None and x != int(x):
                raise Unsupported("a limit that is not a whole number")
        return None if lo is None else int(lo), None if hi is None else int(hi)

    def integer(self, a, s):
        lo, hi = self.bounds(s)
        for word, d in (("exclusiveMinimum", 1), ("exclusiveMaximum", -1)):
            if word in s:
                if s[word] != int(s[word]):
                    raise Unsupported("a limit that is not a whole number")
                x = int(s[word]) + d
                if d == 1:
                    lo = x if lo is None else max(lo, x)
                else:
                    hi = x if hi is None else min(hi, x)
        return self.nfa.join(self.whole(a, lo, hi))

    def whole(self, a, lo, hi):
        if lo is not None and hi is not None and lo > hi:
            raise Unsupported("a schema that allows nothing")
        ends = []
        if hi is None or hi >= 0:
            ends.append(self.natural(a, max(lo or 0, 0), hi))
        if lo is None or lo < 0:
            top = None if lo is None else -lo
            ends.append(self.natural(self.nfa.lit(a, "-"), max(1, -hi if hi is not None else 1), top))
        return ends

    def natural(self, a, lo, hi):
        """Whole numbers from lo to hi without leading zeros."""
        nfa = self.nfa
        ends = []
        if lo == 0:
            ends.append(nfa.lit(a, "0"))
            lo = 1
        size = len(str(lo))
        last = size if hi is None else len(str(hi))
        for n in range(size, last + 1):
            low = str(lo) if n == size else "1" + "0" * (n - 1)
            high = str(hi) if hi is not None and n == last else "9" * n
            if low <= high:
                ends.append(self.between(a, low, high))
        if hi is None:
            ends.append(nfa.digit_loop(nfa.digits(nfa.oneof(a, "123456789"), size)))
        return nfa.join(ends)

    def between(self, a, low, high):
        nfa = self.nfa
        if not low:
            return a
        x, y = int(low[0]), int(high[0])
        n = len(low) - 1
        if x == y:
            return self.between(nfa.lit(a, low[0]), low[1:], high[1:])
        ends = [self.between(nfa.lit(a, low[0]), low[1:], "9" * n),
                self.between(nfa.lit(a, high[0]), "0" * n, high[1:])]
        if y - x > 1:
            ends.append(nfa.digits(nfa.edge(a, 48 + x + 1, 48 + y - 1), n))
        return nfa.join(ends)

    def number(self, a, s):
        nfa = self.nfa
        if "exclusiveMinimum" in s or "exclusiveMaximum" in s:
            raise Unsupported("exclusive limits on a number")
        lo, hi = self.bounds(s)
        if lo is None and hi is None:
            b = nfa.join([nfa.join([a]), nfa.lit(a, "-")])
            b = nfa.join([nfa.lit(b, "0"), nfa.digit_loop(nfa.oneof(b, "123456789"))])
            b = nfa.join([b, nfa.digit_loop(nfa.digits(nfa.lit(b, "."), 1))])
            e = nfa.oneof(b, "eE")
            e = nfa.join([e, nfa.oneof(e, "+-")])
            return nfa.join([b, nfa.digit_loop(nfa.digits(e, 1))])
        # -0.5 and friends sit between -1 and 0, so only allow them when both ends do
        ends = []
        if hi is None or hi >= 0:
            ends += self.decimals(a, max(lo or 0, 0), hi)
        if lo is None or lo < 0:
            ends += self.decimals(nfa.lit(a, "-"), max(0, -hi if hi is not None else 0),
                                  None if lo is None else -lo)
        return nfa.join(ends)

    def decimals(self, a, lo, hi):
        nfa = self.nfa
        ends = []
        if hi is None or lo < hi:
            b = self.natural(a, lo, None if hi is None else hi - 1)
            ends += [b, nfa.digit_loop(nfa.digits(nfa.lit(b, "."), 1))]
        if hi is not None:
            b = nfa.lit(a, str(hi))
            zeros = nfa.join([nfa.lit(b, ".0")])
            nfa.edge(zeros, 48, 48, zeros)
            ends += [b, zeros]
        return ends


def build(schema, sep, indent, limit):
    b = Builder(schema, sep, indent, limit)
    end = b.value(0, schema)
    return b.nfa, end
