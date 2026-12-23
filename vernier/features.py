import re

import numpy as np

from .spans import spans

GROUPS = {
    "probability": ["logp_mean", "logp_min", "logp_sum", "logp_first"],
    "entropy": ["entropy_mean", "entropy_max"],
    "gap": ["gap_mean", "gap_min"],
    "blocked": ["blocked_mean", "blocked_max", "blocked_first", "top_blocked"],
    "field": ["is_string", "is_number", "is_bool", "is_null", "is_choice", "is_date", "depth", "index"],
    "length": ["chars", "tokens"],
    "source": ["in_source", "words_in_source", "times_in_source"],
}
NAMES = [n for g in GROUPS.values() for n in g]


def leaf_schema(schema, path):
    """The schema of a leaf, looking only through properties and items."""
    for part in re.findall(r"[^.\[\]]+|\[\d+\]", path):
        schema = schema.get("items", {}) if part[0] == "[" else schema.get("properties", {}).get(part, {})
    return schema


def plain(s):
    return " ".join(s.casefold().split())


def field_rows(text, sizes, stats, schema, source):
    """One dict of features per field.

    sizes is the byte length of each answer token and stats its line of numbers from generate().
    """
    ends = np.cumsum(sizes)
    starts = ends - sizes
    source = plain(source)
    words = set(re.findall(r"\w+", source))
    squeezed = source.replace(",", "")
    out = []
    for path, value, a, b in spans(text):
        a, b = len(text[:a].encode()), len(text[:b].encode())
        hit = [s for s, x, y in zip(stats, starts, ends) if x < b and y > a]
        if not hit:  # written after the budget ran out, not by the model
            continue
        raw, logp, ent, gap, blocked, top = np.array(hit).T
        kind = leaf_schema(schema, path)
        shown = plain(value if isinstance(value, str) else str(value).lower())
        found = re.findall(r"\w+", shown)
        n = squeezed.count(shown.replace(",", "")) if shown else 0
        out.append({
            "path": path, "value": value,
            "raw_mean": float(np.exp(raw).mean()), "raw_min": float(np.exp(raw.min())),
            "renorm_mean": float(np.exp(logp).mean()), "renorm_min": float(np.exp(logp.min())),
            "logp_mean": logp.mean(), "logp_min": logp.min(), "logp_sum": logp.sum(), "logp_first": logp[0],
            "entropy_mean": ent.mean(), "entropy_max": ent.max(),
            "gap_mean": gap.mean(), "gap_min": gap.min(),
            "blocked_mean": blocked.mean(), "blocked_max": blocked.max(), "blocked_first": blocked[0],
            "top_blocked": top.max(),
            "is_string": isinstance(value, str), "is_bool": isinstance(value, bool), "is_null": value is None,
            "is_number": isinstance(value, (int, float)) and not isinstance(value, bool),
            "is_choice": "enum" in kind, "is_date": kind.get("format") == "date",
            "depth": path.count(".") + path.count("["),
            "index": int((re.findall(r"\[(\d+)\]", path) or [0])[-1]),
            "chars": len(shown), "tokens": len(hit),
            "in_source": n > 0, "times_in_source": min(n, 20),
            "words_in_source": sum(w in words for w in found) / len(found) if found else 0.0,
        })
    return out
