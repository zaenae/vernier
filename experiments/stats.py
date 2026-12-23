import gzip
import json

import numpy as np
from jsonschema import Draft202012Validator

from experiments.config import DATA, RAW
from experiments.score import fields, parse, parse_json


def load_docs(split):
    return {d["id"]: d for d in map(json.loads, (DATA / f"{split}.jsonl").open())}


def load_raw(model, split, job):
    """Rows from every part of a job, live files or the compressed ones in git."""
    rows = []
    for path in sorted([*RAW.glob(f"{model}-{split}-{job}*.jsonl"), *RAW.glob(f"{model}-{split}-{job}*.jsonl.gz")]):
        if path.suffix == ".gz" and path.with_suffix("").exists():
            continue
        with (gzip.open(path, "rt") if path.suffix == ".gz" else path.open()) as f:
            rows += map(json.loads, f)
    return rows


def judge(doc, row):
    got = parse(row["text"], row["arm"])
    marks = fields(doc, got)
    whole = parse_json(row["text"])
    return {"id": doc["id"], "set": doc["set"], "kind": doc["kind"], "arm": row["arm"],
            "right": sum(marks.values()), "n": len(marks), "parsed": got is not None,
            "valid": whole is not None and Draft202012Validator(doc["schema"]).is_valid(whole),
            "cut": row["end"] == "length", "whole": all(marks.values())}


def resample(n, reps=10_000, seed=0):
    """Bootstrap weights: how often each of n documents is drawn, one row per resample."""
    rng = np.random.default_rng(seed)
    return rng.multinomial(n, np.full(n, 1 / n), size=reps).astype(np.float32)


def ratio_ci(top, bottom, w):
    """Pooled ratio sum(top)/sum(bottom) with a 95% interval, and the resampled values."""
    draws = (w @ np.asarray(top, np.float32)) / (w @ np.asarray(bottom, np.float32))
    lo, hi = np.quantile(draws, [0.025, 0.975])
    return float(np.sum(top) / np.sum(bottom)), float(lo), float(hi), draws


def p_value(draws):
    """Two-sided bootstrap p-value for a difference of zero."""
    return float(min(1.0, 2 * (min((draws <= 0).sum(), (draws >= 0).sum()) + 1) / (len(draws) + 1)))


def holm(ps):
    order = np.argsort(ps)
    out, worst = [0.0] * len(ps), 0.0
    for rank, i in enumerate(order):
        worst = max(worst, min(1.0, ps[i] * (len(ps) - rank)))
        out[i] = worst
    return out
