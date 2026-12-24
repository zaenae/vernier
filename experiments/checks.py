"""Two checks a doubtful reader would ask for.  python -m experiments.checks --split test"""
import argparse
import json
import re

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

from experiments.config import RAW, ROOT
from experiments.fields import is_amount
from experiments.rq3 import value_rows
from experiments.score import fields, leaves, parse_json, same
from experiments.stats import load_docs, load_raw


def moved(docs, rows):
    """Wrong list fields, and how many of them hold the right value at another position."""
    wrong = elsewhere = 0
    for r in rows:
        doc, answer = docs[r["id"]], parse_json(r["text"])
        gold, got = dict(leaves(doc["gold"])), dict(leaves(answer))
        for path, right in fields(doc, answer).items():
            if right or "[" not in path:
                continue
            wrong += 1
            kin = [v for p, v in got.items() if re.sub(r"\d+", "", p) == re.sub(r"\d+", "", path)]
            elsewhere += gold[path] is not None and any(same(gold[path], v, is_amount(doc, path)) for v in kin)
    return {"wrong list fields": wrong, "right value at another position": elsewhere}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="0.5b")
    ap.add_argument("--split", default="test")
    a = ap.parse_args()
    out = moved(load_docs(a.split), [r for r in load_raw(a.model, a.split, "main") if r["arm"] == "masked"])
    # does the detector find the wrong field inside a document, or only the hard documents?
    t = pd.read_parquet(RAW / f"scores-{a.model}-{a.split}.parquet")
    t = t[value_rows(t) & (t.set == "sob")]
    docs = [g for _, g in t.groupby("id") if 0 < g.wrong.sum() < len(g)]
    out["sob documents with right and wrong fields"] = len(docs)
    out["mean AUROC inside a document"] = {
        m: float(np.mean([roc_auc_score(g.wrong, g[m]) for g in docs])) for m in ("min probability", "boosted trees")}
    (ROOT / f"results/checks-{a.model}-{a.split}.json").write_text(json.dumps(out, indent=1) + "\n")
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
