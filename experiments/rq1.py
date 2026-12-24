"""RQ1 tables from saved answers.  python -m experiments.rq1 --model 0.5b --split val"""
import argparse
import json

import pandas as pd

from experiments.config import ROOT
from experiments.stats import judge, load_docs, load_raw, p_value, ratio_ci, resample

ARMS = ["lines", "prompted", "masked", "masked_indent", "masked_bare", "reason"]
PAIRS = [("masked", "prompted"), ("masked_indent", "prompted"), ("masked_indent", "masked"),
         ("masked_bare", "masked"), ("reason", "masked"), ("prompted", "lines")]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="0.5b")
    ap.add_argument("--split", default="val")
    a = ap.parse_args()
    docs = load_docs(a.split)
    rows = load_raw(a.model, a.split, "main") + load_raw(a.model, a.split, "other")
    d = pd.DataFrame([judge(docs[r["id"]], r) for r in rows])
    arms = [x for x in ARMS if x in set(d.arm)]
    out = {"model": a.model, "split": a.split, "levels": [], "pairs": []}
    # exploratory: is the gain only broken JSON being repaired?
    fine = d.id.isin(d.id[(d.arm == "prompted") & d.valid])
    groups = [("all", d), ("public", d[d.set != "synth"]), *d.groupby("set"),
              ("prompted was valid", d[fine]), ("prompted was not valid", d[~fine])]
    for name, part in groups:
        # only documents that every arm has answered
        full = part.groupby("id").arm.nunique()
        part = part[part.id.isin(full[full == len(arms)].index)].sort_values("id")
        by = {arm: part[part.arm == arm].reset_index(drop=True) for arm in arms}
        n = len(by[arms[0]])
        if n == 0:
            continue
        w = resample(n)
        draws = {}
        for arm, t in by.items():
            acc, lo, hi, draws[arm] = ratio_ci(t.right, t.n, w)
            out["levels"].append({"set": name, "arm": arm, "docs": n, "fields": int(t.n.sum()), "accuracy": acc,
                                  "lo": lo, "hi": hi, "valid": t.valid.mean(), "parsed": t.parsed.mean(),
                                  "whole": t.whole.mean(), "cut": t.cut.mean(),
                                  "accuracy_if_parsed": t.right[t.parsed].sum() / max(1, t.n[t.parsed].sum())})
        for x, y in PAIRS:
            if x in by and y in by:
                diff = draws[x] - draws[y]
                lo, hi = (float(v) for v in pd.Series(diff).quantile([0.025, 0.975]))
                each = by[x].right / by[x].n - by[y].right / by[y].n
                gap = by[x].right.sum() / by[x].n.sum() - by[y].right.sum() / by[y].n.sum()
                out["pairs"].append({"set": name, "a": x, "b": y, "diff": gap, "lo": lo, "hi": hi,
                                     "p": p_value(diff), "doc_sd": float(each.std())})
    path = ROOT / "results" / f"rq1-{a.model}-{a.split}.json"
    path.write_text(json.dumps(out, indent=1) + "\n")
    pd.set_option("display.width", 160)
    print(pd.DataFrame(out["levels"]).round(3).to_string(index=False))
    print(pd.DataFrame(out["pairs"]).round(3).to_string(index=False))


if __name__ == "__main__":
    main()
