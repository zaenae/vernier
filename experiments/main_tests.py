"""The three tests named in the protocol, Holm corrected.  python -m experiments.main_tests --split test"""
import argparse
import json

import pandas as pd

from experiments.config import ROOT
from experiments.stats import holm


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="0.5b")
    ap.add_argument("--split", default="test")
    a = ap.parse_args()
    rq1, rq3 = (json.loads((ROOT / f"results/{q}-{a.model}-{a.split}.json").read_text()) for q in ("rq1", "rq3"))
    pair = next(p for p in rq1["pairs"] if (p["set"], p["a"], p["b"]) == ("all", "masked", "prompted"))
    unseen = {r["method"]: r for r in rq3["results"] if r["part"] == "unseen schemas"}
    trees, less = unseen[rq3["detector"]], unseen["without blocked"]
    rows = [
        {"test": "field accuracy, masked minus prompted", **{k: pair[k] for k in ("diff", "lo", "hi", "p")}},
        {"test": f"AUROC, detector minus {trees['against']}", "diff": trees["diff"], "lo": trees["diff lo"],
         "hi": trees["diff hi"], "p": trees["p"]},
        # stored as without minus with, so the signs turn around
        {"test": "AUROC, detector minus detector without blocked probability", "diff": -less["diff"],
         "lo": -less["diff hi"], "hi": -less["diff lo"], "p": less["p"]},
    ]
    for r, p in zip(rows, holm([r["p"] for r in rows])):
        r["p holm"] = p
    (ROOT / f"results/main-tests-{a.model}-{a.split}.json").write_text(json.dumps(rows, indent=1) + "\n")
    print(pd.DataFrame(rows).round(4).to_string(index=False))


if __name__ == "__main__":
    main()
