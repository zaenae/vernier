"""Sort every wrong field of the masked arm into types.  python -m experiments.errors --model 0.5b --split val"""
import argparse
import json
import re
from difflib import SequenceMatcher

import pandas as pd

from experiments.config import RAW, ROOT
from experiments.fields import is_amount
from experiments.score import clean, fields, leaves, number, parse_json, same
from experiments.stats import load_docs, load_raw


def error_type(doc, path, gold, answer):
    if path not in answer:
        return "left out"
    want, got = gold[path], answer[path]
    if want is None:
        return "made up a value for an empty field"
    if got is None:
        return "null for a value that exists"
    if isinstance(want, bool) or isinstance(got, bool):
        return "wrong true/false"
    a, b = clean(str(want)), clean(str(got))
    others = [v for p, v in gold.items() if p != path and v is not None and not isinstance(v, bool)]
    # one-digit numbers match some other field by chance too often
    if len(b) > 1 and any(same(v, got, is_amount(doc, path)) for v in others):
        return "value of another field"
    if number(want) is None and a and b and (a in b or b in a):
        return "too long or too short"
    digits = [re.sub(r"\D", "", x) for x in (a, b)]
    if number(want) is None and digits[0] == digits[1] and SequenceMatcher(None, a, b).ratio() > 0.8:
        return "small spelling change"
    return "wrong value from the text" if b.replace(",", "") in clean(doc["text"]).replace(",", "") else "wrong value not in the text"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="0.5b")
    ap.add_argument("--split", default="val")
    a = ap.parse_args()
    docs = load_docs(a.split)
    scores = pd.read_parquet(RAW / f"scores-{a.model}-{a.split}.parquet").set_index(["id", "path"])
    rows, total = [], 0
    for r in load_raw(a.model, a.split, "main"):
        if r["arm"] != "masked":
            continue
        doc = docs[r["id"]]
        gold, answer = dict(leaves(doc["gold"])), dict(leaves(parse_json(r["text"])))
        marks = fields(doc, parse_json(r["text"]))
        total += len(marks)
        for path, right in marks.items():
            if not right:
                key = (r["id"], path)
                rows.append({"id": r["id"], "set": doc["set"], "path": path,
                             "type": error_type(doc, path, gold, answer), "gold": gold[path],
                             "got": answer.get(path),
                             "doubt": scores.loc[key, "boosted trees"] if key in scores.index else None})
    d = pd.DataFrame(rows)
    out = {"model": a.model, "split": a.split, "fields": total, "wrong": len(d), "types": []}
    for kind, t in d.groupby("type"):
        out["types"].append({"type": kind, "count": len(t), "share": len(t) / len(d),
                             **{s: int((t.set == s).sum()) for s in ("sob", "cord", "synth")},
                             "flagged": float((t.doubt.dropna() > 0.5).mean()) if t.doubt.notna().any() else None,
                             "examples": t.sample(min(3, len(t)), random_state=0)[["path", "gold", "got"]].to_dict("records")})
    out["types"].sort(key=lambda x: -x["count"])
    # wrong fields the detector was most sure about
    missed = d.dropna(subset="doubt").nsmallest(10, "doubt")
    out["most confident misses"] = missed[["id", "path", "type", "gold", "got", "doubt"]].to_dict("records")
    (ROOT / f"results/errors-{a.model}-{a.split}.json").write_text(json.dumps(out, indent=1, ensure_ascii=False) + "\n")
    d.sample(min(150, len(d)), random_state=0).to_csv(
        ROOT / f"results/errors-{a.model}-{a.split}-sample.csv", index=False)
    print(f"{len(d)} of {total} fields wrong")
    print(pd.DataFrame(out["types"]).drop(columns="examples").round(2).to_string(index=False))


if __name__ == "__main__":
    main()
