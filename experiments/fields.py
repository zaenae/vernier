"""Turn saved `masked` answers into one labelled row per field."""
import re

import pandas as pd
from transformers import AutoTokenizer

from experiments.config import MODELS
from experiments.score import AMOUNTS, leaves, parse_json, same, scored
from experiments.stats import load_docs, load_raw
from vernier.features import field_rows


def is_amount(doc, path):
    return doc["set"] == "cord" and re.split(r"[.\]]", path)[-1] in AMOUNTS


def table(model, split, arm="masked", job=None):
    docs = load_docs(split)
    tok = AutoTokenizer.from_pretrained(MODELS[model][0], revision=MODELS[model][1])
    size = {t: len(t) for t in tok.get_vocab()}  # one stand-in character per byte
    jobs = [job] if job else ["main", "masked"]
    rows, seen = [], set()
    for j in jobs:
        for r in load_raw(model, split, j):
            if r["arm"] != arm or r["id"] in seen:
                continue
            seen.add(r["id"])
            doc = docs[r["id"]]
            toks = tok.convert_ids_to_tokens(r["toks"][r["start"]:])
            gold = dict(leaves(doc["gold"]))
            for f in field_rows(r["text"], [size[t] for t in toks], r["stats"][r["start"]:], doc["schema"],
                                doc["text"]):
                if not scored(gold.get(f["path"])):
                    continue
                f["wrong"] = not same(gold.get(f["path"]), f["value"], is_amount(doc, f["path"]))
                f["extra"] = f["path"] not in gold
                rows.append({"id": doc["id"], "set": doc["set"], "kind": doc["kind"], "cut": r["end"] == "length", **f})
    return pd.DataFrame(rows)


def agreement(model, split, t):
    """Share of the sampled answers that give the same value for the field."""
    docs = load_docs(split)
    samples = {}
    for r in load_raw(model, split, "samples"):
        samples.setdefault(r["id"], []).append(dict(leaves(parse_json(r["text"]))))
    out = []
    for uid, path, value in zip(t.id, t.path, t.value):
        got = samples[uid]
        amount = is_amount(docs[uid], path)
        out.append(sum(path in s and same(value, s[path], amount) for s in got) / len(got))
    return out
