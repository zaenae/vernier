"""Build data/{train,val,test}.jsonl. Splits are by group, so nothing in test shares a source with train."""
import collections
import json
import random

import pandas as pd
import pyarrow.parquet as pq
from huggingface_hub import HfFileSystem, hf_hub_download
from transformers import AutoTokenizer

import vernier
from experiments.config import CORD, DATA, MAX_PROMPT, MODELS, SIZES, SOB
from experiments.prompts import prompt
from experiments.synth import HELD_OUT, SCHEMAS, make

TEXT = {"type": ["string", "null"]}
RECEIPT = {
    "type": "object",
    "properties": {
        "items": {"type": "array", "items": {
            "type": "object",
            "properties": {"name": {"type": "string"}, "count": TEXT, "price": TEXT},
            "required": ["name", "count", "price"], "additionalProperties": False}},
        **{k: TEXT for k in ("subtotal", "tax", "total", "cash", "change")}},
    "required": ["items", "subtotal", "tax", "total", "cash", "change"],
    "additionalProperties": False,
}
tok = AutoTokenizer.from_pretrained(MODELS["0.5b"][0], revision=MODELS["0.5b"][1])
vocab = vernier.vocab_from(tok)


def usable(doc):
    if len(tok.encode(prompt(doc, "prompted"))) > MAX_PROMPT:
        return False
    try:
        dfa = vernier.compile(doc["schema"], vocab)
    except (vernier.Unsupported, vernier.TooLarge):
        return False
    # the gold answer has to be something the mask can write
    end = dfa.step_bytes(0, json.dumps(doc["gold"], ensure_ascii=False).encode())
    return end is not None and dfa.done(end)


def sob():
    name, rev = SOB
    d = pd.concat(pd.read_parquet(hf_hub_download(name, f"data/{s}-00000-of-00001.parquet", repo_type="dataset",
                                                  revision=rev)) for s in ("train", "validation", "test"))
    d = d.sort_values("record_id").drop_duplicates("record_id")
    # union-find over anything two records share
    parent = list(range(len(d)))

    def root(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    for col in ("source_id", "context", "question", "json_schema"):
        seen = {}
        for i, v in enumerate(d[col]):
            j = seen.setdefault(v, i)
            parent[root(i)] = root(j)
    groups = collections.defaultdict(list)
    for i, r in enumerate(d.itertuples()):
        groups[root(i)].append(r)
    keys = sorted(groups, key=lambda k: groups[k][0].record_id)
    random.Random(0).shuffle(keys)
    stats = collections.Counter(records=len(d), groups=len(groups))
    out = {}
    keys = iter(keys)
    for split, n in SIZES["sob"].items():
        out[split] = []
        while len(out[split]) < n:
            r = groups[next(keys)][0]  # one record per group
            stats["looked at"] += 1
            schema, gold = json.loads(r.json_schema), json.loads(r.ground_truth)
            gold = reorder(schema, gold)
            doc = {"id": r.record_id[:16], "set": "sob", "kind": "sob", "text": r.context, "question": r.question,
                   "schema": schema, "gold": gold}
            if usable(doc):
                out[split].append(doc)
    stats["kept"] = sum(map(len, out.values()))
    print("sob", dict(stats))
    return out


def reorder(schema, v):
    if isinstance(v, dict) and "properties" in schema:
        return {k: reorder(s, v[k]) for k, s in schema["properties"].items() if k in v}
    if isinstance(v, list) and isinstance(schema.get("items"), dict):
        return [reorder(schema["items"], x) for x in v]
    return v


def receipt_text(rec):
    rows = collections.defaultdict(list)
    for line in rec["valid_line"]:
        for w in line["words"]:
            rows[w["row_id"]].append((w["quad"]["x1"], w["quad"]["y1"], w["text"]))
    rows = sorted(rows.values(), key=lambda r: min(y for _, y, _ in r))
    return "\n".join(" ".join(t for _, _, t in sorted(r)) for r in rows)


def cord():
    fs = HfFileSystem()
    out, seen = {}, set()
    # test first, so a receipt that CORD repeats across its splits stays in test
    for split, theirs in (("test", "test"), ("val", "validation"), ("train", "train")):
        recs = []
        for f in sorted(fs.glob(f"datasets/{CORD[0]}@{CORD[1]}/data/{theirs}-*.parquet")):
            with fs.open(f) as fh:  # only the text column, the images are large
                recs += pq.ParquetFile(fh).read(columns=["ground_truth"]).column(0).to_pylist()
        docs, dropped = [], collections.Counter()
        for i, r in enumerate(recs):
            r = json.loads(r)
            g = r["gt_parse"]
            menu = g.get("menu", [])
            menu = menu if isinstance(menu, list) else [menu]
            sub, total = g.get("sub_total", {}), g.get("total", {})
            if not (isinstance(sub, dict) and isinstance(total, dict) and all(isinstance(m, dict) for m in menu)):
                dropped["odd shape"] += 1
                continue
            gold = {"items": [{"name": m.get("nm"), "count": m.get("cnt"), "price": m.get("price")} for m in menu],
                    "subtotal": sub.get("subtotal_price"), "tax": sub.get("tax_price"),
                    "total": total.get("total_price"), "cash": total.get("cashprice"),
                    "change": total.get("changeprice")}
            text = receipt_text(r)
            doc = {"id": f"cord-{theirs}-{i}", "set": "cord", "kind": "cord", "text": text,
                   "question": "Read the receipt. Copy amounts as printed. Use null for anything not on it.",
                   "schema": RECEIPT, "gold": gold}
            if not usable(doc):  # mostly a field with two labelled values
                dropped["gold does not fit the schema"] += 1
            elif text in seen:
                dropped["repeated"] += 1
            else:
                seen.add(text)
                docs.append(doc)
        random.Random(0).shuffle(docs)
        out[split] = docs[:SIZES["cord"][split]]
        print("cord", split, len(recs), "read,", len(out[split]), "kept", dict(dropped))
    return out


def synth():
    out = {}
    seen = [k for k in SCHEMAS if k not in HELD_OUT]
    start = 0
    for split, n in SIZES["synth"].items():
        kinds = [seen[i % len(seen)] for i in range(n)]
        if split == "test":
            kinds[:n // 2] = [HELD_OUT[i % 2] for i in range(n // 2)]
        out[split] = [{"id": f"synth-{k}-{start + i}", "set": "synth", "kind": k, **make(k, start + i)}
                      for i, k in enumerate(kinds)]
        assert all(usable(d) for d in out[split])
        start += n
    return out


if __name__ == "__main__":
    DATA.mkdir(exist_ok=True)
    parts = [sob(), cord(), synth()]
    texts = {}
    for split in ("train", "val", "test"):
        docs = [d for p in parts for d in p[split]]
        texts[split] = docs
        (DATA / f"{split}.jsonl").write_text("".join(json.dumps(d) + "\n" for d in docs))
        print(split, dict(collections.Counter(d["set"] for d in docs)))
    for a, b in (("train", "val"), ("train", "test"), ("val", "test")):
        same = {d["text"] for d in texts[a]} & {d["text"] for d in texts[b]}
        sa, sb = ({json.dumps(d["schema"]) for d in texts[x] if d["set"] == "sob"} for x in (a, b))
        print(a, b, "shared texts", len(same), "shared sob schemas", len(sa & sb))
