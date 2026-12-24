"""Generate answers and append them to results/raw/<model>-<split>-<job>.jsonl. Restarts where it stopped.

python -m experiments.run --model 0.5b --split val --job main
"""
import argparse
import json
import time

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

import vernier
from experiments.config import DATA, MAX_NEW, MAX_REASON, MODELS, RAW
from experiments.prompts import prompt
from vernier.generate import Row, generate

# prompt, then the rows that share it: (arm, mask layout, reasoning, copies, temperature)
LINE = {"sep": (", ", ": ")}
INDENT = {"sep": (",", ": "), "indent": 2}
JOBS = {
    "main": [("prompted", [("prompted", None, False, 1, 0), ("masked", LINE, False, 1, 0),
                           ("masked_indent", INDENT, False, 1, 0)])],
    "other": [("lines", [("lines", None, False, 1, 0)]),
              ("masked_bare", [("masked_bare", LINE, False, 1, 0)]),
              ("reason", [("reason", LINE, True, 1, 0)])],
    "masked": [("prompted", [("masked", LINE, False, 1, 0)])],
    "samples": [("prompted", [("sample", LINE, False, 5, 0.7)])],
}


def load(name):
    repo, rev = MODELS[name]
    tok = AutoTokenizer.from_pretrained(repo, revision=rev)
    model = AutoModelForCausalLM.from_pretrained(repo, revision=rev, dtype=torch.bfloat16).eval()
    return tok, model


def read(split):
    return [json.loads(x) for x in (DATA / f"{split}.jsonl").open()]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="0.5b")
    ap.add_argument("--split", default="val")
    ap.add_argument("--job", default="main", choices=JOBS)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--every", type=int, default=1, help="use every n-th document")
    ap.add_argument("--part", default="0/1", help="run every n-th batch, for several processes")
    ap.add_argument("--threads", type=int, default=4)
    a = ap.parse_args()
    torch.set_num_threads(a.threads)
    tok, model = load(a.model)
    vocab = vernier.vocab_from(tok, model.config.vocab_size)
    table = vernier.byte_table()
    eos = [tok.convert_tokens_to_ids(t) for t in ("<|im_end|>", "<|endoftext|>")]
    bridge = tok.encode("\n\nJSON: ")
    docs = read(a.split)[::a.every]
    docs.sort(key=lambda d: len(d["text"]) + len(json.dumps(d["schema"])))
    batches = [docs[i:i + a.batch] for i in range(0, len(docs), a.batch)]
    k, n = map(int, a.part.split("/"))
    RAW.mkdir(parents=True, exist_ok=True)
    path = RAW / f"{a.model}-{a.split}-{a.job}{f'-{k}' if n > 1 else ''}.jsonl"
    done = {(r["id"], r["arm"]) for r in map(json.loads, path.open())} if path.exists() else set()
    t0 = time.time()
    with path.open("a") as out:
        for b, batch in list(enumerate(batches))[k::n]:
            for style, arms in JOBS[a.job]:
                if all((d["id"], arm[0]) in done for d in batch for arm in arms):
                    continue
                rows, meta = [], []
                for i, d in enumerate(batch):
                    for arm, layout, reason, copies, temp in arms:
                        dfa = vernier.compile(d["schema"], vocab, **layout) if layout else None
                        for c in range(copies):
                            rows.append(Row(i, dfa, MAX_REASON if reason else 0, bridge, temp))
                            meta.append((d["id"], arm, c))
                t = time.time()
                generate(model, eos, [tok.encode(prompt(d, style)) for d in batch], rows, MAX_NEW, seed=b)
                sec = round((time.time() - t) / len(rows), 3)
                for (uid, arm, c), r in zip(meta, rows):
                    answer = b"".join(bytes(table[ch] for ch in w)
                                      for w in tok.convert_ids_to_tokens(r.toks[r.start:]))
                    if r.end == "length" and r.dfa is not None and not r.free():
                        answer += r.dfa.finish(r.state)
                    rec = {"id": uid, "arm": arm, "copy": c, "end": r.end, "start": r.start, "sec": sec,
                           "text": answer.decode(errors="replace"), "toks": r.toks}
                    if r.temperature == 0:
                        rec["stats"] = r.stats
                    out.write(json.dumps(rec, ensure_ascii=False) + "\n")
                out.flush()
            print(b + 1, "of", len(batches), "batches,", round(time.time() - t0), "s", flush=True)


if __name__ == "__main__":
    main()
