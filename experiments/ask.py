"""Baseline: show the model each field of its own answer and read off the probability of Yes."""
import argparse
import json

import torch

from experiments.config import RAW
from experiments.fields import table
from experiments.run import load, read


@torch.inference_mode()
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="0.5b")
    ap.add_argument("--split", default="val")
    a = ap.parse_args()
    t = table(a.model, a.split)
    tok, model = load(a.model)
    yes, no = (tok.encode(w)[0] for w in ("Yes", "No"))
    head = model.lm_head.weight[[yes, no]].float()
    path = RAW / f"{a.model}-{a.split}-ask.jsonl"
    done = {json.loads(x)["id"] for x in path.open()} if path.exists() else set()
    with path.open("a") as out:
        for doc in read(a.split):
            f = t[t.id == doc["id"]]
            if doc["id"] in done or not len(f):
                continue
            start = tok.encode("<|im_start|>system\nYou check extracted information.<|im_end|>\n<|im_start|>user\n"
                               f"Text:\n{doc['text']}\n\nTask: {doc['question']}\n\n")
            ends = [tok.encode(f"Proposed value for {p}: {json.dumps(v, ensure_ascii=False)}\n\nIs this value correct? "
                               "Answer Yes or No.<|im_end|>\n<|im_start|>assistant\n") for p, v in zip(f.path, f.value)]
            cache = model.model(input_ids=torch.tensor([start]), use_cache=True).past_key_values
            cache.batch_repeat_interleave(len(ends))
            n = max(map(len, ends))
            # padded on the right, so the answer position differs per row
            ids = torch.tensor([e + [0] * (n - len(e)) for e in ends])
            mask = torch.tensor([[1] * (len(start) + len(e)) + [0] * (n - len(e)) for e in ends])
            hidden = model.model(input_ids=ids, attention_mask=mask, past_key_values=cache).last_hidden_state
            last = hidden[torch.arange(len(ends)), torch.tensor([len(e) - 1 for e in ends])].float()
            p = (last @ head.T).softmax(-1)[:, 0]
            out.write(json.dumps({"id": doc["id"], "yes": dict(zip(f.path, [round(x, 4) for x in p.tolist()]))}) + "\n")
            out.flush()


if __name__ == "__main__":
    main()
