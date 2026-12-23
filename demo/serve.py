"""python -m demo.serve, then open http://localhost:8000. Needs the model extra; index.html alone shows the example."""
import argparse
import functools
import http.server
import json
import pathlib

import joblib
import numpy as np
import pandas as pd
import torch

import vernier
from experiments.config import MODELS, ROOT
from experiments.prompts import prompt
from experiments.run import LINE, load
from vernier.features import field_rows
from vernier.generate import Row, generate

HERE = pathlib.Path(__file__).parent


@functools.cache
def parts():
    tok, model = load("0.5b")
    return tok, model, vernier.vocab_from(tok, model.config.vocab_size), joblib.load(ROOT / "results/detector.joblib")


def extract(text, schema, question):
    tok, model, vocab, det = parts()
    doc = {"text": text, "schema": schema, "question": question}
    row = Row(0, vernier.compile(schema, vocab, **LINE))
    eos = [tok.convert_tokens_to_ids(t) for t in ("<|im_end|>", "<|endoftext|>")]
    generate(model, eos, [tok.encode(prompt(doc, "prompted"))], [row])
    words = tok.convert_ids_to_tokens(row.toks)
    table = vernier.byte_table()
    data = b"".join(bytes(table[c] for c in w) for w in words)
    if row.end == "length":
        data += row.dfa.finish(row.state)
    answer = data.decode()
    rows = field_rows(answer, [len(w) for w in words], row.stats, schema, text)
    if rows:
        x = pd.DataFrame(rows)[det["names"]].astype(float)
        s = np.mean([m.predict_proba(x)[:, 1] for m in det["models"]], 0)
        for r, p in zip(rows, det["scale"].predict_proba(s[:, None])[:, 1]):
            r["doubt"] = float(p)
    keep = ("path", "value", "doubt", "raw_min", "blocked_max", "top_blocked", "in_source", "words_in_source", "is_string",
            "is_number")
    fields = [{k: r[k].item() if isinstance(r[k], np.generic) else r[k] for k in keep} for r in rows]
    return {"text": text, "schema": schema, "question": question, "answer": json.loads(answer), "fields": fields,
            "model": MODELS["0.5b"][0]}


class Handler(http.server.SimpleHTTPRequestHandler):
    def __init__(self, *args):
        super().__init__(*args, directory=HERE)

    def do_POST(self):
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        try:
            code, out = 200, extract(body["text"], body["schema"], body["question"])
        except (vernier.Unsupported, vernier.TooLarge) as e:
            code, out = 400, {"error": f"schema not supported: {e}"}
        data = json.dumps(out).encode()
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int, default=8000)
    ap.add_argument("--save-example", action="store_true", help="rewrite demo/example.js and exit")
    a = ap.parse_args()
    torch.set_num_threads(4)
    if a.save_example:
        out = extract(**json.loads((HERE / "example_input.json").read_text()))
        (HERE / "example.js").write_text("const EXAMPLE = " + json.dumps(out, indent=1, ensure_ascii=False) + ";\n")
    else:
        print(f"http://localhost:{a.port}")
        http.server.HTTPServer(("127.0.0.1", a.port), Handler).serve_forever()
