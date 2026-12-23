import json
import pathlib

import pandas as pd
from huggingface_hub import hf_hub_download, list_repo_files
from transformers import AutoTokenizer

import vernier

ROOT = pathlib.Path(__file__).parent.parent
REPO_BENCH = "epfl-dlab/JSONSchemaBench"
REV_BENCH = "5bd0f4640badc6f3f02df796421d21cb0ca0b141"
MODEL = "Qwen/Qwen2.5-0.5B-Instruct"
REV_MODEL = "7ae557604adf67be50417f59c2c2f167def9a775"


def load_tokenizer():
    return AutoTokenizer.from_pretrained(MODEL, revision=REV_MODEL)


def load_vocab():
    return vernier.vocab_from(load_tokenizer())


def save(name, data):
    path = ROOT / "results" / name
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=0) + "\n")


def bench_files():
    """(subset, table) pairs of JSONSchemaBench. data/ repeats the named subsets, so it is left out."""
    for f in sorted(list_repo_files(REPO_BENCH, repo_type="dataset", revision=REV_BENCH)):
        if f.endswith(".parquet") and not f.startswith("data/"):
            yield f.split("/")[0], pd.read_parquet(
                hf_hub_download(REPO_BENCH, f, repo_type="dataset", revision=REV_BENCH))
