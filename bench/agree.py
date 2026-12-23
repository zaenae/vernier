"""Compare masks with XGrammar along random walks and list where they differ."""
import codecs
import collections
import json
import random
import re

import numpy as np
import xgrammar as xgr
from jsonschema import Draft202012Validator

import vernier
from bench.common import bench_files, load_tokenizer, save

N = 25  # schemas per subset
rng = random.Random(0)
tok = load_tokenizer()
vocab = vernier.vocab_from(tok)
info = xgr.TokenizerInfo.from_huggingface(tok)
comp = xgr.GrammarCompiler(info, cache_enabled=False)
table = vernier.byte_table()
words = tok.convert_ids_to_tokens(range(len(tok)))


raw = [bytes(table.get(c, 63) for c in w) for w in words]
size = np.array([len(w) for w in words])
added = set(tok.get_added_vocab().values())


def valid(schema, text):
    try:
        return Draft202012Validator(schema).is_valid(json.loads(text.decode()))
    except ValueError:
        return False


def reason(schema, dfa, state, out, i, ours):
    """Why one side alone allows token i after the bytes in out."""
    if i in added:
        return "special token written as text inside a string"
    if ours:
        after = dfa.step(state, i)
        ok = valid(schema, out + raw[i] + dfa.finish(after))
        return "valid, checked by finishing the document" if ok else "INVALID"
    try:
        codecs.getincrementaldecoder("utf-8")().decode(out + raw[i])
    except UnicodeDecodeError:
        return "not utf-8"
    if out.endswith(b"\xed"):  # python waits for a third byte before it complains
        return "not utf-8"
    if min(raw[i]) < 32:
        return "raw control character in a string"
    if "ud" in words[i].lower():
        return "lone surrogate escape"
    if re.search(rb"\d\d:\d\d:$", out) and raw[i] == b"6":
        return "leap second"
    if re.search(rb'[{,] ?("[^"]*)?$', out):
        return "undeclared key"
    if not out or out.endswith(b":"):
        return "value of a type the schema leaves open"
    return "other"


def bits(data):
    return np.unpackbits(np.frombuffer(data, np.uint8), bitorder="little")[:len(tok)]


subsets = collections.defaultdict(list)
for name, d in bench_files():
    subsets[name] += list(zip(d.unique_id, d.json_schema))
count = collections.Counter()
diffs = []
for name, rows in subsets.items():
    rng.shuffle(rows)
    done = 0
    for uid, text in rows:
        if done == N:
            break
        try:
            dfa = vernier.compile(text, vocab, limit=20_000)
        except (vernier.Unsupported, vernier.TooLarge):
            continue
        done += 1
        try:
            g = comp.compile_json_schema(text, any_whitespace=False, separators=(", ", ": "), strict_mode=True)
        except Exception as e:
            count["xgrammar refused"] += 1
            diffs.append({"id": uid, "error": str(e)[:200]})
            continue
        m = xgr.GrammarMatcher(g)
        buf = xgr.allocate_token_bitmask(1, info.vocab_size)
        state, out = 0, b""
        schema = json.loads(text)
        for _ in range(60):
            buf[:] = -1
            m.fill_next_token_bitmask(buf)
            theirs = bits(buf.numpy().tobytes())
            ours = bits(dfa.mask(state))
            count["masks"] += 1
            extra, missing = np.flatnonzero(ours > theirs), np.flatnonzero(theirs > ours)
            if len(extra) or len(missing):
                count["masks that differ"] += 1
                for side, ids in (("ours only", extra), ("theirs only", missing)):
                    # a few tokens per mask are enough to name the cause
                    some = [i for i in ids if i in added][:1] + [i for i in ids if i not in added][:5]
                    for r in {reason(schema, dfa, state, out, int(i), side == "ours only"): 0 for i in some}:
                        count[f"{side}: {r}"] += 1
                        if r in ("other", "INVALID"):
                            diffs.append({"id": uid, "after": out[-80:].decode(errors="replace"), "side": side,
                                          "tokens": [words[i] for i in some], "n": len(ids)})
            ids = np.flatnonzero(ours & theirs)
            # short tokens keep the walk moving through structure
            ids = ids[np.argsort(size[ids], kind="stable")[:200]]
            t = int(rng.choice(ids))
            if t == tok.eos_token_id:
                break
            assert m.accept_token(t)
            out += raw[t]
            state = dfa.step(state, t)
        else:
            count["walks cut at 60 tokens"] += 1
        count["schemas"] += 1
save("xgrammar_agreement.json", {"counts": count, "differences": diffs})
for k, n in count.items():
    print(n, k)
print(len({d["id"] for d in diffs}), "schemas with an unexplained difference")
