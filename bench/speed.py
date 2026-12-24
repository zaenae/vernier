"""Compile time, first and cached mask, per-token latency and memory, against XGrammar and llguidance."""
import collections
import json
import multiprocessing
import random
import statistics
import sys
import time

import llguidance
import llguidance.hf
import llguidance.numpy
import numpy as np
import psutil
import xgrammar as xgr
from jsonschema import Draft202012Validator

import vernier
from bench.common import bench_files, load_tokenizer, save

PER_SET = 120  # speed.json and speed_before.json used 5 per set and 5 repeats
REPEATS = 3
SEP = (", ", ": ")
tok = load_tokenizer()
vocab = vernier.vocab_from(tok)
info = xgr.TokenizerInfo.from_huggingface(tok)
comp = xgr.GrammarCompiler(info, cache_enabled=False, max_threads=1)
lltok = llguidance.hf.from_tokenizer(tok)
clock = time.perf_counter


def cases():
    """Schemas that ship with a valid document all three engines accept."""
    rng = random.Random(1)
    subsets = collections.defaultdict(list)
    for name, d in bench_files():
        subsets[name] += list(zip(d.unique_id, d.json_schema))
    out = []
    for name, rows in subsets.items():
        rng.shuffle(rows)
        n = 0
        for uid, text in rows:
            if n == PER_SET:
                break
            try:
                dfa = vernier.compile(text, vocab, limit=20_000)
            except (vernier.Unsupported, vernier.TooLarge):
                continue
            doc = example(dfa, rng)
            ids = tok.encode(doc.decode())
            if len(ids) < 8 or not Draft202012Validator(json.loads(text)).is_valid(json.loads(doc)):
                continue
            try:
                for run in (run_xgr, run_llg, run_vernier):
                    run(text, ids)
            except Exception:
                skipped[name] += 1
                continue
            out.append((uid, text, ids))
            n += 1
    return out


def example(dfa, rng):
    """A short random document, plain letters inside strings."""
    state, out = 0, b""
    letters = b"abcdefghij klmnopqrstuvwxyz0123456789"
    for _ in range(300):
        nxt = [b for b in range(32, 127) if dfa.step_bytes(state, bytes([b])) is not None]
        if not nxt:
            break
        free = [b for b in nxt if b in letters]
        pick = b'"'[0] if len(free) > 30 and b'"'[0] in nxt and rng.random() < 0.15 else rng.choice(free or nxt)
        out += bytes([pick])
        state = dfa.step_bytes(state, bytes([pick]))
    return out + dfa.finish(state)


def run_vernier(text, ids):
    t = clock()
    dfa = vernier.compile(text, vocab, SEP)
    build = clock() - t
    state, times = 0, []
    for i in [*ids, None]:
        t = clock()
        dfa.mask(state)
        times.append(clock() - t)
        if i is not None:
            state = dfa.step(state, i)
            if state is None:
                raise ValueError("rejected")
    return build, times, dfa


def run_xgr(text, ids):
    t = clock()
    g = comp.compile_json_schema(text, any_whitespace=False, separators=SEP)
    m = xgr.GrammarMatcher(g)
    build = clock() - t
    buf = xgr.allocate_token_bitmask(1, info.vocab_size)
    times = []
    for i in [*ids, None]:
        t = clock()
        m.fill_next_token_bitmask(buf)
        times.append(clock() - t)
        if i is not None and not m.accept_token(i):
            raise ValueError("rejected")
    return build, times, g


def run_llg(text, ids):
    t = clock()
    opts = {"item_separator": ", ", "key_separator": ": ", "whitespace_flexible": False}
    g = llguidance.LLMatcher.grammar_from_json_schema(json.loads(text), defaults=opts)
    m = llguidance.LLMatcher(lltok, g)
    build = clock() - t
    if m.is_error():
        raise ValueError(m.get_error())
    buf = llguidance.numpy.allocate_token_bitmask(1, lltok.vocab_size)
    times = []
    for i in [*ids, None]:
        t = clock()
        llguidance.numpy.fill_next_token_bitmask(m, buf, 0)
        times.append(clock() - t)
        if i is not None and not m.consume_token(i):
            raise ValueError("rejected")
    return build, times, m


def memory(run, todo):
    before = psutil.Process().memory_info().rss
    held = [run(text, ids)[2] for _, text, ids in todo]
    return (psutil.Process().memory_info().rss - before) / 1e6 / len(held)


if __name__ == "__main__":
    skipped = collections.Counter()
    todo = cases()
    print(len(todo), "schemas,", sum(len(x[2]) for x in todo), "tokens, skipped", dict(skipped))
    result = {"schemas": len(todo), "skipped": skipped, "repeats": REPEATS, "note": sys.argv[1:]}
    for name, run in (("vernier", run_vernier), ("xgrammar", run_xgr), ("llguidance", run_llg)):
        rounds = []
        for r in range(REPEATS + 1):
            build, first, rest, steps = [], [], [], []
            for _, text, ids in todo:
                b, times, obj = run(text, ids)
                build.append(b)
                first.append(b + times[0])
                steps += times
                if name == "vernier":
                    s, again = 0, []
                    for i in ids:
                        t = clock()
                        obj.mask(s)
                        again.append(clock() - t)
                        s = obj.step(s, i)
                    rest += again
            if r:  # round 0 is the warm-up
                rounds.append({"compile p50 ms": 1e3 * np.median(build), "compile p99 ms": 1e3 * np.quantile(build, .99),
                               "compile + first mask p50 ms": 1e3 * np.median(first),
                               "mask p50 us": 1e6 * np.median(steps), "mask p99 us": 1e6 * np.quantile(steps, .99),
                               "compile + all masks, mean per token us": 1e6 * (sum(build) + sum(steps)) / len(steps),
                               **({"cached mask p50 us": 1e6 * np.median(rest)} if rest else {})})
        row = {k: [statistics.median(x[k] for x in rounds), min(x[k] for x in rounds), max(x[k] for x in rounds)]
               for k in rounds[0]}
        with multiprocessing.get_context("fork").Pool(1) as pool:
            row["resident MB per schema"] = [pool.apply(memory, (run, todo))] * 3
        result[name] = row
        print(name)
        for k, v in row.items():
            print(f"  {k:40} {v[0]:10.2f}  [{v[1]:.2f}, {v[2]:.2f}]")
    save(sys.argv[1] if len(sys.argv) > 1 else "speed.json", result)
