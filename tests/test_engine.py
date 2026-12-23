import json
import random
import re

import numpy as np
import pytest
from hypothesis import HealthCheck, given, settings
from hypothesis import strategies as st
from jsonschema import Draft202012Validator

import vernier

ORDER = {
    "type": "object",
    "properties": {
        "id": {"type": "integer", "minimum": 1, "maximum": 5000},
        "name": {"type": "string", "minLength": 2, "maxLength": 6},
        "note": {"type": ["string", "null"]},
        "status": {"enum": ["new", "sent", "it's \"odd\" é"]},
        "when": {"type": "string", "format": "date"},
        "items": {
            "type": "array", "minItems": 1, "maxItems": 3,
            "items": {
                "type": "object",
                "properties": {"sku": {"type": "string"}, "price": {"type": "number", "minimum": 0}},
                "required": ["price"], "additionalProperties": False,
            },
        },
        "pay": {"anyOf": [{"const": "cash"}, {"type": "object", "properties": {"card": {"type": "boolean"}},
                                              "required": ["card"], "additionalProperties": False}]},
    },
    "required": ["id", "status", "items"],
    "additionalProperties": False,
}


def allowed(dfa, state):
    return np.flatnonzero(np.unpackbits(np.frombuffer(dfa.mask(state), np.uint8), bitorder="little"))


def walk(dfa, toks, eos, rng, steps=40):
    """Random allowed tokens, then the shortest way to finish."""
    first = np.array([t[0] if t else 256 for t in toks])
    state, out = 0, b""
    for _ in range(steps):
        ids = allowed(dfa, state)
        assert len(ids)
        # pick a first byte before a token, or strings would never end
        starts = first[ids]
        t = int(rng.choice(ids[starts == rng.choice(np.unique(starts))]))
        if t == eos:
            return out
        out += toks[t]
        state = dfa.step(state, t)
    return out + dfa.finish(state)


@pytest.fixture(scope="session")
def toks(tok):
    table = vernier.byte_table()
    added = tok.get_added_vocab()
    out = [b""] * len(tok)
    for text, i in tok.get_vocab().items():
        if text not in added:
            out[i] = bytes(table[c] for c in text)
    return out


limits = st.tuples(st.integers(-300, 300), st.integers(0, 400)).map(lambda x: (x[0], x[0] + x[1]))
leaf = st.one_of(
    st.sampled_from([{"type": t} for t in ("string", "integer", "number", "boolean", "null")]),
    st.sampled_from([{"type": "string", "format": f} for f in ("date", "time", "date-time", "uuid")]),
    st.lists(st.one_of(st.text(max_size=5), st.integers(-99, 99), st.none(), st.booleans()), min_size=1,
             max_size=4).map(lambda v: {"enum": v}),
    st.tuples(st.sampled_from(["integer", "number"]), limits).map(
        lambda x: {"type": x[0], "minimum": x[1][0], "maximum": x[1][1]}),
    st.integers(-120, 120).map(lambda x: {"type": "integer", "exclusiveMinimum": x}),
    st.integers(-120, 120).map(lambda x: {"type": "number", "maximum": x}),
    st.tuples(st.integers(0, 4), st.integers(0, 4)).map(
        lambda x: {"type": "string", "minLength": x[0], "maxLength": x[0] + x[1]}),
)


def bigger(inner):
    obj = st.dictionaries(st.text(max_size=6), st.tuples(inner, st.booleans()), min_size=1, max_size=4).map(
        lambda d: {"type": "object", "properties": {k: v[0] for k, v in d.items()},
                   "required": [k for k, v in d.items() if v[1]], "additionalProperties": False})
    arr = st.tuples(inner, st.integers(0, 2), st.integers(0, 3)).map(
        lambda x: {"type": "array", "items": x[0], "minItems": x[1], "maxItems": x[1] + x[2]})
    table = inner.map(lambda s: {"type": "object", "additionalProperties": s})
    return st.one_of(obj, arr, table, st.lists(inner, min_size=1, max_size=3).map(lambda x: {"anyOf": x}))


schemas = st.recursive(leaf, bigger, max_leaves=6)


def check(schema, text):
    value = json.loads(text.decode())
    Draft202012Validator(schema, format_checker=Draft202012Validator.FORMAT_CHECKER).validate(value)


@settings(max_examples=150, deadline=None, suppress_health_check=list(HealthCheck))
@given(schema=schemas, seed=st.integers(0, 10**6))
def test_random_walks_validate(vocab, toks, tok, schema, seed):
    dfa = vernier.compile(schema, vocab)
    check(schema, walk(dfa, toks, tok.eos_token_id, random.Random(seed)))


def test_walks_on_fixed_schema(vocab, toks, tok):
    dfa = vernier.compile(ORDER, vocab)
    for seed in range(100):
        check(ORDER, walk(dfa, toks, tok.eos_token_id, random.Random(seed)))


def test_valid_documents_are_accepted(vocab, tok):
    dfa = vernier.compile(ORDER, vocab)
    items = [{"sku": "a\nb 日本 🎉", "price": 3.25}, {"price": 0}]
    docs = [
        {"id": 1, "status": "new", "items": items},
        {"id": 4999, "name": "zoë", "note": None, "status": "it's \"odd\" é", "when": "2024-02-29",
         "items": items, "pay": {"card": True}},
        {"id": 5000, "note": "", "status": "sent", "items": items[:1], "pay": "cash"},
    ]
    for doc in docs:
        for ascii in (True, False):
            if ascii and "é" in doc["status"]:
                continue  # enum values are written as is, not escaped
            state = 0
            for t in tok.encode(json.dumps(doc, ensure_ascii=ascii)):
                assert t in allowed(dfa, state)
                state = dfa.step(state, t)
            assert dfa.done(state)


@pytest.mark.parametrize("schema,bad", [
    ({"type": "integer", "minimum": 17, "maximum": 230}, ["16", "231", "017", "1e2", "-17"]),
    ({"type": "integer", "exclusiveMinimum": -3, "exclusiveMaximum": 3}, ["-3", "3", "-0"]),
    ({"type": "number", "minimum": -2, "maximum": 1}, ["-2.1", "1.01", "1e9"]),
    ({"type": "string", "format": "date"}, ['"2023-02-29"', '"2024-13-01"', '"1900-02-29"']),
    ({"type": "string"}, ['"\\ud800"', '"a\nb"', '"\\x"', "'a'"]),
    ({"type": "string", "maxLength": 2}, ['"abc"', '"日本語"']),
    (ORDER, ["{}", '{"id": 1}', '{"status": "new", "id": 1}']),
])
def test_rejects(vocab, schema, bad):
    dfa = vernier.compile(schema, vocab)
    for text in bad:
        state = dfa.step_bytes(0, text.encode())
        assert state is None or not dfa.done(state), text


@pytest.mark.parametrize("schema", [
    {}, {"type": "object"}, {"type": "string", "pattern": "a+"}, {"type": "string", "format": "email"},
    {"type": "array"}, {"type": "integer", "multipleOf": 3}, {"not": {"type": "null"}},
    {"type": "object", "properties": {"a": {"type": "string"}}, "required": ["b"]},
    {"oneOf": [{"type": "integer"}, {"type": "number"}]},
    {"$defs": {"t": {"type": "object", "properties": {"kid": {"$ref": "#/$defs/t"}}}}, "$ref": "#/$defs/t"},
    {"type": "array", "items": {"type": "null"}, "uniqueItems": True},
    {"type": "object", "properties": {"a": {"type": "null"}}, "minProperties": 1},
])
def test_unsupported_is_loud(vocab, schema):
    with pytest.raises(vernier.Unsupported):
        vernier.compile(schema, vocab)


def test_masks_match_brute_force(vocab, toks, tok):
    dfa = vernier.compile(ORDER, vocab)
    rng = random.Random(0)
    states = {0}
    for _ in range(12):
        state = 0
        for _ in range(25):
            ids = [i for i in allowed(dfa, state) if i != tok.eos_token_id]
            if not ids:
                break
            state = dfa.step(state, rng.choice(ids))
            states.add(state)
    for state in rng.sample(sorted(states), min(40, len(states))):
        want = [i for i, t in enumerate(toks) if t and dfa.step_bytes(state, t) is not None]
        if dfa.done(state):
            want = sorted(want + [tok.eos_token_id])
        assert allowed(dfa, state).tolist() == want


def test_tokens_with_half_a_character():
    # é is c3 a9, split over two tokens
    vocab = vernier.Vocab([b'"', b"\xc3", b"\xa9", b"\xc3\xa9", b'\xa9"', b""], 5)
    dfa = vernier.compile({"type": "string"}, vocab)
    inside = dfa.step(0, 0)
    assert allowed(dfa, inside).tolist() == [0, 1, 3]
    half = dfa.step(inside, 1)
    assert allowed(dfa, half).tolist() == [2, 4]
    assert dfa.done(dfa.step(half, 4))


@pytest.mark.parametrize("schema", [
    {"type": "string"}, {"type": "string", "minLength": 2}, {"type": "string", "maxLength": 3},
    {"type": "string", "minLength": 1, "maxLength": 150},
    {"anyOf": [{"type": "string", "maxLength": 4}, {"const": "é long constant"}]},
    {"type": "object", "properties": {"a": {"type": "null"}}, "additionalProperties": {"type": "null"}},
])
def test_text_shortcut_matches_brute_force(vocab, toks, tok, schema):
    dfa = vernier.compile(schema, vocab)
    for prefix in ('"', '"a', '"ab', '"abc', '"é', '"é ', '"\\', '{"'):
        state = dfa.step_bytes(0, prefix.encode())
        if state is None:
            continue
        want = [i for i, t in enumerate(toks) if t and dfa.step_bytes(state, t) is not None]
        assert allowed(dfa, state).tolist() == want + [tok.eos_token_id] * dfa.done(state)


@settings(max_examples=60, deadline=None, suppress_health_check=list(HealthCheck))
@given(schema=schemas, seed=st.integers(0, 10**6))
def test_layout_is_that_of_json_dumps(vocab, toks, tok, schema, seed):
    for sep, indent in (((",", ":"), None), ((",", ": "), 2)):
        dfa = vernier.compile(schema, vocab, sep, indent)
        text = walk(dfa, toks, tok.eos_token_id, random.Random(seed))
        check(schema, text)
        # numbers and escapes can be spelled in several ways, so compare with those squeezed out
        want = json.dumps(json.loads(text), separators=sep, indent=indent, ensure_ascii=False)
        assert shape(text.decode()) == shape(want)


def shape(text):
    text = re.sub(r'"(\\.|[^"\\])*"', '"', text)
    return re.sub(r"-?[0-9][0-9.eE+-]*|-?Infinity", "0", text)
