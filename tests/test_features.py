import json

from vernier.features import field_rows
from vernier.spans import spans


def test_spans():
    doc = {"a": [{"b": "x \"é\" y", "c": 1.5}, {"b": "", "c": None}], "d": {}, "e": [], "f": True}
    for text in (json.dumps(doc), json.dumps(doc, indent=2, ensure_ascii=False)):
        got = {p: (v, text[i:j]) for p, v, i, j in spans(text)}
        assert list(got) == ["a[0].b", "a[0].c", "a[1].b", "a[1].c", "f"]
        assert all(json.loads(s) == v for v, s in got.values())


def test_features_use_the_tokens_of_the_field():
    text = '{"n": 12, "s": "é b"}'
    toks = ['{"', "n", '":', " ", "1", "2", ',', ' "', "s", '": "', "é", " b", '"}']
    stats = [[-float(i), -float(i), 0, 0, 0, 0] for i in range(len(toks))]
    schema = {"properties": {"n": {"type": "integer"}, "s": {"type": "string"}}}
    n, s = field_rows(text, [len(t.encode()) for t in toks], stats, schema, "12 É  B")
    assert (n["logp_first"], n["logp_min"], n["tokens"]) == (-4, -5, 2)
    assert (s["logp_first"], s["logp_min"], s["tokens"]) == (-9, -12, 4)
    assert n["in_source"] and s["in_source"] and s["words_in_source"] == 1
