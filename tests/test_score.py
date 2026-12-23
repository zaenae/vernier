import json

from experiments.score import fields, parse, same

DOC = {"set": "cord", "gold": {"items": [{"name": "TEA", "price": "60.000"}], "tax": None, "note": "x" * 61}}


def test_same():
    assert same("60.000", "Rp 60,000", amount=True)
    assert not same("60.000", "6.000", amount=True)
    assert same("FREE", "free", amount=True)
    assert same("Nico Hülkenberg", "nico  hülkenberg.")
    assert same(3, "3") and same(1.5, 1.5) and same(True, "true")
    assert not same(1, True) and not same("null", None)


def test_fields():
    good = {"items": [{"name": "tea", "price": "60,000"}], "tax": None}
    assert fields(DOC, good) == {"items[0].name": True, "items[0].price": True, "tax": True}
    assert fields(DOC, {"items": []}) == {"items[0].name": False, "items[0].price": False, "tax": True}
    assert not any(fields(DOC, None).values())


def test_parse():
    assert parse('Sure:\n```json\n{"a": 1}\n```', "prompted") == {"a": 1}
    assert parse('{"a": ', "prompted") is None
    assert parse("items[0].name = Tea\n- tax = null", "lines") == {"items[0].name": "Tea", "tax": None}
    assert parse(json.dumps({"a": 1}, indent=2), "lines") == {"a": 1}
