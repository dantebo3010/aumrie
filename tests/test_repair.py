import json

import pytest

from aumrie._fake import FAKE_STORAGE_REPLY
from aumrie.inventory.repair import (
    RepairError,
    extract_payload,
    parse_bbox,
    parse_days,
    parse_money,
    parse_quantity,
    parse_snapshot,
)


def test_clean_constrained_output_needs_no_repair():
    res = parse_snapshot(FAKE_STORAGE_REPLY)
    assert res.repairs == [] and not res.repaired
    inv = res.snapshot.inventory
    assert [s.name for s in inv.shelves] == ["top shelf", "door"]
    assert inv.shelves[1].items[0].bbox.x0 == 580


def test_legacy_2024_yaml_is_repaired(fixtures):
    res = parse_snapshot((fixtures / "legacy_reply.yaml").read_text())
    inv = res.snapshot.inventory
    assert res.snapshot.kind == "storage" and inv.location == "fridge"
    shelves = {s.name: s for s in inv.shelves}
    assert set(shelves) == {"top shelf", "middle shelf", "door"}
    yog = shelves["top shelf"].items[0]
    assert (yog.name, yog.quantity, yog.unit, yog.shelf_life_days) == ("Yogurt", 6, "pots", 10)
    assert (yog.cost.amount, yog.cost.currency) == (4.5, "USD")
    assert shelves["top shelf"].items[1].shelf_life_days == 14
    ham, butter = shelves["middle shelf"].items
    assert ham.name == "Ham" and ham.cost is None
    assert butter.shelf_life_days == 30 and butter.cost.currency == "GBP"
    oj = shelves["door"].items[0]
    assert oj.name == "orange juice" and oj.shelf_life_days == 5  # conservative lower bound
    assert (oj.cost.amount, oj.cost.currency) == (2.5, "GBP")  # midpoint of a range
    assert any("YAML" in r for r in res.repairs)
    assert any("code fence" in r for r in res.repairs)


def test_dish_mode_yaml(fixtures):
    res = parse_snapshot((fixtures / "dish_reply.yaml").read_text())
    dish = res.snapshot.dish
    assert res.snapshot.kind == "dish" and dish.name == "Spaghetti bolognese"
    assert dish.shelf_life_days == 3
    assert (dish.cooking_cost.amount, dish.cooking_cost.currency) == (6.5, "EUR")
    assert [i.name for i in dish.ingredients] == ["spaghetti", "minced beef", "tomato"]
    assert dish.ingredients[0].amount == "200 g"


def test_truncated_json_is_closed(fixtures):
    res = parse_snapshot((fixtures / "truncated_reply.json").read_text())
    items = res.snapshot.inventory.items()
    assert res.snapshot.inventory.location == "pantry"
    assert [i.name for _, i in items] == ["rice", "pasta"]
    # the cost object was cut mid-key: the amount survives, the currency falls back to the
    # one the prompt asked for, and both steps are recorded as repairs
    assert (items[1][1].cost.amount, items[1][1].cost.currency) == (1.1, "GBP")
    assert "closed truncated JSON" in res.repairs
    assert any("pasta: cost" in r for r in res.repairs)


def test_think_block_fence_bbox_and_bad_items(fixtures):
    res = parse_snapshot((fixtures / "think_fenced_reply.txt").read_text())
    items = res.snapshot.inventory.items()
    assert [i.name for _, i in items] == ["eggs"]  # zero-quantity and nameless items dropped
    eggs = items[0][1]
    assert eggs.cost.currency == "GBP"
    assert (eggs.bbox.x0, eggs.bbox.y0, eggs.bbox.x1, eggs.bbox.y1) == (580, 160, 740, 210)
    assert eggs.confidence == 0.9
    joined = " ".join(res.repairs)
    assert "<think>" in joined and "quantity 0" in joined and "without a name" in joined


def test_mode_overrides_kind():
    text = json.dumps({"kind": "dish", "dish": {"name": "x"}, "shelves": []})
    res = parse_snapshot(text, mode="storage")
    assert res.snapshot.kind == "storage"


def test_garbage_raises():
    with pytest.raises(RepairError):
        parse_snapshot("")
    with pytest.raises(RepairError):
        parse_snapshot("I cannot see a fridge in this image.")
    with pytest.raises(RepairError):
        extract_payload("just words")


@pytest.mark.parametrize(
    "value,days",
    [
        ("7 days", 7),
        ("1 week", 7),
        ("2-3 weeks", 14),
        ("3 months", 90),
        ("1 year", 365),
        (5, 5),
        ("12 hours", 0.5),
        ("a while", None),
        (-3, None),
        ({"days": 4}, 4),
    ],
)
def test_parse_days(value, days):
    assert parse_days(value) == days


@pytest.mark.parametrize(
    "value,expected",
    [
        ("$3.50", (3.5, "USD")),
        ("£2", (2.0, "GBP")),
        ("€1,20", (1.2, "EUR")),
        ("2.5 USD", (2.5, "USD")),
        ("2-4 GBP", (3.0, "GBP")),
        (7, (7.0, "GBP")),
        ("$3 for a box", (3.0, "USD")),
        ({"amount": 1, "currency": "eur"}, (1.0, "EUR")),
    ],
)
def test_parse_money(value, expected):
    m = parse_money(value, "GBP")
    assert (m["amount"], m["currency"]) == expected


def test_parse_quantity_and_bbox():
    assert parse_quantity("2 bottles") == (2.0, "bottles")
    assert parse_quantity("three") == (3.0, None)
    assert parse_bbox([0.1, 0.2, 0.3, 0.4]) == {"x0": 100, "y0": 200, "x1": 300, "y1": 400}
    assert parse_bbox({"xmin": 10, "ymin": 20, "xmax": 1200, "ymax": 40}) == {
        "x0": 10,
        "y0": 20,
        "x1": 1000,
        "y1": 40,
    }
    assert parse_bbox([5, 5, 5, 9]) is None
    assert parse_bbox("[1, 2, 3]") is None
