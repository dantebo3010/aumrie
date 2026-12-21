import json

import pytest
from pydantic import ValidationError

from aumrie.inventory.schema import (
    BBox,
    Inventory,
    Item,
    Money,
    Snapshot,
    normalise_name,
    snapshot_json_schema,
)


def test_item_defaults_and_bounds():
    it = Item(name="  Milk ")
    assert it.name == "Milk" and it.quantity == 1 and it.bbox is None
    with pytest.raises(ValidationError):
        Item(name="milk", quantity=0)
    with pytest.raises(ValidationError):
        Item(name="milk", shelf_life_days=-1)
    with pytest.raises(ValidationError):
        Item(name="milk", colour="white")  # extra fields are rejected


def test_money_requires_iso_code():
    assert Money(amount=1.5, currency="GBP").currency == "GBP"
    for bad in ("£", "gbp", "POUNDS"):
        with pytest.raises(ValidationError):
            Money(amount=1, currency=bad)


def test_bbox_ordering_and_pixels():
    b = BBox(x0=100, y0=200, x1=500, y1=600)
    assert b.to_pixels(1000, 500) == (100, 100, 500, 300)
    assert BBox.from_pixels((100, 100, 500, 300), 1000, 500) == b
    with pytest.raises(ValidationError):
        BBox(x0=500, y0=0, x1=100, y1=10)
    with pytest.raises(ValidationError):
        BBox(x0=0, y0=0, x1=1001, y1=10)


def test_snapshot_kind_must_match_payload():
    with pytest.raises(ValidationError):
        Snapshot(kind="storage")
    with pytest.raises(ValidationError):
        Snapshot(kind="dish", inventory=Inventory())
    s = Snapshot(kind="dish", dish={"name": "soup"})
    assert s.dish.ingredients == []


def test_inventory_shelf_lookup():
    inv = Inventory(shelves=[{"name": "Top Shelf", "items": [{"name": "eggs", "quantity": 6}]}])
    assert inv.shelf("top  shelf").items[0].name == "eggs"
    assert inv.shelf("door") is None
    assert inv.shelf("door", create=True).name == "door"
    assert inv.total_items() == 6


def test_json_schema_is_generated_from_models():
    schema = snapshot_json_schema("auto")
    text = json.dumps(schema)
    assert "shelf_life_days" in text and "bbox" in text
    assert set(schema["properties"]) == {"kind", "inventory", "dish"}
    storage = snapshot_json_schema("storage")
    assert storage["properties"]["kind"]["const"] == "storage"
    assert "inventory" in storage["required"]


def test_json_schema_without_grounding_has_no_bbox():
    assert "bbox" not in json.dumps(snapshot_json_schema("auto", grounding=False))


def test_normalise_name():
    assert normalise_name("Orange_Juice ") == normalise_name("orange-juice") == "orange juice"
