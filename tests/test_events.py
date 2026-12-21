from datetime import datetime, timezone

import pytest
from pydantic import ValidationError

from aumrie.inventory import EventLog, Inventory, InventoryEvent, apply_event, apply_events


def base() -> Inventory:
    return Inventory.model_validate(
        {
            "location": "fridge",
            "shelves": [
                {
                    "name": "door",
                    "items": [
                        {
                            "name": "eggs",
                            "quantity": 3,
                            "shelf_life_days": 21,
                            "cost": {"amount": 0.9, "currency": "GBP"},
                        },
                        {"name": "orange juice", "quantity": 2, "unit": "bottle"},
                    ],
                },
                {"name": "top shelf", "items": [{"name": "yoghurt", "quantity": 4}]},
            ],
        }
    )


def ev(action, item, **kw):
    return InventoryEvent(action=action, item=item, **kw)


def test_take_decrements_and_scales_cost():
    inv = base()
    assert apply_event(inv, ev("take", "Eggs")) == []
    eggs = inv.shelves[0].items[0]
    assert eggs.quantity == 2 and eggs.cost.amount == 0.6 and eggs.shelf_life_days == 21


def test_take_last_one_removes_item():
    inv = base()
    apply_event(inv, ev("take", "yoghurts", quantity=4))  # plural matches singular
    assert inv.shelf("top shelf").items == []


def test_take_more_than_recorded_warns_and_never_goes_negative():
    inv = base()
    warnings = apply_event(inv, ev("take", "orange juice", quantity=5))
    assert "only 2" in warnings[0]
    assert all(i.name != "orange juice" for _, i in inv.items())


def test_take_unknown_item_is_ignored_with_warning():
    inv = base()
    warnings = apply_event(inv, ev("take", "caviar"))
    assert "not in the inventory" in warnings[0]
    assert inv == base()


def test_take_from_unexpected_shelf_warns():
    warnings = apply_event(base(), ev("take", "eggs", shelf="top shelf"))
    assert "recorded on 'door'" in warnings[0]


def test_put_existing_increments_and_new_item_goes_to_shelf():
    inv = base()
    apply_event(inv, ev("put", "eggs", quantity=6))
    assert inv.shelf("door").items[0].quantity == 9
    w = apply_event(inv, ev("put", "butter", shelf="door"))
    assert "new item" in w[0] and inv.shelf("door").items[-1].name == "butter"
    w = apply_event(inv, ev("put", "ham"))
    assert inv.shelf("unsorted").items[0].name == "ham"


def test_put_known_item_on_other_shelf_copies_metadata():
    inv = base()
    apply_event(inv, ev("put", "eggs", shelf="top shelf", quantity=2))
    moved = inv.shelf("top shelf").items[-1]
    assert moved.name == "eggs" and moved.quantity == 2 and moved.shelf_life_days == 21


def test_apply_events_orders_by_time_and_leaves_baseline_untouched():
    b = base()
    t = lambda h: datetime(2026, 12, 1, h, tzinfo=timezone.utc)  # noqa: E731
    res = apply_events(
        b, [ev("take", "eggs", quantity=3, ts=t(10)), ev("put", "eggs", quantity=1, ts=t(9))]
    )
    assert res.applied == 2 and res.warnings == []
    # the put (09:00) is applied before the take (10:00): 3 + 1 - 3 = 1
    assert res.inventory.shelf("door").items[0].quantity == 1
    assert b == base()


def test_event_validation():
    with pytest.raises(ValidationError):
        InventoryEvent(action="steal", item="eggs")
    with pytest.raises(ValidationError):
        InventoryEvent(action="take", item="eggs", quantity=0)


def test_event_log_roundtrip_and_replay(tmp_path, fixtures):
    log = EventLog(tmp_path / "events.jsonl")
    for line in (fixtures / "events.jsonl").read_text().splitlines():
        log.append(InventoryEvent.model_validate_json(line))
    assert len(log.read()) == 4
    since = datetime(2026, 12, 1, 8, 30, tzinfo=timezone.utc)
    assert len(log.read(since=since)) == 2
    res = log.replay(base())
    door = {i.name: i.quantity for i in res.inventory.shelf("door").items}
    assert door == {"eggs": 1, "orange juice": 1, "milk": 1}
    assert len(res.warnings) == 2  # new milk, unknown caviar
