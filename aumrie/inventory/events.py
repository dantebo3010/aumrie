"""Event log: apply take/put interactions to an inventory.

A live inventory is a baseline (usually the latest snapshot read) plus the
take/put events detected since. Events never drive quantities negative; anything
that does not line up with the baseline (taking an item that was never seen,
taking more than recorded) is applied conservatively and reported as a warning,
because those mismatches are exactly what an evaluation needs to see.
"""

from __future__ import annotations

import json
from collections.abc import Iterable
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

from .schema import Inventory, Item, normalise_name

EventSource = Literal["pose", "vlm", "combined", "manual"]
UNSORTED = "unsorted"


class InventoryEvent(BaseModel):
    model_config = ConfigDict(extra="forbid")

    action: Literal["take", "put"]
    item: str = Field(min_length=1, max_length=120)
    quantity: float = Field(default=1, gt=0)
    shelf: str | None = None
    ts: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))
    source: EventSource = "manual"
    clip_id: str | None = None
    confidence: float | None = Field(default=None, ge=0, le=1)


@dataclass
class ApplyResult:
    inventory: Inventory
    applied: int = 0
    warnings: list[str] = field(default_factory=list)


def match_key(name: str) -> str:
    """Normalised name with naive singularisation, so 'Eggs' matches 'egg'."""
    words = []
    for w in normalise_name(name).split():
        if len(w) > 3 and w.endswith("es") and w[-3] in "sxz":
            w = w[:-2]
        elif len(w) > 3 and w.endswith("s") and not w.endswith("ss"):
            w = w[:-1]
        words.append(w)
    return " ".join(words)


def _find(inv: Inventory, name: str, shelf: str | None) -> tuple[int, int] | None:
    key = match_key(name)
    hits = [
        (si, ii)
        for si, s in enumerate(inv.shelves)
        for ii, it in enumerate(s.items)
        if match_key(it.name) == key
    ]
    if not hits:
        return None
    if shelf:
        skey = normalise_name(shelf)
        on_shelf = [h for h in hits if normalise_name(inv.shelves[h[0]].name) == skey]
        if on_shelf:
            return on_shelf[0]
    return hits[0]


def apply_event(inv: Inventory, ev: InventoryEvent) -> list[str]:
    """Apply one event in place. Returns warnings."""
    warnings: list[str] = []
    hit = _find(inv, ev.item, ev.shelf)
    if ev.action == "take":
        if hit is None:
            warnings.append(f"take of {ev.item!r} which is not in the inventory; ignored")
            return warnings
        si, ii = hit
        item = inv.shelves[si].items[ii]
        if ev.shelf and normalise_name(ev.shelf) != normalise_name(inv.shelves[si].name):
            warnings.append(
                f"{ev.item!r} taken from {ev.shelf!r} but recorded on {inv.shelves[si].name!r}"
            )
        remaining = item.quantity - ev.quantity
        if remaining < -1e-9:
            warnings.append(f"took {ev.quantity:g} {ev.item!r} but only {item.quantity:g} recorded")
        if remaining <= 1e-9:
            del inv.shelves[si].items[ii]
        else:
            inv.shelves[si].items[ii] = _with_quantity(item, remaining)
        return warnings

    # put
    if hit is not None and (
        ev.shelf is None or normalise_name(inv.shelves[hit[0]].name) == normalise_name(ev.shelf)
    ):
        si, ii = hit
        item = inv.shelves[si].items[ii]
        inv.shelves[si].items[ii] = _with_quantity(item, item.quantity + ev.quantity)
        return warnings
    shelf = inv.shelf(ev.shelf or UNSORTED, create=True)
    assert shelf is not None
    template = inv.shelves[hit[0]].items[hit[1]] if hit else None
    if template is not None:
        new = template.model_copy(update={"quantity": ev.quantity, "bbox": None})
    else:
        new = Item(name=ev.item, quantity=ev.quantity)
        warnings.append(f"put of new item {ev.item!r}; shelf life and cost unknown")
    shelf.items.append(new)
    return warnings


def _with_quantity(item: Item, q: float) -> Item:
    update: dict = {"quantity": round(q, 6)}
    if item.cost is not None and item.quantity > 0:
        per_unit = item.cost.amount / item.quantity
        update["cost"] = item.cost.model_copy(update={"amount": round(per_unit * q, 2)})
    return item.model_copy(update=update)


def apply_events(baseline: Inventory, events: Iterable[InventoryEvent]) -> ApplyResult:
    inv = baseline.model_copy(deep=True)
    result = ApplyResult(inventory=inv)
    for ev in sorted(events, key=lambda e: e.ts):
        for w in apply_event(inv, ev):
            result.warnings.append(f"{ev.ts.isoformat()} {ev.action} {ev.item}: {w}")
        result.applied += 1
    inv.shelves = [s for s in inv.shelves if s.items or s.name != UNSORTED]
    return result


class EventLog:
    """Append-only JSON-lines event log."""

    def __init__(self, path: str | Path):
        self.path = Path(path)

    def append(self, ev: InventoryEvent) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self.path.open("a", encoding="utf-8") as f:
            f.write(ev.model_dump_json() + "\n")

    def read(self, since: datetime | None = None) -> list[InventoryEvent]:
        if not self.path.exists():
            return []
        out = []
        for n, line in enumerate(self.path.read_text(encoding="utf-8").splitlines(), 1):
            if not line.strip():
                continue
            try:
                ev = InventoryEvent.model_validate(json.loads(line))
            except Exception as exc:  # a corrupt line must not take the inventory down
                raise ValueError(f"{self.path}:{n}: invalid event: {exc}") from exc
            if since is None or ev.ts > since:
                out.append(ev)
        return out

    def replay(self, baseline: Inventory, since: datetime | None = None) -> ApplyResult:
        return apply_events(baseline, self.read(since))
