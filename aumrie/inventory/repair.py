"""Validate-and-repair for VLM output.

Constrained decoding (JSON schema / grammar) is the primary path, so a
well-behaved server returns JSON that already validates. This module is the
fallback for everything else: servers without schema support, truncated
replies, code fences, ``<think>`` blocks, and the free-form YAML the 2024
prototype asked for (dict-of-shelves, ``"7 days"``, ``"$3.50"``...).

Nothing here trusts the model. Each change is recorded in ``RepairResult.repairs``
so a receipt shows exactly what was altered, and items that cannot be repaired
are dropped (and recorded) rather than guessed.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from typing import Any

import yaml
from pydantic import ValidationError

from .schema import GRID, Snapshot, SnapshotMode

__all__ = ["RepairError", "RepairResult", "extract_payload", "parse_snapshot"]


class RepairError(ValueError):
    """Raised when no valid snapshot can be recovered from the text."""


@dataclass
class RepairResult:
    snapshot: Snapshot
    repairs: list[str] = field(default_factory=list)
    parsed: Any = None

    @property
    def repaired(self) -> bool:
        return bool(self.repairs)


# --------------------------------------------------------------------------- text -> object

_THINK = re.compile(r"<think>.*?(</think>|$)", re.S | re.I)
_FENCE = re.compile(r"```(?:json|yaml|yml)?\s*\n?(.*?)(?:```|$)", re.S | re.I)


def extract_payload(text: str, repairs: list[str] | None = None) -> Any:
    """Turn raw model text into a Python object (JSON first, then YAML)."""
    notes = repairs if repairs is not None else []
    if not isinstance(text, str) or not text.strip():
        raise RepairError("empty model output")
    body = text
    if _THINK.search(body):
        body = _THINK.sub("", body)
        notes.append("stripped <think> block")
    m = _FENCE.search(body)
    if m and "```" in body:
        body = m.group(1)
        notes.append("stripped code fence")
    body = body.strip()

    try:
        return json.loads(body)
    except json.JSONDecodeError:
        pass

    start = _first_bracket(body)
    if start is not None:
        candidate = body[start:]
        try:
            obj, end = json.JSONDecoder().raw_decode(candidate)
            if candidate[end:].strip() or start:
                notes.append("ignored text around JSON")
            return obj
        except json.JSONDecodeError:
            closed = _close_truncated_json(candidate)
            if closed is not None:
                notes.append("closed truncated JSON")
                return closed

    try:
        obj = yaml.safe_load(body)
    except yaml.YAMLError as exc:
        raise RepairError(f"output is neither JSON nor YAML: {exc}") from exc
    if not isinstance(obj, (dict, list)):
        raise RepairError("output did not contain a mapping or list")
    notes.append("parsed YAML instead of JSON")
    return obj


def _first_bracket(s: str) -> int | None:
    idx = [i for i in (s.find("{"), s.find("[")) if i >= 0]
    return min(idx) if idx else None


def _close_truncated_json(s: str, max_cuts: int = 200) -> Any | None:
    """Best-effort recovery of JSON cut off by a token limit.

    Walks back to the last complete element and appends the missing closers.
    """
    text = s
    for _ in range(max_cuts):
        stack: list[str] = []
        in_str = esc = False
        last_comma = -1
        for i, ch in enumerate(text):
            if in_str:
                if esc:
                    esc = False
                elif ch == "\\":
                    esc = True
                elif ch == '"':
                    in_str = False
                continue
            if ch == '"':
                in_str = True
            elif ch in "{[":
                stack.append("}" if ch == "{" else "]")
            elif ch in "}]":
                if stack:
                    stack.pop()
            elif ch == ",":
                last_comma = i
        attempt = text + ('"' if in_str else "")
        attempt = re.sub(r"[\s,:]+$", "", attempt)
        attempt += "".join(reversed(stack))
        try:
            return json.loads(attempt)
        except json.JSONDecodeError:
            if last_comma <= 0:
                return None
            text = text[:last_comma]
    return None


# --------------------------------------------------------------------------- value parsers

_CURRENCY_SYMBOLS = {"£": "GBP", "€": "EUR", "¥": "JPY", "₹": "INR", "$": "USD"}
_ISO_CODES = frozenset(
    [
        "USD",
        "GBP",
        "EUR",
        "JPY",
        "INR",
        "CNY",
        "AUD",
        "CAD",
        "CHF",
        "SEK",
        "NOK",
        "DKK",
        "PLN",
        "CZK",
        "HUF",
        "NZD",
        "SGD",
        "HKD",
        "KRW",
        "BRL",
        "MXN",
        "ZAR",
        "TRY",
        "AED",
        "SAR",
        "THB",
        "IDR",
        "MYR",
        "PHP",
        "VND",
        "RUB",
        "ILS",
    ]
)
_NUM = r"(\d+(?:[.,]\d+)?)"
_DURATION_UNITS = {
    "minute": 1 / 1440,
    "min": 1 / 1440,
    "hour": 1 / 24,
    "hr": 1 / 24,
    "h": 1 / 24,
    "day": 1,
    "d": 1,
    "week": 7,
    "wk": 7,
    "w": 7,
    "month": 30,
    "mo": 30,
    "year": 365,
    "yr": 365,
}


def _to_float(s: str) -> float:
    return float(s.replace(",", "."))


def parse_days(value: Any) -> float | None:
    """``"7 days"`` -> 7, ``"1-2 weeks"`` -> 7 (conservative lower bound), ``5`` -> 5."""
    if value is None or isinstance(value, bool):
        return None
    if isinstance(value, (int, float)):
        return float(value) if value >= 0 else None
    if isinstance(value, dict):
        for k in ("days", "value", "amount"):
            if k in value:
                return parse_days(value[k])
        return None
    s = str(value).strip().lower()
    m = re.search(_NUM + r"(?:\s*(?:-|–|to)\s*" + _NUM + r")?\s*([a-z]*)", s)
    if not m:
        return None
    lo = _to_float(m.group(1))
    unit = m.group(3).rstrip("s") if m.group(3) not in ("s",) else ""
    factor = 1.0
    if unit:
        for name, f in _DURATION_UNITS.items():
            if unit == name or unit.startswith(name):
                factor = f
                break
        else:
            return None
    return round(lo * factor, 3)


def parse_money(value: Any, default_currency: str) -> dict | None:
    """``"$3.50"`` -> 3.5 USD, ``"2-4 GBP"`` -> 3 GBP (midpoint), ``2`` -> 2 <default>."""
    if value is None or isinstance(value, bool):
        return None
    if isinstance(value, (int, float)):
        return {"amount": float(value), "currency": default_currency} if value >= 0 else None
    if isinstance(value, dict):
        amount = value.get("amount", value.get("value", value.get("cost")))
        cur = value.get("currency") or default_currency
        inner = parse_money(amount, str(cur).upper()[:3] if cur else default_currency)
        if inner and isinstance(cur, str) and re.fullmatch(r"[A-Za-z]{3}", cur.strip()):
            inner["currency"] = cur.strip().upper()
        return inner
    s = str(value).strip()
    currency = default_currency
    for sym, code in _CURRENCY_SYMBOLS.items():
        if sym in s:
            currency = code
            break
    for token in re.findall(r"[A-Za-z]{3}", s):
        if token.upper() in _ISO_CODES and (
            token.isupper() or token.upper() == s.strip().upper()[-3:]
        ):
            currency = token.upper()
            break
    m = re.search(_NUM + r"(?:\s*(?:-|–|to)\s*[^\d]*" + _NUM + r")?", s)
    if not m:
        return None
    lo = _to_float(m.group(1))
    hi = _to_float(m.group(2)) if m.group(2) else lo
    return {"amount": round((lo + hi) / 2, 2), "currency": currency}


def parse_quantity(value: Any) -> tuple[float | None, str | None]:
    if value is None or isinstance(value, bool):
        return None, None
    if isinstance(value, (int, float)):
        return (float(value), None) if value > 0 else (None, None)
    s = str(value).strip().lower()
    m = re.match(_NUM + r"\s*([a-z][a-z ]*)?", s)
    if not m:
        words = {"one": 1, "two": 2, "three": 3, "four": 4, "five": 5, "a": 1, "an": 1}
        first = s.split()[0] if s.split() else ""
        return (float(words[first]), None) if first in words else (None, None)
    q = _to_float(m.group(1))
    unit = (m.group(2) or "").strip() or None
    return (q if q > 0 else None), unit


def parse_bbox(value: Any) -> dict | None:
    """Accept ``[x0,y0,x1,y1]`` or a dict; rescale 0-1 floats; clamp; reject degenerate."""
    if value is None:
        return None
    if isinstance(value, dict):
        keys = [
            ("x0", "y0", "x1", "y1"),
            ("xmin", "ymin", "xmax", "ymax"),
            ("x_min", "y_min", "x_max", "y_max"),
            ("left", "top", "right", "bottom"),
        ]
        for ks in keys:
            if all(k in value for k in ks):
                value = [value[k] for k in ks]
                break
        else:
            return None
    if isinstance(value, str):
        nums = re.findall(r"-?\d+(?:\.\d+)?", value)
        value = [float(n) for n in nums]
    if not isinstance(value, (list, tuple)) or len(value) != 4:
        return None
    try:
        coords = [float(v) for v in value]
    except (TypeError, ValueError):
        return None
    if all(0 <= c <= 1 for c in coords) and any(0 < c < 1 for c in coords):
        coords = [c * GRID for c in coords]
    x0, y0, x1, y1 = coords
    x0, x1 = sorted((x0, x1))
    y0, y1 = sorted((y0, y1))
    clamp = [int(round(max(0, min(GRID, c)))) for c in (x0, y0, x1, y1)]
    if clamp[2] <= clamp[0] or clamp[3] <= clamp[1]:
        return None
    return dict(zip(("x0", "y0", "x1", "y1"), clamp))


# --------------------------------------------------------------------------- shape normalisation

_NAME_KEYS = ("name", "item", "item_name", "food", "product", "label")
_QTY_KEYS = ("quantity", "qty", "count", "amount", "number")
_LIFE_KEYS = (
    "shelf_life_days",
    "shelf_life",
    "shelflife",
    "potential_shelf_life",
    "potential_shelflife",
    "expiry_days",
    "days_left",
    "shelf_life_in_days",
)
_COST_KEYS = ("cost", "price", "estimated_cost", "cost_estimate", "cost_usd", "value")
_BOX_KEYS = ("bbox", "bbox_2d", "box_2d", "box", "bounding_box")
_STORAGE_WORDS = ("fridge", "refrigerator", "freezer", "pantry", "cupboard", "shelves", "inventory")
_DISH_WORDS = ("dish", "meal", "recipe", "food_item")


def _first(d: dict, keys: tuple[str, ...]) -> Any:
    for k in keys:
        if k in d and d[k] not in (None, ""):
            return d[k]
    lower = {str(k).lower().replace(" ", "_"): v for k, v in d.items()}
    for k in keys:
        if k in lower and lower[k] not in (None, ""):
            return lower[k]
    return None


def _norm_item(raw: Any, currency: str, notes: list[str], where: str) -> dict | None:
    if isinstance(raw, str):
        notes.append(f"{where}: item given as bare string")
        raw = {"name": raw}
    if not isinstance(raw, dict):
        notes.append(f"{where}: dropped non-object item")
        return None
    name = _first(raw, _NAME_KEYS)
    if name is None and len(raw) == 1:
        ((k, v),) = raw.items()
        if isinstance(v, dict):
            notes.append(f"{where}: item keyed by name")
            return _norm_item({"name": k, **v}, currency, notes, where)
    if not name or not isinstance(name, (str, int, float)):
        notes.append(f"{where}: dropped item without a name")
        return None
    out: dict[str, Any] = {"name": str(name).strip()[:120]}

    qty_raw = _first(raw, _QTY_KEYS)
    if isinstance(qty_raw, (int, float)) and not isinstance(qty_raw, bool) and qty_raw <= 0:
        notes.append(f"{where}/{out['name']}: dropped item with quantity {qty_raw}")
        return None
    if qty_raw is not None:
        q, unit = parse_quantity(qty_raw)
        if q is None:
            notes.append(f"{where}/{out['name']}: unparseable quantity {qty_raw!r} -> 1")
        else:
            out["quantity"] = q
            if unit and not raw.get("unit"):
                out["unit"] = unit[:24]
    if isinstance(raw.get("unit"), str) and raw["unit"].strip():
        out["unit"] = raw["unit"].strip()[:24]

    life_raw = _first(raw, _LIFE_KEYS)
    if life_raw is not None:
        days = parse_days(life_raw)
        if days is None or days > 3650:
            notes.append(f"{where}/{out['name']}: dropped shelf life {life_raw!r}")
        else:
            out["shelf_life_days"] = days
            if not isinstance(life_raw, (int, float)):
                notes.append(f"{where}/{out['name']}: shelf life {life_raw!r} -> {days} days")

    cost_raw = _first(raw, _COST_KEYS)
    if cost_raw is not None:
        money = parse_money(cost_raw, currency)
        if money is None:
            notes.append(f"{where}/{out['name']}: dropped cost {cost_raw!r}")
        else:
            out["cost"] = money
            if not (isinstance(cost_raw, dict) and set(cost_raw) == {"amount", "currency"}):
                notes.append(
                    f"{where}/{out['name']}: cost {cost_raw!r} -> "
                    f"{money['amount']} {money['currency']}"
                )

    box_raw = _first(raw, _BOX_KEYS)
    if box_raw is not None:
        box = parse_bbox(box_raw)
        if box is None:
            notes.append(f"{where}/{out['name']}: dropped invalid bbox {box_raw!r}")
        else:
            out["bbox"] = box
            if box_raw != box:
                notes.append(f"{where}/{out['name']}: normalised bbox")

    conf = raw.get("confidence")
    if isinstance(conf, (int, float)) and not isinstance(conf, bool):
        if 0 <= conf <= 1:
            out["confidence"] = float(conf)
        elif 1 < conf <= 100:
            out["confidence"] = conf / 100
            notes.append(f"{where}/{out['name']}: confidence percent -> fraction")
    return out


def _norm_items(raw: Any, currency: str, notes: list[str], where: str) -> list[dict]:
    if isinstance(raw, dict):
        # {"milk": {...}, "eggs": {...}} or a single item object
        if _first(raw, _NAME_KEYS) is not None:
            raw = [raw]
        else:
            notes.append(f"{where}: items given as mapping")
            raw = [
                {"name": k, **v} if isinstance(v, dict) else {"name": k, "quantity": v}
                for k, v in raw.items()
            ]
    if isinstance(raw, str):
        raw = [raw]
    if not isinstance(raw, list):
        notes.append(f"{where}: dropped non-list items")
        return []
    items = [_norm_item(r, currency, notes, where) for r in raw]
    return [i for i in items if i is not None]


def _norm_shelves(raw: Any, currency: str, notes: list[str]) -> list[dict]:
    shelves: list[dict] = []
    if isinstance(raw, list):
        for n, s in enumerate(raw):
            if isinstance(s, dict) and ("items" in s or "name" in s or "shelf" in s):
                name = str(s.get("name") or s.get("shelf") or f"shelf {n + 1}")
                shelves.append(
                    {
                        "name": name[:60],
                        "items": _norm_items(s.get("items", []), currency, notes, name),
                    }
                )
            else:
                # list of items with no shelf structure
                notes.append("items without shelves -> single 'unsorted' shelf")
                return [
                    {"name": "unsorted", "items": _norm_items(raw, currency, notes, "unsorted")}
                ]
    elif isinstance(raw, dict):
        notes.append("shelves given as mapping")
        for k, v in raw.items():
            name = str(k).replace("_", " ").strip()[:60] or "unsorted"
            items = v.get("items", v) if isinstance(v, dict) else v
            shelves.append({"name": name, "items": _norm_items(items, currency, notes, name)})
    return shelves


def _guess_location(text: str) -> str:
    t = text.lower()
    for word, loc in (
        ("freezer", "freezer"),
        ("pantry", "pantry"),
        ("cupboard", "cupboard"),
        ("fridge", "fridge"),
        ("refrigerator", "fridge"),
    ):
        if word in t:
            return loc
    return "fridge"


def _norm_inventory(raw: Any, currency: str, notes: list[str], hint: str = "") -> dict:
    if isinstance(raw, dict):
        loc = raw.get("location")
        if "shelves" in raw:
            shelves = _norm_shelves(raw["shelves"], currency, notes)
        elif "items" in raw:
            shelves = _norm_shelves(raw["items"], currency, notes)
        else:
            shelves = _norm_shelves(raw, currency, notes)
        location = loc if loc in ("fridge", "freezer", "pantry", "cupboard", "other") else None
        if location is None:
            location = _guess_location(str(loc or hint))
            if loc is not None:
                notes.append(f"location {loc!r} -> {location}")
        return {"location": location, "shelves": shelves}
    return {"location": _guess_location(hint), "shelves": _norm_shelves(raw, currency, notes)}


def _norm_dish(raw: Any, currency: str, notes: list[str]) -> dict | None:
    if isinstance(raw, str):
        return {"name": raw[:120]}
    if not isinstance(raw, dict):
        return None
    name = _first(raw, ("name", "dish", "dish_name", "identified_dish", "food", "title"))
    if isinstance(name, dict):
        return _norm_dish(
            {**name, **{k: v for k, v in raw.items() if k != "dish"}}, currency, notes
        )
    if not name:
        notes.append("dish without a name")
        return None
    out: dict[str, Any] = {"name": str(name)[:120]}
    life = _first(raw, _LIFE_KEYS)
    if life is not None and (d := parse_days(life)) is not None:
        out["shelf_life_days"] = d
    cost = _first(raw, ("cooking_cost", "cost", "price", "estimated_cost"))
    if cost is not None and (m := parse_money(cost, currency)) is not None:
        out["cooking_cost"] = m
    ingredients = []
    for ing in raw.get("ingredients") or []:
        if isinstance(ing, str):
            ingredients.append({"name": ing[:120]})
        elif isinstance(ing, dict):
            n = _first(ing, ("name", "ingredient", "item"))
            if n is None and len(ing) == 1:
                ((n, amt),) = ing.items()
                ingredients.append({"name": str(n)[:120], "amount": str(amt)[:60]})
                continue
            if n:
                amt = _first(ing, ("amount", "quantity", "qty"))
                entry = {"name": str(n)[:120]}
                if amt is not None:
                    entry["amount"] = str(amt)[:60]
                ingredients.append(entry)
    if isinstance(raw.get("ingredients"), dict):
        notes.append("ingredients given as mapping")
        ingredients = [
            {"name": str(k)[:120], "amount": str(v)[:60]} for k, v in raw["ingredients"].items()
        ]
    out["ingredients"] = ingredients
    box = _first(raw, _BOX_KEYS)
    if box is not None and (b := parse_bbox(box)) is not None:
        out["bbox"] = b
    return out


def normalise_snapshot(obj: Any, mode: SnapshotMode, currency: str, notes: list[str]) -> dict:
    """Map whatever the model produced onto the :class:`Snapshot` shape."""
    if isinstance(obj, list):
        notes.append("top-level list -> storage inventory")
        obj = {"kind": "storage", "inventory": {"shelves": obj}}
    if not isinstance(obj, dict):
        raise RepairError("top-level value is not an object")

    kind = obj.get("kind")
    if kind not in ("storage", "dish"):
        if mode in ("storage", "dish"):
            kind = mode
        elif "dish" in obj or "ingredients" in obj or any(k in obj for k in _DISH_WORDS):
            kind = "dish"
        else:
            kind = "storage"
        notes.append(f"inferred kind={kind}")
    if mode in ("storage", "dish") and kind != mode:
        notes.append(f"kind {kind} overridden by requested mode {mode}")
        kind = mode

    if kind == "storage":
        inv = obj.get("inventory")
        if inv is None:
            hint = ""
            for k in list(obj):
                if any(w in str(k).lower() for w in _STORAGE_WORDS) and k != "kind":
                    hint = str(k)
                    inv = obj[k]
                    notes.append(f"inventory taken from key {k!r}")
                    break
            if inv is None:
                inv = {k: v for k, v in obj.items() if k != "kind"}
            out = _norm_inventory(inv, currency, notes, hint)
        else:
            out = _norm_inventory(
                inv, currency, notes, str(inv.get("location", "")) if isinstance(inv, dict) else ""
            )
        return {"kind": "storage", "inventory": out}

    dish_raw = obj.get("dish", obj)
    if isinstance(dish_raw, str) and dish_raw is not obj:
        dish_raw = {**obj, "name": dish_raw}
    dish = _norm_dish(dish_raw, currency, notes)
    if dish is None:
        raise RepairError("could not find a dish in the output")
    return {"kind": "dish", "dish": dish}


def parse_snapshot(text: str, mode: SnapshotMode = "auto", currency: str = "GBP") -> RepairResult:
    """Parse model text into a validated :class:`Snapshot`, repairing where needed."""
    notes: list[str] = []
    obj = extract_payload(text, notes)
    try:
        snap = Snapshot.model_validate(obj)
        if mode in ("storage", "dish") and snap.kind != mode:
            raise ValueError("kind mismatch")
        return RepairResult(snapshot=snap, repairs=notes, parsed=obj)
    except (ValidationError, ValueError):
        pass
    shaped = normalise_snapshot(obj, mode, currency, notes)
    try:
        snap = Snapshot.model_validate(shaped)
    except ValidationError as exc:
        raise RepairError(f"output could not be repaired: {exc.errors()[:3]}") from exc
    if not notes:
        notes.append("normalised shape")
    return RepairResult(snapshot=snap, repairs=notes, parsed=obj)
