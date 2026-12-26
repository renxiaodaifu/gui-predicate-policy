"""Deterministic local predicate evaluation over `PrivateStateStore`.

Implements the closed predicate set (`top_k`, `nth`, `filter`, `count`, `sum`, `cmp`)
with zero-cost exact-match `public_filter` validated against the page's public column
whitelist.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

from middleware.state_store import ItemRecord, PrivateStateStore

VALID_OPS = frozenset({"==", "!=", ">", ">=", "<", "<=", "between"})
VALID_ORDERS = frozenset({"desc", "asc"})


def count_public_candidates(
    public_records: Sequence[dict[str, str]],
    public_filter: dict[str, str] | None,
) -> int:
    """Count records matching `public_filter` using public column values only."""
    if not public_filter:
        return len(public_records)
    return sum(
        1
        for rec in public_records
        if all(rec.get(k) == v for k, v in public_filter.items())
    )


def _filter_by_public(
    store: PrivateStateStore,
    public_filter: dict[str, str] | None,
) -> list[ItemRecord]:
    """Return items matching exact-match `public_filter` after verifying public-column whitelist."""
    if not public_filter:
        return list(store.items)
    allowed = set(store.public_columns)
    for col in public_filter:
        if col not in allowed:
            raise PermissionError(f"Column {col!r} is not in public whitelist {sorted(allowed)}")
    return [
        item for item in store.items
        if all(item.public_values.get(k) == v for k, v in public_filter.items())
    ]


def _require_private_attr(store: PrivateStateStore, attr: str) -> None:
    """Ensure `attr` is a declared private numeric attribute on the active page."""
    if attr not in store.private_attrs:
        raise PermissionError(f"Attribute {attr!r} is not a private attribute on {store.resource_id!r}")


def _matches_op(val: float, op: str, value: float, value_hi: float | None = None) -> bool:
    """Evaluate a numeric comparison operator."""
    if op == "==":
        return val == value
    if op == "!=":
        return val != value
    if op == ">":
        return val > value
    if op == ">=":
        return val >= value
    if op == "<":
        return val < value
    if op == "<=":
        return val <= value
    if op == "between":
        if value_hi is None:
            raise ValueError("value_hi is required when op='between'")
        return value <= val <= value_hi
    raise ValueError(f"Unsupported op: {op!r}")


def eval_top_k(
    store: PrivateStateStore,
    attr: str,
    k: int,
    order: str = "desc",
    public_filter: dict[str, str] | None = None,
) -> list[str]:
    """Return opaque `item_id`s of the top-k items as an unordered set in current page render order."""
    if k < 1:
        raise ValueError(f"k must be >= 1, got {k}")
    if order not in VALID_ORDERS:
        raise ValueError(f"Invalid order: {order!r}")
    _require_private_attr(store, attr)
    candidates = _filter_by_public(store, public_filter)
    ranked = sorted(candidates, key=lambda it: (it.private_values[attr], it.entity_id), reverse=(order == "desc"))
    selected = ranked[:k]
    selected.sort(key=lambda it: it.render_index)
    return [it.item_id for it in selected]


def eval_nth(
    store: PrivateStateStore,
    attr: str,
    n: int,
    order: str = "desc",
    public_filter: dict[str, str] | None = None,
) -> str | None:
    """Return the opaque `item_id` of the 1-indexed n-th ranked item, or None if out of range."""
    if n < 1:
        raise ValueError(f"n must be >= 1, got {n}")
    if order not in VALID_ORDERS:
        raise ValueError(f"Invalid order: {order!r}")
    _require_private_attr(store, attr)
    candidates = _filter_by_public(store, public_filter)
    if n > len(candidates):
        return None
    ranked = sorted(candidates, key=lambda it: (it.private_values[attr], it.entity_id), reverse=(order == "desc"))
    return ranked[n - 1].item_id


def eval_filter(
    store: PrivateStateStore,
    attr: str,
    op: str,
    value: float,
    value_hi: float | None = None,
    public_filter: dict[str, str] | None = None,
) -> list[str]:
    """Return opaque `item_id`s satisfying the numeric condition in current page render order."""
    if op not in VALID_OPS:
        raise ValueError(f"Invalid op: {op!r}")
    _require_private_attr(store, attr)
    candidates = _filter_by_public(store, public_filter)
    matched = [
        it for it in candidates
        if _matches_op(it.private_values[attr], op, float(value), None if value_hi is None else float(value_hi))
    ]
    matched.sort(key=lambda it: it.render_index)
    return [it.item_id for it in matched]


def eval_count(
    store: PrivateStateStore,
    attr: str,
    op: str,
    value: float,
    value_hi: float | None = None,
    public_filter: dict[str, str] | None = None,
) -> int:
    """Return the integer count of items satisfying the numeric condition."""
    return len(eval_filter(store, attr, op, value, value_hi=value_hi, public_filter=public_filter))


def eval_sum(
    store: PrivateStateStore,
    attr: str,
    op: str | None = None,
    value: float | None = None,
    value_hi: float | None = None,
    public_filter: dict[str, str] | None = None,
) -> float:
    """Return the sum (rounded to 2 decimal places) of `attr` over matched items."""
    _require_private_attr(store, attr)
    candidates = _filter_by_public(store, public_filter)
    if op is not None:
        if op not in VALID_OPS:
            raise ValueError(f"Invalid op: {op!r}")
        if value is None:
            raise ValueError("value is required when op is specified")
        candidates = [
            it for it in candidates
            if _matches_op(it.private_values[attr], op, float(value), None if value_hi is None else float(value_hi))
        ]
    return round(sum(it.private_values[attr] for it in candidates), 2)


def eval_cmp(
    store: PrivateStateStore,
    item_id_a: str,
    item_id_b: str,
    attr: str,
) -> str:
    """Compare two items by `attr` and return '<', '==', or '>'."""
    _require_private_attr(store, attr)
    rec_a = store.get_by_item_id(item_id_a)
    rec_b = store.get_by_item_id(item_id_b)
    if rec_a is None or rec_b is None:
        raise KeyError(f"Unknown item_id in cmp({item_id_a!r}, {item_id_b!r})")
    va = rec_a.private_values[attr]
    vb = rec_b.private_values[attr]
    if va < vb:
        return "<"
    if va > vb:
        return ">"
    return "=="


def evaluate_predicate(store: PrivateStateStore, predicate: str, params: dict[str, Any]) -> Any:
    """Dispatch predicate evaluation by name using the unified parameter dictionary."""
    if predicate == "top_k":
        return eval_top_k(
            store,
            attr=params["attr"],
            k=int(params["k"]),
            order=params.get("order", "desc"),
            public_filter=params.get("public_filter"),
        )
    if predicate == "nth":
        return eval_nth(
            store,
            attr=params["attr"],
            n=int(params["n"]),
            order=params.get("order", "desc"),
            public_filter=params.get("public_filter"),
        )
    if predicate == "filter":
        return eval_filter(
            store,
            attr=params["attr"],
            op=params["op"],
            value=float(params["value"]),
            value_hi=params.get("value_hi"),
            public_filter=params.get("public_filter"),
        )
    if predicate == "count":
        return eval_count(
            store,
            attr=params["attr"],
            op=params["op"],
            value=float(params["value"]),
            value_hi=params.get("value_hi"),
            public_filter=params.get("public_filter"),
        )
    if predicate == "sum":
        return eval_sum(
            store,
            attr=params["attr"],
            op=params.get("op"),
            value=params.get("value"),
            value_hi=params.get("value_hi"),
            public_filter=params.get("public_filter"),
        )
    if predicate == "cmp":
        return eval_cmp(
            store,
            item_id_a=params["item_id_a"],
            item_id_b=params["item_id_b"],
            attr=params["attr"],
        )
    raise ValueError(f"Unsupported predicate: {predicate!r}")
