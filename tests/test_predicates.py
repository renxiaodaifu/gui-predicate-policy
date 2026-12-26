"""Unit tests for `tools.predicates`."""

from __future__ import annotations

import pytest

from middleware.state_store import ItemRecord, PrivateStateStore
from tools.predicates import (
    count_public_candidates,
    eval_cmp,
    eval_count,
    eval_filter,
    eval_nth,
    eval_sum,
    eval_top_k,
    evaluate_predicate,
)


def _sample_store() -> PrivateStateStore:
    store = PrivateStateStore()
    store.update_page_items(
        resource_id="l1_invoice_001",
        public_columns=["invoice_no", "status"],
        private_attrs=["amount"],
        items=[
            ItemRecord("I1", "E01", render_index=2, public_values={"invoice_no": "INV-1", "status": "Pending"}, private_values={"amount": 500.0}),
            ItemRecord("I2", "E02", render_index=0, public_values={"invoice_no": "INV-2", "status": "Open"}, private_values={"amount": 1200.5}),
            ItemRecord("I3", "E03", render_index=3, public_values={"invoice_no": "INV-3", "status": "Pending"}, private_values={"amount": 300.25}),
            ItemRecord("I4", "E04", render_index=1, public_values={"invoice_no": "INV-4", "status": "Pending"}, private_values={"amount": 950.0}),
        ],
    )
    return store


def test_top_k_and_nth() -> None:
    store = _sample_store()
    assert eval_top_k(store, "amount", k=2, order="desc") == ["I2", "I4"]
    assert eval_top_k(store, "amount", k=1, order="asc") == ["I3"]
    # Render order: I2 (0, 1200.5), I4 (1, 950.0), I1 (2, 500.0), I3 (3, 300.25)
    assert eval_top_k(store, "amount", k=2, order="asc") == ["I1", "I3"]
    assert eval_top_k(store, "amount", k=3, order="asc") == ["I4", "I1", "I3"]
    assert eval_top_k(store, "amount", k=2, order="desc", public_filter={"status": "Pending"}) == ["I4", "I1"]
    assert eval_nth(store, "amount", n=2, order="desc") == "I4"
    assert eval_nth(store, "amount", n=5, order="desc") is None


def test_filter_preserves_render_order_and_aggregates() -> None:
    store = _sample_store()
    # I2 (render_index=0, 1200.5) and I4 (render_index=1, 950.0) and I1 (render_index=2, 500.0)
    assert eval_filter(store, "amount", ">=", 500.0) == ["I2", "I4", "I1"]
    assert eval_filter(store, "amount", "between", 400.0, 1000.0) == ["I4", "I1"]
    assert eval_count(store, "amount", ">", 400.0, public_filter={"status": "Pending"}) == 2
    assert eval_sum(store, "amount", public_filter={"status": "Pending"}) == 1750.25
    assert eval_sum(store, "amount", op=">", value=900.0) == 2150.5


def test_cmp_and_dispatch() -> None:
    store = _sample_store()
    assert eval_cmp(store, "I1", "I2", "amount") == "<"
    assert eval_cmp(store, "I2", "I1", "amount") == ">"
    assert eval_cmp(store, "I1", "I1", "amount") == "=="
    assert evaluate_predicate(store, "top_k", {"attr": "amount", "k": 1}) == ["I2"]


def test_public_filter_rejects_private_column() -> None:
    store = _sample_store()
    with pytest.raises(PermissionError):
        eval_top_k(store, "amount", k=1, public_filter={"amount": "500.0"})
    with pytest.raises(PermissionError):
        eval_sum(store, "unknown_attr")


def test_count_public_candidates() -> None:
    records = [
        {"invoice_no": "INV-1", "status": "Pending"},
        {"invoice_no": "INV-2", "status": "Open"},
        {"invoice_no": "INV-3", "status": "Pending"},
    ]
    assert count_public_candidates(records, None) == 3
    assert count_public_candidates(records, {"status": "Pending"}) == 2
    assert count_public_candidates(records, {"invoice_no": "INV-1"}) == 1
    assert count_public_candidates(records, {"status": "Closed"}) == 0


def test_top_k_and_nth_tie_breaking_by_entity_id() -> None:
    """Verify ties on private values break deterministically on public entity_id regardless of render order."""
    items_fwd = [
        ItemRecord("I1", "000000187", render_index=0, public_values={"status": "Pending"}, private_values={"purchase_date": 1000.0}),
        ItemRecord("I2", "000000188", render_index=1, public_values={"status": "Pending"}, private_values={"purchase_date": 1000.0}),
        ItemRecord("I3", "000000189", render_index=2, public_values={"status": "Pending"}, private_values={"purchase_date": 1000.0}),
    ]
    items_rev = [
        ItemRecord("I1", "000000189", render_index=0, public_values={"status": "Pending"}, private_values={"purchase_date": 1000.0}),
        ItemRecord("I2", "000000187", render_index=1, public_values={"status": "Pending"}, private_values={"purchase_date": 1000.0}),
        ItemRecord("I3", "000000188", render_index=2, public_values={"status": "Pending"}, private_values={"purchase_date": 1000.0}),
    ]

    store_fwd = PrivateStateStore()
    store_fwd.update_page_items("sa_orders", ["status"], ["purchase_date"], items_fwd)
    store_rev = PrivateStateStore()
    store_rev.update_page_items("sa_orders", ["status"], ["purchase_date"], items_rev)

    assert eval_top_k(store_fwd, "purchase_date", k=1, order="desc") == ["I3"]  # 000000189
    assert eval_top_k(store_rev, "purchase_date", k=1, order="desc") == ["I1"]  # 000000189
    assert eval_top_k(store_fwd, "purchase_date", k=1, order="asc") == ["I1"]   # 000000187
    assert eval_top_k(store_rev, "purchase_date", k=1, order="asc") == ["I2"]   # 000000187
    assert eval_nth(store_fwd, "purchase_date", n=2, order="desc") == "I2"      # 000000188
    assert eval_nth(store_rev, "purchase_date", n=2, order="desc") == "I3"      # 000000188
    assert eval_nth(store_fwd, "purchase_date", n=2, order="asc") == "I2"       # 000000188
    assert eval_nth(store_rev, "purchase_date", n=2, order="asc") == "I3"       # 000000188
