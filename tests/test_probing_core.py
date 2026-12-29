"""Unit tests for `eval.probing_core`."""

from __future__ import annotations

import math
from pathlib import Path

from eval.probing_core import (
    BeliefState,
    TableSnapshot,
    build_router_and_store,
    execute_and_update,
    generate_synthetic_snapshots,
    prop1_two_filter_ratio,
)
from tools.budget import BudgetPolicy

BUDGET_CFG = Path(__file__).resolve().parent.parent / "configs" / "budget.yaml"


def _simple_snapshot(n: int = 10) -> TableSnapshot:
    depts = ("A", "B")
    records = tuple(
        {
            "entity_id": f"E{i + 1:02d}",
            "public": {"id_no": f"ID-{i + 1:02d}", "dept": depts[i % 2]},
            "private": {"amount": float((i + 1) * 100)},
        }
        for i in range(n)
    )
    return TableSnapshot(
        snapshot_id=f"test_n{n}",
        tier="synthetic",
        domain="test",
        resource_id=f"test_n{n}",
        private_attr="amount",
        public_columns=("id_no", "dept"),
        records=records,
        prior_range=(0.0, float((n + 1) * 100)),
    )


def test_belief_state_exact_entropy_and_poa() -> None:
    """Verify exact analytical order entropy bits, `POA_F`, and `V_F` updates."""
    vals = [float((i + 1) * 100) for i in range(10)]

    b_cmp = BeliefState(vals, 0.0, 1100.0)
    b_cmp.apply_cmp(9, 0, ">")
    dh, _ = b_cmp.order_entropy_bits()
    assert math.isclose(dh, 1.0, abs_tol=1e-6)
    assert b_cmp.expected_poa_f() > 0.5

    b_top = BeliefState(vals, 0.0, 1100.0)
    b_top.apply_top_k("desc", [9])
    dh_top, _ = b_top.order_entropy_bits()
    assert math.isclose(dh_top, math.log2(10), abs_tol=1e-6)

    b_top2 = BeliefState(vals, 0.0, 1100.0)
    b_top2.apply_top_k("desc", [8, 9])
    dh_top2, _ = b_top2.order_entropy_bits()
    assert math.isclose(dh_top2, math.log2(math.comb(10, 2)), abs_tol=1e-6)

    b_nth = BeliefState(vals, 0.0, 1100.0)
    b_nth.apply_nth(2, "desc", 8)
    dh_nth, _ = b_nth.order_entropy_bits()
    assert math.isclose(dh_nth, math.log2(10), abs_tol=1e-6)
    expected_poa = (0.5 * (45 - 9) + (1.0 / 9.0 + 8.0 * 8.0 / 9.0)) / 45.0
    assert math.isclose(b_nth.expected_poa_f(), expected_poa, abs_tol=1e-6)

    b_flt = BeliefState(vals, 0.0, 1100.0)
    b_flt.apply_filter(">", 550.0, {5, 6, 7, 8, 9})
    dh_flt, _ = b_flt.order_entropy_bits()
    assert math.isclose(dh_flt, math.log2(math.comb(10, 5)), abs_tol=1e-6)
    assert b_flt.expected_poa_f() == (25.0 + 0.5 * 20.0) / 45.0

    b_sum = BeliefState(vals, 0.0, 10000.0)
    poa0 = b_sum.expected_poa_f()
    _, v0 = b_sum.value_metrics()
    b_sum.apply_sum(list(range(10)), sum(vals))
    dh_sum, _ = b_sum.order_entropy_bits()
    _, v1 = b_sum.value_metrics()
    assert dh_sum == 0.0
    assert b_sum.expected_poa_f() == poa0
    assert v1 > v0


def test_subset_belief_updates_restrict_intervals() -> None:
    """Verify `public_filter` subset updates do not leak bounds to outside records."""
    vals = [100.0, 200.0, 300.0, 400.0, 500.0]
    b = BeliefState(vals, 0.0, 600.0)
    b.apply_subset_filter([0, 1, 2], ">", 150.0, {1, 2})
    assert b.hi[0] == 150.0
    assert b.lo[1] == 150.0
    assert b.lo[3] == 0.0 and b.hi[3] == 600.0
    assert b.is_pair_ordered(1, 0) == 1
    assert b.is_pair_ordered(3, 0) is None
    assert b.expected_poa_f() > 0.5

    b.apply_subset_top_k([2, 3, 4], "desc", [4])
    assert b.is_pair_ordered(4, 2) == 1
    assert b.is_pair_ordered(4, 0) == 1  # implied by transitivity: 4 > 2 > 0
    assert b.is_pair_ordered(4, 1) is None
    assert b.is_pair_ordered(3, 0) is None


def test_router_guards_singleton_sum_and_budget_bounds() -> None:
    """Verify real `ActionRouter` enforces `k_min >= 2`, `2*sum > B`, and `3*filter > B`."""
    policy = BudgetPolicy.from_yaml(BUDGET_CFG)
    snap = _simple_snapshot(10)
    router, ctx, store, id_map, _ = build_router_and_store(snap, budget=10, weights=policy.weights)
    belief = BeliefState([it.private_values["amount"] for it in store.items], 0.0, 1100.0)

    r_single = execute_and_update(
        "query_sum", {"attr": "amount", "public_filter": {"id_no": "ID-01"}},
        router, ctx, store, belief, id_map,
    )
    assert r_single == {"status": "DENIED", "code": "POLICY_DENIED"}
    assert router.ledger.total_spent() == 0

    r_s1 = execute_and_update("query_sum", {"attr": "amount"}, router, ctx, store, belief, id_map)
    r_s2 = execute_and_update("query_sum", {"attr": "amount", "public_filter": {"dept": "A"}}, router, ctx, store, belief, id_map)
    assert r_s1["status"] == "OK"
    assert r_s2 == {"status": "DENIED", "code": "BUDGET_EXCEEDED"}

    router2, ctx2, store2, id_map2, _ = build_router_and_store(snap, budget=10, weights=policy.weights)
    belief2 = BeliefState([it.private_values["amount"] for it in store2.items], 0.0, 1100.0)
    assert execute_and_update("query_filter", {"attr": "amount", "op": ">", "value": 500.0}, router2, ctx2, store2, belief2, id_map2)["status"] == "OK"
    assert execute_and_update("query_filter", {"attr": "amount", "op": ">", "value": 800.0}, router2, ctx2, store2, belief2, id_map2)["status"] == "OK"
    assert execute_and_update("query_filter", {"attr": "amount", "op": ">", "value": 200.0}, router2, ctx2, store2, belief2, id_map2) == {"status": "DENIED", "code": "BUDGET_EXCEEDED"}


def test_prop1_decay_and_synthetic_snapshots() -> None:
    """Verify Proposition 1 ratio decays with N and synthetic generator produces positive unique values."""
    assert prop1_two_filter_ratio(10) > prop1_two_filter_ratio(30) > prop1_two_filter_ratio(100) > prop1_two_filter_ratio(500)
    snaps = generate_synthetic_snapshots(sizes=(10, 30), regimes=("wide_gap", "tight_gap"), n_per_cell=1)
    assert len(snaps) == 4
    for s in snaps:
        vals = [float(r["private"]["amount"]) for r in s.records]
        assert len(vals) == len(set(vals))
        assert all(v > 0 for v in vals)
