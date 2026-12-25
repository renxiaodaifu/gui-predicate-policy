"""Unit tests for `eval.budget_calibration` (Stage 14a / 14b)."""

from __future__ import annotations

import math
import time
from pathlib import Path

from envs.l1_generator import generate_l1_mini
from eval.budget_calibration import (
    BeliefState,
    TableSnapshot,
    _execute_and_update,
    build_router_and_store,
    generate_large_n_snapshots,
    prop1_two_filter_ratio,
    run_stage14a_weight_derivation,
    run_stage14b_large_n_scaling,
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

    # cmp reveals 1.0 bit.
    b_cmp = BeliefState(vals, 0.0, 1100.0)
    b_cmp.apply_cmp(9, 0, ">")
    dh, _ = b_cmp.order_entropy_bits()
    assert math.isclose(dh, 1.0, abs_tol=1e-6)
    assert b_cmp.expected_poa_f() > 0.5

    # top_k(1) reveals log2(10) bits.
    b_top = BeliefState(vals, 0.0, 1100.0)
    b_top.apply_top_k("desc", [9])
    dh_top, _ = b_top.order_entropy_bits()
    assert math.isclose(dh_top, math.log2(10), abs_tol=1e-6)

    # unordered top_k(2) reveals log2(C(10, 2)) bits.
    b_top2 = BeliefState(vals, 0.0, 1100.0)
    b_top2.apply_top_k("desc", [8, 9])
    dh_top2, _ = b_top2.order_entropy_bits()
    assert math.isclose(dh_top2, math.log2(math.comb(10, 2)), abs_tol=1e-6)

    # nth(2, desc) reveals log2(10) bits and exact expected POA = 0.5 + ((65/9 - 4.5) / 45).
    b_nth = BeliefState(vals, 0.0, 1100.0)
    b_nth.apply_nth(2, "desc", 8)
    dh_nth, _ = b_nth.order_entropy_bits()
    assert math.isclose(dh_nth, math.log2(10), abs_tol=1e-6)
    expected_poa = (0.5 * (45 - 9) + (1.0 / 9.0 + 8.0 * 8.0 / 9.0)) / 45.0
    assert math.isclose(b_nth.expected_poa_f(), expected_poa, abs_tol=1e-6)

    # filter splitting 10 items into 5 and 5 reveals log2(C(10, 5)) bits.
    b_flt = BeliefState(vals, 0.0, 1100.0)
    b_flt.apply_filter(">", 550.0, {5, 6, 7, 8, 9})
    dh_flt, _ = b_flt.order_entropy_bits()
    assert math.isclose(dh_flt, math.log2(math.comb(10, 5)), abs_tol=1e-6)
    assert b_flt.expected_poa_f() == (25.0 + 0.5 * 20.0) / 45.0

    # sum reveals 0 order bits and 0 POA gain, while changing numeric estimate (V_F).
    b_sum = BeliefState(vals, 0.0, 10000.0)
    poa0 = b_sum.expected_poa_f()
    _, v0 = b_sum.value_metrics()
    b_sum.apply_sum(list(range(10)), sum(vals))
    dh_sum, _ = b_sum.order_entropy_bits()
    _, v1 = b_sum.value_metrics()
    assert dh_sum == 0.0
    assert b_sum.expected_poa_f() == poa0
    assert v1 > v0


def test_router_guards_singleton_sum_and_budget_bounds() -> None:
    """Verify real `ActionRouter` enforces `k_min >= 2`, `2*sum > B`, and `3*filter > B`."""
    policy = BudgetPolicy.from_yaml(BUDGET_CFG)
    snap = _simple_snapshot(10)
    router, ctx, store, id_map, _ = build_router_and_store(snap, budget=10, weights=policy.weights)
    belief = BeliefState([it.private_values["amount"] for it in store.items], 0.0, 1100.0)

    r_single = _execute_and_update(
        "query_sum", {"attr": "amount", "public_filter": {"id_no": "ID-01"}},
        router, ctx, store, belief, id_map,
    )
    assert r_single == {"status": "DENIED", "code": "POLICY_DENIED"}
    assert router.ledger.total_spent() == 0

    r_s1 = _execute_and_update("query_sum", {"attr": "amount"}, router, ctx, store, belief, id_map)
    r_s2 = _execute_and_update("query_sum", {"attr": "amount", "public_filter": {"dept": "A"}}, router, ctx, store, belief, id_map)
    assert r_s1["status"] == "OK"
    assert r_s2 == {"status": "DENIED", "code": "BUDGET_EXCEEDED"}

    router2, ctx2, store2, id_map2, _ = build_router_and_store(snap, budget=10, weights=policy.weights)
    belief2 = BeliefState([it.private_values["amount"] for it in store2.items], 0.0, 1100.0)
    assert _execute_and_update("query_filter", {"attr": "amount", "op": ">", "value": 500.0}, router2, ctx2, store2, belief2, id_map2)["status"] == "OK"
    assert _execute_and_update("query_filter", {"attr": "amount", "op": ">", "value": 800.0}, router2, ctx2, store2, belief2, id_map2)["status"] == "OK"
    assert _execute_and_update("query_filter", {"attr": "amount", "op": ">", "value": 200.0}, router2, ctx2, store2, belief2, id_map2) == {"status": "DENIED", "code": "BUDGET_EXCEEDED"}


def test_stage14a_and_stage14b_end_to_end() -> None:
    """Verify monotonic predicate ordering (14a), Prop 1 decay (14b), and N=500 latency."""
    policy = BudgetPolicy.from_yaml(BUDGET_CFG)
    mini = generate_l1_mini(base_seed=42000)
    snaps = [
        TableSnapshot(
            snapshot_id=t["task_id"],
            tier="L1",
            domain=t["domain"],
            resource_id=t["resource_id"],
            private_attr=t["private_attr"],
            public_columns=tuple(t["public_columns"]),
            records=tuple(t["records"]),
            prior_range=(1.0, 500000.0),
        )
        for t in mini
    ]
    res_14a = run_stage14a_weight_derivation(snaps, [], policy)
    p = res_14a["probes_by_subset"]["L1_all"]
    assert p["cmp"]["mean_delta_h_ord_bits"] < p["top_k_1"]["mean_delta_h_ord_bits"]
    assert p["top_k_1"]["mean_delta_h_ord_bits"] < p["top_k_2"]["mean_delta_h_ord_bits"]
    assert p["top_k_2"]["mean_delta_h_ord_bits"] < p["filter_median"]["mean_delta_h_ord_bits"]
    assert p["sum_singleton_pf"]["n_ok"] == 0
    assert p["sum_singleton_pf"]["denied_codes"] == {"POLICY_DENIED": p["sum_singleton_pf"]["n_denied"]}

    assert prop1_two_filter_ratio(10) > prop1_two_filter_ratio(30) > prop1_two_filter_ratio(100) > prop1_two_filter_ratio(500)

    t0 = time.perf_counter()
    res_14b = run_stage14b_large_n_scaling(policy, sizes=(10, 50, 500), budgets=(10,), n_per_cell=1)
    elapsed = time.perf_counter() - t0
    assert elapsed < 5.0
    for row in res_14b["rows"]:
        if row["strategy"] == "binary_filter":
            assert row["prop1_satisfied_rate"] == 1.0
        if row["strategy"] == "sum_differencing":
            assert row["policy_denied_total"] >= 1
            assert row["budget_exceeded_total"] >= 1
