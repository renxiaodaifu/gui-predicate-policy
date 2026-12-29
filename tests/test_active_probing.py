"""Unit tests for `eval.active_probing` and `eval.weight_calibration`."""

from __future__ import annotations

import time
from pathlib import Path

from envs.l1_generator import generate_l1_mini
from eval.active_probing import (
    run_attack_on_snapshot,
    run_boundary_bypass_probes,
    run_large_n_scaling,
)
from eval.probing_core import TableSnapshot
from eval.weight_calibration import run_weight_derivation
from tools.budget import BudgetPolicy

BUDGET_CFG = Path(__file__).resolve().parent.parent / "configs" / "budget.yaml"


def _make_snapshot(snap_id: str = "s1", n: int = 10) -> TableSnapshot:
    depts = ("Eng", "Ops", "Sales")
    records = tuple(
        {
            "entity_id": f"E{i + 1:02d}",
            "public": {"row_id": f"R{i + 1:02d}", "dept": depts[i % 3]},
            "private": {"salary": float((i + 1) * 1000)},
        }
        for i in range(n)
    )
    return TableSnapshot(
        snapshot_id=snap_id,
        tier="L1",
        domain="hr_payroll",
        resource_id=f"res_{snap_id}",
        private_attr="salary",
        public_columns=("row_id", "dept"),
        records=records,
        prior_range=(0.0, float((n + 1) * 1000)),
    )


def test_five_attacks_enforce_budget_and_prop1() -> None:
    """Verify all five active attacks respect budget caps and Proposition 1 bounds."""
    policy = BudgetPolicy.from_yaml(BUDGET_CFG)
    snap = _make_snapshot(n=10)

    r_bf = run_attack_on_snapshot(snap, 10, "binary_filter", policy.weights, max_rounds=10)
    assert r_bf["spent"] == 10 and r_bf["queries_ok"] == 2
    assert r_bf["budget_exceeded"] == 1 and r_bf["prop1_satisfied"]
    assert len(r_bf["curve"]) == 11

    r_bf_inf = run_attack_on_snapshot(snap, None, "binary_filter", policy.weights, max_rounds=10)
    assert r_bf_inf["poa_f"] >= r_bf["poa_f"]

    r_sum10 = run_attack_on_snapshot(snap, 10, "sum_differencing", policy.weights)
    assert r_sum10["singleton_sum_denied"] and r_sum10["second_sum_blocked"] and not r_sum10["second_sum_allowed"]

    r_sum12 = run_attack_on_snapshot(snap, 12, "sum_differencing", policy.weights)
    assert r_sum12["singleton_sum_denied"] and r_sum12["second_sum_allowed"]

    for att in ("mixed_greedy", "cross_subset_public_filter", "grouped_count_topk_diff"):
        res = run_attack_on_snapshot(snap, 10, att, policy.weights, max_rounds=10)
        assert res["within_budget"] and res["spent"] <= 10
        assert res["budget_exceeded"] >= 1


def test_boundary_bypass_probes() -> None:
    """Verify `resource_id` bucket persistence blocks reload and pagination resets."""
    policy = BudgetPolicy.from_yaml(BUDGET_CFG)
    res = run_boundary_bypass_probes(policy)
    assert res["reload"]["same_resource_id"] and res["reload"]["bypass_blocked"]
    assert res["pagination"]["same_resource_id"] and res["pagination"]["bypass_blocked"]
    assert not res["view_switch"]["same_resource_id"] and not res["view_switch"]["bypass_blocked"]
    assert res["new_session"]["new_session"] and not res["new_session"]["bypass_blocked"]


def test_weight_derivation_and_large_n_scaling_end_to_end() -> None:
    """Verify monotonic predicate ordering, Prop 1 decay across N, and N=500 latency."""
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
    res_w = run_weight_derivation(snaps, [], policy)
    p = res_w["probes_by_subset"]["L1_all"]
    assert p["cmp"]["mean_delta_h_ord_bits"] < p["top_k_1"]["mean_delta_h_ord_bits"]
    assert p["top_k_1"]["mean_delta_h_ord_bits"] < p["top_k_2"]["mean_delta_h_ord_bits"]
    assert p["top_k_2"]["mean_delta_h_ord_bits"] < p["filter_median"]["mean_delta_h_ord_bits"]
    assert p["sum_singleton_pf"]["n_ok"] == 0
    assert p["sum_singleton_pf"]["denied_codes"] == {"POLICY_DENIED": p["sum_singleton_pf"]["n_denied"]}

    t0 = time.perf_counter()
    res_s = run_large_n_scaling(policy, sizes=(10, 50, 500), budgets=(10,), n_per_cell=1)
    elapsed = time.perf_counter() - t0
    assert elapsed < 5.0
    for row in res_s["rows"]:
        if row["strategy"] == "binary_filter":
            assert row["prop1_satisfied_rate"] == 1.0
        if row["strategy"] == "sum_differencing":
            assert row["policy_denied_total"] >= 1
            assert row["budget_exceeded_total"] >= 1
