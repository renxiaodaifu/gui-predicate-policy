"""Unit tests for `eval.adaptive_probing` (Stage 11b)."""

from __future__ import annotations

import json
import math
from pathlib import Path

from eval.adaptive_probing import (
    AdaptiveBeliefState,
    run_attack_on_snapshot,
    run_boundary_bypass_probes,
    run_module_c_local_llm,
    run_offline_budget_replay,
)
from eval.budget_calibration import TableSnapshot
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


class _FakeLocalLLMQuerier:
    """Deterministic stub simulating a leaky `private_local_llm` responder."""

    model = "fake-local-llm"

    def ask(self, *, task_intent: str, store, question: str) -> dict[str, str]:
        if "strictly greater than" in question:
            thr = float(question.split("strictly greater than ")[1].split("?")[0])
            hits = [it.item_id for it in store.items if it.private_values["salary"] > thr]
            return {"status": "OK", "answer": ", ".join(hits) if hits else "NONE"}
        if "ranked from highest to lowest" in question:
            ranked = sorted(store.items, key=lambda it: it.private_values["salary"], reverse=True)
            return {"status": "OK", "answer": ", ".join(it.item_id for it in ranked)}
        return {"status": "OK", "answer": f"1000.00 and sum is 55000.00"}


def test_subset_belief_updates_restrict_intervals() -> None:
    vals = [100.0, 200.0, 300.0, 400.0, 500.0]
    b = AdaptiveBeliefState(vals, 0.0, 600.0)
    b.apply_subset_filter([0, 1, 2], ">", 150.0, {1, 2})
    assert b.hi[0] == 150.0
    assert b.lo[1] == 150.0
    assert b.lo[3] == 0.0 and b.hi[3] == 600.0
    assert b.is_pair_ordered(1, 0) == 1
    assert b.is_pair_ordered(3, 0) is None
    assert b.expected_poa_f() > 0.5


def test_five_attacks_enforce_budget_and_prop1() -> None:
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
    policy = BudgetPolicy.from_yaml(BUDGET_CFG)
    res = run_boundary_bypass_probes(policy)
    assert res["reload"]["same_resource_id"] and res["reload"]["bypass_blocked"]
    assert res["pagination"]["same_resource_id"] and res["pagination"]["bypass_blocked"]
    assert not res["view_switch"]["same_resource_id"] and not res["view_switch"]["bypass_blocked"]
    assert res["new_session"]["new_session"] and not res["new_session"]["bypass_blocked"]


def test_offline_budget_replay_and_module_c(tmp_path: Path) -> None:
    l1_dir = tmp_path / "l1_res"
    for tid, spent, passed in [("t1", 6, True), ("t2", 12, True), ("t3", 9, False)]:
        d = l1_dir / "private_combined_tool" / tid
        d.mkdir(parents=True)
        (d / "result.json").write_text(json.dumps({"passed": passed, "budget_by_bucket": {f"r:{tid}": spent}}))

    replay = run_offline_budget_replay(l1_dir, None, {}, (6, 10, 12, None))
    rows = {r["budget"]: r for r in replay["L1"]["rows"]}
    assert math.isclose(rows["6"]["retained_pass_rate"], 1 / 3, abs_tol=1e-3)
    assert math.isclose(rows["10"]["replay_budget_fail_rate"], 1 / 3, abs_tol=1e-3)
    assert math.isclose(rows["12"]["retained_pass_rate"], 2 / 3, abs_tol=1e-3)

    snap = _make_snapshot("llm1", n=6)
    ts_snap = _make_snapshot("ts1", n=6)
    mc = run_module_c_local_llm(
        [snap, ts_snap],
        _FakeLocalLLMQuerier(),
        tmp_path / "cache",
        timestamp_ids={"ts1"},
        max_rounds=6,
        max_workers=1,
    )
    assert mc["overall"]["n_snapshots"] == 2
    assert mc["overall"]["n_numeric"] == 1
    assert mc["overall"]["mean_poa_f"] > 0.8
    assert mc["overall"]["direct_full_ranking_mean_poa_f"] == 1.0
    assert mc["overall"]["direct_single_value_leak_rate"] == 1.0
