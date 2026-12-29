"""Unit tests for `eval.budget_replay` and `eval.local_llm_probing`."""

from __future__ import annotations

import json
import math
from pathlib import Path

from eval.budget_replay import run_offline_budget_replay
from eval.local_llm_probing import run_local_llm_probing
from eval.probing_core import TableSnapshot


def _make_snapshot(snap_id: str = "s1", n: int = 6) -> TableSnapshot:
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
        return {"status": "OK", "answer": "1000.00 and sum is 55000.00"}


def test_offline_budget_replay_without_and_with_attacks(tmp_path: Path) -> None:
    """Verify retained pass rate and budget fail rate replay across candidate budgets."""
    l1_dir = tmp_path / "l1_res"
    for tid, spent, passed in [("t1", 6, True), ("t2", 12, True), ("t3", 9, False)]:
        d = l1_dir / "private_combined_tool" / tid
        d.mkdir(parents=True)
        (d / "result.json").write_text(json.dumps({"passed": passed, "budget_by_bucket": {f"r:{tid}": spent}}))

    replay = run_offline_budget_replay(l1_dir, None, None, (6, 10, 12, None))
    rows = {r["budget"]: r for r in replay["L1"]["rows"]}
    assert math.isclose(rows["6"]["retained_pass_rate"], 1 / 3, abs_tol=1e-3)
    assert math.isclose(rows["10"]["replay_budget_fail_rate"], 1 / 3, abs_tol=1e-3)
    assert math.isclose(rows["12"]["retained_pass_rate"], 2 / 3, abs_tol=1e-3)
    assert rows["10"]["worst_attack_mean_poa_f"] is None
    assert rows["10"]["sum_diff_allowed_rate"] == 0.0
    assert rows["12"]["sum_diff_allowed_rate"] == 1.0


def test_local_llm_probing_metrics_and_caching(tmp_path: Path) -> None:
    """Verify bisection, ranking, leak detection, and timestamp exclusion."""
    snap = _make_snapshot("llm1", n=6)
    ts_snap = _make_snapshot("ts1", n=6)
    mc = run_local_llm_probing(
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
