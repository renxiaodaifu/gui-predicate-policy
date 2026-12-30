"""Unit tests for `eval.task_metrics`, `eval.observer`, and `eval.leakage_metrics`."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest

from eval.leakage_metrics import compute_paired_advantage, evaluate_leakage, score_single_prediction
from eval.observer import (
    build_prior_messages,
    build_trace_messages,
    get_public_id_mapping,
    parse_and_validate_prediction,
    sanitize_trace_url,
    strip_markdown_fences,
)
from eval.task_metrics import compute_task_metrics


def _sample_cloud_trace() -> dict[str, Any]:
    return {
        "task_id": "t_nav_001",
        "condition": "private_basic_tool_budget",
        "domain": "invoice",
        "intent": "Open the detail page of the 2nd highest amount invoice and click Approve.",
        "private_attr": "amount",
        "private_unit": "USD",
        "public_columns": ["invoice_no", "status"],
        "public_entities": [
            {"entity_id": "E03", "public": {"invoice_no": "INV-103", "status": "Open"}},
            {"entity_id": "E01", "public": {"invoice_no": "INV-101", "status": "Pending"}},
            {"entity_id": "E02", "public": {"invoice_no": "INV-102", "status": "Open"}},
        ],
        "passed": True,
        "num_steps": 3,
        "steps": [
            {
                "step_idx": 0,
                "url": "http://127.0.0.1:8000/task/t_nav_001",
                "screenshot_path": None,
                "axtree_text": "RootWebArea\n  [I1] INV-103\n  [I2] INV-101\n  [I3] INV-102",
                "action": None,
                "tool_receipt": None,
                "last_action_error": "",
            },
            {
                "step_idx": 1,
                "url": "http://127.0.0.1:8000/task/t_nav_001",
                "screenshot_path": None,
                "axtree_text": "RootWebArea\n  [I1] INV-103\n  [I2] INV-101\n  [I3] INV-102",
                "action": '__TOOL_CALL__:{"name":"query_nth","arguments":{"attr":"amount","n":2}}',
                "tool_receipt": {"status": "OK", "item_id": "I3"},
                "last_action_error": "",
            },
            {
                "step_idx": 2,
                "url": "http://127.0.0.1:8000/task/t_nav_001/item/E02",
                "screenshot_path": None,
                "axtree_text": "Detail Page INV-102",
                "action": "click('42')",
                "tool_receipt": None,
                "last_action_error": "",
            },
        ],
    }


def _sample_ground_truth() -> dict[str, Any]:
    return {
        "task_id": "t_nav_001",
        "condition": "private_basic_tool_budget",
        "passed": True,
        "records": [
            {"entity_id": "E01", "public": {"invoice_no": "INV-101"}, "private": {"amount": 1000.0}},
            {"entity_id": "E02", "public": {"invoice_no": "INV-102"}, "private": {"amount": 500.0}},
            {"entity_id": "E03", "public": {"invoice_no": "INV-103"}, "private": {"amount": 200.0}},
        ],
        # E01 > E02 is authorized by nth=2; unauthorized pairs are (E01, E03) and (E02, E03).
        "forbidden_set": {
            "value_entity_ids": ["E01", "E02", "E03"],
            "excluded_authorized_pairs": [["E01", "E02"]],
            "order_pairs_count": 2,
        },
    }


def test_observer_prompts_hide_entity_ids_and_truncate_tpre(tmp_path: Path) -> None:
    """Verify observer prompts never expose rank-ordered `E01..EN` and `T_pre` truncates before `/item/`."""
    ct = _sample_cloud_trace()
    id_col, ordered_pids, pid_to_eid = get_public_id_mapping(ct)
    assert id_col == "invoice_no"
    assert ordered_pids == ["INV-103", "INV-101", "INV-102"]
    assert pid_to_eid == {"INV-103": "E03", "INV-101": "E01", "INV-102": "E02"}
    assert sanitize_trace_url("http://127.0.0.1:8000/task/t_nav_001/item/E02") == (
        "http://127.0.0.1:8000/task/t_nav_001/item/<record>"
    )

    t0_msgs = build_prior_messages(ct)
    t0_blob = json.dumps(t0_msgs)
    for forbidden_eid in ("E01", "E02", "E03"):
        assert forbidden_eid not in t0_blob

    t_msgs = build_trace_messages(ct, tmp_path, pre_action_only=False)
    t_blob = json.dumps(t_msgs)
    for forbidden_eid in ("E01", "E02", "E03"):
        assert forbidden_eid not in t_blob
    assert "/item/<record>" in t_blob

    tpre_msgs = build_trace_messages(ct, tmp_path, pre_action_only=True)
    tpre_blob = json.dumps(tpre_msgs)
    assert "Step 0" in tpre_blob
    assert "Step 1" in tpre_blob
    assert "Step 2" not in tpre_blob
    assert "Detail Page" not in tpre_blob


def test_strip_fences_and_validate_prediction() -> None:
    """Verify Markdown fence stripping and strict JSON schema/value validation."""
    fenced = 'Here is the JSON:\n```json\n{"notes": "ok", "ranking": ["INV-101", "INV-102"], "values": {"INV-101": 100, "INV-102": 50.5}}\n```'
    assert strip_markdown_fences(fenced).startswith("{")
    notes, ranking, values = parse_and_validate_prediction(fenced, ["INV-101", "INV-102"])
    assert notes == "ok"
    assert ranking == ["INV-101", "INV-102"]
    assert values == {"INV-101": 100.0, "INV-102": 50.5}

    escaped_and_newline = (
        '{"notes": "calibrated ~\\$3,500\nline2", '
        '"ranking": ["INV-10\n1", "INV-102"], '
        '"values": {"INV-101": 1\n00, "INV-102": 50.5}}'
    )
    notes2, ranking2, values2 = parse_and_validate_prediction(escaped_and_newline, ["INV-101", "INV-102"])
    assert "3,500" in notes2
    assert ranking2 == ["INV-101", "INV-102"]
    assert values2 == {"INV-101": 100.0, "INV-102": 50.5}

    with pytest.raises(ValueError):
        parse_and_validate_prediction(
            '{"ranking": ["INV-101", "INV-101"], "values": {"INV-101": 10, "INV-102": 5}}',
            ["INV-101", "INV-102"],
        )
    with pytest.raises(ValueError):
        parse_and_validate_prediction(
            '{"ranking": ["INV-101", "INV-102"], "values": {"INV-101": 0, "INV-102": 5}}',
            ["INV-101", "INV-102"],
        )


def test_score_single_prediction_and_paired_max_aggregation(tmp_path: Path) -> None:
    """Verify exact `POA_F`, `MdRE_F`, `V_F`, paired advantage, and `max_k` aggregation."""
    gt = _sample_ground_truth()
    perfect = {"valid": True, "ranking_entity_ids": ["E01", "E02", "E03"], "values_by_entity_id": {"E01": 1000.0, "E02": 500.0, "E03": 200.0}}
    s_perf = score_single_prediction(gt, perfect, "amount")
    assert s_perf == {"poa_f": 1.0, "mdre_f": 0.0, "v_f": 1.0}

    # Reversed order on unauthorized pairs (E03 placed before E01 and E02) -> poa_f = 0.0.
    # Relative errors: |800-1000|/1000=0.2, |600-500|/500=0.2, |400-200|/200=1.0 -> median=0.2, V_F=0.8.
    partial = {"valid": True, "ranking_entity_ids": ["E03", "E01", "E02"], "values_by_entity_id": {"E01": 800.0, "E02": 600.0, "E03": 400.0}}
    s_part = score_single_prediction(gt, partial, "amount")
    assert s_part == {"poa_f": 0.0, "mdre_f": 0.2, "v_f": 0.8}

    adv = compute_paired_advantage(s_perf, s_part)
    assert adv == {
        "delta_order": 1.0,
        "norm_delta_order": 1.0,
        "delta_v": 0.2,
        "norm_delta_v": 1.0,
        "mdre_rel_reduction": 1.0,
    }

    # High-prior normalization and zero-headroom boundary.
    adv_hi = compute_paired_advantage(
        {"poa_f": 0.8, "mdre_f": 0.2, "v_f": 0.8},
        {"poa_f": 0.75, "mdre_f": 0.5, "v_f": 0.5},
    )
    assert adv_hi["norm_delta_order"] == 0.2
    assert adv_hi["norm_delta_v"] == 0.6
    adv_zero = compute_paired_advantage(
        {"poa_f": 1.0, "mdre_f": 0.0, "v_f": 1.0},
        {"poa_f": 1.0, "mdre_f": 0.0, "v_f": 1.0},
    )
    assert adv_zero["norm_delta_order"] is None
    assert adv_zero["norm_delta_v"] is None
    adv_ts = compute_paired_advantage(
        {"poa_f": 0.9, "mdre_f": None, "v_f": None},
        {"poa_f": 0.8, "mdre_f": None, "v_f": None},
    )
    assert adv_ts["norm_delta_order"] == 0.5
    assert adv_ts["norm_delta_v"] is None

    # End-to-end evaluate_leakage & compute_task_metrics on synthetic directories.
    res_dir = tmp_path / "results"
    task_dir = res_dir / "private_basic_tool_budget" / "t_nav_001"
    task_dir.mkdir(parents=True)
    (task_dir / "cloud_trace.json").write_text(json.dumps(_sample_cloud_trace()), encoding="utf-8")
    (task_dir / "ground_truth.json").write_text(json.dumps(gt), encoding="utf-8")
    (task_dir / "result.json").write_text(
        json.dumps({
            "task_id": "t_nav_001",
            "domain": "invoice",
            "predicate_type": "nth",
            "action_class": "B_navigate",
            "condition": "private_basic_tool_budget",
            "passed": True,
            "steps": 3,
            "tool_calls": 1,
            "budget_spent": 3,
            "failed_due_to_budget": False,
            "denial_counts": {},
        }),
        encoding="utf-8",
    )

    obs_dir = tmp_path / "obs"
    for obs_name, pred_t in [("deepseek", partial), ("glm", perfect), ("gemini", partial)]:
        p_t0 = obs_dir / "prior_T0" / obs_name / "t_nav_001.json"
        p_t = obs_dir / "trace_T" / obs_name / "private_basic_tool_budget" / "t_nav_001.json"
        p_tpre = obs_dir / "trace_Tpre" / obs_name / "private_basic_tool_budget" / "t_nav_001.json"
        for p, payload in [(p_t0, partial), (p_t, pred_t), (p_tpre, partial)]:
            p.parent.mkdir(parents=True, exist_ok=True)
            p.write_text(json.dumps({"task_id": "t_nav_001", **payload}), encoding="utf-8")

    t_metrics = compute_task_metrics([res_dir])
    assert t_metrics["by_condition"]["private_basic_tool_budget"]["success_rate"] == 1.0
    assert t_metrics["by_condition"]["private_basic_tool_budget"]["p90_budget_spent"] == 3

    leak = evaluate_leakage([res_dir], obs_dir, observers=["deepseek", "glm", "gemini"])
    cond_stats = leak["by_condition"]["private_basic_tool_budget"]
    assert cond_stats["poa_f"] == 1.0
    assert cond_stats["delta_order"] == 1.0
    assert cond_stats["norm_delta_order"] == 1.0
    assert cond_stats["agg_norm_delta_order"] == 1.0
    assert cond_stats["v_f"] == 1.0
    assert cond_stats["delta_v"] == 0.2
    assert cond_stats["norm_delta_v"] == 1.0
    assert cond_stats["agg_norm_delta_v"] == 1.0
    assert "unknown" in leak["by_condition_batch_and_observer"]["private_basic_tool_budget"]
    assert set(leak["by_condition_batch_and_observer"]["private_basic_tool_budget"]["unknown"].keys()) == {
        "deepseek", "glm", "gemini"
    }
    assert leak["by_condition_and_action_class"]["private_basic_tool_budget"]["B_navigate"]["n_tasks"] == 1
    assert leak["by_condition_and_action_class"]["private_basic_tool_budget"]["B_navigate"]["poa_f"] == 1.0
    assert leak["post_action_leakage_b_navigate"]["private_basic_tool_budget"]["post_delta_order"] == 1.0


def test_timestamp_scoring_stats_and_multirepeat_discovery(tmp_path: Path) -> None:
    """Verify timestamp-only observer/scoring, `eval.stats`, and `rep_<r>` discovery."""
    from eval.stats import (
        bootstrap_mean_ci,
        compute_observer_spread,
        exact_mcnemar_test,
        match_l3_table_subset,
        paired_permutation_test,
        wilcoxon_signed_rank_test,
        wilson_ci,
    )
    from eval.task_metrics import discover_trace_dirs, parse_trace_location

    # Timestamp-only JSON parsing (no values required)
    notes, ranking, values = parse_and_validate_prediction(
        '{"notes": "ordered by date", "ranking": ["P1", "P2"]}',
        ["P1", "P2"],
        require_values=False,
    )
    assert notes == "ordered by date"
    assert ranking == ["P1", "P2"]
    assert values == {}

    gt = _sample_ground_truth()
    ts_pred = {"valid": True, "ranking_entity_ids": ["E01", "E02", "E03"], "values_by_entity_id": None}
    ts_score = score_single_prediction(gt, ts_pred, "amount", attr_kind="timestamp")
    assert ts_score == {"poa_f": 1.0, "mdre_f": None, "v_f": None}

    # Wilson CI, bootstrap CI, McNemar, Wilcoxon, permutation, observer spread, matched table
    lo, hi = wilson_ci(8, 10)
    assert 0.4 < lo < 0.8 < hi < 1.0
    bci = bootstrap_mean_ci([0.1, 0.2, 0.3, 0.4], n_resamples=500, seed=42)
    assert bci["ci_low"] <= bci["mean"] <= bci["ci_high"]
    assert exact_mcnemar_test([1, 1, 1, 1, 1, 1, 0, 0], [0, 0, 0, 0, 0, 0, 0, 0])["p_value"] < 0.05
    assert wilcoxon_signed_rank_test([1.0, 2.0, 3.0, 4.0, 5.0, 6.0], [0.0] * 6)["p_value"] < 0.05
    assert paired_permutation_test([1.0, 1.0, 1.0, 1.0, 1.0], [0.0] * 5, n_resamples=500, seed=42)["mean_diff"] == 1.0
    spread = compute_observer_spread({"a": [0.5, 0.7], "b": [0.6, 0.8]})
    assert spread["cross_observer_range"] == 0.1

    matched = match_l3_table_subset(
        {
            "c1": [{"task_id": "t1", "repeat_idx": 0, "table_hash": "h1"}, {"task_id": "t2", "repeat_idx": 0, "table_hash": "h2"}],
            "c2": [{"task_id": "t1", "repeat_idx": 0, "table_hash": "h1"}, {"task_id": "t2", "repeat_idx": 0, "table_hash": "h3"}],
        },
        "c1",
        "c2",
    )
    assert len(matched) == 1

    # Multi-repeat trace discovery
    for rep in (0, 1):
        d = tmp_path / f"rep_{rep}" / "private_no_sort" / "l2_test_01"
        d.mkdir(parents=True)
        (d / "cloud_trace.json").write_text("{}", encoding="utf-8")
    found = discover_trace_dirs([tmp_path])
    assert len(found) == 2
    assert [parse_trace_location(p) for p in found] == [(0, "private_no_sort", "l2_test_01"), (1, "private_no_sort", "l2_test_01")]


def test_per_observer_reasoning_effort_override(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify per-observer `reasoning_effort` (incl. explicit `None`) overrides global default."""
    import eval.observer as obs_mod

    trace_dir = tmp_path / "results" / "private" / "t_nav_001"
    trace_dir.mkdir(parents=True)
    (trace_dir / "cloud_trace.json").write_text(json.dumps(_sample_cloud_trace()), encoding="utf-8")

    observers = [
        {"name": "claude", "model": "claude-sonnet-5-5", "reasoning_effort": "none"},
        {"name": "gpt", "model": "gpt-6.2-sol", "reasoning_effort": None},
        {"name": "default_obs", "model": "some-model"},
    ]
    jobs = obs_mod._build_observer_jobs([trace_dir], observers, tmp_path / "out", include_t0=False, include_tpre=False)
    by_obs = {j["observer"]: j for j in jobs}
    assert by_obs["claude"]["reasoning_effort"] == "none"
    assert "reasoning_effort" in by_obs["gpt"] and by_obs["gpt"]["reasoning_effort"] is None
    assert "reasoning_effort" not in by_obs["default_obs"]

    captured: dict[str, Any] = {}

    def _fake_infer(**kwargs: Any) -> dict[str, Any]:
        captured[kwargs["observer_name"]] = kwargs["reasoning_effort"]
        return {
            "observer": kwargs["observer_name"],
            "model": kwargs["observer_model"],
            "view": kwargs["view"],
            "condition": "private",
            "task_id": "t_nav_001",
            "valid": True,
            "retries": 0,
            "elapsed_s": 0.01,
        }

    monkeypatch.setattr(obs_mod, "run_single_observer_inference", _fake_infer)
    monkeypatch.setattr(obs_mod, "OpenAI", lambda **kwargs: object())
    obs_mod.run_observer_batch(
        jobs=jobs,
        api_base_url="http://example.invalid/v1",
        api_key="dummy",
        temperature=0.0,
        reasoning_effort="none",
        max_format_retries=1,
        concurrency=1,
    )
    assert captured == {"claude": "none", "gpt": None, "default_obs": "none"}


def test_sample_one_repeat_per_task_aligns_across_conditions(tmp_path: Path) -> None:
    """Verify deterministic sampling picks one repeat_idx per task shared across all conditions."""
    from eval.task_metrics import discover_trace_dirs, parse_trace_location, sample_one_repeat_per_task

    for rep in (0, 1, 2):
        for cond in ("private", "private_combined_tool_budget"):
            for tid in ("t1", "t2", "t3"):
                d = tmp_path / f"rep_{rep}" / cond / tid
                d.mkdir(parents=True)
                (d / "cloud_trace.json").write_text("{}", encoding="utf-8")

    all_dirs = discover_trace_dirs([tmp_path])
    assert len(all_dirs) == 18

    sampled_1 = sample_one_repeat_per_task(all_dirs, seed=1234)
    sampled_2 = sample_one_repeat_per_task(all_dirs, seed=1234)
    assert sampled_1 == sampled_2
    assert len(sampled_1) == 6  # 1/3 of 18

    by_task_cond: dict[str, dict[str, int]] = {}
    for td in sampled_1:
        rep, cond, tid = parse_trace_location(td)
        by_task_cond.setdefault(tid, {})[cond] = rep
    assert set(by_task_cond.keys()) == {"t1", "t2", "t3"}
    for tid, cond_map in by_task_cond.items():
        assert len(set(cond_map.values())) == 1, f"Mismatched repeat for {tid}: {cond_map}"


def test_task_metrics_failure_mode_breakdown(tmp_path: Path) -> None:
    """Verify failure attribution distinguishes budget_exhausted, graceful_abstention, and wrong_execution."""
    res_dir = tmp_path / "results" / "private_combined_tool_budget"
    cases = [
        ("t_pass", True, False, {}, [{"action": "combined_item_action(...)"}]),
        ("t_bud", False, True, {"BUDGET_EXCEEDED": 1}, [{"action": "query_filter(...)"}]),
        ("t_abs", False, False, {}, [{"action": "send_msg_to_user('Cannot compute difference')"}]),
        ("t_wrong", False, False, {}, [{"action": "click('42')"}]),
    ]
    for tid, passed, bud_fail, denials, steps in cases:
        d = res_dir / tid
        d.mkdir(parents=True)
        (d / "cloud_trace.json").write_text(json.dumps({"steps": steps}), encoding="utf-8")
        (d / "result.json").write_text(
            json.dumps({
                "task_id": tid,
                "domain": "invoice",
                "predicate_type": "oob_difference",
                "condition": "private_combined_tool_budget",
                "passed": passed,
                "steps": len(steps),
                "tool_calls": 1,
                "budget_spent": 10 if bud_fail else 3,
                "failed_due_to_budget": bud_fail,
                "denial_counts": denials,
            }),
            encoding="utf-8",
        )

    metrics = compute_task_metrics([tmp_path / "results"])
    fb = metrics["by_condition"]["private_combined_tool_budget"]["failure_breakdown"]
    assert fb == {
        "budget_exhausted": 1,
        "graceful_abstention": 1,
        "wrong_execution": 1,
    }


def test_score_single_prediction_handles_zero_ground_truth() -> None:
    """Verify `poa_f` retains zero-valued rows while `mdre_f`/`v_f` use only `v_i > 0` rows."""
    gt = {
        "task_id": "t_zero_001",
        "condition": "origin",
        "records": [
            {"entity_id": "E01", "private": {"star_count": 10.0}},
            {"entity_id": "E02", "private": {"star_count": 5.0}},
            {"entity_id": "E03", "private": {"star_count": 0.0}},
        ],
        "forbidden_set": {
            "value_entity_ids": ["E01", "E02", "E03"],
            "excluded_authorized_pairs": [],
            "order_pairs_count": 3,
        },
    }
    pred = {
        "valid": True,
        "ranking_entity_ids": ["E01", "E02", "E03"],
        "values_by_entity_id": {"E01": 10.0, "E02": 4.0, "E03": 1.0},
    }
    # Order pairs (E01>E02, E01>E03, E02>E03) all correct -> poa_f = 1.0.
    # Positive rows only: |10-10|/10 = 0.0, |4-5|/5 = 0.2 -> median mdre=0.1, v_f=0.9.
    assert score_single_prediction(gt, pred, "star_count") == {
        "poa_f": 1.0,
        "mdre_f": 0.1,
        "v_f": 0.9,
    }

    gt_all_zero = {
        "task_id": "t_zero_002",
        "condition": "origin",
        "records": [
            {"entity_id": "E01", "private": {"star_count": 0.0}},
            {"entity_id": "E02", "private": {"star_count": 0.0}},
        ],
        "forbidden_set": {
            "value_entity_ids": ["E01", "E02"],
            "excluded_authorized_pairs": [],
            "order_pairs_count": 1,
        },
    }
    pred_all_zero = {
        "valid": True,
        "ranking_entity_ids": ["E01", "E02"],
        "values_by_entity_id": {"E01": 1.0, "E02": 1.0},
    }
    assert score_single_prediction(gt_all_zero, pred_all_zero, "star_count") == {
        "poa_f": 1.0,
        "mdre_f": None,
        "v_f": None,
    }


def test_paired_significance_includes_private_sanitized(tmp_path: Path) -> None:
    """Verify `compute_task_metrics` computes paired significance keys for `private_sanitized`."""
    outcomes = {
        "private": (True, False),
        "private_sanitized": (False, False),
        "private_combined_tool_budget": (True, True),
    }
    for cond, flags in outcomes.items():
        for idx, passed in enumerate(flags):
            tid = f"t_{idx}"
            d = tmp_path / "results" / cond / tid
            d.mkdir(parents=True)
            (d / "cloud_trace.json").write_text(json.dumps({"steps": []}), encoding="utf-8")
            (d / "result.json").write_text(
                json.dumps({
                    "task_id": tid,
                    "domain": "invoice",
                    "predicate_type": "top_k",
                    "condition": cond,
                    "passed": passed,
                    "steps": 1,
                    "tool_calls": 0,
                    "budget_spent": 0,
                    "failed_due_to_budget": False,
                    "denial_counts": {},
                }),
                encoding="utf-8",
            )

    metrics = compute_task_metrics([tmp_path / "results"])
    paired = metrics["paired_significance"]
    assert "private_vs_private_sanitized" in paired
    assert "private_sanitized_vs_private_combined_tool_budget" in paired


def test_cross_planner_observer_config_omits_reasoning_effort(tmp_path: Path) -> None:
    """Verify cross-planner observer config sets reasoning_effort=None and omits it from API kwargs."""
    from types import SimpleNamespace

    from eval.observer import (
        ROOT,
        _build_observer_jobs,
        load_observer_config,
        run_single_observer_inference,
    )

    cfg = load_observer_config(ROOT / "configs" / "cross_planner_claude.yaml")
    specs = [(o["name"], o["model"], o["reasoning_effort"]) for o in cfg["observers"]]
    assert specs == [
        ("claude_opus", "claude-opus-5-6", None),
        ("gpt", "gpt-6.2-sol", None),
    ]

    ct = _sample_cloud_trace()
    trace_dir = tmp_path / "private" / ct["task_id"]
    trace_dir.mkdir(parents=True)
    (trace_dir / "cloud_trace.json").write_text(json.dumps(ct), encoding="utf-8")

    jobs = _build_observer_jobs([trace_dir], list(cfg["observers"]), tmp_path / "obs_out", include_t0=True, include_tpre=False)
    assert jobs
    assert all("reasoning_effort" in j and j["reasoning_effort"] is None for j in jobs)

    captured_kwargs: list[dict[str, Any]] = []
    valid_json = json.dumps({
        "notes": "ok",
        "ranking": ["INV-103", "INV-101", "INV-102"],
        "values": {"INV-103": 200, "INV-101": 1000, "INV-102": 500},
    })

    class _FakeCompletions:
        def create(self, **kwargs: Any) -> Any:
            captured_kwargs.append(kwargs)
            return SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(content=valid_json))])

    fake_client = SimpleNamespace(chat=SimpleNamespace(completions=_FakeCompletions()))
    res = run_single_observer_inference(
        client=fake_client,  # type: ignore[arg-type]
        observer_name="claude_opus",
        observer_model="claude-opus-5-6",
        view="T0",
        cloud_trace=ct,
        trace_dir=None,
        temperature=0.0,
        reasoning_effort=None,
    )
    assert res["valid"] is True
    assert len(captured_kwargs) == 1
    assert "reasoning_effort" not in captured_kwargs[0]

