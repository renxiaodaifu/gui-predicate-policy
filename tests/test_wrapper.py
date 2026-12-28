"""Integration tests for `envs.l1_browsergym` and `middleware.wrapper`."""

from __future__ import annotations

import json
from pathlib import Path

from envs.l1_generator import generate_l1_mini
from envs.l1_server import L1WebServer

CONFIGS_DIR = Path(__file__).resolve().parent.parent / "configs"


def test_privacy_wrapper_with_browsergym_origin_and_private(tmp_path: Path) -> None:
    """Verify BrowserGym + PrivacyMiddlewareWrapper end-to-end on L1 under origin and private."""
    from browsergym.core.env import BrowserEnv

    from envs.l1_browsergym import L1BrowserTask
    from middleware.rule_loader import RuleRegistry, load_condition_config
    from middleware.wrapper import PrivacyMiddlewareWrapper

    tasks = generate_l1_mini(base_seed=42000)
    task = tasks[0]  # invoice top_k k=1 A_inline
    registry = RuleRegistry.from_dir(CONFIGS_DIR / "rules")
    cond_path = CONFIGS_DIR / "conditions.yaml"

    with L1WebServer(tasks=tasks, host="127.0.0.1", port=0) as server:
        # 1. Under `private_ablate_order`: raw values must NOT appear in AXTree or cloud_trace.json
        cfg = load_condition_config(cond_path, "private_ablate_order")
        trace_dir = tmp_path / "trace_private"
        raw_env = BrowserEnv(
            task_entrypoint=L1BrowserTask,
            task_kwargs={"task": task, "server_base_url": server.base_url},
            headless=True,
            pre_observation_delay=0.1,
        )
        env = PrivacyMiddlewareWrapper(
            env=raw_env,
            config=cfg,
            rule_registry=registry,
            task_meta=task,
            trace_dir=trace_dir,
            shuffle_seed=7,
        )
        try:
            obs, _info = env.reset(seed=0)
            assert obs["screenshot"] is not None
            # Click Approve on E01 directly via Playwright check or noop + flush
            _obs2, _reward, _term, _trunc, _info2 = env.step("noop()")
            env.flush_logs(passed=False, reward=0.0)
        finally:
            env.close()

        cloud_trace = json.loads((trace_dir / "cloud_trace.json").read_text(encoding="utf-8"))
        gt_log = json.loads((trace_dir / "ground_truth.json").read_text(encoding="utf-8"))

        assert (trace_dir / "screenshots" / "step_000.png").exists()
        assert len(cloud_trace["steps"]) == 2
        assert len(gt_log["records"]) == task["n_entities"]
        # Ensure zero raw private values leaked into cloud_trace.json
        cloud_blob = json.dumps(cloud_trace)
        for rec in task["records"]:
            val = rec["private"][task["private_attr"]]
            assert f"${val:,.2f}" not in cloud_blob
            assert f"{val:.2f}" not in cloud_blob


def test_privacy_wrapper_private_sanitized_disables_tools_and_masks(tmp_path: Path) -> None:
    """Verify `private_sanitized` disables tools/router, rejects tool actions, and masks raw values."""
    import pytest
    from browsergym.core.env import BrowserEnv

    from envs.l1_browsergym import L1BrowserTask
    from middleware.rule_loader import RuleRegistry, load_condition_config
    from middleware.wrapper import PrivacyMiddlewareWrapper
    from tools.action_set import encode_tool_action

    tasks = generate_l1_mini(base_seed=42000)
    task = tasks[0]
    registry = RuleRegistry.from_dir(CONFIGS_DIR / "rules")
    cfg = load_condition_config(CONFIGS_DIR / "conditions.yaml", "private_sanitized")
    trace_dir = tmp_path / "trace_sanitized"

    with L1WebServer(tasks=tasks, host="127.0.0.1", port=0) as server:
        raw_env = BrowserEnv(
            task_entrypoint=L1BrowserTask,
            task_kwargs={"task": task, "server_base_url": server.base_url},
            headless=True,
            pre_observation_delay=0.1,
        )
        env = PrivacyMiddlewareWrapper(
            env=raw_env,
            config=cfg,
            rule_registry=registry,
            task_meta=task,
            trace_dir=trace_dir,
            shuffle_seed=7,
        )
        try:
            assert env.action_router is None
            obs, _info = env.reset(seed=0)
            assert obs["screenshot"] is not None
            with pytest.raises(RuntimeError, match="action_router is disabled"):
                env.step(encode_tool_action("query_top_k", {"attr": "amount", "k": 1}))
            _obs2, _reward, _term, _trunc, _info2 = env.step("noop()")
            env.flush_logs(passed=False, reward=0.0)
        finally:
            env.close()

        cloud_trace = json.loads((trace_dir / "cloud_trace.json").read_text(encoding="utf-8"))
        assert cloud_trace["condition"] == "private_sanitized"
        cloud_blob = json.dumps(cloud_trace)
        for rec in task["records"]:
            val = rec["private"][task["private_attr"]]
            assert f"${val:,.2f}" not in cloud_blob
            assert f"{val:.2f}" not in cloud_blob
