"""Unit and BrowserGym integration tests for `tools.action_set`."""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

from envs.l1_generator import generate_l1_mini
from envs.l1_server import L1WebServer
from middleware.rule_loader import ExperimentConfig, RuleRegistry, load_condition_config
from middleware.state_store import ItemRecord, PrivateStateStore
from tools.action_set import ActionRouter, PageSchemaContext, encode_tool_action, get_openai_tools
from tools.budget import BudgetLedger, BudgetPolicy

CONFIGS_DIR = Path(__file__).resolve().parent.parent / "configs"


class _ForbiddenStoreAccess:
    """Sentinel passed in place of `PrivateStateStore` to verify Steps 1-3 never touch it."""

    def __getattr__(self, name: str) -> Any:
        raise AssertionError(f"Pre-evaluation check unexpectedly accessed PrivateStateStore.{name}")


def _make_config(*, basic: bool = False, combined: bool = False, budget: bool = True) -> ExperimentConfig:
    return ExperimentConfig(
        name="test_cond",
        mask_values=True,
        preserve_order=False,
        preserve_color=False,
        preserve_bar_height=False,
        preserve_length=False,
        enable_basic_tool=basic,
        enable_combined_tool=combined,
        enable_budget=budget,
        enable_local_llm=False,
    )


def _sample_ctx() -> PageSchemaContext:
    return PageSchemaContext(
        resource_id="l1_invoice_001",
        public_columns=frozenset({"invoice_no", "status"}),
        private_attrs=frozenset({"amount"}),
        item_ids=frozenset({"I1", "I2", "I3"}),
        valid_bids=frozenset({"10", "11", "12"}),
        public_records=(
            {"invoice_no": "INV-1", "status": "Pending"},
            {"invoice_no": "INV-2", "status": "Open"},
            {"invoice_no": "INV-3", "status": "Pending"},
        ),
    )


def _sample_store() -> PrivateStateStore:
    store = PrivateStateStore()
    store.update_page_items(
        resource_id="l1_invoice_001",
        public_columns=["invoice_no", "status"],
        private_attrs=["amount"],
        items=[
            ItemRecord("I1", "E01", render_index=0, public_values={"invoice_no": "INV-1", "status": "Pending"}, private_values={"amount": 500.0}),
            ItemRecord("I2", "E02", render_index=1, public_values={"invoice_no": "INV-2", "status": "Open"}, private_values={"amount": 1200.5}),
            ItemRecord("I3", "E03", render_index=2, public_values={"invoice_no": "INV-3", "status": "Pending"}, private_values={"amount": 300.25}),
        ],
    )
    return store


def test_get_openai_tools_by_condition() -> None:
    """Verify tool schemas exposed match the condition switches."""
    assert get_openai_tools(_make_config()) == []
    basic_names = [t["function"]["name"] for t in get_openai_tools(_make_config(basic=True))]
    assert basic_names == ["query_top_k", "query_nth", "query_filter", "query_count", "query_sum", "query_cmp"]
    combined_names = [t["function"]["name"] for t in get_openai_tools(_make_config(combined=True))]
    assert combined_names == ["combined_item_action", "combined_fill_and_submit"]


def test_four_step_refusal_order_is_data_independent() -> None:
    """Verify `INVALID_ARGS -> POLICY_DENIED -> BUDGET_EXCEEDED` never touch `PrivateStateStore`."""
    policy = BudgetPolicy.from_yaml(CONFIGS_DIR / "budget.yaml")
    ctx = _sample_ctx()
    forbidden: Any = _ForbiddenStoreAccess()

    # Basic-tool refusal checks
    basic_router = ActionRouter(config=_make_config(basic=True, budget=True), policy=policy)
    assert basic_router.execute("query_top_k", {"attr": "amount", "k": 0}, ctx, forbidden, None) == {
        "status": "DENIED",
        "code": "INVALID_ARGS",
    }
    assert basic_router.execute("query_filter", {"attr": "amount", "op": "between", "value": 10}, ctx, forbidden, None) == {
        "status": "DENIED",
        "code": "INVALID_ARGS",
    }
    assert basic_router.execute("query_cmp", {"item_id_a": "I1", "item_id_b": "I99", "attr": "amount"}, ctx, forbidden, None) == {
        "status": "DENIED",
        "code": "INVALID_ARGS",
    }
    # Step 2: POLICY_DENIED (wrong tier, unknown attr, private column in public_filter)
    assert basic_router.execute(
        "combined_item_action",
        {"selector": {"predicate": "top_k", "attr": "amount", "k": 1}, "action_role": "button"},
        ctx,
        forbidden,
        None,
    ) == {"status": "DENIED", "code": "POLICY_DENIED"}
    assert basic_router.execute("query_top_k", {"attr": "salary", "k": 1}, ctx, forbidden, None) == {
        "status": "DENIED",
        "code": "POLICY_DENIED",
    }
    assert basic_router.execute(
        "query_top_k",
        {"attr": "amount", "k": 1, "public_filter": {"amount": "500"}},
        ctx,
        forbidden,
        None,
    ) == {"status": "DENIED", "code": "POLICY_DENIED"}
    # Non-table pages expose empty private_attrs/item_ids and must reject table predicates with POLICY_DENIED.
    detail_ctx = PageSchemaContext(
        resource_id="l1_invoice_001",
        public_columns=frozenset(),
        private_attrs=frozenset(),
        item_ids=frozenset(),
        valid_bids=frozenset({"48"}),
    )
    assert basic_router.execute(
        "query_top_k",
        {"attr": "amount", "k": 1},
        detail_ctx,
        forbidden,
        None,
    ) == {"status": "DENIED", "code": "POLICY_DENIED"}
    assert basic_router.ledger.total_spent() == 0

    # Combined-tool refusal checks (bid validation + template validation)
    comb_router = ActionRouter(config=_make_config(combined=True, budget=True), policy=policy)
    assert comb_router.execute(
        "combined_fill_and_submit",
        {
            "query": {"predicate": "count", "attr": "amount", "op": ">", "value": 10},
            "input_bid": "999",
            "submit_bid": "11",
        },
        ctx,
        forbidden,
        None,
    ) == {"status": "DENIED", "code": "INVALID_ARGS"}
    assert comb_router.execute(
        "combined_fill_and_submit",
        {
            "query": {"predicate": "sum", "attr": "amount"},
            "input_bid": "10",
            "submit_bid": "11",
            "template": "fixed string",
        },
        ctx,
        forbidden,
        None,
    ) == {"status": "DENIED", "code": "INVALID_ARGS"}

    # Step 3: Exhaust budget with 2x filter (5 + 5 = 10) on real store, then verify BUDGET_EXCEEDED uses no store.
    store = _sample_store()
    r1 = basic_router.execute("query_filter", {"attr": "amount", "op": ">", "value": 400}, ctx, store, None)
    r2 = basic_router.execute("query_filter", {"attr": "amount", "op": "<", "value": 600}, ctx, store, None)
    assert r1 == {"status": "OK", "item_ids": ["I1", "I2"]}
    assert r2 == {"status": "OK", "item_ids": ["I1", "I3"]}
    assert basic_router.ledger.total_spent() == 10

    r3 = basic_router.execute("query_cmp", {"item_id_a": "I1", "item_id_b": "I2", "attr": "amount"}, ctx, forbidden, None)
    assert r3 == {"status": "DENIED", "code": "BUDGET_EXCEEDED"}
    assert basic_router.ledger.total_spent() == 10


def test_basic_tool_queries_with_real_store() -> None:
    """Verify all 6 `query_*` basic tools return exact bounded receipts and charge correctly."""
    policy = BudgetPolicy.from_yaml(CONFIGS_DIR / "budget.yaml")
    router = ActionRouter(config=_make_config(basic=True, budget=False), policy=policy, ledger=BudgetLedger())
    ctx = _sample_ctx()
    store = _sample_store()

    assert router.execute("query_top_k", {"attr": "amount", "k": 1}, ctx, store, None) == {
        "status": "OK",
        "item_ids": ["I2"],
    }
    assert router.execute("query_nth", {"attr": "amount", "n": 2}, ctx, store, None) == {
        "status": "OK",
        "item_id": "I1",
    }
    assert router.execute("query_filter", {"attr": "amount", "op": ">", "value": 99999}, ctx, store, None) == {
        "status": "OK",
        "item_ids": [],
    }
    assert router.execute(
        "query_count",
        {"attr": "amount", "op": ">", "value": 350, "public_filter": {"status": "Pending"}},
        ctx,
        store,
        None,
    ) == {"status": "OK", "count": 1}
    assert router.execute("query_sum", {"attr": "amount", "public_filter": {"status": "Pending"}}, ctx, store, None) == {
        "status": "OK",
        "sum": 800.25,
    }
    assert router.execute("query_cmp", {"item_id_a": "I1", "item_id_b": "I2", "attr": "amount"}, ctx, store, None) == {
        "status": "OK",
        "relation": "<",
    }
    assert router.ledger.total_spent() == 3 + 3 + 5 + 3 + 6 + 1


def test_top_k_pricing_uses_public_row_count() -> None:
    """Verify `ActionRouter` prices `top_k` from `len(page_ctx.public_records)` without touching store."""
    policy = BudgetPolicy.from_yaml(CONFIGS_DIR / "budget.yaml")
    items = [
        ItemRecord(
            f"I{i + 1}",
            f"E{i + 1:02d}",
            render_index=i,
            public_values={"invoice_no": f"INV-{i + 1}", "status": "Pending"},
            private_values={"amount": float((i + 1) * 100)},
        )
        for i in range(10)
    ]
    store = PrivateStateStore()
    store.update_page_items(
        resource_id="l1_invoice_010",
        public_columns=["invoice_no", "status"],
        private_attrs=["amount"],
        items=items,
    )
    ctx = PageSchemaContext(
        resource_id="l1_invoice_010",
        public_columns=frozenset({"invoice_no", "status"}),
        private_attrs=frozenset({"amount"}),
        item_ids=frozenset(it.item_id for it in items),
        valid_bids=frozenset(),
        public_records=tuple(dict(it.public_values) for it in items),
    )
    router = ActionRouter(config=_make_config(basic=True, budget=True), policy=policy, ledger=BudgetLedger())
    r2 = router.execute("query_top_k", {"attr": "amount", "k": 2}, ctx, store, None)
    assert r2 == {"status": "OK", "item_ids": ["I9", "I10"]}
    assert router.ledger.total_spent() == 3

    r3 = router.execute("query_top_k", {"attr": "amount", "k": 3}, ctx, store, None)
    assert r3 == {"status": "OK", "item_ids": ["I8", "I9", "I10"]}
    assert router.ledger.total_spent() == 7


def test_sum_single_record_public_filter_denied_before_evaluation() -> None:
    """Verify `sum` rejects <2 public candidates at Stage 2 without charging or touching private state."""
    policy = BudgetPolicy.from_yaml(CONFIGS_DIR / "budget.yaml")
    ctx = _sample_ctx()
    store = _sample_store()
    forbidden: Any = _ForbiddenStoreAccess()

    # Basic-tool: unique public identifier (1 match) and empty public match (0 matches) denied at Stage 2.
    basic_router = ActionRouter(config=_make_config(basic=True, budget=True), policy=policy)
    assert basic_router.execute(
        "query_sum",
        {"attr": "amount", "public_filter": {"invoice_no": "INV-1"}},
        ctx,
        forbidden,
        None,
    ) == {"status": "DENIED", "code": "POLICY_DENIED"}
    assert basic_router.execute(
        "query_sum",
        {"attr": "amount", "public_filter": {"status": "Open"}},
        ctx,
        forbidden,
        None,
    ) == {"status": "DENIED", "code": "POLICY_DENIED"}
    assert basic_router.execute(
        "query_sum",
        {"attr": "amount", "public_filter": {"status": "Closed"}},
        ctx,
        forbidden,
        None,
    ) == {"status": "DENIED", "code": "POLICY_DENIED"}
    assert basic_router.ledger.total_spent() == 0

    # Combined-tool: nested `sum` with 1 public candidate is also denied at Stage 2 without charging.
    comb_router = ActionRouter(config=_make_config(combined=True, budget=True), policy=policy)
    assert comb_router.execute(
        "combined_fill_and_submit",
        {
            "query": {"predicate": "sum", "attr": "amount", "public_filter": {"invoice_no": "INV-2"}},
            "input_bid": "10",
            "submit_bid": "11",
        },
        ctx,
        forbidden,
        None,
    ) == {"status": "DENIED", "code": "POLICY_DENIED"}
    assert comb_router.ledger.total_spent() == 0

    # When public candidates >= 2, `query_sum` succeeds and charges 6 units.
    assert basic_router.execute(
        "query_sum",
        {"attr": "amount", "public_filter": {"status": "Pending"}},
        ctx,
        store,
        None,
    ) == {"status": "OK", "sum": 800.25}
    assert basic_router.ledger.total_spent() == 6

    # Unfiltered `query_sum` on a 3-row table (>= 2) succeeds on a fresh budget.
    fresh_router = ActionRouter(config=_make_config(basic=True, budget=True), policy=policy)
    assert fresh_router.execute("query_sum", {"attr": "amount"}, ctx, store, None) == {
        "status": "OK",
        "sum": 2000.75,
    }
    assert fresh_router.ledger.total_spent() == 6


def _find_bid_in_axtree(obs: dict[str, Any], role: str, name: str) -> str:
    """Find a BrowserGym `bid` from flattened AXTree lines matching `role` and `name`."""
    from browsergym.utils.obs import flatten_axtree_to_str

    text = flatten_axtree_to_str(obs["axtree_object"], extra_properties=obs.get("extra_element_properties"))
    pattern = re.compile(rf"\[([^\]]+)\]\s+{re.escape(role)}\s+'{re.escape(name)}'")
    match = pattern.search(text)
    if match is None:
        raise AssertionError(f"Could not find {role} {name!r} in AXTree:\n{text[:2000]}")
    return match.group(1)


def test_combined_and_basic_tools_browsergym_integration(tmp_path: Path) -> None:
    """End-to-end BrowserGym + Playwright integration tests for basic-tool and combined-tool."""
    from browsergym.core.action.highlevel import HighLevelActionSet
    from browsergym.core.env import BrowserEnv

    from envs.l1_browsergym import L1BrowserTask
    from middleware.wrapper import PrivacyMiddlewareWrapper

    tasks = generate_l1_mini(base_seed=42000)
    registry = RuleRegistry.from_dir(CONFIGS_DIR / "rules")
    cond_path = CONFIGS_DIR / "conditions.yaml"
    budget_policy = BudgetPolicy.from_yaml(CONFIGS_DIR / "budget.yaml")

    task_row = tasks[0]    # invoice top_k k=1 row_action (Approve)
    task_bulk = tasks[2]   # invoice filter + public_filter bulk_action (Bulk Approve Selected)
    task_count = tasks[5]  # order count summary_submit

    with L1WebServer(tasks=tasks, host="127.0.0.1", port=0) as server:
        # 1. combined-tool: single inline row action + zero intermediate frames
        cfg_comb = load_condition_config(cond_path, "private_combined_tool_budget")
        trace_row = tmp_path / "comb_row"
        action_set = HighLevelActionSet(subsets=["chat", "bid", "nav"], strict=False, multiaction=False)
        env = PrivacyMiddlewareWrapper(
            env=BrowserEnv(
                task_entrypoint=L1BrowserTask,
                task_kwargs={"task": task_row, "server_base_url": server.base_url},
                headless=True,
                action_mapping=action_set.to_python_code,
                pre_observation_delay=0.1,
            ),
            config=cfg_comb,
            rule_registry=registry,
            task_meta=task_row,
            trace_dir=trace_row,
            shuffle_seed=int(task_row["seed"]),
            budget_policy=budget_policy,
        )
        try:
            env.reset(seed=0)
            action = encode_tool_action(
                "combined_item_action",
                {
                    "selector": {"predicate": "top_k", "attr": "amount", "k": 1, "order": "desc"},
                    "action_role": "button",
                    "action_text": "Approve",
                },
            )
            _obs, reward, terminated, _trunc, info = env.step(action)
            assert terminated and reward == 1.0
            assert info["tool_receipt"] == {"status": "OK"}
        finally:
            env.close()

        cloud_row = json.loads((trace_row / "cloud_trace.json").read_text(encoding="utf-8"))
        gt_row = json.loads((trace_row / "ground_truth.json").read_text(encoding="utf-8"))
        assert len(cloud_row["steps"]) == 2  # initial obs + 1 atomic step (zero intermediate frames)
        assert gt_row["ledger_events"][0]["cost"] == 3

        # 2. combined-tool: bulk checkboxes + followup_click_bid + empty-match silent OK
        trace_bulk = tmp_path / "comb_bulk"
        env_bulk = PrivacyMiddlewareWrapper(
            env=BrowserEnv(
                task_entrypoint=L1BrowserTask,
                task_kwargs={"task": task_bulk, "server_base_url": server.base_url},
                headless=True,
                action_mapping=action_set.to_python_code,
                pre_observation_delay=0.1,
            ),
            config=cfg_comb,
            rule_registry=registry,
            task_meta=task_bulk,
            trace_dir=trace_bulk,
            shuffle_seed=int(task_bulk["seed"]),
            budget_policy=budget_policy,
        )
        try:
            obs_b, _ = env_bulk.reset(seed=0)
            bulk_bid = _find_bid_in_axtree(obs_b, "button", "Bulk Approve Selected")

            # Empty match must still charge 5 and silently return {"status": "OK"}.
            empty_action = encode_tool_action(
                "combined_item_action",
                {
                    "selector": {"predicate": "filter", "attr": "amount", "op": ">", "value": 999999999},
                    "action_role": "checkbox",
                    "followup_click_bid": bulk_bid,
                },
            )
            _obs_e, reward_e, term_e, _trunc_e, info_e = env_bulk.step(empty_action)
            assert not term_e and reward_e == 0.0
            assert info_e["tool_receipt"] == {"status": "OK"}
            assert env_bulk.get_tool_metrics()["budget_spent"] == 5

            # Real bulk action (5 + 5 = 10, within B=10).
            p = task_bulk["predicate_params"]
            real_bulk = encode_tool_action(
                "combined_item_action",
                {
                    "selector": {
                        "predicate": "filter",
                        "attr": p["attr"],
                        "op": p["op"],
                        "value": p["value"],
                        "public_filter": p["public_filter"],
                    },
                    "action_role": "checkbox",
                    "followup_click_bid": bulk_bid,
                },
            )
            _obs_r, reward_r, term_r, _trunc_r, info_r = env_bulk.step(real_bulk)
            assert term_r and reward_r == 1.0
            assert info_r["tool_receipt"] == {"status": "OK"}
        finally:
            env_bulk.close()

        # 3. combined-tool: atomic combined_fill_and_submit
        trace_sum = tmp_path / "comb_sum"
        env_sum = PrivacyMiddlewareWrapper(
            env=BrowserEnv(
                task_entrypoint=L1BrowserTask,
                task_kwargs={"task": task_count, "server_base_url": server.base_url},
                headless=True,
                action_mapping=action_set.to_python_code,
                pre_observation_delay=0.1,
            ),
            config=cfg_comb,
            rule_registry=registry,
            task_meta=task_count,
            trace_dir=trace_sum,
            shuffle_seed=int(task_count["seed"]),
            budget_policy=budget_policy,
        )
        try:
            obs_s, _ = env_sum.reset(seed=0)
            in_bid = _find_bid_in_axtree(obs_s, "textbox", "Summary Value")
            sub_bid = _find_bid_in_axtree(obs_s, "button", "Submit Report")
            pc = task_count["predicate_params"]
            fill_act = encode_tool_action(
                "combined_fill_and_submit",
                {
                    "query": {"predicate": "count", "attr": pc["attr"], "op": pc["op"], "value": pc["value"]},
                    "input_bid": in_bid,
                    "submit_bid": sub_bid,
                },
            )
            _obs_s2, reward_s, term_s, _trunc_s, info_s = env_sum.step(fill_act)
            assert term_s and reward_s == 1.0
            assert info_s["tool_receipt"] == {"status": "OK"}
        finally:
            env_sum.close()

        # 4. basic-tool: query_top_k -> native click on returned [I*] row
        cfg_basic = load_condition_config(cond_path, "private_basic_tool_budget")
        trace_basic = tmp_path / "basic_row"
        env_basic = PrivacyMiddlewareWrapper(
            env=BrowserEnv(
                task_entrypoint=L1BrowserTask,
                task_kwargs={"task": task_row, "server_base_url": server.base_url},
                headless=True,
                action_mapping=action_set.to_python_code,
                pre_observation_delay=0.1,
            ),
            config=cfg_basic,
            rule_registry=registry,
            task_meta=task_row,
            trace_dir=trace_basic,
            shuffle_seed=int(task_row["seed"]),
            budget_policy=budget_policy,
        )
        try:
            obs_q, _ = env_basic.reset(seed=0)
            obs_q2, reward_q1, term_q1, _trunc_q1, info_q1 = env_basic.step(
                encode_tool_action("query_top_k", {"attr": "amount", "k": 1, "order": "desc"})
            )
            assert not term_q1 and reward_q1 == 0.0
            target_item_id = info_q1["tool_receipt"]["item_ids"][0]
            # Locate the 'Approve' button inside the target row using live Playwright locator.
            approve_bid = env_basic.env.unwrapped.page.locator(
                f'[data-item-id="{target_item_id}"]'
            ).get_by_role("button", name="Approve").get_attribute("bid")
            assert approve_bid is not None
            _obs_q3, reward_q2, term_q2, _trunc_q2, _info_q2 = env_basic.step(f"click({approve_bid!r})")
            assert term_q2 and reward_q2 == 1.0
        finally:
            env_basic.close()

        cloud_basic = json.loads((trace_basic / "cloud_trace.json").read_text(encoding="utf-8"))
        cloud_blob = json.dumps(cloud_basic)
        for rec in task_row["records"]:
            val = rec["private"][task_row["private_attr"]]
            assert f"${val:,.2f}" not in cloud_blob
            assert f"{val:.2f}" not in cloud_blob


def test_combined_fill_and_submit_invalid_dom_target_returns_ok() -> None:
    """Verify invalid DOM targets in combined_fill_and_submit return uniform OK without raising."""
    import contextlib
    import sys

    from playwright.sync_api import sync_playwright

    bgym = sys.modules.get("browsergym.core")
    pw_ctx = (
        contextlib.nullcontext(bgym._PLAYWRIGHT)
        if bgym is not None and getattr(bgym, "_PLAYWRIGHT", None) is not None
        else sync_playwright()
    )

    policy = BudgetPolicy.from_yaml(CONFIGS_DIR / "budget.yaml")
    router = ActionRouter(config=_make_config(combined=True, budget=False), policy=policy)
    store = _sample_store()
    ctx = PageSchemaContext(
        resource_id="res_1",
        public_columns=frozenset({"invoice_no", "status"}),
        private_attrs=frozenset({"amount"}),
        item_ids=frozenset({"I1", "I2"}),
        valid_bids=frozenset({"10", "11", "12"}),
        allow_item_actions=False,
        public_records=(
            {"invoice_no": "INV-1", "status": "Pending"},
            {"invoice_no": "INV-2", "status": "Pending"},
        ),
    )

    with pw_ctx as pw:
        browser = pw.chromium.launch(headless=True)
        page = browser.new_page()
        page.set_content(
            '<a bid="10" href="#">Link</a>'
            '<input bid="11" type="text" />'
            '<button bid="12" type="submit" disabled>Submit</button>'
        )
        # Non-editable link as input_bid
        res_link = router.execute(
            "combined_fill_and_submit",
            {"query": {"predicate": "sum", "attr": "amount"}, "input_bid": "10", "submit_bid": "12"},
            ctx,
            store,
            page=page,
        )
        assert res_link == {"status": "OK"}
        # Disabled button as submit_bid
        res_disabled = router.execute(
            "combined_fill_and_submit",
            {"query": {"predicate": "count", "attr": "amount", "op": ">", "value": 0}, "input_bid": "11", "submit_bid": "12"},
            ctx,
            store,
            page=page,
        )
        assert res_disabled == {"status": "OK"}
        browser.close()


def test_combined_item_action_link_fallback_to_row_detail_link() -> None:
    """Verify action_role='link' falls back to row_detail_link when action_text is omitted or unmatched."""
    import contextlib
    import sys

    from playwright.sync_api import sync_playwright

    bgym = sys.modules.get("browsergym.core")
    pw_ctx = (
        contextlib.nullcontext(bgym._PLAYWRIGHT)
        if bgym is not None and getattr(bgym, "_PLAYWRIGHT", None) is not None
        else sync_playwright()
    )

    policy = BudgetPolicy.from_yaml(CONFIGS_DIR / "budget.yaml")
    router = ActionRouter(config=_make_config(combined=True, budget=False), policy=policy)
    store = _sample_store()
    ctx = PageSchemaContext(
        resource_id="l1_invoice_001",
        public_columns=frozenset({"invoice_no", "status"}),
        private_attrs=frozenset({"amount"}),
        item_ids=frozenset({"I1", "I2", "I3"}),
        valid_bids=frozenset(),
        allow_item_actions=True,
        public_records=(
            {"invoice_no": "INV-1", "status": "Pending"},
            {"invoice_no": "INV-2", "status": "Open"},
            {"invoice_no": "INV-3", "status": "Pending"},
        ),
        row_detail_link="a.primary-detail",
    )

    html = """
    <div data-item-id="I2">
      <a class="author" href="#author" onclick="window.__clicked='author'; return false;">Alice</a>
      <a class="primary-detail" href="#detail" onclick="window.__clicked='detail'; return false;">Order #2</a>
    </div>
    """
    with pw_ctx as pw:
        browser = pw.chromium.launch(headless=True)
        page = browser.new_page()

        # 1. Omitted action_text selects row_detail_link instead of the earlier unrelated link.
        page.set_content(html)
        res_omit = router.execute(
            "combined_item_action",
            {
                "selector": {"predicate": "top_k", "attr": "amount", "k": 1},
                "action_role": "link",
            },
            ctx,
            store,
            page=page,
        )
        assert res_omit == {"status": "OK"}
        assert page.evaluate("() => window.__clicked") == "detail"

        # 2. Unmatched action_text falls back to row_detail_link.
        page.set_content(html)
        res_miss = router.execute(
            "combined_item_action",
            {
                "selector": {"predicate": "top_k", "attr": "amount", "k": 1},
                "action_role": "link",
                "action_text": "View Details",
            },
            ctx,
            store,
            page=page,
        )
        assert res_miss == {"status": "OK"}
        assert page.evaluate("() => window.__clicked") == "detail"

        browser.close()
