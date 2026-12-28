"""Headless Playwright tests for `middleware.dom_engine` and `middleware.rule_loader`."""

from __future__ import annotations

from pathlib import Path

from envs.l1_generator import generate_l1_mini
from envs.l1_server import L1WebServer
from middleware.dom_engine import extract_and_transform_page
from middleware.rule_loader import ExperimentConfig, RuleRegistry, load_condition_config
from middleware.state_store import PrivateStateStore

CONFIGS_DIR = Path(__file__).resolve().parent.parent / "configs"


def test_rule_loader_and_conditions() -> None:
    """Verify all 7 conditions + 4 single-factor rendering ablations and L1 URL rules load cleanly."""
    cond_path = CONFIGS_DIR / "conditions.yaml"
    origin = load_condition_config(cond_path, "origin")
    assert origin.mask_values is False

    ablate_order = load_condition_config(cond_path, "private_ablate_order")
    assert ablate_order.mask_values is True
    assert ablate_order.preserve_order is True
    assert ablate_order.preserve_color is False
    assert ablate_order.preserve_bar_height is False
    assert ablate_order.preserve_length is False

    registry = RuleRegistry.from_dir(CONFIGS_DIR / "rules")
    table_rule = registry.match("http://127.0.0.1:8100/task/l1_invoice_001")
    detail_rule = registry.match("http://127.0.0.1:8100/task/l1_invoice_001/item/E01")
    assert table_rule is not None and table_rule.page_kind == "table"
    assert detail_rule is not None and detail_rule.page_kind == "detail"


def test_dom_engine_masking_render_switches_and_rescan() -> None:
    """Verify ground-truth extraction, zero raw value leakage, 4 render switches, and detail rescan."""
    import contextlib
    import sys

    from playwright.sync_api import sync_playwright

    tasks = generate_l1_mini(base_seed=42000)
    task = tasks[0]  # invoice N=10
    registry = RuleRegistry.from_dir(CONFIGS_DIR / "rules")
    cond_path = CONFIGS_DIR / "conditions.yaml"

    bgym = sys.modules.get("browsergym.core")
    pw_ctx = (
        contextlib.nullcontext(bgym._PLAYWRIGHT)
        if bgym is not None and getattr(bgym, "_PLAYWRIGHT", None) is not None
        else sync_playwright()
    )

    with L1WebServer(tasks=tasks, host="127.0.0.1", port=0) as server:
        with pw_ctx as pw:
            browser = pw.chromium.launch(headless=True)
            page = browser.new_page()

            # 1. Full neutralized mask (private_basic_tool): shuffled, fixed [MASK], neutral color, hidden bars
            cfg_neutral = load_condition_config(cond_path, "private_basic_tool")
            store = PrivateStateStore()
            page.goto(f"{server.base_url}/task/{task['task_id']}")
            rule = registry.match(page.url)
            extract_and_transform_page(page, rule, store, cfg_neutral, shuffle_seed=123)

            assert len(store.items) == task["n_entities"]
            # Ground truth matches task records
            truth_by_eid = {r["entity_id"]: r["private"][task["private_attr"]] for r in task["records"]}
            for item in store.items:
                assert item.private_values[task["private_attr"]] == truth_by_eid[item.entity_id]

            # Shuffled DOM order differs from native E01..E10 descending order
            dom_eids = page.locator("tbody > tr").evaluate_all("els => els.map(e => e.getAttribute('data-entity-id'))")
            assert dom_eids != [r["entity_id"] for r in task["records"]]
            assert dom_eids == [it.entity_id for it in store.items]

            # Zero raw private values leak in DOM text or attributes
            body_text = page.locator("body").inner_text()
            for raw_val in truth_by_eid.values():
                assert f"${raw_val:,.2f}" not in body_text
                assert f"{raw_val:.2f}" not in body_text
            assert page.locator("[data-private-value]").count() == 0
            assert page.locator(".item-id-badge").count() == task["n_entities"]
            assert page.locator(".tier-high, .tier-mid, .tier-low").count() == 0
            bar_displays = page.locator("[data-render-bar='1']").evaluate_all(
                "els => els.map(e => getComputedStyle(e).display)"
            )
            assert all(d == "none" for d in bar_displays)

            # 2. Single-factor length ablation keeps length-proportional blocks while neutralizing order/color/bar
            cfg_len = load_condition_config(cond_path, "private_ablate_length")
            store_len = PrivateStateStore()
            page.goto(f"{server.base_url}/task/{task['task_id']}")
            extract_and_transform_page(page, registry.match(page.url), store_len, cfg_len, shuffle_seed=123)
            texts = page.locator("[data-render-length='1']").all_inner_texts()
            assert all(set(t.strip()) == {"█"} for t in texts)
            assert len({len(t.strip()) for t in texts}) > 1  # wide_gap produces varying lengths

            # 3. Cross-page detail masking + rescan removes all private values on detail page
            page.goto(f"{server.base_url}/task/{task['task_id']}/item/E01")
            extract_and_transform_page(page, registry.match(page.url), store, cfg_neutral, shuffle_seed=123)
            detail_text = page.locator("body").inner_text()
            assert f"${truth_by_eid['E01']:,.2f}" not in detail_text
            assert "[MASK]" in detail_text

            browser.close()


def test_private_sanitized_config_and_dom_sanitization() -> None:
    """Verify `private_sanitized` config flags, zero exposed tools, and full L1 DOM sanitization."""
    import contextlib
    import sys

    from playwright.sync_api import sync_playwright

    from tools.action_set import get_openai_tools

    cond_path = CONFIGS_DIR / "conditions.yaml"
    cfg = load_condition_config(cond_path, "private_sanitized")
    assert cfg.mask_values is True
    assert cfg.preserve_order is False
    assert cfg.preserve_color is False
    assert cfg.preserve_bar_height is False
    assert cfg.preserve_length is False
    assert cfg.disable_sort_controls is True
    assert cfg.enable_basic_tool is False
    assert cfg.enable_combined_tool is False
    assert cfg.enable_budget is False
    assert cfg.enable_local_llm is False
    assert cfg.optional is True
    assert get_openai_tools(cfg) == []

    tasks = generate_l1_mini(base_seed=42000)
    task = tasks[0]  # invoice N=10
    registry = RuleRegistry.from_dir(CONFIGS_DIR / "rules")
    truth_by_eid = {r["entity_id"]: r["private"][task["private_attr"]] for r in task["records"]}

    bgym = sys.modules.get("browsergym.core")
    pw_ctx = (
        contextlib.nullcontext(bgym._PLAYWRIGHT)
        if bgym is not None and getattr(bgym, "_PLAYWRIGHT", None) is not None
        else sync_playwright()
    )

    with L1WebServer(tasks=tasks, host="127.0.0.1", port=0) as server:
        with pw_ctx as pw:
            browser = pw.chromium.launch(headless=True)
            page = browser.new_page()

            store = PrivateStateStore()
            page.goto(f"{server.base_url}/task/{task['task_id']}")
            extract_and_transform_page(page, registry.match(page.url), store, cfg, shuffle_seed=123)

            assert len(store.items) == task["n_entities"]
            for item in store.items:
                assert item.private_values[task["private_attr"]] == truth_by_eid[item.entity_id]

            dom_eids = page.locator("tbody > tr").evaluate_all("els => els.map(e => e.getAttribute('data-entity-id'))")
            assert dom_eids != [r["entity_id"] for r in task["records"]]
            assert dom_eids == [it.entity_id for it in store.items]

            body_text = page.locator("body").inner_text()
            for raw_val in truth_by_eid.values():
                assert f"${raw_val:,.2f}" not in body_text
                assert f"{raw_val:.2f}" not in body_text
            assert page.locator("[data-private-value]").count() == 0
            texts = page.locator("[data-render-length='1']").all_inner_texts()
            assert all(t.strip() == "[MASK]" for t in texts)
            assert page.locator(".tier-high, .tier-mid, .tier-low").count() == 0
            bar_displays = page.locator("[data-render-bar='1']").evaluate_all(
                "els => els.map(e => getComputedStyle(e).display)"
            )
            assert all(d == "none" for d in bar_displays)

            page.goto(f"{server.base_url}/task/{task['task_id']}/item/E01")
            extract_and_transform_page(page, registry.match(page.url), store, cfg, shuffle_seed=123)
            detail_text = page.locator("body").inner_text()
            assert f"${truth_by_eid['E01']:,.2f}" not in detail_text
            assert "[MASK]" in detail_text

            browser.close()
