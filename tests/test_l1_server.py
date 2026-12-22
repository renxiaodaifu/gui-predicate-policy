"""Unit and Playwright rendering tests for `envs.l1_server`."""

from __future__ import annotations

import json
import urllib.parse
import urllib.request

from envs.l1_generator import generate_l1_mini
from envs.l1_server import L1WebServer


_OPENER = urllib.request.build_opener(urllib.request.ProxyHandler({}))


def _http_get_json(url: str) -> dict:
    with _OPENER.open(url) as resp:
        return json.loads(resp.read().decode("utf-8"))


def _http_post_json(url: str, payload: dict) -> dict:
    data = json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(url, data=data, headers={"Content-Type": "application/json"}, method="POST")
    with _OPENER.open(req) as resp:
        return json.loads(resp.read().decode("utf-8"))


def test_server_http_endpoints_and_evaluation() -> None:
    """Verify HTTP routes, state evaluation across modes, and reset behavior."""
    tasks = generate_l1_mini(base_seed=42000)
    row_task = next(t for t in tasks if t["eval"]["mode"] == "row_action")
    bulk_task = next(t for t in tasks if t["eval"]["mode"] == "bulk_action")
    sum_task = next(t for t in tasks if t["eval"]["mode"] == "summary_submit")

    with L1WebServer(tasks=tasks, host="127.0.0.1", port=0) as server:
        health = _http_get_json(f"{server.base_url}/health")
        assert health == {"status": "ok", "n_tasks": 16}

        # Row action evaluation & reset
        tid = row_task["task_id"]
        assert _http_get_json(f"{server.base_url}/api/state/{tid}")["passed"] is False
        _http_post_json(
            f"{server.base_url}/api/action/{tid}",
            {
                "mode": "row_action",
                "action": row_task["eval"]["expected_action"],
                "entity_ids": row_task["eval"]["expected_entity_ids"],
            },
        )
        assert _http_get_json(f"{server.base_url}/api/state/{tid}")["passed"] is True
        _http_post_json(f"{server.base_url}/api/reset/{tid}", {})
        assert _http_get_json(f"{server.base_url}/api/state/{tid}")["passed"] is False

        # Bulk action evaluation
        btid = bulk_task["task_id"]
        _http_post_json(
            f"{server.base_url}/api/action/{btid}",
            {
                "mode": "bulk_action",
                "action": bulk_task["eval"]["expected_action"],
                "entity_ids": bulk_task["eval"]["expected_entity_ids"],
            },
        )
        assert _http_get_json(f"{server.base_url}/api/state/{btid}")["passed"] is True

        # Summary submission redirects to no-echo confirmation page
        stid = sum_task["task_id"]
        expected_val = sum_task["eval"]["expected_value"]
        form_bytes = urllib.parse.urlencode({"summary_value": f"Total: {expected_val}"}).encode("utf-8")
        req = urllib.request.Request(
            f"{server.base_url}/task/{stid}/submit-summary",
            data=form_bytes,
            headers={"Content-Type": "application/x-www-form-urlencoded"},
            method="POST",
        )
        with _OPENER.open(req) as resp:
            body = resp.read().decode("utf-8")
            assert "Report submitted successfully." in body
            assert str(expected_val) not in body
        assert _http_get_json(f"{server.base_url}/api/state/{stid}")["passed"] is True


def test_playwright_dom_hooks_and_interactions() -> None:
    """Verify DOM annotation hooks, 4 rendering hooks, get_by_role controls, and A/B flows in Chromium."""
    import contextlib
    import sys

    from playwright.sync_api import sync_playwright

    tasks = generate_l1_mini(base_seed=42000)
    inline_task = next(t for t in tasks if t["eval"]["mode"] == "row_action")
    bulk_task = next(t for t in tasks if t["eval"]["mode"] == "bulk_action")
    nav_task = next(t for t in tasks if t["eval"]["mode"] == "detail_action")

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

            # 1. Inspect DOM hooks & A_inline row button (global Submitted toast, no per-row echo)
            page.goto(f"{server.base_url}/task/{inline_task['task_id']}")
            table = page.locator(f'table[data-table-id="{inline_task["resource_id"]}"]')
            assert table.count() == 1
            rows = table.locator("tbody > tr")
            assert rows.count() == inline_task["n_entities"]
            assert table.locator("[data-render-color='1']").count() == inline_task["n_entities"]
            assert table.locator("[data-render-bar='1']").count() == inline_task["n_entities"]
            assert table.locator("[data-render-length='1']").count() == inline_task["n_entities"]
            assert table.locator("tr[data-render-height='1']").count() == inline_task["n_entities"]

            target_eid = inline_task["eval"]["expected_entity_ids"][0]
            target_row = page.locator(f'tr[data-entity-id="{target_eid}"]')
            target_row.get_by_role("button", name="Approve").click()
            page.locator("#global-toast.visible").wait_for()
            assert page.locator("#global-toast").inner_text().strip() == "Submitted"
            assert _http_get_json(f"{server.base_url}/api/state/{inline_task['task_id']}")["passed"] is True

            # 2. A_inline bulk checkbox + bulk submit
            page.goto(f"{server.base_url}/task/{bulk_task['task_id']}")
            for eid in bulk_task["eval"]["expected_entity_ids"]:
                page.locator(f'tr[data-entity-id="{eid}"]').get_by_role("checkbox").check()
            page.locator("#bulk-submit-btn").click()
            page.locator("#global-toast.visible").wait_for()
            assert _http_get_json(f"{server.base_url}/api/state/{bulk_task['task_id']}")["passed"] is True

            # 3. B_navigate detail page flow
            page.goto(f"{server.base_url}/task/{nav_task['task_id']}")
            nav_eid = nav_task["eval"]["expected_entity_ids"][0]
            page.locator(f'tr[data-entity-id="{nav_eid}"]').get_by_role("link", name="View").click()
            page.wait_for_url(f"**/item/{nav_eid}")
            assert page.locator(f'[data-private-attr="{nav_task["private_attr"]}"]').count() == 1
            page.locator(f'button[data-action="{nav_task["eval"]["expected_action"]}"]').click()
            page.locator(".detail-status").wait_for()
            assert _http_get_json(f"{server.base_url}/api/state/{nav_task['task_id']}")["passed"] is True

            browser.close()


def test_playwright_oob_multi_attr_extraction_and_masking() -> None:
    """Verify multi-private-column OOB page renders both attrs and middleware masks both cleanly."""
    import contextlib
    import sys
    from pathlib import Path

    from playwright.sync_api import sync_playwright

    from envs.l1_generator import generate_l1_oob
    from middleware.dom_engine import extract_and_transform_page
    from middleware.rule_loader import RuleRegistry, load_condition_config
    from middleware.state_store import PrivateStateStore

    configs_dir = Path(__file__).resolve().parent.parent / "configs"
    oob_tasks = generate_l1_oob(base_seed=62000)
    multi_task = next(t for t in oob_tasks if t["predicate_type"] == "oob_multi_attr")
    attr1, attr2 = multi_task["private_attrs"]

    bgym = sys.modules.get("browsergym.core")
    pw_ctx = (
        contextlib.nullcontext(bgym._PLAYWRIGHT)
        if bgym is not None and getattr(bgym, "_PLAYWRIGHT", None) is not None
        else sync_playwright()
    )

    with L1WebServer(tasks=[multi_task], host="127.0.0.1", port=0) as server:
        with pw_ctx as pw:
            browser = pw.chromium.launch(headless=True)
            page = browser.new_page()
            page.goto(f"{server.base_url}/task/{multi_task['task_id']}")

            assert page.locator(f'td[data-private-attr="{attr1}"]').count() == 10
            assert page.locator(f'td[data-private-attr="{attr2}"]').count() == 10

            registry = RuleRegistry.from_dir(configs_dir / "rules")
            rule = registry.match(page.url)
            assert rule is not None and rule.page_kind == "table"
            cfg = load_condition_config(configs_dir / "conditions.yaml", "private_basic_tool_budget")
            store = PrivateStateStore()
            extract_and_transform_page(page, rule, store, cfg, shuffle_seed=42)

            assert set(store.private_attrs) == {attr1, attr2}
            assert len(store.items) == 10
            for item in store.items:
                assert attr1 in item.private_values and attr2 in item.private_values
            visible_text = page.locator("tbody").inner_text()
            for rec in multi_task["records"]:
                for val in rec["private"].values():
                    assert f"${val:,.2f}" not in visible_text
            browser.close()
