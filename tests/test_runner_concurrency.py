"""Unit tests for process-pool concurrency and resume in `runner.run_experiment`."""

from __future__ import annotations

import json
import os
import time
from pathlib import Path
from typing import Any

import pytest

from envs.l1_generator import generate_l1_mini
from envs.l1_server import L1WebServer


def _dummy_isolated_worker(job: dict[str, Any]) -> dict[str, Any]:
    """Top-level picklable worker simulating per-process L1WebServer isolation and latency."""
    task = job["task"]
    trace_dir = Path(job["trace_dir"])
    delay_s = float(job["delay_s"])
    with L1WebServer(tasks=[task], host="127.0.0.1", port=0) as server:
        time.sleep(delay_s)
        port = server.port
    res = {
        "task_id": task["task_id"],
        "condition": job["cond_name"],
        "passed": True,
        "steps": 1,
        "elapsed_s": delay_s,
        "pid": os.getpid(),
        "port": port,
    }
    trace_dir.mkdir(parents=True, exist_ok=True)
    (trace_dir / "result.json").write_text(json.dumps(res) + "\n", encoding="utf-8")
    return res


def test_parallel_batch_order_isolation_and_resume(tmp_path: Path) -> None:
    """Verify multi-process execution preserves order, runs concurrently, and supports resume."""
    from runner.run_experiment import run_batch_jobs

    tasks = generate_l1_mini(base_seed=42000)[:3]
    jobs = [
        {
            "task": t,
            "cond_name": "origin",
            "trace_dir": str(tmp_path / "origin" / t["task_id"]),
            "delay_s": 0.25 - idx * 0.05,  # intentionally finish out-of-order
        }
        for idx, t in enumerate(tasks)
    ]

    results = run_batch_jobs(jobs=jobs, concurrency=3, resume=False, worker_fn=_dummy_isolated_worker)
    assert [r["task_id"] for r in results] == [t["task_id"] for t in tasks]
    assert len({r["pid"] for r in results}) >= 2  # actually dispatched across worker processes

    # Resume must return cached results without calling worker_fn.
    def _fail_if_called(job: dict[str, Any]) -> dict[str, Any]:
        raise AssertionError(f"Worker should not be called on resume for {job['task']['task_id']}")

    resumed = run_batch_jobs(jobs=jobs, concurrency=3, resume=True, worker_fn=_fail_if_called)
    assert resumed == results


def _dummy_slot_worker(job: dict[str, Any]) -> dict[str, Any]:
    """Top-level picklable worker recording the bound container slot, URL, and execution window."""
    task = job["task"]
    start_t = time.perf_counter()
    delay_s = float(job.get("delay_s", 0.0))
    if delay_s > 0:
        time.sleep(delay_s)
    end_t = time.perf_counter()
    return {
        "task_id": task["task_id"],
        "condition": job["cond_name"],
        "passed": True,
        "steps": 1,
        "elapsed_s": round(end_t - start_t, 4),
        "start_t": start_t,
        "end_t": end_t,
        "containers": job.get("containers"),
        "shop_url": job.get("shop_url"),
        "gitlab_url": job.get("gitlab_url"),
        "reddit_url": job.get("reddit_url"),
    }


def test_invalid_concurrency_raises() -> None:
    """Verify concurrency < 1 raises ValueError immediately."""
    from runner.run_experiment import run_batch_jobs

    with pytest.raises(ValueError):
        run_batch_jobs(jobs=[], concurrency=0)


def test_webarena_multi_slot_dispatch_and_multi_site_sets() -> None:
    """Verify dynamic slot pool runs disjoint single-site and multi-site tasks concurrently without collisions."""
    from runner.run_experiment import run_batch_jobs

    site_slots = {
        "shopping": [
            {"url": "http://localhost:7770", "container": "shop_1"},
            {"url": "http://localhost:17770", "container": "shop_2"},
        ],
        "gitlab": [
            {"url": "http://localhost:8023", "container": "gl_1"},
            {"url": "http://localhost:18023", "container": "gl_2"},
        ],
        "reddit": [
            {"url": "http://localhost:9999", "container": "rd_1"},
            {"url": "http://localhost:19999", "container": "rd_2"},
        ],
    }
    jobs = [
        {"task": {"task_id": f"shop_{i}", "tier": "L3", "sites": ["shopping"]}, "cond_name": "origin", "trace_dir": f"/tmp/shop_{i}", "delay_s": 0.25}
        for i in range(4)
    ] + [
        {"task": {"task_id": f"gl_rd_{i}", "tier": "L3", "sites": ["gitlab", "reddit"]}, "cond_name": "origin", "trace_dir": f"/tmp/gl_rd_{i}", "delay_s": 0.25}
        for i in range(4)
    ]

    results = run_batch_jobs(
        jobs=jobs,
        concurrency=6,
        resume=False,
        worker_fn=_dummy_slot_worker,
        site_slots=site_slots,
    )
    assert [r["task_id"] for r in results] == [j["task"]["task_id"] for j in jobs]

    # All configured containers must be exercised.
    used_containers = {c for r in results for c in r["containers"].values()}
    assert used_containers == {"shop_1", "shop_2", "gl_1", "gl_2", "rd_1", "rd_2"}

    # No two tasks with overlapping execution windows may share the same container.
    for i in range(len(results)):
        for j in range(i + 1, len(results)):
            ri, rj = results[i], results[j]
            overlap = min(ri["end_t"], rj["end_t"]) > max(ri["start_t"], rj["start_t"])
            if overlap:
                ci = set(ri["containers"].values())
                cj = set(rj["containers"].values())
                assert ci.isdisjoint(cj), f"Container collision between {ri['task_id']} {ci} and {rj['task_id']} {cj}"

    # Disjoint single-site shopping tasks and multi-site gitlab+reddit tasks must overlap in time.
    shop_res = results[:4]
    gl_rd_res = results[4:]
    assert any(
        min(s["end_t"], m["end_t"]) > max(s["start_t"], m["start_t"])
        for s in shop_res
        for m in gl_rd_res
    ), "Expected disjoint shopping and gitlab+reddit tasks to run concurrently"

    # URLs must match the bound container names.
    expected_urls = {
        "shop_1": "http://localhost:7770",
        "shop_2": "http://localhost:17770",
        "gl_1": "http://localhost:8023",
        "gl_2": "http://localhost:18023",
        "rd_1": "http://localhost:9999",
        "rd_2": "http://localhost:19999",
    }
    for r in shop_res:
        assert r["shop_url"] == expected_urls[r["containers"]["shopping"]]
    for r in gl_rd_res:
        assert r["gitlab_url"] == expected_urls[r["containers"]["gitlab"]]
        assert r["reddit_url"] == expected_urls[r["containers"]["reddit"]]


def test_browser_ui_tools_include_press_select_and_tab_focus() -> None:
    """Verify the 3 newly added BrowserGym UI tools exist and map to valid BrowserGym actions."""
    from runner.run_experiment import _BROWSER_UI_OPENAI_TOOLS, _browser_ui_tool_to_action

    names = [t["function"]["name"] for t in _BROWSER_UI_OPENAI_TOOLS]
    for expected in ("click", "fill", "scroll", "go_back", "send_msg_to_user", "noop", "keyboard_press", "select_option", "tab_focus"):
        assert expected in names

    assert _browser_ui_tool_to_action("keyboard_press", {"bid": "42", "key": "Enter"}) == "press('42', 'Enter')"
    assert _browser_ui_tool_to_action("select_option", {"bid": "12", "option": "Pending"}) == "select_option('12', 'Pending')"
    assert _browser_ui_tool_to_action("tab_focus", {"index": 1}) == "tab_focus(1)"


def test_format_axtree_for_prompt_viewport_after_scroll(monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify oversized AXTree switches to filter_visible_only=True only in tool mode after scroll(...)."""
    import runner.run_experiment as mod

    calls: list[bool] = []

    def _fake_flatten(_tree: Any, extra_properties: Any = None, filter_visible_only: bool = False) -> str:
        calls.append(filter_visible_only)
        return "VISIBLE" if filter_visible_only else "X" * 17000

    monkeypatch.setattr(mod, "flatten_axtree_to_str", _fake_flatten)
    obs = {"axtree_object": {}, "extra_element_properties": {}}

    # Tool mode + scroll(...) + >16000 chars -> switches to viewport-only.
    calls.clear()
    out_scroll = mod._format_axtree_for_prompt(obs, is_tool_mode=True, last_action="scroll(0, 500)")
    assert out_scroll == "VISIBLE"
    assert calls == [False, True]

    # Non-tool mode + scroll(...) -> unchanged (full tree truncated).
    calls.clear()
    out_orig = mod._format_axtree_for_prompt(obs, is_tool_mode=False, last_action="scroll(0, 500)")
    assert out_orig.endswith("...[truncated]")
    assert calls == [False]

    # Tool mode + click(...) -> unchanged (full tree truncated).
    calls.clear()
    out_click = mod._format_axtree_for_prompt(obs, is_tool_mode=True, last_action="click('12')")
    assert out_click.endswith("...[truncated]")
    assert calls == [False]
