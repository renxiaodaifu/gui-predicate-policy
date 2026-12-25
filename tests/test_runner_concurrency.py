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
    """Top-level picklable worker recording the bound container slot and URL."""
    task = job["task"]
    return {
        "task_id": task["task_id"],
        "condition": job["cond_name"],
        "passed": True,
        "steps": 1,
        "elapsed_s": 0.01,
        "containers": job.get("containers"),
        "admin_url": job.get("admin_url"),
        "gitlab_url": job.get("gitlab_url"),
        "reddit_url": job.get("reddit_url"),
    }


def test_invalid_concurrency_raises() -> None:
    """Verify concurrency < 1 raises ValueError immediately."""
    from runner.run_experiment import run_batch_jobs

    with pytest.raises(ValueError):
        run_batch_jobs(jobs=[], concurrency=0)


def test_webarena_multi_slot_dispatch_and_multi_site_sets() -> None:
    """Verify single-site tasks fan out across site slots and multi-site tasks pair container sets."""
    from runner.run_experiment import run_batch_jobs

    site_slots = {
        "shopping_admin": [
            {"url": "http://localhost:7780/admin", "container": "sa_1"},
            {"url": "http://localhost:17780/admin", "container": "sa_2"},
            {"url": "http://localhost:27780/admin", "container": "sa_3"},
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
        {"task": {"task_id": f"sa_{i}", "tier": "L2", "sites": ["shopping_admin"]}, "cond_name": "origin", "trace_dir": f"/tmp/sa_{i}"}
        for i in range(6)
    ] + [
        {"task": {"task_id": f"gl_rd_{i}", "tier": "L3", "sites": ["gitlab", "reddit"]}, "cond_name": "origin", "trace_dir": f"/tmp/gl_rd_{i}"}
        for i in range(4)
    ]

    results = run_batch_jobs(
        jobs=jobs,
        concurrency=5,
        resume=False,
        worker_fn=_dummy_slot_worker,
        site_slots=site_slots,
    )
    assert [r["task_id"] for r in results] == [j["task"]["task_id"] for j in jobs]
    sa_containers = [r["containers"]["shopping_admin"] for r in results[:6]]
    assert sa_containers == ["sa_1", "sa_2", "sa_3", "sa_1", "sa_2", "sa_3"]
    sa_urls = [r["admin_url"] for r in results[:6]]
    assert sa_urls == [
        "http://localhost:7780/admin",
        "http://localhost:17780/admin",
        "http://localhost:27780/admin",
        "http://localhost:7780/admin",
        "http://localhost:17780/admin",
        "http://localhost:27780/admin",
    ]
    multi_pairs = [(r["containers"]["gitlab"], r["containers"]["reddit"]) for r in results[6:]]
    assert multi_pairs == [("gl_1", "rd_1"), ("gl_2", "rd_2"), ("gl_1", "rd_1"), ("gl_2", "rd_2")]
    assert [r["gitlab_url"] for r in results[6:]] == [
        "http://localhost:8023",
        "http://localhost:18023",
        "http://localhost:8023",
        "http://localhost:18023",
    ]
    assert [r["reddit_url"] for r in results[6:]] == [
        "http://localhost:9999",
        "http://localhost:19999",
        "http://localhost:9999",
        "http://localhost:19999",
    ]
