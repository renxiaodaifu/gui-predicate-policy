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


def test_invalid_concurrency_raises() -> None:
    """Verify concurrency < 1 raises ValueError immediately."""
    from runner.run_experiment import run_batch_jobs

    with pytest.raises(ValueError):
        run_batch_jobs(jobs=[], concurrency=0)
