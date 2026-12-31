"""Batch experiment runner for L1, L2, and L3 privacy benchmarks.

Handles multi-process concurrency (`--concurrency N`), dynamic WebArena per-site
container-slot reservation, database baseline snapshots/resets after write tasks,
and task-level resume (`--resume`). Single-episode agent execution lives in
`runner.agent_loop`.
"""

from __future__ import annotations

import argparse
import json
import os
import time
import traceback
from concurrent.futures import FIRST_COMPLETED, ProcessPoolExecutor, as_completed, wait
from pathlib import Path
from typing import Any

import yaml
from openai import APIError, APIStatusError, OpenAI

from envs.l1_server import L1WebServer, load_tasks_from_paths
from envs.webarena_reset import DEFAULT_CONTAINERS, WebArenaStateManager, is_write_task
from envs.webarena_sites import (
    DEFAULT_ADMIN_URL,
    DEFAULT_GITLAB_URL,
    DEFAULT_REDDIT_URL,
    DEFAULT_SHOP_URL,
)
from middleware.rule_loader import RuleRegistry, load_condition_config
from runner.agent_loop import run_single_task
from tools.budget import BudgetPolicy
from tools.local_llm_querier import LocalLLMQuerier

ROOT = Path(__file__).resolve().parent.parent

_SITE_URL_JOB_KEYS: dict[str, str] = {
    "shopping": "shop_url",
    "shopping_admin": "admin_url",
    "gitlab": "gitlab_url",
    "reddit": "reddit_url",
}


def load_dotenv(path: Path) -> None:
    """Load KEY=VALUE pairs from `.env` into `os.environ` without overriding existing vars."""
    if not path.exists():
        return
    for raw_line in path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, _, val = line.partition("=")
        os.environ.setdefault(key.strip(), val.strip().strip("\"'"))


def load_site_slots(
    slot_config: Path | None,
    *,
    shop_url: str,
    admin_url: str,
    gitlab_url: str,
    reddit_url: str,
) -> dict[str, list[dict[str, str]]]:
    """Load per-site WebArena `(url, container)` slots from YAML, or fall back to single defaults."""
    if slot_config is None:
        defaults = {
            "shopping": shop_url,
            "shopping_admin": admin_url,
            "gitlab": gitlab_url,
            "reddit": reddit_url,
        }
        return {
            site: [{"url": url, "container": DEFAULT_CONTAINERS[site]}]
            for site, url in defaults.items()
        }
    raw = yaml.safe_load(slot_config.read_text(encoding="utf-8")) or {}
    sites_raw = raw.get("sites")
    if not isinstance(sites_raw, dict) or not sites_raw:
        raise ValueError(f"Slot config {slot_config} must define a non-empty 'sites' mapping")
    slots: dict[str, list[dict[str, str]]] = {}
    for site, entries in sites_raw.items():
        if site not in _SITE_URL_JOB_KEYS:
            raise ValueError(f"Unsupported site {site!r} in {slot_config}")
        if not isinstance(entries, list) or not entries:
            raise ValueError(f"Site {site!r} in {slot_config} must have at least one slot")
        parsed_entries: list[dict[str, str]] = []
        for entry in entries:
            url = str((entry or {}).get("url") or "").strip()
            container = str((entry or {}).get("container") or "").strip()
            if not url or not container:
                raise ValueError(f"Invalid slot entry for {site!r} in {slot_config}: {entry!r}")
            parsed_entries.append({"url": url, "container": container})
        slots[str(site)] = parsed_entries
    return slots


def _run_job_isolated(job: dict[str, Any]) -> dict[str, Any]:
    """Worker entrypoint executing one `(condition, task)` in an isolated process."""
    load_dotenv(ROOT / ".env")
    task = job["task"]
    cond_name = str(job["cond_name"])
    trace_dir = Path(job["trace_dir"])
    max_steps = int(job["max_steps"])
    base_url = str(job["api_base_url"])
    api_key = str(job["api_key"])
    model_name = str(job["model_name"])
    temperature = float(job["temperature"])
    reasoning_effort = job.get("reasoning_effort")
    max_tokens = int(job.get("max_tokens", 512))
    timeout_s = float(job.get("timeout_s", 60.0))

    rule_registry = RuleRegistry.from_dir(ROOT / "configs" / "rules")
    condition = load_condition_config(ROOT / "configs" / "conditions.yaml", cond_name)
    budget_policy = BudgetPolicy.from_yaml(ROOT / "configs" / "budget.yaml")
    client = OpenAI(base_url=base_url, api_key=api_key, timeout=timeout_s, max_retries=5)
    local_llm_querier = LocalLLMQuerier.from_env_and_config() if condition.enable_local_llm else None

    tier = str(task.get("tier", "L1")).upper()
    repeat_idx = int(job.get("repeat_idx", 0))
    try:
        if tier in ("L2", "L3"):
            shop_url = str(job.get("shop_url", DEFAULT_SHOP_URL))
            admin_url = str(job.get("admin_url", DEFAULT_ADMIN_URL))
            gitlab_url = str(job.get("gitlab_url", DEFAULT_GITLAB_URL))
            reddit_url = str(job.get("reddit_url", DEFAULT_REDDIT_URL))
            snapshot_dir = job.get("snapshot_dir")
            reset_after = bool(job.get("reset_after_write", True)) and bool(snapshot_dir)
            state_mgr = (
                WebArenaStateManager(Path(snapshot_dir), containers=job.get("containers"))
                if reset_after
                else None
            )
            try:
                return run_single_task(
                    task=task,
                    condition=condition,
                    rule_registry=rule_registry,
                    server_base_url=None,
                    client=client,
                    model_name=model_name,
                    temperature=temperature,
                    trace_dir=trace_dir,
                    max_steps=max_steps,
                    reasoning_effort=reasoning_effort,
                    max_tokens=max_tokens,
                    budget_policy=budget_policy,
                    shop_url=shop_url,
                    admin_url=admin_url,
                    gitlab_url=gitlab_url,
                    reddit_url=reddit_url,
                    repeat_idx=repeat_idx,
                    local_llm_querier=local_llm_querier,
                )
            finally:
                if state_mgr is not None and is_write_task(task):
                    for site in task.get("sites", []):
                        if site in ("shopping_admin", "shopping", "gitlab", "reddit"):
                            state_mgr.restore_baseline(site)

        with L1WebServer(tasks=[task], host="127.0.0.1", port=0) as server:
            return run_single_task(
                task=task,
                condition=condition,
                rule_registry=rule_registry,
                server_base_url=server.base_url,
                client=client,
                model_name=model_name,
                temperature=temperature,
                trace_dir=trace_dir,
                max_steps=max_steps,
                reasoning_effort=reasoning_effort,
                max_tokens=max_tokens,
                budget_policy=budget_policy,
                repeat_idx=repeat_idx,
                local_llm_querier=local_llm_querier,
            )
    except APIStatusError as exc:
        raise RuntimeError(f"{type(exc).__name__} (status={exc.status_code}): {exc}") from None
    except APIError as exc:
        raise RuntimeError(f"{type(exc).__name__}: {exc}") from None


def run_batch_jobs(
    jobs: list[dict[str, Any]],
    concurrency: int = 1,
    resume: bool = False,
    worker_fn: Any = _run_job_isolated,
    site_slots: dict[str, list[dict[str, str]]] | None = None,
) -> list[dict[str, Any]]:
    """Execute a list of experiment jobs sequentially or across `concurrency` worker processes.

    Preserves input job order in the returned list and skips completed jobs whose
    `trace_dir/result.json` already exists when `resume=True`.
    """
    if concurrency < 1:
        raise ValueError(f"concurrency must be >= 1, got {concurrency}")

    ordered_results: list[dict[str, Any] | None] = [None] * len(jobs)
    pending: list[tuple[int, dict[str, Any]]] = []

    for idx, job in enumerate(jobs):
        result_file = Path(job["trace_dir"]) / "result.json"
        if resume and result_file.exists():
            cached = json.loads(result_file.read_text(encoding="utf-8"))
            ordered_results[idx] = cached
            print(
                f"[{cached['condition']}] {cached['task_id']} -> RESUMED passed={cached['passed']} "
                f"steps={cached['steps']}",
                flush=True,
            )
        else:
            pending.append((idx, job))

    if not pending:
        return [r for r in ordered_results if r is not None]

    is_webarena = any(str(job["task"].get("tier", "L1")).upper() in ("L2", "L3") for _i, job in pending)
    failed_jobs: list[tuple[int, str, str, str]] = []

    if concurrency == 1:
        for idx, job in pending:
            res = worker_fn(job)
            ordered_results[idx] = res
            print(
                f"[{res['condition']}] {res['task_id']} -> passed={res['passed']} "
                f"steps={res['steps']} ({res['elapsed_s']}s)",
                flush=True,
            )
    elif is_webarena:
        # Dynamic per-site container-slot reservation pool: disjoint single-site and
        # multi-site tasks run concurrently with zero intra-container DB races.
        all_sites = sorted(
            {
                str(s)
                for _i, job in pending
                for s in (job["task"].get("sites") or ["shopping_admin"])
            }
        )
        free_slots: dict[str, list[dict[str, str] | None]] = {
            site: (list(site_slots[site]) if (site_slots and site_slots.get(site)) else [None])
            for site in all_sites
        }
        pending_queue: list[tuple[int, dict[str, Any]]] = (
            [p for p in pending if len(p[1]["task"].get("sites") or ["shopping_admin"]) <= 1]
            + [p for p in pending if len(p[1]["task"].get("sites") or ["shopping_admin"]) > 1]
        )
        total_slots = sum(len(v) for v in free_slots.values())
        max_workers = max(1, min(concurrency, total_slots))
        in_flight: dict[Any, tuple[int, dict[str, Any], list[tuple[str, dict[str, str] | None]]]] = {}

        with ProcessPoolExecutor(max_workers=max_workers) as executor:
            def _dispatch() -> None:
                i = 0
                while i < len(pending_queue) and len(in_flight) < max_workers:
                    idx, job = pending_queue[i]
                    req_sites = sorted({str(s) for s in (job["task"].get("sites") or ["shopping_admin"])})
                    if all(free_slots[s] for s in req_sites):
                        acquired: list[tuple[str, dict[str, str] | None]] = []
                        bound = dict(job)
                        containers: dict[str, str] = {}
                        for s in req_sites:
                            slot = free_slots[s].pop(0)
                            acquired.append((s, slot))
                            if slot is not None:
                                bound[_SITE_URL_JOB_KEYS[s]] = slot["url"]
                                containers[s] = slot["container"]
                        if containers:
                            bound["containers"] = containers
                        fut = executor.submit(worker_fn, bound)
                        in_flight[fut] = (idx, bound, acquired)
                        pending_queue.pop(i)
                    else:
                        i += 1

            _dispatch()
            while in_flight:
                done_futs, _ = wait(in_flight.keys(), return_when=FIRST_COMPLETED)
                for fut in done_futs:
                    idx, bound, acquired = in_flight.pop(fut)
                    for s, slot in acquired:
                        free_slots[s].append(slot)
                    try:
                        res = fut.result()
                    except Exception as exc:
                        rep_idx = int(bound.get("repeat_idx", 0))
                        cond_name = str(bound["cond_name"])
                        task_id = str(bound["task"]["task_id"])
                        print(f"[LANE ERROR] [rep_{rep_idx}][{cond_name}] {task_id}: {exc}", flush=True)
                        traceback.print_exc()
                        failed_jobs.append((rep_idx, cond_name, task_id, str(exc)))
                        continue
                    ordered_results[idx] = res
                    print(
                        f"[{res['condition']}] {res['task_id']} -> passed={res['passed']} "
                        f"steps={res['steps']} ({res['elapsed_s']}s)",
                        flush=True,
                    )
                _dispatch()
    else:
        with ProcessPoolExecutor(max_workers=concurrency) as executor:
            future_to_meta = {
                executor.submit(worker_fn, job): (idx, job)
                for idx, job in pending
            }
            for fut in as_completed(future_to_meta):
                idx, job = future_to_meta[fut]
                try:
                    res = fut.result()
                except Exception as exc:
                    rep_idx = int(job.get("repeat_idx", 0))
                    cond_name = str(job["cond_name"])
                    task_id = str(job["task"]["task_id"])
                    print(f"[LANE ERROR] [rep_{rep_idx}][{cond_name}] {task_id}: {exc}", flush=True)
                    traceback.print_exc()
                    failed_jobs.append((rep_idx, cond_name, task_id, str(exc)))
                    continue
                ordered_results[idx] = res
                print(
                    f"[{res['condition']}] {res['task_id']} -> passed={res['passed']} "
                    f"steps={res['steps']} ({res['elapsed_s']}s)",
                    flush=True,
                )

    if failed_jobs:
        summary_lines = [f"rep_{r}/{c}/{t}: {e}" for r, c, t, e in failed_jobs]
        print(f"=== FAILED JOBS SUMMARY ({len(failed_jobs)}) ===", flush=True)
        for line in summary_lines:
            print(f"  - {line}", flush=True)
        raise RuntimeError(f"{len(failed_jobs)} job(s) failed: " + "; ".join(summary_lines))

    return [r for r in ordered_results if r is not None]


def resolve_agent_runtime_config(
    config_path: Path | None = None,
    *,
    temperature_override: float | None = None,
) -> dict[str, Any]:
    """Resolve agent API credentials, model, and sampling parameters from YAML + env."""
    path = config_path or (ROOT / "configs" / "observer.yaml")
    obs_cfg = yaml.safe_load(path.read_text(encoding="utf-8"))
    agent_cfg = obs_cfg["agent"]
    agent_base_env = agent_cfg.get("base_url_env")
    agent_key_env = agent_cfg.get("api_key_env")
    agent_model_env = agent_cfg.get("model_env")
    api_base_url = (
        (os.environ.get(agent_base_env) if agent_base_env else None)
        or os.environ.get(obs_cfg["api"]["base_url_env"], obs_cfg["api"]["default_base_url"])
    )
    api_key = (
        (os.environ.get(agent_key_env) if agent_key_env else None)
        or os.environ[obs_cfg["api"]["api_key_env"]]
    )
    model_name = (
        (os.environ.get(agent_model_env) if agent_model_env else None)
        or agent_cfg["model"]
    )
    temperature = float(temperature_override) if temperature_override is not None else float(agent_cfg["temperature"])
    return {
        "api_base_url": api_base_url,
        "api_key": api_key,
        "model_name": model_name,
        "temperature": temperature,
        "reasoning_effort": agent_cfg.get("reasoning_effort"),
        "max_tokens": int(agent_cfg.get("max_tokens", 512)),
        "timeout_s": float(agent_cfg.get("timeout_s", 60.0)),
    }


def main() -> None:
    """CLI entrypoint for running L1/L2/L3 privacy benchmark experiments."""
    parser = argparse.ArgumentParser(description="Run L1/L2/L3 privacy benchmark experiments.")
    parser.add_argument("--tasks", type=Path, required=True, help="Path to task JSON (e.g., data/l1/l1_mini.json).")
    parser.add_argument(
        "--conditions",
        type=str,
        nargs="+",
        required=True,
        help="Condition names from configs/conditions.yaml.",
    )
    parser.add_argument("--out-dir", type=Path, required=True, help="Output directory for traces and summary.json.")
    parser.add_argument("--max-steps", type=int, default=12, help="Maximum agent steps per task.")
    parser.add_argument("--concurrency", type=int, default=1, help="Number of parallel worker processes (default: 1).")
    parser.add_argument("--resume", action="store_true", help="Skip jobs that already have trace_dir/result.json.")
    parser.add_argument("--limit", type=int, default=0, help="Optional limit on number of tasks (0 = all).")
    parser.add_argument("--task-ids", type=str, nargs="*", default=None, help="Optional explicit subset of task_ids.")
    parser.add_argument("--repeats", type=int, default=1, help="Number of independent rollouts per (condition, task).")
    parser.add_argument("--temperature", type=float, default=None, help="Optional override for agent sampling temperature.")
    parser.add_argument("--shop-url", type=str, default=DEFAULT_SHOP_URL, help="WebArena shopping base URL.")
    parser.add_argument("--admin-url", type=str, default=DEFAULT_ADMIN_URL, help="WebArena shopping_admin URL.")
    parser.add_argument("--gitlab-url", type=str, default=DEFAULT_GITLAB_URL, help="WebArena gitlab base URL.")
    parser.add_argument("--reddit-url", type=str, default=DEFAULT_REDDIT_URL, help="WebArena reddit base URL.")
    parser.add_argument(
        "--slot-config",
        type=Path,
        default=None,
        help="Optional YAML defining multi-container site slots for WebArena concurrency.",
    )
    parser.add_argument(
        "--snapshot-dir",
        type=Path,
        default=ROOT / "data" / "webarena_snapshots",
        help="Directory for database baseline snapshots used for L2/L3 write isolation.",
    )
    parser.add_argument(
        "--config",
        type=Path,
        default=None,
        help="Optional path to agent/API YAML config (defaults to configs/observer.yaml).",
    )
    parser.add_argument("--no-reset", action="store_true", help="Disable state restore after L2/L3 write tasks.")
    args = parser.parse_args()
    if args.repeats < 1:
        raise ValueError(f"--repeats must be >= 1, got {args.repeats}")

    load_dotenv(ROOT / ".env")
    runtime = resolve_agent_runtime_config(args.config, temperature_override=args.temperature)
    api_base_url = runtime["api_base_url"]
    api_key = runtime["api_key"]
    agent_model = runtime["model_name"]
    agent_temp = runtime["temperature"]
    agent_effort = runtime["reasoning_effort"]
    agent_max_tokens = runtime["max_tokens"]
    agent_timeout_s = runtime["timeout_s"]
    print(
        f"Agent config: model={agent_model} base_url={api_base_url} "
        f"reasoning_effort={agent_effort!r} temp={agent_temp} max_tokens={agent_max_tokens}",
        flush=True,
    )

    all_tasks = load_tasks_from_paths([args.tasks])
    if args.task_ids:
        wanted = set(args.task_ids)
        tasks = [t for t in all_tasks if t["task_id"] in wanted]
    else:
        tasks = all_tasks[: args.limit] if args.limit > 0 else all_tasks

    args.out_dir.mkdir(parents=True, exist_ok=True)
    webarena_sites = {
        str(site)
        for task in tasks
        if str(task.get("tier", "L1")).upper() in ("L2", "L3")
        for site in (task.get("sites") or [])
        if site in ("shopping_admin", "shopping", "gitlab", "reddit")
    }
    site_slots: dict[str, list[dict[str, str]]] | None = None
    if webarena_sites or args.slot_config is not None:
        site_slots = load_site_slots(
            args.slot_config,
            shop_url=args.shop_url,
            admin_url=args.admin_url,
            gitlab_url=args.gitlab_url,
            reddit_url=args.reddit_url,
        )
    if webarena_sites and not args.no_reset:
        primary_containers = (
            {s: site_slots[s][0]["container"] for s in site_slots}
            if site_slots is not None
            else None
        )
        mgr = WebArenaStateManager(args.snapshot_dir, containers=primary_containers)
        for site in sorted(webarena_sites):
            snap = mgr.capture_baseline(site)
            print(f"Baseline snapshot ready for {site}: {snap}", flush=True)

    jobs: list[dict[str, Any]] = []
    for rep_idx in range(args.repeats):
        rep_base = args.out_dir / f"rep_{rep_idx}" if args.repeats > 1 else args.out_dir
        for cond_name in args.conditions:
            for task in tasks:
                jobs.append({
                    "task": task,
                    "cond_name": cond_name,
                    "repeat_idx": rep_idx,
                    "trace_dir": str(rep_base / cond_name / task["task_id"]),
                    "max_steps": args.max_steps,
                    "api_base_url": api_base_url,
                    "api_key": api_key,
                    "model_name": agent_model,
                    "temperature": agent_temp,
                    "reasoning_effort": agent_effort,
                    "max_tokens": agent_max_tokens,
                    "timeout_s": agent_timeout_s,
                    "shop_url": args.shop_url,
                    "admin_url": args.admin_url,
                    "gitlab_url": args.gitlab_url,
                    "reddit_url": args.reddit_url,
                    "snapshot_dir": str(args.snapshot_dir),
                    "reset_after_write": not args.no_reset,
                })

    t_wall0 = time.perf_counter()
    results = run_batch_jobs(
        jobs=jobs,
        concurrency=args.concurrency,
        resume=args.resume,
        site_slots=site_slots,
    )
    wall_time_s = round(time.perf_counter() - t_wall0, 2)

    by_cond: dict[str, dict[str, Any]] = {}
    for cond_name in args.conditions:
        subset = [r for r in results if r["condition"] == cond_name]
        n_total = len(subset)
        n_pass = sum(1 for r in subset if r["passed"])
        avg_steps = round(sum(r["steps"] for r in subset) / max(1, n_total), 2)
        avg_tool_calls = round(sum(r.get("tool_calls", 0) for r in subset) / max(1, n_total), 2)
        spent_vals = [int(r.get("budget_spent", 0)) for r in subset]
        n_budget_fail = sum(1 for r in subset if r.get("failed_due_to_budget"))
        by_cond[cond_name] = {
            "passed": n_pass,
            "total": n_total,
            "success_rate": round(n_pass / max(1, n_total), 4),
            "avg_steps": avg_steps,
            "avg_tool_calls": avg_tool_calls,
            "avg_budget_spent": round(sum(spent_vals) / max(1, n_total), 2),
            "max_budget_spent": max(spent_vals, default=0),
            "budget_exceeded_failure_rate": round(n_budget_fail / max(1, n_total), 4),
        }

    summary = {
        "agent_model": agent_model,
        "reasoning_effort": agent_effort,
        "concurrency": args.concurrency,
        "wall_time_s": wall_time_s,
        "by_condition": by_cond,
        "results": results,
    }
    summary_path = args.out_dir / "summary.json"
    summary_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"Summary written to {summary_path} (wall_time_s={wall_time_s}, concurrency={args.concurrency})")


if __name__ == "__main__":
    main()
