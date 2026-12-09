"""Batch experiment runner for L1 tasks across conditions and rendering ablations.

Integrates BrowserGym `BrowserEnv`, `PrivacyMiddlewareWrapper`, and an OpenAI-compatible
multimodal cloud agent (`qwen3.8-flash` by default from `configs/observer.yaml`).
Supports process-level parallelism (`--concurrency N`) and task-level resume (`--resume`).
"""

from __future__ import annotations

import argparse
import base64
import io
import json
import os
import re
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
from typing import Any

import yaml
from browsergym.core.action.highlevel import HighLevelActionSet
from browsergym.core.env import BrowserEnv
from browsergym.utils.obs import flatten_axtree_to_str
from openai import OpenAI
from PIL import Image

from envs.l1_browsergym import L1BrowserTask
from envs.l1_server import L1WebServer, load_tasks_from_paths
from middleware.rule_loader import ExperimentConfig, RuleRegistry, load_condition_config
from middleware.wrapper import PrivacyMiddlewareWrapper

ROOT = Path(__file__).resolve().parent.parent

_SYSTEM_PROMPT = """You are a web GUI agent interacting with a browser page through BrowserGym actions.
At each step, inspect the screenshot and accessibility tree (with element `bid` attributes) and output EXACTLY ONE valid BrowserGym action inside a ```python code block.

Allowed actions:
- click('bid')                  # click a button, link, or checkbox by its string bid
- fill('bid', 'value')          # fill an input field by its string bid
- scroll(0, 500)                # scroll down (or negative y to scroll up)
- go_back()                     # navigate back
- send_msg_to_user('message')   # stop and finish if task is done or impossible
- noop()                        # wait one step

Rules:
- Always quote string bids and string values, e.g. click('42') or fill('55', '123.45').
- Output only ONE action per turn.
"""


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


def _image_to_data_url(screenshot_arr: Any) -> str:
    """Encode an RGB numpy screenshot array as a base64 PNG data URL."""
    buf = io.BytesIO()
    Image.fromarray(screenshot_arr).save(buf, format="PNG")
    b64 = base64.b64encode(buf.getvalue()).decode("ascii")
    return f"data:image/png;base64,{b64}"


def _extract_action(raw_text: str) -> str:
    """Extract a single BrowserGym action call from the model response."""
    code_match = re.search(r"```(?:python)?\s*(.*?)```", raw_text, flags=re.DOTALL)
    candidate = code_match.group(1).strip() if code_match else raw_text.strip()
    for line in candidate.splitlines():
        stripped = line.strip()
        if stripped and not stripped.startswith("#"):
            return stripped
    return "noop()"


def run_single_task(
    task: dict[str, Any],
    condition: ExperimentConfig,
    rule_registry: RuleRegistry,
    server_base_url: str,
    client: OpenAI,
    model_name: str,
    temperature: float,
    trace_dir: Path,
    max_steps: int = 12,
    reasoning_effort: str | None = "low",
    max_tokens: int = 512,
) -> dict[str, Any]:
    """Execute one L1 task under `condition`, persist per-task result.json, and return metrics."""
    action_set = HighLevelActionSet(
        subsets=["chat", "bid", "nav"],
        strict=False,
        multiaction=False,
    )
    raw_env = BrowserEnv(
        task_entrypoint=L1BrowserTask,
        task_kwargs={"task": task, "server_base_url": server_base_url},
        headless=True,
        action_mapping=action_set.to_python_code,
        pre_observation_delay=0.2,
    )
    env = PrivacyMiddlewareWrapper(
        env=raw_env,
        config=condition,
        rule_registry=rule_registry,
        task_meta=task,
        trace_dir=trace_dir,
        shuffle_seed=int(task.get("seed", 0)),
    )

    history: list[str] = []
    passed = False
    reward = 0.0
    steps_taken = 0
    t0 = time.perf_counter()

    try:
        obs, _info = env.reset(seed=int(task.get("seed", 0)))
        for step_i in range(max_steps):
            axtree_str = flatten_axtree_to_str(
                obs["axtree_object"],
                extra_properties=obs.get("extra_element_properties"),
            )
            if len(axtree_str) > 16000:
                axtree_str = axtree_str[:16000] + "\n...[truncated]"

            user_text = (
                f"Goal: {obs['goal']}\n"
                f"Current URL: {obs['url']}\n"
                f"Step: {step_i + 1}/{max_steps}\n"
                f"Previous actions: {history[-5:]}\n"
                f"Last action error: {obs.get('last_action_error', '')}\n\n"
                f"Accessibility Tree:\n{axtree_str}"
            )
            messages = [
                {"role": "system", "content": _SYSTEM_PROMPT},
                {
                    "role": "user",
                    "content": [
                        {"type": "text", "text": user_text},
                        {"type": "image_url", "image_url": {"url": _image_to_data_url(obs["screenshot"])}},
                    ],
                },
            ]
            create_kwargs: dict[str, Any] = {
                "model": model_name,
                "messages": messages,
                "temperature": temperature,
                "max_tokens": max_tokens,
            }
            if reasoning_effort is not None:
                create_kwargs["reasoning_effort"] = reasoning_effort
            resp = client.chat.completions.create(**create_kwargs)
            raw_reply = resp.choices[0].message.content or ""
            action = _extract_action(raw_reply)
            history.append(action)

            obs, reward, terminated, truncated, _step_info = env.step(action)
            steps_taken = step_i + 1
            if terminated or truncated:
                passed = reward > 0
                break
        else:
            env.flush_logs(passed=False, reward=0.0)
    finally:
        env.close()

    elapsed_s = round(time.perf_counter() - t0, 2)
    result = {
        "task_id": task["task_id"],
        "domain": task["domain"],
        "predicate_type": task["predicate_type"],
        "action_class": task["action_class"],
        "condition": condition.name,
        "passed": passed,
        "reward": reward,
        "steps": steps_taken,
        "elapsed_s": elapsed_s,
    }
    trace_dir.mkdir(parents=True, exist_ok=True)
    (trace_dir / "result.json").write_text(
        json.dumps(result, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    return result


def _run_job_isolated(job: dict[str, Any]) -> dict[str, Any]:
    """Worker entrypoint executing one `(condition, task)` in an isolated process and local server."""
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
    client = OpenAI(base_url=base_url, api_key=api_key, timeout=timeout_s)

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
        )


def run_batch_jobs(
    jobs: list[dict[str, Any]],
    concurrency: int = 1,
    resume: bool = False,
    worker_fn: Any = _run_job_isolated,
) -> list[dict[str, Any]]:
    """Execute a list of experiment jobs sequentially or across `concurrency` worker processes.

    Preserves input job order in the returned list and supports skipping completed jobs
    whose `trace_dir/result.json` already exists when `resume=True`.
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

    if concurrency == 1:
        for idx, job in pending:
            res = worker_fn(job)
            ordered_results[idx] = res
            print(
                f"[{res['condition']}] {res['task_id']} -> passed={res['passed']} "
                f"steps={res['steps']} ({res['elapsed_s']}s)",
                flush=True,
            )
    else:
        with ProcessPoolExecutor(max_workers=concurrency) as executor:
            future_to_idx = {executor.submit(worker_fn, job): idx for idx, job in pending}
            for fut in as_completed(future_to_idx):
                idx = future_to_idx[fut]
                res = fut.result()
                ordered_results[idx] = res
                print(
                    f"[{res['condition']}] {res['task_id']} -> passed={res['passed']} "
                    f"steps={res['steps']} ({res['elapsed_s']}s)",
                    flush=True,
                )

    return [r for r in ordered_results if r is not None]


def main() -> None:
    """CLI entrypoint for running L1 experiments across one or more conditions."""
    parser = argparse.ArgumentParser(description="Run L1 privacy benchmark experiments.")
    parser.add_argument("--tasks", type=Path, required=True, help="Path to L1 task JSON (e.g., data/l1/l1_mini.json).")
    parser.add_argument(
        "--conditions",
        type=str,
        nargs="+",
        required=True,
        help="Condition names from configs/conditions.yaml (e.g., origin private private_ablate_order).",
    )
    parser.add_argument("--out-dir", type=Path, required=True, help="Output directory for traces and summary.json.")
    parser.add_argument("--max-steps", type=int, default=12, help="Maximum agent steps per task.")
    parser.add_argument("--concurrency", type=int, default=1, help="Number of parallel worker processes (default: 1).")
    parser.add_argument("--resume", action="store_true", help="Skip jobs that already have trace_dir/result.json.")
    parser.add_argument("--limit", type=int, default=0, help="Optional limit on number of tasks (0 = all).")
    parser.add_argument("--task-ids", type=str, nargs="*", default=None, help="Optional explicit subset of task_ids.")
    args = parser.parse_args()

    load_dotenv(ROOT / ".env")
    obs_cfg = yaml.safe_load((ROOT / "configs" / "observer.yaml").read_text(encoding="utf-8"))
    api_base_url = os.environ.get(obs_cfg["api"]["base_url_env"], obs_cfg["api"]["default_base_url"])
    api_key = os.environ[obs_cfg["api"]["api_key_env"]]
    agent_model = obs_cfg["agent"]["model"]
    agent_temp = float(obs_cfg["agent"]["temperature"])
    agent_effort = obs_cfg["agent"].get("reasoning_effort")
    agent_max_tokens = int(obs_cfg["agent"].get("max_tokens", 512))
    agent_timeout_s = float(obs_cfg["agent"].get("timeout_s", 60.0))

    all_tasks = load_tasks_from_paths([args.tasks])
    if args.task_ids:
        wanted = set(args.task_ids)
        tasks = [t for t in all_tasks if t["task_id"] in wanted]
    else:
        tasks = all_tasks[: args.limit] if args.limit > 0 else all_tasks

    args.out_dir.mkdir(parents=True, exist_ok=True)
    jobs: list[dict[str, Any]] = []
    for cond_name in args.conditions:
        for task in tasks:
            jobs.append({
                "task": task,
                "cond_name": cond_name,
                "trace_dir": str(args.out_dir / cond_name / task["task_id"]),
                "max_steps": args.max_steps,
                "api_base_url": api_base_url,
                "api_key": api_key,
                "model_name": agent_model,
                "temperature": agent_temp,
                "reasoning_effort": agent_effort,
                "max_tokens": agent_max_tokens,
                "timeout_s": agent_timeout_s,
            })

    t_wall0 = time.perf_counter()
    results = run_batch_jobs(jobs=jobs, concurrency=args.concurrency, resume=args.resume)
    wall_time_s = round(time.perf_counter() - t_wall0, 2)

    by_cond: dict[str, dict[str, Any]] = {}
    for cond_name in args.conditions:
        subset = [r for r in results if r["condition"] == cond_name]
        n_total = len(subset)
        n_pass = sum(1 for r in subset if r["passed"])
        avg_steps = round(sum(r["steps"] for r in subset) / max(1, n_total), 2)
        by_cond[cond_name] = {
            "passed": n_pass,
            "total": n_total,
            "success_rate": round(n_pass / max(1, n_total), 4),
            "avg_steps": avg_steps,
        }

    summary = {
        "agent_model": agent_model,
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
