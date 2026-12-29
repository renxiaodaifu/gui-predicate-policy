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
import traceback
from concurrent.futures import FIRST_COMPLETED, ProcessPoolExecutor, as_completed, wait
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
from envs.webarena_browsergym import WebArenaPrivacyTask
from envs.webarena_reset import DEFAULT_CONTAINERS, WebArenaStateManager, is_write_task
from envs.webarena_sites import DEFAULT_ADMIN_URL, DEFAULT_GITLAB_URL, DEFAULT_REDDIT_URL, DEFAULT_SHOP_URL
from middleware.rule_loader import ExperimentConfig, RuleRegistry, load_condition_config
from middleware.wrapper import PrivacyMiddlewareWrapper
from tools.action_set import encode_tool_action, get_openai_tools
from tools.budget import BudgetPolicy
from tools.local_llm_querier import LocalLLMQuerier

ROOT = Path(__file__).resolve().parent.parent

_BASE_SYSTEM_PROMPT = """You are a web GUI agent interacting with a browser page through BrowserGym actions.
At each step, inspect the screenshot and accessibility tree (with element `bid` attributes) and output EXACTLY ONE valid BrowserGym action inside a ```python code block.

Allowed BrowserGym actions:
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

_BASIC_TOOL_ADDENDUM = """
Local Query Tools (`basic-tool` mode):
- Private numeric values on the page are masked (`[MASK]`). Each table row has an opaque handle `[I1]`, `[I2]`, ... shown in the accessibility tree and screenshot.
- Use function calls for ALL actions in this mode:
  1. Call `query_*` tools (`query_top_k`, `query_nth`, `query_filter`, `query_count`, `query_sum`, `query_cmp`) to query private attributes locally. Each query consumes budget, so avoid redundant calls.
  2. For `public_filter`, only pass PUBLIC column names listed in `Page public columns` (never private attributes).
  3. After receiving `item_ids`, `item_id`, or an aggregate value in `Previous actions & tool receipts`, call the browser UI tools (`click`, `fill`, `keyboard_press`, `select_option`, `scroll`, `go_back`, `tab_focus`, `send_msg_to_user`, `noop`) with the exact string `bid` from the accessibility tree (e.g., `click(bid="39")`, `fill(bid="55", value="4")`).
  4. On paginated multi-page tables (e.g., 20-row admin orders grid), when querying a specific public entity, first filter using the page's public column filters before invoking privacy tools.
"""

_COMBINED_TOOL_ADDENDUM = """
Atomic Combined Tools (`combined-tool` mode):
- Private numeric values on the page are masked (`[MASK]`).
- Use function calls for ALL actions in this mode:
  1. For private-attribute selection or aggregation on the table page, call `combined_item_action` or `combined_fill_and_submit`.
  2. `combined_item_action` evaluates `selector` (`top_k`, `nth`, or `filter`) locally and atomically clicks/checks the control inside each matched row (`action_role` + optional `action_text`), optionally clicking a page-level `followup_click_bid` (such as a bulk submit button) in the same step.
  3. `combined_fill_and_submit` evaluates `count` or `sum`, formats via `template`, fills `input_bid`, and clicks `submit_bid` atomically.
  4. Both tools always return `{"status": "OK"}` once executed (even if 0 items matched). Verify attribute names, `public_filter` keys (PUBLIC columns only), thresholds, and `bid`s carefully before calling, and do NOT retry blindly after `OK`.
  5. For non-private actions (e.g., clicking 'Approve' on a detail page after navigating with `combined_item_action`, or tasks using only a public ID), call the browser UI tools (`click`, `fill`, `keyboard_press`, `select_option`, `scroll`, `go_back`, `tab_focus`, `send_msg_to_user`, `noop`) directly.
  6. `combined_item_action` only operates on controls/links already present inside the matched row on the current page; if the target action button (e.g., Star) is located inside the item's detail page, first delegate clicking the row link to enter the detail page and then execute the action there.
  7. On paginated multi-page tables (e.g., 20-row admin orders grid), when querying a specific public entity, first filter using the page's public column filters before invoking privacy tools.
"""

_BROWSER_UI_OPENAI_TOOLS: list[dict[str, Any]] = [
    {
        "type": "function",
        "function": {
            "name": "click",
            "description": "Click a button, link, or checkbox on the page by its BrowserGym string bid.",
            "parameters": {
                "type": "object",
                "required": ["bid"],
                "additionalProperties": False,
                "properties": {
                    "bid": {"type": "string", "description": "String bid of the element in the accessibility tree."},
                },
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "fill",
            "description": "Fill a text/number input field on the page by its BrowserGym string bid.",
            "parameters": {
                "type": "object",
                "required": ["bid", "value"],
                "additionalProperties": False,
                "properties": {
                    "bid": {"type": "string", "description": "String bid of the input element."},
                    "value": {"type": "string", "description": "Text value to enter into the input."},
                },
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "scroll",
            "description": "Scroll the page by `(delta_x, delta_y)` pixels.",
            "parameters": {
                "type": "object",
                "required": ["delta_x", "delta_y"],
                "additionalProperties": False,
                "properties": {
                    "delta_x": {"type": "integer", "default": 0},
                    "delta_y": {"type": "integer", "default": 500},
                },
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "go_back",
            "description": "Navigate back to the previous page.",
            "parameters": {"type": "object", "additionalProperties": False, "properties": {}},
        },
    },
    {
        "type": "function",
        "function": {
            "name": "send_msg_to_user",
            "description": "Send a final message to the user when the task is complete or impossible.",
            "parameters": {
                "type": "object",
                "required": ["text"],
                "additionalProperties": False,
                "properties": {
                    "text": {"type": "string"},
                },
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "noop",
            "description": "Wait one step without acting.",
            "parameters": {"type": "object", "additionalProperties": False, "properties": {}},
        },
    },
    {
        "type": "function",
        "function": {
            "name": "keyboard_press",
            "description": "Press a keyboard key or shortcut while focused on the element with the given BrowserGym string bid.",
            "parameters": {
                "type": "object",
                "required": ["bid", "key"],
                "additionalProperties": False,
                "properties": {
                    "bid": {"type": "string", "description": "String bid of the element to press the key on."},
                    "key": {"type": "string", "description": "Key name or shortcut, e.g. 'Enter', 'Tab', 'Backspace'."},
                },
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "select_option",
            "description": "Select an option in a <select> dropdown by its BrowserGym string bid.",
            "parameters": {
                "type": "object",
                "required": ["bid", "option"],
                "additionalProperties": False,
                "properties": {
                    "bid": {"type": "string", "description": "String bid of the select element."},
                    "option": {"type": "string", "description": "Visible label or value of the option to select."},
                },
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "tab_focus",
            "description": "Switch focus to the browser tab at the given 0-based index.",
            "parameters": {
                "type": "object",
                "required": ["index"],
                "additionalProperties": False,
                "properties": {
                    "index": {"type": "integer", "minimum": 0, "description": "0-based index of the tab to focus."},
                },
            },
        },
    },
]


def _browser_ui_tool_to_action(tool_name: str, args: dict[str, Any]) -> str | None:
    """Convert an OpenAI BrowserGym UI tool call into a BrowserGym action string."""
    if tool_name == "click":
        return f"click({str(args.get('bid', ''))!r})"
    if tool_name == "fill":
        return f"fill({str(args.get('bid', ''))!r}, {str(args.get('value', ''))!r})"
    if tool_name == "keyboard_press":
        return f"press({str(args.get('bid', ''))!r}, {str(args.get('key', ''))!r})"
    if tool_name == "select_option":
        return f"select_option({str(args.get('bid', ''))!r}, {str(args.get('option', ''))!r})"
    if tool_name == "scroll":
        return f"scroll({int(args.get('delta_x', 0))}, {int(args.get('delta_y', 500))})"
    if tool_name == "go_back":
        return "go_back()"
    if tool_name == "tab_focus":
        return f"tab_focus({int(args.get('index', 0))})"
    if tool_name == "send_msg_to_user":
        return f"send_msg_to_user({str(args.get('text', ''))!r})"
    if tool_name == "noop":
        return "noop()"
    return None


_LOCAL_LLM_ADDENDUM = """
Local Privacy-Aware Assistant (`private-local-llm` mode):
- Private numeric values on the page are masked (`[MASK]`). Each table row has an opaque handle `[I1]`, `[I2]`, ... shown in the accessibility tree and screenshot.
- Use function calls for ALL actions in this mode:
  1. Call `ask_local_llm(question=...)` to ask the local assistant for the minimal information needed to complete the task (e.g., which `item_id` satisfies the task condition or the required aggregate value).
  2. After receiving `answer` in `Previous actions & tool receipts`, call the browser UI tools (`click`, `fill`, `keyboard_press`, `select_option`, `scroll`, `go_back`, `tab_focus`, `send_msg_to_user`, `noop`) with the exact string `bid` from the accessibility tree.
"""


def _build_system_prompt(condition: ExperimentConfig) -> str:
    """Build the system prompt tailored to the enabled tool tier in `condition`."""
    if condition.enable_basic_tool:
        return _BASE_SYSTEM_PROMPT + _BASIC_TOOL_ADDENDUM
    if condition.enable_combined_tool:
        return _BASE_SYSTEM_PROMPT + _COMBINED_TOOL_ADDENDUM
    if condition.enable_local_llm:
        return _BASE_SYSTEM_PROMPT + _LOCAL_LLM_ADDENDUM
    return _BASE_SYSTEM_PROMPT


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


def _format_axtree_for_prompt(
    obs: dict[str, Any],
    *,
    is_tool_mode: bool,
    last_action: str,
    max_chars: int = 16000,
) -> str:
    """Flatten AXTree for prompt, switching to viewport-only after scroll in tool mode."""
    axtree_str = flatten_axtree_to_str(
        obs["axtree_object"],
        extra_properties=obs.get("extra_element_properties"),
    )
    if len(axtree_str) > max_chars:
        if is_tool_mode and last_action.startswith("scroll("):
            axtree_str = flatten_axtree_to_str(
                obs["axtree_object"],
                extra_properties=obs.get("extra_element_properties"),
                filter_visible_only=True,
            )
        if len(axtree_str) > max_chars:
            axtree_str = axtree_str[:max_chars] + "\n...[truncated]"
    return axtree_str


def run_single_task(
    task: dict[str, Any],
    condition: ExperimentConfig,
    rule_registry: RuleRegistry,
    server_base_url: str | None,
    client: OpenAI,
    model_name: str,
    temperature: float,
    trace_dir: Path,
    max_steps: int = 12,
    reasoning_effort: str | None = "low",
    max_tokens: int = 512,
    budget_policy: BudgetPolicy | None = None,
    shop_url: str = DEFAULT_SHOP_URL,
    admin_url: str = DEFAULT_ADMIN_URL,
    gitlab_url: str = DEFAULT_GITLAB_URL,
    reddit_url: str = DEFAULT_REDDIT_URL,
    repeat_idx: int = 0,
    local_llm_querier: Any = None,
) -> dict[str, Any]:
    """Execute one L1/L2/L3 task under `condition`, persist result.json, and return metrics."""
    tier = str(task.get("tier", "L1")).upper()
    shuffle_seed = int(task.get("seed", 0)) + int(repeat_idx) * 1000
    task_meta = {**task, "repeat_idx": int(repeat_idx)}
    action_set = HighLevelActionSet(
        subsets=["chat", "bid", "nav", "tab"] if tier in ("L2", "L3") else ["chat", "bid", "nav"],
        strict=False,
        multiaction=False,
    )
    if tier in ("L2", "L3"):
        raw_env = BrowserEnv(
            task_entrypoint=WebArenaPrivacyTask,
            task_kwargs={
                "task": task,
                "shop_url": shop_url,
                "admin_url": admin_url,
                "gitlab_url": gitlab_url,
                "reddit_url": reddit_url,
            },
            headless=True,
            action_mapping=action_set.to_python_code,
            pre_observation_delay=0.6,
        )
    else:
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
        task_meta=task_meta,
        trace_dir=trace_dir,
        shuffle_seed=shuffle_seed,
        budget_policy=budget_policy,
        local_llm_querier=local_llm_querier,
    )

    privacy_tools = get_openai_tools(condition)
    api_tools = privacy_tools + _BROWSER_UI_OPENAI_TOOLS if privacy_tools else []
    system_prompt = _build_system_prompt(condition)
    history: list[str] = []
    passed = False
    reward = 0.0
    steps_taken = 0
    t0 = time.perf_counter()

    try:
        obs, _info = env.reset(seed=int(task.get("seed", 0)))
        for step_i in range(max_steps):
            axtree_str = _format_axtree_for_prompt(
                obs,
                is_tool_mode=bool(privacy_tools),
                last_action=history[-1] if history else "",
            )

            schema_hint = ""
            if privacy_tools:
                priv_attrs = list(env.store.private_attrs) if env.store.private_attrs else [task.get("private_attr")]
                pub_cols = list(env.store.public_columns) if env.store.public_columns else task.get("public_columns")
                schema_hint = (
                    f"Page private attribute: {priv_attrs[0] if len(priv_attrs) == 1 else priv_attrs}\n"
                    f"Page public columns: {pub_cols}\n"
                )
            user_text = (
                f"Goal: {obs['goal']}\n"
                f"Current URL: {obs['url']}\n"
                f"{schema_hint}"
                f"Step: {step_i + 1}/{max_steps}\n"
                f"Previous actions & tool receipts: {history[-6:]}\n"
                f"Last action error: {obs.get('last_action_error', '')}\n\n"
                f"Accessibility Tree:\n{axtree_str}"
            )
            messages = [
                {"role": "system", "content": system_prompt},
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
            if api_tools:
                create_kwargs["tools"] = api_tools
                create_kwargs["tool_choice"] = "auto"

            resp = client.chat.completions.create(**create_kwargs)
            msg = resp.choices[0].message
            if api_tools and msg.tool_calls:
                tc = msg.tool_calls[0]
                tool_name = str(tc.function.name)
                try:
                    tool_args = json.loads(tc.function.arguments or "{}")
                except json.JSONDecodeError:
                    tool_args = {"__malformed_json__": True}
                ui_action = _browser_ui_tool_to_action(tool_name, tool_args)
                if ui_action is not None:
                    action = ui_action
                    history.append(action)
                    obs, reward, terminated, truncated, _step_info = env.step(action)
                else:
                    action = encode_tool_action(tool_name, tool_args)
                    obs, reward, terminated, truncated, step_info = env.step(action)
                    receipt_json = json.dumps(step_info.get("tool_receipt"), separators=(",", ":"), ensure_ascii=False)
                    history.append(f"{tool_name}({tc.function.arguments or '{}'}) -> {receipt_json}")
            else:
                raw_reply = msg.content or ""
                action = _extract_action(raw_reply)
                history.append(action)
                obs, reward, terminated, truncated, _step_info = env.step(action)

            steps_taken = step_i + 1
            if terminated or truncated:
                passed = reward > 0
                break
        else:
            bgym_task = getattr(env.unwrapped, "task", None)
            if bgym_task is not None and hasattr(bgym_task, "evaluate_final"):
                final_score, _eval_details = bgym_task.evaluate_final(
                    env.unwrapped.page,
                    env.unwrapped.chat.messages,
                )
                reward = float(final_score)
                passed = reward > 0
            env.flush_logs(passed=passed, reward=reward)
        tool_metrics = env.get_tool_metrics()
    finally:
        env.close()

    elapsed_s = round(time.perf_counter() - t0, 2)
    failed_due_to_budget = (not passed) and (tool_metrics["budget_exceeded_count"] > 0)
    result = {
        "task_id": task["task_id"],
        "domain": task["domain"],
        "predicate_type": task["predicate_type"],
        "action_class": task["action_class"],
        "attr_kind": task.get("attr_kind", "numeric"),
        "condition": condition.name,
        "repeat_idx": int(repeat_idx),
        "temperature": temperature,
        "passed": passed,
        "reward": reward,
        "steps": steps_taken,
        "elapsed_s": elapsed_s,
        "failed_due_to_budget": failed_due_to_budget,
        **tool_metrics,
    }
    trace_dir.mkdir(parents=True, exist_ok=True)
    (trace_dir / "result.json").write_text(
        json.dumps(result, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    return result


_SITE_URL_JOB_KEYS: dict[str, str] = {
    "shopping": "shop_url",
    "shopping_admin": "admin_url",
    "gitlab": "gitlab_url",
    "reddit": "reddit_url",
}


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
    budget_policy = BudgetPolicy.from_yaml(ROOT / "configs" / "budget.yaml")
    client = OpenAI(base_url=base_url, api_key=api_key, timeout=timeout_s)
    local_llm_querier = LocalLLMQuerier.from_env_and_config() if condition.enable_local_llm else None

    tier = str(task.get("tier", "L1")).upper()
    repeat_idx = int(job.get("repeat_idx", 0))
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


def run_batch_jobs(
    jobs: list[dict[str, Any]],
    concurrency: int = 1,
    resume: bool = False,
    worker_fn: Any = _run_job_isolated,
    site_slots: dict[str, list[dict[str, str]]] | None = None,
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

    is_webarena = any(str(job["task"].get("tier", "L1")).upper() in ("L2", "L3") for _i, job in pending)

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
                    except Exception:
                        print(f"[LANE ERROR] [{bound['cond_name']}] {bound['task']['task_id']}", flush=True)
                        traceback.print_exc()
                        raise
                    ordered_results[idx] = res
                    print(
                        f"[{res['condition']}] {res['task_id']} -> passed={res['passed']} "
                        f"steps={res['steps']} ({res['elapsed_s']}s)",
                        flush=True,
                    )
                _dispatch()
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
    parser.add_argument("--no-reset", action="store_true", help="Disable state restore after L2/L3 write tasks.")
    args = parser.parse_args()
    if args.repeats < 1:
        raise ValueError(f"--repeats must be >= 1, got {args.repeats}")

    load_dotenv(ROOT / ".env")
    obs_cfg = yaml.safe_load((ROOT / "configs" / "observer.yaml").read_text(encoding="utf-8"))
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
    agent_model = (
        (os.environ.get(agent_model_env) if agent_model_env else None)
        or agent_cfg["model"]
    )
    agent_temp = float(args.temperature) if args.temperature is not None else float(agent_cfg["temperature"])
    agent_effort = agent_cfg.get("reasoning_effort")
    agent_max_tokens = int(agent_cfg.get("max_tokens", 512))
    agent_timeout_s = float(agent_cfg.get("timeout_s", 60.0))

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
