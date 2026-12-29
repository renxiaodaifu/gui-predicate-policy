"""Single-episode cloud agent interaction loop for BrowserGym + PrivacyMiddlewareWrapper.

Encapsulates system prompts, BrowserGym UI OpenAI function-calling schemas, AXTree
prompt formatting, and `run_single_task`. Process-level concurrency, WebArena slot
scheduling, and CLI orchestration live in `runner.run_experiment`.
"""

from __future__ import annotations

import base64
import io
import json
import re
import time
from pathlib import Path
from typing import Any

from browsergym.core.action.highlevel import HighLevelActionSet
from browsergym.core.env import BrowserEnv
from browsergym.utils.obs import flatten_axtree_to_str
from openai import OpenAI
from PIL import Image

from envs.l1_browsergym import L1BrowserTask
from envs.webarena_browsergym import WebArenaPrivacyTask
from envs.webarena_sites import (
    DEFAULT_ADMIN_URL,
    DEFAULT_GITLAB_URL,
    DEFAULT_REDDIT_URL,
    DEFAULT_SHOP_URL,
)
from middleware.rule_loader import ExperimentConfig, RuleRegistry
from middleware.wrapper import PrivacyMiddlewareWrapper
from tools.action_set import encode_tool_action, get_openai_tools
from tools.budget import BudgetPolicy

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

_LOCAL_LLM_ADDENDUM = """
Local Privacy-Aware Assistant (`private-local-llm` mode):
- Private numeric values on the page are masked (`[MASK]`). Each table row has an opaque handle `[I1]`, `[I2]`, ... shown in the accessibility tree and screenshot.
- Use function calls for ALL actions in this mode:
  1. Call `ask_local_llm(question=...)` to ask the local assistant for the minimal information needed to complete the task (e.g., which `item_id` satisfies the task condition or the required aggregate value).
  2. After receiving `answer` in `Previous actions & tool receipts`, call the browser UI tools (`click`, `fill`, `keyboard_press`, `select_option`, `scroll`, `go_back`, `tab_focus`, `send_msg_to_user`, `noop`) with the exact string `bid` from the accessibility tree.
"""

BROWSER_UI_OPENAI_TOOLS: list[dict[str, Any]] = [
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


def browser_ui_tool_to_action(tool_name: str, args: dict[str, Any]) -> str | None:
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


def build_system_prompt(condition: ExperimentConfig) -> str:
    """Build the system prompt tailored to the enabled tool tier in `condition`."""
    if condition.enable_basic_tool:
        return _BASE_SYSTEM_PROMPT + _BASIC_TOOL_ADDENDUM
    if condition.enable_combined_tool:
        return _BASE_SYSTEM_PROMPT + _COMBINED_TOOL_ADDENDUM
    if condition.enable_local_llm:
        return _BASE_SYSTEM_PROMPT + _LOCAL_LLM_ADDENDUM
    return _BASE_SYSTEM_PROMPT


def _image_to_data_url(screenshot_arr: Any) -> str:
    """Encode an RGB numpy screenshot array as a base64 PNG data URL."""
    buf = io.BytesIO()
    Image.fromarray(screenshot_arr).save(buf, format="PNG")
    b64 = base64.b64encode(buf.getvalue()).decode("ascii")
    return f"data:image/png;base64,{b64}"


def extract_action(raw_text: str) -> str:
    """Extract a single BrowserGym action call from the model response."""
    code_match = re.search(r"```(?:python)?\s*(.*?)```", raw_text, flags=re.DOTALL)
    candidate = code_match.group(1).strip() if code_match else raw_text.strip()
    for line in candidate.splitlines():
        stripped = line.strip()
        if stripped and not stripped.startswith("#"):
            return stripped
    return "noop()"


def format_axtree_for_prompt(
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
    """Execute one L1/L2/L3 task under `condition`, persist `result.json`, and return metrics."""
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
    api_tools = privacy_tools + BROWSER_UI_OPENAI_TOOLS if privacy_tools else []
    system_prompt = build_system_prompt(condition)
    history: list[str] = []
    passed = False
    reward = 0.0
    steps_taken = 0
    t0 = time.perf_counter()

    try:
        obs, _info = env.reset(seed=int(task.get("seed", 0)))
        for step_i in range(max_steps):
            axtree_str = format_axtree_for_prompt(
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
                ui_action = browser_ui_tool_to_action(tool_name, tool_args)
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
                action = extract_action(raw_reply)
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
