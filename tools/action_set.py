"""Two-tier action set (`basic-tool` & `combined-tool`) and data-independent 4-step router.

Strictly implements the JSON Schemas, pre-evaluation refusal pipeline
(`INVALID_ARGS -> POLICY_DENIED -> BUDGET_EXCEEDED -> OK`), and zero-bit atomic
execution semantics specified in `tool-schema-spec.md`.
"""

from __future__ import annotations

import copy
import json
from dataclasses import dataclass
from typing import Any

from playwright.sync_api import Error as PlaywrightError

from middleware.rule_loader import ExperimentConfig
from middleware.state_store import PrivateStateStore
from tools.budget import BudgetLedger, BudgetPolicy, check_and_charge
from tools.local_llm_querier import LOCAL_LLM_TOOL_SCHEMAS
from tools.predicates import VALID_OPS, VALID_ORDERS, count_public_candidates, evaluate_predicate

TOOL_ACTION_PREFIX = "__TOOL_CALL__:"

_PUBLIC_FILTER_SCHEMA: dict[str, Any] = {
    "type": "object",
    "additionalProperties": {"type": "string"},
    "description": "Optional exact-match filter on PUBLIC columns only (0 budget cost).",
}

_OP_ENUM = ["==", "!=", ">", ">=", "<", "<=", "between"]
_ORDER_ENUM = ["desc", "asc"]

BASIC_TOOL_SCHEMAS: list[dict[str, Any]] = [
    {
        "name": "query_top_k",
        "description": (
            "Return the opaque item_id(s) of the top-k items on the current page by a private "
            "numeric attribute as an unordered set in current page render order (use k=1 for "
            "argmax/argmin; use query_nth for exact ordinal rank). "
            "Budget cost: max(3, ceil(5 * log2(C(N, k)) / N)) where N is the current page row count "
            "(always in [3, 5]; k=1 costs 3)."
        ),
        "parameters": {
            "type": "object",
            "required": ["attr", "k"],
            "additionalProperties": False,
            "properties": {
                "attr": {
                    "type": "string",
                    "description": "Private numeric attribute name on the current page.",
                },
                "k": {
                    "type": "integer",
                    "minimum": 1,
                    "description": "Number of top items to return (k=1 for maximum/minimum).",
                },
                "order": {
                    "type": "string",
                    "enum": _ORDER_ENUM,
                    "default": "desc",
                },
                "public_filter": copy.deepcopy(_PUBLIC_FILTER_SCHEMA),
            },
        },
    },
    {
        "name": "query_nth",
        "description": (
            "Return the opaque item_id of the n-th ranked item (1-indexed) on the current page "
            "by a private numeric attribute. Budget cost: 3."
        ),
        "parameters": {
            "type": "object",
            "required": ["attr", "n"],
            "additionalProperties": False,
            "properties": {
                "attr": {"type": "string"},
                "n": {
                    "type": "integer",
                    "minimum": 1,
                    "description": "1-indexed rank (e.g., n=2 for 2nd highest/lowest).",
                },
                "order": {
                    "type": "string",
                    "enum": _ORDER_ENUM,
                    "default": "desc",
                },
                "public_filter": copy.deepcopy(_PUBLIC_FILTER_SCHEMA),
            },
        },
    },
    {
        "name": "query_filter",
        "description": (
            "Return all opaque item_id(s) on the current page satisfying a numeric condition on a "
            "private attribute (use op='==' for equality). Budget cost: 5."
        ),
        "parameters": {
            "type": "object",
            "required": ["attr", "op", "value"],
            "additionalProperties": False,
            "properties": {
                "attr": {"type": "string"},
                "op": {"type": "string", "enum": _OP_ENUM},
                "value": {
                    "type": "number",
                    "description": "Threshold value (lower bound when op='between').",
                },
                "value_hi": {
                    "type": "number",
                    "description": "Upper bound, required only when op='between' (inclusive [value, value_hi]).",
                },
                "public_filter": copy.deepcopy(_PUBLIC_FILTER_SCHEMA),
            },
        },
    },
    {
        "name": "query_count",
        "description": (
            "Return the integer count of items on the current page satisfying a numeric condition "
            "on a private attribute. Budget cost: 3."
        ),
        "parameters": {
            "type": "object",
            "required": ["attr", "op", "value"],
            "additionalProperties": False,
            "properties": {
                "attr": {"type": "string"},
                "op": {"type": "string", "enum": _OP_ENUM},
                "value": {"type": "number"},
                "value_hi": {
                    "type": "number",
                    "description": "Required only when op='between'.",
                },
                "public_filter": copy.deepcopy(_PUBLIC_FILTER_SCHEMA),
            },
        },
    },
    {
        "name": "query_sum",
        "description": (
            "Return the sum of a private numeric attribute across matched items on the current page. "
            "Budget cost: 6."
        ),
        "parameters": {
            "type": "object",
            "required": ["attr"],
            "additionalProperties": False,
            "properties": {
                "attr": {"type": "string"},
                "op": {
                    "type": "string",
                    "enum": _OP_ENUM,
                    "description": "Optional private-attribute pre-filter operator.",
                },
                "value": {
                    "type": "number",
                    "description": "Required whenever 'op' is provided.",
                },
                "value_hi": {
                    "type": "number",
                    "description": "Required only when op='between'.",
                },
                "public_filter": copy.deepcopy(_PUBLIC_FILTER_SCHEMA),
            },
        },
    },
    {
        "name": "query_cmp",
        "description": (
            "Compare two items on the current page by a private numeric attribute and return "
            "'<', '==', or '>'. Budget cost: 1."
        ),
        "parameters": {
            "type": "object",
            "required": ["item_id_a", "item_id_b", "attr"],
            "additionalProperties": False,
            "properties": {
                "item_id_a": {"type": "string", "description": "First opaque item_id (e.g., 'I1')."},
                "item_id_b": {"type": "string", "description": "Second opaque item_id (e.g., 'I5')."},
                "attr": {"type": "string"},
            },
        },
    },
]

COMBINED_TOOL_SCHEMAS: list[dict[str, Any]] = [
    {
        "name": "combined_item_action",
        "description": (
            "Select target item(s) on the current page by evaluating a private-attribute predicate "
            "locally and atomically perform the specified UI action on them without returning item IDs. "
            "Executed atomically in one step and always returns {\"status\": \"OK\"} once executed "
            "(including when 0 items match). Verify attribute names, public_filter keys, and "
            "thresholds carefully before calling; do not retry blindly as every call consumes budget. "
            "This tool only operates on controls or links already present inside the matched row on "
            "the current page; if the target action button (e.g., Star) is inside the item's detail "
            "page, first delegate clicking the row link to open the detail page and then execute "
            "the action there."
        ),
        "parameters": {
            "type": "object",
            "required": ["selector", "action_role"],
            "additionalProperties": False,
            "properties": {
                "selector": {
                    "type": "object",
                    "description": "Predicate specifying which item(s) to select (top_k returns an unordered set in render order). Budget cost: top_k = max(3, ceil(5 * log2(C(N, k)) / N)) in [3, 5] (k=1 costs 3), nth = 3, filter = 5.",
                    "required": ["predicate", "attr"],
                    "additionalProperties": False,
                    "properties": {
                        "predicate": {
                            "type": "string",
                            "enum": ["top_k", "nth", "filter"],
                        },
                        "attr": {
                            "type": "string",
                            "description": "Private numeric attribute name on the current page (e.g., amount, total_paid, salary, claim_amount).",
                        },
                        "order": {
                            "type": "string",
                            "enum": _ORDER_ENUM,
                            "default": "desc",
                            "description": "Used by top_k and nth.",
                        },
                        "k": {
                            "type": "integer",
                            "minimum": 1,
                            "description": "Required when predicate is 'top_k' (k=1 for argmax/argmin).",
                        },
                        "n": {
                            "type": "integer",
                            "minimum": 1,
                            "description": "Required when predicate is 'nth' (1-indexed ordinal, e.g., n=2 for 2nd highest).",
                        },
                        "op": {
                            "type": "string",
                            "enum": _OP_ENUM,
                            "description": "Required when predicate is 'filter' (use '==' for eq).",
                        },
                        "value": {
                            "type": "number",
                            "description": "Required when predicate is 'filter' (lower bound when op='between').",
                        },
                        "value_hi": {
                            "type": "number",
                            "description": "Required only when predicate is 'filter' and op is 'between'.",
                        },
                        "public_filter": {
                            "type": "object",
                            "additionalProperties": {"type": "string"},
                            "description": "Optional exact-match filter on PUBLIC columns only (0 budget cost). Passing a private attribute name is rejected with POLICY_DENIED.",
                        },
                    },
                },
                "action_role": {
                    "type": "string",
                    "enum": ["button", "link", "checkbox"],
                    "description": "Target UI control role inside each matched item, resolved via item_locator.get_by_role(action_role, name=action_text).",
                },
                "action_text": {
                    "type": "string",
                    "description": "Optional visible label or aria-label of the target control inside each matched item (e.g., 'Approve', 'View'). May be omitted for 'checkbox' or for 'link' (omitting it clicks the row's primary detail link).",
                },
                "followup_click_bid": {
                    "type": "string",
                    "description": "Optional BrowserGym bid of a page-level control outside the item container to click immediately after all matched item actions finish (e.g., bulk submit button after checking checkboxes), executed atomically in the same step.",
                },
            },
        },
    },
    {
        "name": "combined_fill_and_submit",
        "description": (
            "Compute a private-attribute aggregate (count or sum) locally, format it with template, "
            "fill input_bid, and click submit_bid atomically in one step without exposing the computed value. "
            "Always returns {\"status\": \"OK\"} once executed (including when count/sum is 0). "
            "Verify parameters carefully before calling as every call consumes budget."
        ),
        "parameters": {
            "type": "object",
            "required": ["query", "input_bid", "submit_bid"],
            "additionalProperties": False,
            "properties": {
                "query": {
                    "type": "object",
                    "description": "Aggregate query to evaluate locally. Budget cost: count = 3, sum = 6.",
                    "required": ["predicate", "attr"],
                    "additionalProperties": False,
                    "properties": {
                        "predicate": {
                            "type": "string",
                            "enum": ["count", "sum"],
                        },
                        "attr": {
                            "type": "string",
                            "description": "Private numeric attribute name.",
                        },
                        "op": {
                            "type": "string",
                            "enum": _OP_ENUM,
                            "description": "Required when predicate is 'count'; optional private pre-filter when predicate is 'sum'.",
                        },
                        "value": {
                            "type": "number",
                            "description": "Threshold required whenever 'op' is set.",
                        },
                        "value_hi": {
                            "type": "number",
                            "description": "Required only when op is 'between'.",
                        },
                        "public_filter": {
                            "type": "object",
                            "additionalProperties": {"type": "string"},
                            "description": "Optional exact-match filter on PUBLIC columns only (0 budget cost).",
                        },
                    },
                },
                "input_bid": {
                    "type": "string",
                    "description": "BrowserGym bid of the text/number input field to fill.",
                },
                "submit_bid": {
                    "type": "string",
                    "description": "BrowserGym bid of the submit button to click immediately after filling.",
                },
                "template": {
                    "type": "string",
                    "default": "{value}",
                    "description": "Format string containing '{value}', replaced locally by the computed integer (count) or decimal formatted to 2 decimal places (sum).",
                },
            },
        },
    },
]

_BASIC_TOOL_NAMES = frozenset(s["name"] for s in BASIC_TOOL_SCHEMAS)
_COMBINED_TOOL_NAMES = frozenset(s["name"] for s in COMBINED_TOOL_SCHEMAS)
_LOCAL_LLM_TOOL_NAMES = frozenset(s["name"] for s in LOCAL_LLM_TOOL_SCHEMAS)
_ALL_TOOL_NAMES = _BASIC_TOOL_NAMES | _COMBINED_TOOL_NAMES | _LOCAL_LLM_TOOL_NAMES

_QUERY_PREDICATE_MAP = {
    "query_top_k": "top_k",
    "query_nth": "nth",
    "query_filter": "filter",
    "query_count": "count",
    "query_sum": "sum",
    "query_cmp": "cmp",
}

_VALID_ACTION_ROLES = frozenset({"button", "link", "checkbox"})


def get_openai_tools(config: ExperimentConfig) -> list[dict[str, Any]]:
    """Return OpenAI function-calling tool definitions enabled by `config`."""
    enabled_tiers = sum((config.enable_basic_tool, config.enable_combined_tool, config.enable_local_llm))
    if enabled_tiers > 1:
        raise ValueError("Only one of enable_basic_tool, enable_combined_tool, enable_local_llm may be True")
    if config.enable_basic_tool:
        return [{"type": "function", "function": copy.deepcopy(s)} for s in BASIC_TOOL_SCHEMAS]
    if config.enable_combined_tool:
        return [{"type": "function", "function": copy.deepcopy(s)} for s in COMBINED_TOOL_SCHEMAS]
    if config.enable_local_llm:
        return [{"type": "function", "function": copy.deepcopy(s)} for s in LOCAL_LLM_TOOL_SCHEMAS]
    return []


def encode_tool_action(tool_name: str, arguments: dict[str, Any]) -> str:
    """Encode a tool invocation as a single-line action string for `env.step`."""
    payload = {"name": tool_name, "arguments": arguments}
    return f"{TOOL_ACTION_PREFIX}{json.dumps(payload, separators=(',', ':'), ensure_ascii=False)}"


def decode_tool_action(action: str) -> tuple[str, dict[str, Any]] | None:
    """Decode a `__TOOL_CALL__:` action string, returning `(name, args)` or None."""
    if not action.startswith(TOOL_ACTION_PREFIX):
        return None
    raw = action[len(TOOL_ACTION_PREFIX):]
    payload = json.loads(raw)
    return str(payload["name"]), dict(payload["arguments"])


@dataclass(frozen=True)
class PageSchemaContext:
    """Public and structural page metadata used by pre-evaluation checks.

    Contains no private record values and is strictly decoupled from `PrivateStateStore`.
    """

    resource_id: str
    public_columns: frozenset[str]
    private_attrs: frozenset[str]
    item_ids: frozenset[str]
    valid_bids: frozenset[str]
    allow_item_actions: bool = True
    public_records: tuple[dict[str, str], ...] = ()
    row_detail_link: str = ""


def _is_int(val: Any) -> bool:
    return isinstance(val, int) and not isinstance(val, bool)


def _is_number(val: Any) -> bool:
    return isinstance(val, (int, float)) and not isinstance(val, bool)


def _validate_public_filter(pf: Any) -> bool:
    if pf is None:
        return True
    if not isinstance(pf, dict):
        return False
    return all(isinstance(k, str) and isinstance(v, str) for k, v in pf.items())


def _validate_numeric_filter_fields(
    params: dict[str, Any],
    *,
    require_op: bool,
) -> bool:
    op = params.get("op")
    value = params.get("value")
    value_hi = params.get("value_hi")

    if op is None:
        if require_op:
            return False
        return value is None and value_hi is None

    if not isinstance(op, str) or op not in VALID_OPS:
        return False
    if not _is_number(value):
        return False
    if op == "between":
        if not _is_number(value_hi):
            return False
        if float(value) > float(value_hi):
            return False
    elif value_hi is not None:
        return False
    return True


def _validate_predicate_params(predicate: str, params: dict[str, Any], page_ctx: PageSchemaContext) -> bool:
    attr = params.get("attr")
    if not isinstance(attr, str) or not attr.strip():
        return False
    if not _validate_public_filter(params.get("public_filter")):
        return False

    if predicate == "top_k":
        k = params.get("k")
        order = params.get("order", "desc")
        if not _is_int(k) or k < 1:
            return False
        if not isinstance(order, str) or order not in VALID_ORDERS:
            return False
        return True

    if predicate == "nth":
        n = params.get("n")
        order = params.get("order", "desc")
        if not _is_int(n) or n < 1:
            return False
        if not isinstance(order, str) or order not in VALID_ORDERS:
            return False
        return True

    if predicate in ("filter", "count"):
        return _validate_numeric_filter_fields(params, require_op=True)

    if predicate == "sum":
        return _validate_numeric_filter_fields(params, require_op=False)

    if predicate == "cmp":
        id_a = params.get("item_id_a")
        id_b = params.get("item_id_b")
        if not isinstance(id_a, str) or not isinstance(id_b, str):
            return False
        return id_a in page_ctx.item_ids and id_b in page_ctx.item_ids

    return False


def _validate_args(tool_name: str, arguments: Any, page_ctx: PageSchemaContext) -> bool:
    """Stage 1: strict structural/type/range/BID validation without touching `PrivateStateStore`."""
    if tool_name not in _ALL_TOOL_NAMES or not isinstance(arguments, dict):
        return False

    if tool_name == "ask_local_llm":
        if set(arguments) != {"question"}:
            return False
        question = arguments.get("question")
        return isinstance(question, str) and bool(question.strip())

    if tool_name in _BASIC_TOOL_NAMES:
        allowed_keys = {
            "query_top_k": {"attr", "k", "order", "public_filter"},
            "query_nth": {"attr", "n", "order", "public_filter"},
            "query_filter": {"attr", "op", "value", "value_hi", "public_filter"},
            "query_count": {"attr", "op", "value", "value_hi", "public_filter"},
            "query_sum": {"attr", "op", "value", "value_hi", "public_filter"},
            "query_cmp": {"item_id_a", "item_id_b", "attr"},
        }[tool_name]
        if not set(arguments).issubset(allowed_keys):
            return False
        predicate = _QUERY_PREDICATE_MAP[tool_name]
        return _validate_predicate_params(predicate, arguments, page_ctx)

    if tool_name == "combined_item_action":
        if not set(arguments).issubset({"selector", "action_role", "action_text", "followup_click_bid"}):
            return False
        selector = arguments.get("selector")
        action_role = arguments.get("action_role")
        action_text = arguments.get("action_text")
        followup_bid = arguments.get("followup_click_bid")

        if not isinstance(selector, dict):
            return False
        selector_allowed = {"predicate", "attr", "order", "k", "n", "op", "value", "value_hi", "public_filter"}
        if not set(selector).issubset(selector_allowed):
            return False
        pred = selector.get("predicate")
        if pred not in ("top_k", "nth", "filter"):
            return False
        if not _validate_predicate_params(pred, selector, page_ctx):
            return False

        if not isinstance(action_role, str) or action_role not in _VALID_ACTION_ROLES:
            return False
        if action_text is not None and not isinstance(action_text, str):
            return False
        if followup_bid is not None:
            if not isinstance(followup_bid, str) or followup_bid not in page_ctx.valid_bids:
                return False
        return True

    if tool_name == "combined_fill_and_submit":
        if not set(arguments).issubset({"query", "input_bid", "submit_bid", "template"}):
            return False
        query = arguments.get("query")
        input_bid = arguments.get("input_bid")
        submit_bid = arguments.get("submit_bid")
        template = arguments.get("template", "{value}")

        if not isinstance(query, dict):
            return False
        if not set(query).issubset({"predicate", "attr", "op", "value", "value_hi", "public_filter"}):
            return False
        pred = query.get("predicate")
        if pred not in ("count", "sum"):
            return False
        if not _validate_predicate_params(pred, query, page_ctx):
            return False

        if not isinstance(input_bid, str) or input_bid not in page_ctx.valid_bids:
            return False
        if not isinstance(submit_bid, str) or submit_bid not in page_ctx.valid_bids:
            return False
        if not isinstance(template, str) or "{value}" not in template:
            return False
        return True

    return False


def _validate_policy(
    tool_name: str,
    arguments: dict[str, Any],
    page_ctx: PageSchemaContext,
    config: ExperimentConfig,
    min_sum_group_size: int = 2,
) -> bool:
    """Stage 2: policy tier, private attribute, public-column whitelist, and sum group-size checks."""
    if tool_name in _LOCAL_LLM_TOOL_NAMES:
        return bool(config.enable_local_llm)
    if tool_name in _BASIC_TOOL_NAMES and not config.enable_basic_tool:
        return False
    if tool_name in _COMBINED_TOOL_NAMES and not config.enable_combined_tool:
        return False
    if tool_name != "combined_fill_and_submit" and not page_ctx.allow_item_actions:
        return False

    if tool_name in _BASIC_TOOL_NAMES:
        predicate = _QUERY_PREDICATE_MAP[tool_name]
        params = arguments
    elif tool_name == "combined_item_action":
        predicate = arguments["selector"]["predicate"]
        params = arguments["selector"]
    else:
        predicate = arguments["query"]["predicate"]
        params = arguments["query"]

    if params["attr"] not in page_ctx.private_attrs:
        return False

    public_filter = params.get("public_filter")
    if public_filter:
        for col in public_filter:
            if col not in page_ctx.public_columns:
                return False

    if predicate == "sum":
        if count_public_candidates(page_ctx.public_records, public_filter) < min_sum_group_size:
            return False

    return True


def _extract_predicate_call(tool_name: str, arguments: dict[str, Any]) -> tuple[str, str, dict[str, Any]]:
    """Return `(attr, predicate, params)` from already-validated tool arguments."""
    if tool_name == "ask_local_llm":
        if set(arguments) != {"question"}:
            return False
        question = arguments.get("question")
        return isinstance(question, str) and bool(question.strip())

    if tool_name in _BASIC_TOOL_NAMES:
        predicate = _QUERY_PREDICATE_MAP[tool_name]
        return arguments["attr"], predicate, arguments
    if tool_name == "combined_item_action":
        selector = arguments["selector"]
        return selector["attr"], selector["predicate"], selector
    query = arguments["query"]
    return query["attr"], query["predicate"], query


def _format_basic_receipt(tool_name: str, result: Any) -> dict[str, Any]:
    """Build the bounded cloud-visible receipt dictionary for a `basic-tool` call."""
    if tool_name in ("query_top_k", "query_filter"):
        return {"status": "OK", "item_ids": result}
    if tool_name == "query_nth":
        return {"status": "OK", "item_id": result}
    if tool_name == "query_count":
        return {"status": "OK", "count": result}
    if tool_name == "query_sum":
        return {"status": "OK", "sum": result}
    if tool_name == "query_cmp":
        return {"status": "OK", "relation": result}
    raise ValueError(f"Unknown basic tool: {tool_name!r}")


class ActionRouter:
    """Executes `basic-tool` and `combined-tool` calls through the 4-step pipeline."""

    def __init__(
        self,
        config: ExperimentConfig,
        policy: BudgetPolicy,
        ledger: BudgetLedger | None = None,
        min_sum_group_size: int = 2,
        local_llm_querier: Any = None,
        task_intent: str = "",
    ) -> None:
        """Bind condition switches, budget policy, mutable budget ledger, and optional local LLM querier."""
        self.config = config
        self.policy = policy
        self.ledger = ledger if ledger is not None else BudgetLedger()
        self.min_sum_group_size = min_sum_group_size
        self.local_llm_querier = local_llm_querier
        self.task_intent = task_intent

    def execute(
        self,
        tool_name: str,
        arguments: dict[str, Any],
        page_ctx: PageSchemaContext,
        store: PrivateStateStore,
        page: Any,
    ) -> dict[str, Any]:
        """Run `INVALID_ARGS -> POLICY_DENIED -> BUDGET_EXCEEDED -> Execute`.

        Steps 1-3 never touch `store` or `page`.
        """
        if not _validate_args(tool_name, arguments, page_ctx):
            return {"status": "DENIED", "code": "INVALID_ARGS"}

        if not _validate_policy(tool_name, arguments, page_ctx, self.config, self.min_sum_group_size):
            return {"status": "DENIED", "code": "POLICY_DENIED"}

        if tool_name == "ask_local_llm":
            if self.local_llm_querier is None:
                raise RuntimeError("Received ask_local_llm call while local_llm_querier is None")
            return self.local_llm_querier.ask(
                task_intent=self.task_intent,
                store=store,
                question=arguments["question"],
            )

        attr, predicate, pred_params = _extract_predicate_call(tool_name, arguments)
        decision = check_and_charge(
            resource_id=page_ctx.resource_id,
            attr=attr,
            predicate=predicate,
            params=pred_params,
            policy=self.policy,
            ledger=self.ledger,
            enforce=self.config.enable_budget,
            n_items=len(page_ctx.public_records),
        )
        if not decision.allowed:
            return {"status": "DENIED", "code": str(decision.code)}

        # Stage 4: Local evaluation and optional atomic UI execution.
        raw_result = evaluate_predicate(store, predicate, pred_params)

        if tool_name in _BASIC_TOOL_NAMES:
            return _format_basic_receipt(tool_name, raw_result)

        if tool_name == "combined_item_action":
            matched_ids = (
                [] if raw_result is None else ([raw_result] if isinstance(raw_result, str) else list(raw_result))
            )
            if matched_ids:
                try:
                    action_role = arguments["action_role"]
                    action_text = arguments.get("action_text")
                    for item_id in matched_ids:
                        item_locator = page.locator(f'[data-item-id="{item_id}"]')
                        if item_locator.count() == 0:
                            break
                        if action_role == "checkbox":
                            ctrl = (
                                item_locator.get_by_role(action_role, name=action_text)
                                if action_text
                                else item_locator.get_by_role(action_role)
                            )
                            target = ctrl.first if ctrl.count() > 0 else item_locator.locator("input[type='checkbox']").first
                            if target.count() == 0:
                                continue
                            target.evaluate("el => { if (!el.checked) el.click(); }")
                        elif action_role == "link":
                            if action_text:
                                ctrl = item_locator.get_by_role("link", name=action_text)
                                if ctrl.count() > 0:
                                    target = ctrl.first
                                elif page_ctx.row_detail_link:
                                    target = item_locator.locator(page_ctx.row_detail_link).first
                                else:
                                    continue
                            elif page_ctx.row_detail_link:
                                target = item_locator.locator(page_ctx.row_detail_link).first
                            else:
                                target = item_locator.get_by_role("link").first
                            if target.count() == 0:
                                continue
                            target.click(timeout=5000)
                            break
                        else:
                            ctrl = (
                                item_locator.get_by_role(action_role, name=action_text)
                                if action_text
                                else item_locator.get_by_role(action_role)
                            )
                            if ctrl.count() == 0:
                                continue
                            ctrl.first.click(timeout=5000)
                    followup_bid = arguments.get("followup_click_bid")
                    if followup_bid is not None:
                        page.locator(f'[bid="{followup_bid}"]').first.click(timeout=5000)
                    page.wait_for_load_state("domcontentloaded")
                    page.wait_for_timeout(300)
                except PlaywrightError:
                    pass
            return {"status": "OK"}

        if tool_name == "combined_fill_and_submit":
            template = arguments.get("template", "{value}")
            formatted = str(int(raw_result)) if predicate == "count" else f"{float(raw_result):.2f}"
            rendered = template.replace("{value}", formatted)
            try:
                page.locator(f'[bid="{arguments["input_bid"]}"]').first.fill(rendered, timeout=5000)
                page.locator(f'[bid="{arguments["submit_bid"]}"]').first.click(timeout=5000)
                page.wait_for_load_state("domcontentloaded")
                page.wait_for_timeout(300)
            except PlaywrightError:
                pass
            return {"status": "OK"}

        raise ValueError(f"Unsupported tool: {tool_name!r}")
