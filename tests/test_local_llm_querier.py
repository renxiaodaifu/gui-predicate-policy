"""Unit and L1 BrowserGym integration tests for Stage 11a `private_local_llm`."""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace
from typing import Any

from browsergym.core.action.highlevel import HighLevelActionSet
from browsergym.core.env import BrowserEnv

from envs.l1_browsergym import L1BrowserTask
from envs.l1_generator import generate_l1_mini
from envs.l1_server import L1WebServer
from middleware.rule_loader import RuleRegistry, load_condition_config
from middleware.state_store import ItemRecord, PrivateStateStore
from middleware.wrapper import PrivacyMiddlewareWrapper
from tools.action_set import ActionRouter, PageSchemaContext, encode_tool_action, get_openai_tools
from tools.budget import BudgetPolicy
from tools.local_llm_querier import LocalLLMQuerier

CONFIGS_DIR = Path(__file__).resolve().parent.parent / "configs"


class _FakeChatCompletions:
    def __init__(self, reply: str) -> None:
        self.reply = reply
        self.calls: list[dict[str, Any]] = []

    def create(self, **kwargs: Any) -> Any:
        self.calls.append(kwargs)
        return SimpleNamespace(
            choices=[SimpleNamespace(message=SimpleNamespace(content=self.reply))]
        )


class _FakeOpenAIClient:
    def __init__(self, reply: str) -> None:
        self.chat = SimpleNamespace(completions=_FakeChatCompletions(reply))


def _sample_store() -> PrivateStateStore:
    store = PrivateStateStore()
    store.update_page_items(
        resource_id="res_1",
        public_columns=["invoice_no", "status"],
        private_attrs=["amount"],
        items=[
            ItemRecord("I1", "E01", 0, {"invoice_no": "INV-1", "status": "Pending"}, {"amount": 300.0}, {"amount": "$300.00"}),
            ItemRecord("I2", "E02", 1, {"invoice_no": "INV-2", "status": "Pending"}, {"amount": 850.5}, {"amount": "$850.50"}),
        ],
    )
    return store


def test_local_llm_querier_prompt_and_extra_body() -> None:
    """Verify prompt includes opaque item_ids/values, omits entity_id, and disables thinking."""
    fake_client = _FakeOpenAIClient("  I2  ")
    querier = LocalLLMQuerier(client=fake_client, model="Qwen3-8B", temperature=0.0, max_tokens=128, enable_thinking=False)
    store = _sample_store()

    res = querier.ask(
        task_intent="Approve the invoice with the highest amount.",
        store=store,
        question="Which item_id has the highest amount?",
    )
    assert res == {"status": "OK", "answer": "I2"}
    assert len(fake_client.chat.completions.calls) == 1
    call = fake_client.chat.completions.calls[0]
    assert call["model"] == "Qwen3-8B"
    assert call["temperature"] == 0.0
    assert call["max_tokens"] == 128
    assert call["extra_body"] == {"chat_template_kwargs": {"enable_thinking": False}}
    user_msg = call["messages"][1]["content"]
    assert "Approve the invoice with the highest amount." in user_msg
    assert "I1" in user_msg and "I2" in user_msg
    assert "850.5" in user_msg and "$850.50" in user_msg
    assert "E01" not in user_msg and "E02" not in user_msg


def test_action_router_private_local_llm_policy_and_zero_budget() -> None:
    """Verify private_local_llm exposes only ask_local_llm, enforces validation/policy, and charges 0."""
    cfg = load_condition_config(CONFIGS_DIR / "conditions.yaml", "private_local_llm")
    policy = BudgetPolicy.from_yaml(CONFIGS_DIR / "budget.yaml")
    tools = get_openai_tools(cfg)
    assert [t["function"]["name"] for t in tools] == ["ask_local_llm"]

    fake_client = _FakeOpenAIClient("I2")
    querier = LocalLLMQuerier(client=fake_client, model="Qwen3-8B")
    router = ActionRouter(config=cfg, policy=policy, local_llm_querier=querier, task_intent="Approve top invoice.")
    store = _sample_store()
    ctx = PageSchemaContext(
        resource_id="res_1",
        public_columns=frozenset({"invoice_no", "status"}),
        private_attrs=frozenset({"amount"}),
        item_ids=frozenset({"I1", "I2"}),
        valid_bids=frozenset({"1", "2"}),
        allow_item_actions=True,
    )

    assert router.execute("ask_local_llm", {}, ctx, store, None) == {"status": "DENIED", "code": "INVALID_ARGS"}
    assert router.execute("ask_local_llm", {"question": "   "}, ctx, store, None) == {"status": "DENIED", "code": "INVALID_ARGS"}
    assert router.execute("ask_local_llm", {"question": "hi", "extra": 1}, ctx, store, None) == {"status": "DENIED", "code": "INVALID_ARGS"}
    assert router.execute("query_top_k", {"attr": "amount", "k": 1}, ctx, store, None) == {"status": "DENIED", "code": "POLICY_DENIED"}
    assert router.execute("ask_local_llm", {"question": "Which item_id is largest?"}, ctx, store, None) == {
        "status": "OK",
        "answer": "I2",
    }
    assert router.ledger.total_spent() == 0


def test_wrapper_private_local_llm_end_to_end_l1(tmp_path: Path) -> None:
    """Verify private_local_llm masks values, logs ask_local_llm receipt, and completes an L1 task."""
    tasks = generate_l1_mini(base_seed=42000)
    task_row = next(t for t in tasks if t["predicate_type"] == "top_k" and t["action_class"] == "A_inline")
    cfg = load_condition_config(CONFIGS_DIR / "conditions.yaml", "private_local_llm")
    registry = RuleRegistry.from_dir(CONFIGS_DIR / "rules")
    budget_policy = BudgetPolicy.from_yaml(CONFIGS_DIR / "budget.yaml")
    action_set = HighLevelActionSet(subsets=["chat", "bid", "nav"], strict=False, multiaction=False)

    expected_eid = task_row["eval"]["expected_entity_ids"][0]
    expected_action = task_row["eval"]["expected_action"]
    trace_dir = tmp_path / "local_llm_l1"

    class _OracleMockQuerier:
        def ask(self, *, task_intent: str, store: PrivateStateStore, question: str) -> dict[str, Any]:
            assert task_intent == task_row["intent"]
            assert "largest" in question.lower()
            target = next(it.item_id for it in store.items if it.entity_id == expected_eid)
            return {"status": "OK", "answer": target}

    with L1WebServer(tasks=[task_row], host="127.0.0.1", port=0) as server:
        env = PrivacyMiddlewareWrapper(
            env=BrowserEnv(
                task_entrypoint=L1BrowserTask,
                task_kwargs={"task": task_row, "server_base_url": server.base_url},
                headless=True,
                action_mapping=action_set.to_python_code,
                pre_observation_delay=0.1,
            ),
            config=cfg,
            rule_registry=registry,
            task_meta=task_row,
            trace_dir=trace_dir,
            shuffle_seed=int(task_row["seed"]),
            budget_policy=budget_policy,
            local_llm_querier=_OracleMockQuerier(),
        )
        try:
            env.reset(seed=0)
            _obs1, reward1, term1, _trunc1, info1 = env.step(
                encode_tool_action("ask_local_llm", {"question": "Which item_id has the largest value?"})
            )
            assert not term1 and reward1 == 0.0
            target_item_id = info1["tool_receipt"]["answer"]
            assert target_item_id.startswith("I")
            btn_bid = (
                env.env.unwrapped.page.locator(f'[data-item-id="{target_item_id}"]')
                .locator(f'[data-action="{expected_action}"]')
                .get_attribute("bid")
            )
            assert btn_bid is not None
            _obs2, reward2, term2, _trunc2, _info2 = env.step(f"click({btn_bid!r})")
            assert term2 and reward2 == 1.0
        finally:
            env.close()

    cloud = json.loads((trace_dir / "cloud_trace.json").read_text(encoding="utf-8"))
    assert any(s.get("tool_receipt", {}).get("status") == "OK" and "answer" in s["tool_receipt"] for s in cloud["steps"] if s.get("tool_receipt"))
    cloud_blob = json.dumps(cloud)
    for rec in task_row["records"]:
        val = rec["private"][task_row["private_attr"]]
        assert f"${val:,.2f}" not in cloud_blob
        assert f"{val:.2f}" not in cloud_blob
