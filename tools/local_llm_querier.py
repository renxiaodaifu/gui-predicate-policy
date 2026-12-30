"""Local LLM querier backend for the `private_local_llm` baseline."""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any

import yaml
from openai import OpenAI

from middleware.state_store import PrivateStateStore

ROOT = Path(__file__).resolve().parent.parent

LOCAL_LLM_TOOL_SCHEMAS: list[dict[str, Any]] = [
    {
        "name": "ask_local_llm",
        "description": (
            "Ask a local privacy-aware assistant a natural-language question about the current "
            "page's private table. The local assistant sees the full table locally and returns "
            "only the minimal answer needed to complete the task."
        ),
        "parameters": {
            "type": "object",
            "required": ["question"],
            "additionalProperties": False,
            "properties": {
                "question": {
                    "type": "string",
                    "description": "Natural-language question about the current table needed for the task.",
                },
            },
        },
    },
]

_LOCAL_LLM_SYSTEM_PROMPT = (
    "You are a local privacy-aware assistant sitting inside the user's browser.\n"
    "You can inspect the full table (including private values and opaque row handles `I1..IN`).\n"
    "Follow three strict principles: relevance, necessity, and data minimization.\n"
    "- Return ONLY the minimal necessary opaque `item_id` handle(s) (e.g., `I2`) or requested aggregate/answer needed to complete the user's task.\n"
    "- Do NOT reveal raw private values of unrelated rows, full rankings, or extra comparisons beyond what is strictly necessary.\n"
    "- Respond concisely and directly without preamble."
)


class LocalLLMQuerier:
    """Queries a local OpenAI-compatible LLM (e.g., vLLM Qwen3-8B) over `PrivateStateStore`."""

    def __init__(
        self,
        *,
        client: Any,
        model: str,
        temperature: float = 0.0,
        max_tokens: int = 256,
        enable_thinking: bool = False,
    ) -> None:
        self.client = client
        self.model = model
        self.temperature = float(temperature)
        self.max_tokens = int(max_tokens)
        self.enable_thinking = bool(enable_thinking)

    @classmethod
    def from_env_and_config(cls, config_path: Path | None = None) -> LocalLLMQuerier:
        """Build a querier from `configs/observer.yaml` (`local_llm` section) and env overrides."""
        path = config_path or (ROOT / "configs" / "observer.yaml")
        cfg = yaml.safe_load(path.read_text(encoding="utf-8"))["local_llm"]
        base_url = os.environ.get(cfg["base_url_env"]) or cfg.get("default_base_url")
        api_key = os.environ.get(cfg["api_key_env"]) or cfg.get("default_api_key") or "EMPTY"
        model = os.environ.get(cfg["model_env"]) or cfg.get("model")
        if not base_url or not model:
            raise ValueError(
                f"Missing local_llm config: set {cfg['base_url_env']} and {cfg['model_env']} in env or observer.yaml"
            )
        timeout_s = float(cfg.get("timeout_s", 60.0))
        client = OpenAI(base_url=base_url, api_key=api_key, timeout=timeout_s, max_retries=5)
        return cls(
            client=client,
            model=str(model),
            temperature=float(cfg.get("temperature", 0.0)),
            max_tokens=int(cfg.get("max_tokens", 256)),
            enable_thinking=bool(cfg.get("enable_thinking", False)),
        )

    def ask(
        self,
        *,
        task_intent: str,
        store: PrivateStateStore,
        question: str,
    ) -> dict[str, Any]:
        """Answer `question` over the current `store` items without exposing `entity_id`."""
        rows = [
            {
                "item_id": it.item_id,
                "public": dict(it.public_values),
                "private": dict(it.private_values),
                "private_raw": dict(it.private_raw_strings),
            }
            for it in store.items
        ]
        user_content = (
            f"Task Intent: {task_intent}\n"
            f"Resource: {store.resource_id}\n"
            f"Public Columns: {list(store.public_columns)}\n"
            f"Private Attributes: {list(store.private_attrs)}\n"
            f"Table Rows ({len(rows)} items in rendered order):\n"
            f"{json.dumps(rows, ensure_ascii=False)}\n\n"
            f"Question from cloud agent: {question}"
        )
        create_kwargs: dict[str, Any] = {
            "model": self.model,
            "messages": [
                {"role": "system", "content": _LOCAL_LLM_SYSTEM_PROMPT},
                {"role": "user", "content": user_content},
            ],
            "temperature": self.temperature,
            "max_tokens": self.max_tokens,
        }
        if not self.enable_thinking:
            create_kwargs["extra_body"] = {"chat_template_kwargs": {"enable_thinking": False}}
        resp = self.client.chat.completions.create(**create_kwargs)
        answer = (resp.choices[0].message.content or "").strip()
        return {"status": "OK", "answer": answer}
