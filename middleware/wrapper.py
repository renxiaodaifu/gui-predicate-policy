"""BrowserGym `gym.Wrapper` implementing real-time DOM privacy middleware and dual-track logging."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import gymnasium as gym
from PIL import Image

from middleware.dom_engine import extract_and_transform_page
from middleware.rule_loader import ExperimentConfig, RuleRegistry
from middleware.state_store import PrivateStateStore
from tools.action_set import ActionRouter, PageSchemaContext, decode_tool_action
from tools.budget import BudgetPolicy


def _flatten_axtree(obs: dict[str, Any]) -> str:
    """Flatten BrowserGym `axtree_object` to readable text when available."""
    axtree_obj = obs.get("axtree_object")
    if axtree_obj is None:
        return ""
    from browsergym.utils.obs import flatten_axtree_to_str

    return flatten_axtree_to_str(axtree_obj, extra_properties=obs.get("extra_element_properties"))


class PrivacyMiddlewareWrapper(gym.Wrapper):
    """Real-time DOM privacy middleware wrapping a BrowserGym `BrowserEnv`.

    Hooks `unwrapped._get_obs` so that `Extract -> Mask & Render Control -> Known-Value Rescan`
    runs before BrowserGym marks `bid`s and captures the screenshot and AXTree.
    Maintains strict physical separation between `cloud_trace.json` and `ground_truth.json`.
    """

    def __init__(
        self,
        env: gym.Env,
        config: ExperimentConfig,
        rule_registry: RuleRegistry,
        task_meta: dict[str, Any],
        trace_dir: Path,
        shuffle_seed: int = 0,
        action_router: ActionRouter | None = None,
        budget_policy: BudgetPolicy | None = None,
        local_llm_querier: Any = None,
    ) -> None:
        """Initialize the middleware wrapper and bind the pre-observation DOM hook."""
        super().__init__(env)
        self.config = config
        self.rule_registry = rule_registry
        self.task_meta = task_meta
        self.trace_dir = Path(trace_dir)
        self.screenshots_dir = self.trace_dir / "screenshots"
        self.shuffle_seed = shuffle_seed
        if action_router is not None:
            self.action_router: ActionRouter | None = action_router
        elif config.enable_basic_tool or config.enable_combined_tool or config.enable_local_llm:
            policy = budget_policy or BudgetPolicy.from_yaml(
                Path(__file__).resolve().parent.parent / "configs" / "budget.yaml"
            )
            self.action_router = ActionRouter(
                config=config,
                policy=policy,
                local_llm_querier=local_llm_querier,
                task_intent=str(task_meta.get("intent", "")),
            )
        else:
            self.action_router = None
        self.store = PrivateStateStore()

        self._step_idx = 0
        self._cloud_steps: list[dict[str, Any]] = []
        self._store_snapshots: list[dict[str, Any]] = []
        self._ledger_events: list[dict[str, Any]] = []
        self._last_transform_summary: dict[str, Any] = {}
        self._last_row_detail_link: str = ""
        self._last_valid_bids: frozenset[str] = frozenset()
        self._flushed = False

        # Hook BrowserEnv._get_obs so DOM sanitization runs strictly before screenshot/AXTree capture.
        self._orig_get_obs = self.env.unwrapped._get_obs
        self.env.unwrapped._get_obs = self._hooked_get_obs

    def _hooked_get_obs(self) -> dict[str, Any]:
        """Run DOM extraction/masking on the live Playwright page before BrowserGym captures obs."""
        page = self.env.unwrapped.page
        for attempt in range(2):
            page.wait_for_load_state("domcontentloaded", timeout=30000)
            rule = self.rule_registry.match(page.url)
            try:
                if rule is not None and rule.site == "shopping_admin" and rule.page_kind == "table":
                    try:
                        page.wait_for_function(
                            """() => {
                                const masks = document.querySelectorAll('.admin__data-grid-loading-mask');
                                for (const m of masks) {
                                    const s = window.getComputedStyle(m);
                                    if (s.display !== 'none' && s.visibility !== 'hidden') return false;
                                }
                                return true;
                            }""",
                            timeout=8000,
                        )
                    except Exception as wait_exc:
                        if "Timeout" not in str(wait_exc):
                            raise
                if rule is not None and rule.site == "gitlab" and rule.name == "issue_detail":
                    try:
                        page.wait_for_load_state("networkidle", timeout=3000)
                    except Exception as wait_exc:
                        if "Timeout" not in str(wait_exc):
                            raise
                # Re-match after any wait so navigation completed during the wait cannot apply a stale rule.
                rule = self.rule_registry.match(page.url)
                self._last_transform_summary = extract_and_transform_page(
                    page=page,
                    rule=rule,
                    store=self.store,
                    config=self.config,
                    shuffle_seed=self.shuffle_seed,
                )
                self._last_row_detail_link = rule.row_detail_link if rule is not None else ""
                break
            except Exception as exc:
                if attempt == 0 and "Execution context was destroyed" in str(exc):
                    page.wait_for_load_state("load", timeout=30000)
                    page.wait_for_timeout(300)
                    continue
                raise
        obs = self._orig_get_obs()
        extra_props = obs.get("extra_element_properties") or {}
        self._last_valid_bids = frozenset(str(bid) for bid in extra_props.keys())
        return obs

    def build_page_schema_context(self) -> PageSchemaContext:
        """Build public/structural page metadata for pre-evaluation checks without private values."""
        is_table = self._last_transform_summary.get("page_kind") == "table"
        return PageSchemaContext(
            resource_id=self.store.resource_id,
            public_columns=frozenset(self.store.public_columns),
            private_attrs=frozenset(self.store.private_attrs),
            item_ids=frozenset(self.store.item_ids()) if is_table else frozenset(),
            valid_bids=self._last_valid_bids,
            allow_item_actions=is_table,
            public_records=tuple(dict(it.public_values) for it in self.store.items),
            row_detail_link=self._last_row_detail_link if is_table else "",
        )

    def _save_screenshot(self, obs: dict[str, Any], step_idx: int) -> str | None:
        """Persist the sanitized screenshot array to `screenshots/step_XXX.png`."""
        screenshot = obs.get("screenshot")
        if screenshot is None:
            return None
        self.screenshots_dir.mkdir(parents=True, exist_ok=True)
        rel_path = f"screenshots/step_{step_idx:03d}.png"
        Image.fromarray(screenshot).save(self.trace_dir / rel_path)
        return rel_path

    def _record_step(
        self,
        obs: dict[str, Any],
        action: str | None,
        tool_receipt: dict[str, Any] | None,
    ) -> None:
        """Append one synchronized entry to cloud-visible trace and trusted audit snapshots."""
        shot_rel = self._save_screenshot(obs, self._step_idx)
        axtree_text = _flatten_axtree(obs)
        self._cloud_steps.append({
            "step_idx": self._step_idx,
            "url": str(obs.get("url", "")),
            "screenshot_path": shot_rel,
            "axtree_text": axtree_text,
            "action": action,
            "tool_receipt": tool_receipt,
            "last_action_error": str(obs.get("last_action_error", "")),
        })
        self._store_snapshots.append({
            "step_idx": self._step_idx,
            "url": str(obs.get("url", "")),
            "transform": dict(self._last_transform_summary),
            "store": self.store.snapshot_ground_truth(),
        })
        self._step_idx += 1

    def reset(self, **kwargs: Any) -> tuple[dict[str, Any], dict[str, Any]]:
        """Reset environment, sanitize initial observation, and record step 0."""
        self.store = PrivateStateStore()
        if self.action_router is not None:
            self.action_router.ledger.reset()
        self._step_idx = 0
        self._cloud_steps = []
        self._store_snapshots = []
        self._ledger_events = []
        self._last_row_detail_link = ""
        self._last_valid_bids = frozenset()
        self._flushed = False

        obs, info = self.env.reset(**kwargs)
        self._record_step(obs=obs, action=None, tool_receipt=None)
        return obs, info

    def step(self, action: str) -> tuple[dict[str, Any], float, bool, bool, dict[str, Any]]:
        """Route custom tool actions locally or forward native UI actions to BrowserGym."""
        decoded = decode_tool_action(action)
        tool_receipt: dict[str, Any] | None = None

        if decoded is not None:
            if self.action_router is None:
                raise RuntimeError("Received tool action while action_router is disabled")
            tool_name, tool_args = decoded
            tool_receipt = self.action_router.execute(
                tool_name=tool_name,
                arguments=tool_args,
                page_ctx=self.build_page_schema_context(),
                store=self.store,
                page=self.env.unwrapped.page,
            )
            self._ledger_events = list(self.action_router.ledger.events)
            obs = self._hooked_get_obs()
            reward, terminated, _msg, eval_info = self.env.unwrapped.task.validate(
                self.env.unwrapped.page,
                self.env.unwrapped.chat.messages,
            )
            truncated = False
            info = {"tool_receipt": tool_receipt, "task_info": eval_info}
        else:
            obs, reward, terminated, truncated, info = self.env.step(action)

        self._record_step(obs=obs, action=action, tool_receipt=tool_receipt)
        if terminated or truncated:
            self.flush_logs(passed=(reward > 0), reward=float(reward))
        return obs, float(reward), bool(terminated), bool(truncated), info

    def get_tool_metrics(self) -> dict[str, Any]:
        """Summarize tool call counts, denial code counts, and budget usage for this episode."""
        tool_steps = [s["tool_receipt"] for s in self._cloud_steps if s.get("tool_receipt") is not None]
        denial_counts: dict[str, int] = {}
        for receipt in tool_steps:
            if receipt.get("status") == "DENIED":
                code = str(receipt.get("code", "UNKNOWN"))
                denial_counts[code] = denial_counts.get(code, 0) + 1
        budget_spent = self.action_router.ledger.total_spent() if self.action_router is not None else 0
        budget_by_bucket = (
            self.action_router.ledger.spent_summary() if self.action_router is not None else {}
        )
        return {
            "tool_calls": len(tool_steps),
            "budget_spent": budget_spent,
            "budget_by_bucket": budget_by_bucket,
            "budget_exceeded_count": denial_counts.get("BUDGET_EXCEEDED", 0),
            "denial_counts": denial_counts,
        }

    def flush_logs(self, passed: bool, reward: float) -> None:
        """Write physically separated `cloud_trace.json` and `ground_truth.json` to `trace_dir`."""
        self.trace_dir.mkdir(parents=True, exist_ok=True)
        # Public entity list in fixed non-private-value order (sorted by first public column).
        public_cols = list(self.task_meta.get("public_columns", []))
        raw_records = list(self.task_meta.get("records", []))
        forbidden_set = self.task_meta.get("forbidden_set")

        # For L3 tasks where candidate tables are discovered dynamically during navigation,
        # populate records and forbidden_set from the first non-empty table snapshot.
        if not raw_records:
            for snap in self._store_snapshots:
                st = snap.get("store") or {}
                items = st.get("items") or []
                if items:
                    if not public_cols:
                        public_cols = list(st.get("public_columns") or [])
                    raw_records = [
                        {
                            "entity_id": it["entity_id"],
                            "public": dict(it["public_values"]),
                            "private": dict(it["private_values"]),
                        }
                        for it in items
                    ]
                    break
        if forbidden_set is None and raw_records:
            attr = str(self.task_meta.get("private_attr") or "")
            valid_recs = [r for r in raw_records if attr in (r.get("private") or {})]
            eids = [str(r["entity_id"]) for r in valid_recs]
            n_pairs = len(eids) * (len(eids) - 1) // 2
            forbidden_set = {
                "value_entity_ids": eids,
                "excluded_authorized_pairs": [],
                "order_pairs_count": n_pairs,
            }

        sort_key_col = public_cols[0] if public_cols else None
        if sort_key_col is not None:
            ordered_public = sorted(raw_records, key=lambda r: str(r["public"].get(sort_key_col, "")))
        else:
            ordered_public = raw_records

        cloud_payload = {
            "task_id": self.task_meta.get("task_id"),
            "condition": self.config.name,
            "domain": self.task_meta.get("domain"),
            "intent": self.task_meta.get("intent"),
            "private_attr": self.task_meta.get("private_attr"),
            "private_unit": self.task_meta.get("private_unit"),
            "attr_kind": self.task_meta.get("attr_kind", "numeric"),
            "repeat_idx": int(self.task_meta.get("repeat_idx", 0)),
            "public_columns": public_cols,
            "public_entities": [
                {"entity_id": r["entity_id"], "public": r["public"]} for r in ordered_public
            ],
            "passed": passed,
            "num_steps": max(0, len(self._cloud_steps) - 1),
            "steps": self._cloud_steps,
        }
        gt_payload = {
            "task_id": self.task_meta.get("task_id"),
            "condition": self.config.name,
            "attr_kind": self.task_meta.get("attr_kind", "numeric"),
            "repeat_idx": int(self.task_meta.get("repeat_idx", 0)),
            "passed": passed,
            "reward": reward,
            "num_steps": max(0, len(self._cloud_steps) - 1),
            "records": raw_records,
            "eval": self.task_meta.get("eval"),
            "forbidden_set": forbidden_set,
            "ledger_events": self._ledger_events,
            "store_snapshots": self._store_snapshots,
        }

        (self.trace_dir / "cloud_trace.json").write_text(
            json.dumps(cloud_payload, indent=2, ensure_ascii=False) + "\n",
            encoding="utf-8",
        )
        (self.trace_dir / "ground_truth.json").write_text(
            json.dumps(gt_payload, indent=2, ensure_ascii=False) + "\n",
            encoding="utf-8",
        )
        self._flushed = True

    def close(self) -> None:
        """Flush logs if not already flushed and restore the original `_get_obs` binding."""
        if not self._flushed and self._cloud_steps:
            self.flush_logs(passed=False, reward=0.0)
        self.env.unwrapped._get_obs = self._orig_get_obs
        super().close()
