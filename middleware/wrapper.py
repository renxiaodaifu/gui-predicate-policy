"""BrowserGym `gym.Wrapper` implementing real-time DOM privacy middleware and dual-track logging."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Callable

import gymnasium as gym
from PIL import Image

from middleware.dom_engine import extract_and_transform_page
from middleware.rule_loader import ExperimentConfig, RuleRegistry
from middleware.state_store import PrivateStateStore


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
        tool_router: Callable[[str, PrivateStateStore, Any], dict[str, Any] | None] | None = None,
    ) -> None:
        """Initialize the middleware wrapper and bind the pre-observation DOM hook."""
        super().__init__(env)
        self.config = config
        self.rule_registry = rule_registry
        self.task_meta = task_meta
        self.trace_dir = Path(trace_dir)
        self.screenshots_dir = self.trace_dir / "screenshots"
        self.shuffle_seed = shuffle_seed
        self.tool_router = tool_router
        self.store = PrivateStateStore()

        self._step_idx = 0
        self._cloud_steps: list[dict[str, Any]] = []
        self._store_snapshots: list[dict[str, Any]] = []
        self._ledger_events: list[dict[str, Any]] = []
        self._last_transform_summary: dict[str, Any] = {}
        self._flushed = False

        # Hook BrowserEnv._get_obs so DOM sanitization runs strictly before screenshot/AXTree capture.
        self._orig_get_obs = self.env.unwrapped._get_obs
        self.env.unwrapped._get_obs = self._hooked_get_obs

    def _hooked_get_obs(self) -> dict[str, Any]:
        """Run DOM extraction/masking on the live Playwright page before BrowserGym captures obs."""
        page = self.env.unwrapped.page
        rule = self.rule_registry.match(page.url)
        self._last_transform_summary = extract_and_transform_page(
            page=page,
            rule=rule,
            store=self.store,
            config=self.config,
            shuffle_seed=self.shuffle_seed,
        )
        return self._orig_get_obs()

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
        self._step_idx = 0
        self._cloud_steps = []
        self._store_snapshots = []
        self._ledger_events = []
        self._flushed = False

        obs, info = self.env.reset(**kwargs)
        self._record_step(obs=obs, action=None, tool_receipt=None)
        return obs, info

    def step(self, action: str) -> tuple[dict[str, Any], float, bool, bool, dict[str, Any]]:
        """Route custom tool actions locally or forward native UI actions to BrowserGym."""
        tool_receipt: dict[str, Any] | None = None
        if self.tool_router is not None:
            tool_receipt = self.tool_router(action, self.store, self.env.unwrapped.page)

        if tool_receipt is not None:
            # Local predicate or atomic combined tool was handled by tool_router.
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

    def flush_logs(self, passed: bool, reward: float) -> None:
        """Write physically separated `cloud_trace.json` and `ground_truth.json` to `trace_dir`."""
        self.trace_dir.mkdir(parents=True, exist_ok=True)
        # Public entity list in fixed non-private-value order (sorted by first public column).
        public_cols = list(self.task_meta.get("public_columns", []))
        sort_key_col = public_cols[0] if public_cols else None
        raw_records = list(self.task_meta.get("records", []))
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
            "passed": passed,
            "reward": reward,
            "num_steps": max(0, len(self._cloud_steps) - 1),
            "records": raw_records,
            "eval": self.task_meta.get("eval"),
            "forbidden_set": self.task_meta.get("forbidden_set"),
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
