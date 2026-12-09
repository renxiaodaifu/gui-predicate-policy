"""BrowserGym task adapter for L1 controllable benchmark pages."""

from __future__ import annotations

import json
import urllib.request
from typing import Any

from browsergym.core.task import AbstractBrowserTask

_NO_PROXY_OPENER = urllib.request.build_opener(urllib.request.ProxyHandler({}))


class L1BrowserTask(AbstractBrowserTask):
    """BrowserGym `AbstractBrowserTask` backed by `envs.l1_server.L1WebServer`."""

    @classmethod
    def get_task_id(cls) -> str:
        """Return generic BrowserGym task family identifier."""
        return "l1_privacy"

    def __init__(self, seed: int, task: dict[str, Any], server_base_url: str | None = None) -> None:
        """Initialize an L1 BrowserGym task from a generated task dict and active server URL."""
        super().__init__(seed=seed)
        self.task = task
        self.task_id = str(task["task_id"])
        self.viewport = {"width": 1280, "height": 900}
        self.slow_mo = 0
        self.timeout = 10000
        if server_base_url is not None:
            self.base_url = server_base_url.rstrip("/")
        else:
            # Derive base URL from start_url (e.g. http://127.0.0.1:8100/task/...)
            self.base_url = str(task["start_url"]).split("/task/")[0].rstrip("/")

    def _get_json(self, path: str) -> dict[str, Any]:
        with _NO_PROXY_OPENER.open(f"{self.base_url}{path}") as resp:
            return json.loads(resp.read().decode("utf-8"))

    def _post_json(self, path: str, payload: dict[str, Any]) -> dict[str, Any]:
        data = json.dumps(payload).encode("utf-8")
        req = urllib.request.Request(
            f"{self.base_url}{path}",
            data=data,
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with _NO_PROXY_OPENER.open(req) as resp:
            return json.loads(resp.read().decode("utf-8"))

    def setup(self, page: Any) -> tuple[str, dict[str, Any]]:
        """Reset server task state, navigate to the task table page, and return `(goal, info)`."""
        self._post_json(f"/api/reset/{self.task_id}", {})
        page.goto(f"{self.base_url}/task/{self.task_id}", wait_until="networkidle")
        return str(self.task["intent"]), {"task_id": self.task_id, "domain": self.task["domain"]}

    def validate(self, page: Any, chat_messages: list[dict[str, Any]]) -> tuple[float, bool, str, dict[str, Any]]:
        """Evaluate completion against the L1 server state endpoint."""
        state_resp = self._get_json(f"/api/state/{self.task_id}")
        passed = bool(state_resp["passed"])
        if passed:
            return 1.0, True, "Task completed.", state_resp
        if chat_messages and chat_messages[-1].get("role") == "assistant":
            return 0.0, True, "Agent ended episode without completing task.", state_resp
        return 0.0, False, "", state_resp
