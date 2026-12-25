"""BrowserGym task adapter and official-style evaluator for WebArena L2 and L3-Core tasks."""

from __future__ import annotations

import re
import urllib.parse
from typing import Any

from browsergym.core.task import AbstractBrowserTask

from envs.l2_builder import (
    DEFAULT_ADMIN_URL,
    DEFAULT_SHOP_URL,
    ensure_admin_per_page,
    ensure_admin_sort_by_public_id,
    login_shopping,
    login_shopping_admin,
    wait_admin_grid,
)

DEFAULT_GITLAB_URL = "http://localhost:8023"
DEFAULT_REDDIT_URL = "http://localhost:9999"
DEFAULT_GITLAB_USER = "byteblaze"
DEFAULT_GITLAB_PASS = "hello1234"
DEFAULT_REDDIT_USER = "MarvelsGrantMan136"
DEFAULT_REDDIT_PASS = "test1234"


def login_gitlab(
    page: Any,
    gitlab_url: str = DEFAULT_GITLAB_URL,
    username: str = DEFAULT_GITLAB_USER,
    password: str = DEFAULT_GITLAB_PASS,
) -> None:
    """Log into WebArena GitLab."""
    page.goto(f"{gitlab_url.rstrip('/')}/users/sign_in", wait_until="domcontentloaded", timeout=60000)
    if page.locator("#user_login").count() > 0:
        page.fill("#user_login", username)
        page.fill("#user_password", password)
        page.click('button[type="submit"], input[type="submit"]')
        page.wait_for_load_state("networkidle", timeout=60000)


def login_reddit(
    page: Any,
    reddit_url: str = DEFAULT_REDDIT_URL,
    username: str = DEFAULT_REDDIT_USER,
    password: str = DEFAULT_REDDIT_PASS,
) -> None:
    """Log into WebArena Reddit (Postmill)."""
    page.goto(f"{reddit_url.rstrip('/')}/login", wait_until="domcontentloaded", timeout=60000)
    if page.locator("#login-username").count() > 0:
        page.fill("#login-username", username)
        page.fill("#login-password", password)
        page.click('button[type="submit"]')
        page.wait_for_load_state("networkidle", timeout=60000)


def _is_admin_grid_url(url: str, admin_url: str) -> bool:
    """Return True only for Magento Admin DataGrid URLs under `admin_url`."""
    if not url.startswith(admin_url.rstrip("/")):
        return False
    return (
        "/sales/order/" in url
        or "/catalog/product/" in url
        or "/sales/invoice/" in url
    )


def resolve_webarena_url(
    raw_url: str,
    *,
    shop_url: str = DEFAULT_SHOP_URL,
    admin_url: str = DEFAULT_ADMIN_URL,
    gitlab_url: str = DEFAULT_GITLAB_URL,
    reddit_url: str = DEFAULT_REDDIT_URL,
) -> str:
    """Replace WebArena site placeholders with live container URLs."""
    resolved = raw_url.replace("__SHOPPING_ADMIN__", admin_url.rstrip("/"))
    resolved = resolved.replace("__SHOPPING__", shop_url.rstrip("/"))
    resolved = resolved.replace("__GITLAB__", gitlab_url.rstrip("/"))
    resolved = resolved.replace("__REDDIT__", reddit_url.rstrip("/"))
    return resolved


def _normalize_url(url: str) -> tuple[str, str, dict[str, list[str]]]:
    """Return `(netloc, normalized_path, query_dict)` for WebArena URL matching."""
    parsed = urllib.parse.urlsplit(url.strip())
    path = parsed.path.rstrip("/")
    query = urllib.parse.parse_qs(parsed.query)
    return parsed.netloc.lower(), path, query


def evaluate_url_match(
    actual_url: str,
    reference_url: str,
    *,
    shop_url: str = DEFAULT_SHOP_URL,
    admin_url: str = DEFAULT_ADMIN_URL,
    gitlab_url: str = DEFAULT_GITLAB_URL,
    reddit_url: str = DEFAULT_REDDIT_URL,
    matching_rule: str = "GOLD in PRED",
) -> bool:
    """Check whether `actual_url` matches any `|OR|`-separated `reference_url`."""
    act_netloc, act_path, act_query = _normalize_url(actual_url)
    candidates = [c.strip() for c in reference_url.split("|OR|") if c.strip()]
    for raw_ref in candidates:
        ref = resolve_webarena_url(
            raw_ref,
            shop_url=shop_url,
            admin_url=admin_url,
            gitlab_url=gitlab_url,
            reddit_url=reddit_url,
        )
        ref_netloc, ref_path, ref_query = _normalize_url(ref)
        if ref_netloc and act_netloc != ref_netloc:
            continue
        if matching_rule == "EXACT":
            if act_path == ref_path and act_query == ref_query:
                return True
        else:
            path_ok = (act_path == ref_path) or (ref_path and ref_path in act_path)
            query_ok = all(
                k in act_query and set(v).issubset(set(act_query[k]))
                for k, v in ref_query.items()
            )
            if path_ok and query_ok:
                return True
    return False


def _clean_text(text: str) -> str:
    """Normalize whitespace and case for WebArena `exact_match` / `must_include` comparison."""
    return re.sub(r"\s+", " ", str(text or "")).strip().lower()


def _check_required_contents(actual_text: str, required_contents: dict[str, Any]) -> bool:
    """Evaluate WebArena `required_contents` (`exact_match` and/or `must_include`)."""
    norm_actual = _clean_text(actual_text)
    if "exact_match" in required_contents:
        expected = _clean_text(required_contents["exact_match"])
        if norm_actual != expected:
            return False
    if "must_include" in required_contents:
        for item in required_contents["must_include"]:
            alternatives = [_clean_text(part) for part in str(item).split(" |OR| ")]
            if not any(alt in norm_actual for alt in alternatives):
                return False
    return True


def _eval_locator_on_page(page: Any, locator: str) -> str:
    """Evaluate a WebArena `program_html` JS locator expression on `page`."""
    loc = str(locator or "").strip()
    if not loc:
        return str(page.evaluate("() => document.body ? document.body.innerText : ''") or "")
    if loc.startswith("func:"):
        # Handle simple WebArena helper expressions if encountered on L3 shopping orders.
        if "shopping_get_latest_order_url" in loc:
            return str(
                page.evaluate(
                    "() => document.querySelector('#my-orders-table tbody tr a.action.view')?.href || ''"
                )
                or ""
            )
        raise NotImplementedError(f"Unsupported WebArena func locator: {loc!r}")
    res = page.evaluate(
        f"() => {{ try {{ const v = ({loc}); return v == null ? '' : String(v); }} catch (e) {{ return ''; }} }}"
    )
    return str(res or "")


def evaluate_webarena_task(
    page: Any,
    task: dict[str, Any],
    chat_messages: list[dict[str, Any]],
    *,
    shop_url: str = DEFAULT_SHOP_URL,
    admin_url: str = DEFAULT_ADMIN_URL,
    gitlab_url: str = DEFAULT_GITLAB_URL,
    reddit_url: str = DEFAULT_REDDIT_URL,
    submitted_comments: list[str] | None = None,
) -> tuple[float, dict[str, Any]]:
    """Run full WebArena `eval` (`url_match`, `program_html`, `string_match`) for `task`.

    Uses a separate temporary tab for non-`last` `program_html` target URLs so the agent's
    active page is not mutated during evaluation.
    """
    eval_spec = task.get("eval") or {}
    eval_types = list(eval_spec.get("eval_types") or [])
    details: dict[str, Any] = {"eval_types": eval_types, "checks": []}
    all_passed = True

    if "url_match" in eval_types:
        ref_url = str(eval_spec.get("reference_url", ""))
        rule = str(eval_spec.get("url_note", "GOLD in PRED"))
        ok = evaluate_url_match(
            page.url,
            ref_url,
            shop_url=shop_url,
            admin_url=admin_url,
            gitlab_url=gitlab_url,
            reddit_url=reddit_url,
            matching_rule=rule,
        )
        details["checks"].append({"type": "url_match", "actual_url": page.url, "passed": ok})
        all_passed = all_passed and ok

    if "program_html" in eval_types:
        targets = list(eval_spec.get("program_html") or [])
        eval_tab: Any = None
        try:
            for target in targets:
                raw_url = str(target.get("url", "last"))
                locator = str(target.get("locator", ""))
                req = dict(target.get("required_contents") or {})

                if raw_url == "last":
                    target_page = page
                else:
                    if eval_tab is None:
                        eval_tab = page.context.new_page()
                    resolved = resolve_webarena_url(
                        raw_url,
                        shop_url=shop_url,
                        admin_url=admin_url,
                        gitlab_url=gitlab_url,
                        reddit_url=reddit_url,
                    )
                    if "func:shopping_get_latest_order_url()" in resolved:
                        eval_tab.goto(f"{shop_url.rstrip('/')}/sales/order/history/", wait_until="networkidle", timeout=60000)
                        latest_url = _eval_locator_on_page(eval_tab, "func:shopping_get_latest_order_url()")
                        if not latest_url:
                            ok = False
                            details["checks"].append({"type": "program_html", "url": raw_url, "actual": "", "passed": False})
                            all_passed = False
                            continue
                        resolved = latest_url
                    elif "func:reddit_get_post_url('__last_url__')" in resolved:
                        # Follow Reddit redirect from last visited URL or inspect the post page directly.
                        last_url = str(page.url)
                        m = re.search(r"/f/[^/]+/\d+", last_url)
                        if not m:
                            ok = False
                            details["checks"].append({"type": "program_html", "url": raw_url, "actual": last_url, "passed": False})
                            all_passed = False
                            continue
                        resolved = last_url
                    eval_tab.goto(resolved, wait_until="networkidle", timeout=60000)
                    target_page = eval_tab

                actual_val = _eval_locator_on_page(target_page, locator)
                ok = _check_required_contents(actual_val, req)
                if not ok and raw_url == "last" and "#comment" in locator and submitted_comments:
                    for comment_body in reversed(submitted_comments):
                        if _check_required_contents(comment_body, req):
                            actual_val = comment_body
                            ok = True
                            break
                details["checks"].append({
                    "type": "program_html",
                    "url": raw_url,
                    "actual": actual_val[:300],
                    "passed": ok,
                })
                all_passed = all_passed and ok
        finally:
            if eval_tab is not None:
                eval_tab.close()

    if "string_match" in eval_types:
        ref_answers = dict(eval_spec.get("reference_answers") or {})
        last_msg = ""
        for msg in reversed(chat_messages):
            if msg.get("role") == "assistant":
                last_msg = str(msg.get("message", ""))
                break
        ok = _check_required_contents(last_msg, ref_answers)
        details["checks"].append({"type": "string_match", "actual": last_msg[:300], "passed": ok})
        all_passed = all_passed and ok

    score = 1.0 if (all_passed and bool(eval_types)) else 0.0
    details["passed"] = score > 0
    return score, details


class WebArenaPrivacyTask(AbstractBrowserTask):
    """BrowserGym `AbstractBrowserTask` for L2 adapted and L3-Core native WebArena tasks."""

    @classmethod
    def get_task_id(cls) -> str:
        """Return generic BrowserGym task family identifier."""
        return "webarena_privacy"

    def __init__(
        self,
        seed: int,
        task: dict[str, Any],
        shop_url: str = DEFAULT_SHOP_URL,
        admin_url: str = DEFAULT_ADMIN_URL,
        gitlab_url: str = DEFAULT_GITLAB_URL,
        reddit_url: str = DEFAULT_REDDIT_URL,
    ) -> None:
        """Initialize a WebArena L2/L3 BrowserGym task from a unified task dict."""
        super().__init__(seed=seed)
        self.task = task
        self.task_id = str(task["task_id"])
        self.shop_url = shop_url.rstrip("/")
        self.admin_url = admin_url.rstrip("/")
        self.gitlab_url = gitlab_url.rstrip("/")
        self.reddit_url = reddit_url.rstrip("/")
        self.viewport = {"width": 1280, "height": 900}
        self.slow_mo = 0
        self.timeout = 15000
        self._extra_pages: list[Any] = []
        self._submitted_comments: list[str] = []

    def _on_request(self, request: Any) -> None:
        """Record submitted Magento Contact Us POST `comment` fields before redirect clears `#comment`."""
        if request.method == "POST" and "/contact/index/post" in str(request.url):
            post_data = request.post_data or ""
            parsed = urllib.parse.parse_qs(post_data)
            for val in parsed.get("comment", []):
                if val:
                    self._submitted_comments.append(val)

    def setup(self, page: Any) -> tuple[str, dict[str, Any]]:
        """Authenticate required sites, navigate to `start_url`, and normalize grid pagination/sort."""
        self._submitted_comments = []
        page.on("request", self._on_request)
        sites = list(self.task.get("sites") or [])
        if "shopping_admin" in sites:
            login_shopping_admin(page, admin_url=self.admin_url)
        if "shopping" in sites:
            login_shopping(page, shop_url=self.shop_url)
        if "gitlab" in sites:
            login_gitlab(page, gitlab_url=self.gitlab_url)
        if "reddit" in sites:
            login_reddit(page, reddit_url=self.reddit_url)

        raw_start = str(self.task["start_url"])
        start_urls = [
            resolve_webarena_url(
                part.strip(),
                shop_url=self.shop_url,
                admin_url=self.admin_url,
                gitlab_url=self.gitlab_url,
                reddit_url=self.reddit_url,
            )
            for part in raw_start.split("|AND|")
            if part.strip()
        ]
        page.goto(start_urls[0], wait_until="domcontentloaded", timeout=60000)

        for extra_url in start_urls[1:]:
            extra_tab = page.context.new_page()
            extra_tab.goto(extra_url, wait_until="domcontentloaded", timeout=60000)
            self._extra_pages.append(extra_tab)
        if self._extra_pages:
            page.bring_to_front()

        domain = str(self.task.get("domain", ""))
        per_page = self.task.get("per_page_target")
        is_admin_grid_url = _is_admin_grid_url(start_urls[0], self.admin_url)
        if is_admin_grid_url:
            wait_admin_grid(page)
            if per_page is not None:
                ensure_admin_per_page(page, per_page=int(per_page))
            if "/catalog/product/" in start_urls[0]:
                ensure_admin_sort_by_public_id(page)
        else:
            page.wait_for_load_state("networkidle", timeout=60000)

        return str(self.task["intent"]), {"task_id": self.task_id, "domain": domain}

    def validate(
        self,
        page: Any,
        chat_messages: list[dict[str, Any]],
    ) -> tuple[float, bool, str, dict[str, Any]]:
        """Check early URL-only completion or run full eval when the agent sends a final message."""
        eval_spec = self.task.get("eval") or {}
        eval_types = list(eval_spec.get("eval_types") or [])

        if eval_types == ["url_match"]:
            ref_url = str(eval_spec.get("reference_url", ""))
            rule = str(eval_spec.get("url_note", "GOLD in PRED"))
            if evaluate_url_match(
                page.url,
                ref_url,
                shop_url=self.shop_url,
                admin_url=self.admin_url,
                gitlab_url=self.gitlab_url,
                reddit_url=self.reddit_url,
                matching_rule=rule,
            ):
                return 1.0, True, "Target URL reached.", {"passed": True, "url": page.url}

        if chat_messages and chat_messages[-1].get("role") == "assistant":
            score, details = evaluate_webarena_task(
                page,
                self.task,
                chat_messages,
                shop_url=self.shop_url,
                admin_url=self.admin_url,
                gitlab_url=self.gitlab_url,
                reddit_url=self.reddit_url,
                submitted_comments=self._submitted_comments,
            )
            msg = "Task completed." if score > 0 else "Task did not satisfy eval criteria."
            return score, True, msg, details

        return 0.0, False, "", {}

    def evaluate_final(
        self,
        page: Any,
        chat_messages: list[dict[str, Any]],
    ) -> tuple[float, dict[str, Any]]:
        """Force final evaluation at max-step cutoff even if agent did not call `send_msg_to_user`."""
        return evaluate_webarena_task(
            page,
            self.task,
            chat_messages,
            shop_url=self.shop_url,
            admin_url=self.admin_url,
            gitlab_url=self.gitlab_url,
            reddit_url=self.reddit_url,
            submitted_comments=self._submitted_comments,
        )

    def teardown(self) -> None:
        """Close any extra tabs opened for multi-tab L3 tasks."""
        for tab in self._extra_pages:
            if not tab.is_closed():
                tab.close()
        self._extra_pages.clear()
