"""Shared WebArena site constants, authentication helpers, URL resolution, and grid utilities.

Centralizes runtime helpers for all four WebArena sites (`shopping_admin`, `shopping`,
`gitlab`, and `reddit`) so BrowserGym tasks, DOM probes, runners, and evaluation scripts
do not depend on dataset builder modules.
"""

from __future__ import annotations

import re
from typing import Any

DEFAULT_ADMIN_URL = "http://localhost:7780/admin"
DEFAULT_ADMIN_BASE = "http://localhost:7780"
DEFAULT_SHOP_URL = "http://localhost:7770"
DEFAULT_GITLAB_URL = "http://localhost:8023"
DEFAULT_REDDIT_URL = "http://localhost:9999"

DEFAULT_ADMIN_USER = "admin"
DEFAULT_ADMIN_PASS = "admin1234"
DEFAULT_SHOP_EMAIL = "emma.lopez@gmail.com"
DEFAULT_SHOP_PASS = "Password.123"
DEFAULT_GITLAB_USER = "byteblaze"
DEFAULT_GITLAB_PASS = "hello1234"
DEFAULT_REDDIT_USER = "MarvelsGrantMan136"
DEFAULT_REDDIT_PASS = "test1234"

ADMIN_GRID_TABLE_SELECTOR = ".admin__data-grid-outer-wrap > .admin__data-grid-wrap > table.data-grid"


def parse_currency(raw: str) -> float:
    """Parse a currency string such as '$1,234.56' into a rounded float."""
    cleaned = re.sub(r"[^0-9.\-]", "", raw)
    if not cleaned:
        raise ValueError(f"Cannot parse currency value from {raw!r}")
    return round(float(cleaned), 2)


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


def login_shopping_admin(
    page: Any,
    admin_url: str = DEFAULT_ADMIN_URL,
    username: str = DEFAULT_ADMIN_USER,
    password: str = DEFAULT_ADMIN_PASS,
) -> None:
    """Log into the Magento 2 shopping_admin backend and wait for the dashboard."""
    page.goto(admin_url, wait_until="domcontentloaded", timeout=60000)
    if page.locator("#username").count() > 0:
        page.fill("#username", username)
        page.fill("#login", password)
        page.click("button.action-login")
        page.wait_for_load_state("networkidle", timeout=60000)


def login_shopping(
    page: Any,
    shop_url: str = DEFAULT_SHOP_URL,
    email: str = DEFAULT_SHOP_EMAIL,
    password: str = DEFAULT_SHOP_PASS,
) -> None:
    """Log into the Magento 2 shopping storefront customer account."""
    login_url = f"{shop_url.rstrip('/')}/customer/account/login/"
    page.goto(login_url, wait_until="networkidle", timeout=60000)
    if page.locator("#email").count() > 0:
        page.fill("#email", email)
        page.fill("#pass", password)
        page.click("button#send2")
        page.wait_for_load_state("networkidle", timeout=60000)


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


def wait_admin_grid(page: Any, timeout_ms: int = 30000) -> None:
    """Wait for a Magento 2 Admin Knockout DataGrid to finish loading rows."""
    page.wait_for_selector(f"{ADMIN_GRID_TABLE_SELECTOR} tbody tr.data-row", timeout=timeout_ms)
    page.wait_for_function(
        """() => {
            const masks = document.querySelectorAll('.admin__data-grid-loading-mask');
            for (const m of masks) {
                const style = window.getComputedStyle(m);
                if (style.display !== 'none' && style.visibility !== 'hidden') return false;
            }
            const t = document.querySelector('.admin__data-grid-outer-wrap > .admin__data-grid-wrap > table.data-grid');
            return t !== null && t.querySelectorAll('tbody tr.data-row').length > 0;
        }""",
        timeout=timeout_ms,
    )


def ensure_admin_sort_by_public_id(page: Any, timeout_ms: int = 30000) -> None:
    """Sort a Magento 2 Admin DataGrid ascending by its public ID column (2nd header)."""
    header_sel = f"{ADMIN_GRID_TABLE_SELECTOR} thead th:nth-child(2)"
    for _ in range(3):
        cls = page.evaluate(f"() => document.querySelector('{header_sel}')?.className || ''")
        if "_ascend" in cls:
            return
        page.locator(header_sel).click()
        page.wait_for_timeout(1200)
        wait_admin_grid(page, timeout_ms=timeout_ms)
    cls = page.evaluate(f"() => document.querySelector('{header_sel}')?.className || ''")
    if "_ascend" not in cls:
        raise RuntimeError(f"Failed to sort admin grid by public ID ascending; class={cls!r}")


def ensure_admin_per_page(page: Any, per_page: int = 20, timeout_ms: int = 30000) -> None:
    """Switch a Magento 2 Admin DataGrid to `per_page` rows using its native pager control."""
    cur_val = page.evaluate(
        "() => document.querySelector('.admin__data-grid-pager-wrap .selectmenu-value input')?.value || ''"
    )
    if str(cur_val).strip() == str(per_page):
        return
    page.locator(".admin__data-grid-pager-wrap .selectmenu-toggle").first.click()
    page.locator(".admin__data-grid-pager-wrap .selectmenu-item-action", has_text=str(per_page)).first.click()
    page.wait_for_function(
        f"""() => {{
            const t = document.querySelector('{ADMIN_GRID_TABLE_SELECTOR}');
            return t !== null && t.querySelectorAll('tbody tr.data-row').length === {per_page};
        }}""",
        timeout=timeout_ms,
    )
    wait_admin_grid(page, timeout_ms=timeout_ms)
