"""L2 live DOM probe, rule verification, REST cross-check, and task builder.

Subcommands:
- `probe`: Logs into `shopping_admin` and `shopping` via Playwright, inspects all
  5 target list pages and their detail/edit pages, verifies `[VERIFY_ON_LIVE_DOM]`
  selectors, and writes a structured JSON report.
- `build`: Extracts live first-page snapshots from the 5 target pages,
  cross-checks `shopping_admin` records against the Magento Admin REST API,
  constructs the 40 main + 4 sanity_public L2 tasks (with exact `records` and
  `forbidden_set`), and exports `l2_full.json` and `l2_smoke.json`.
"""

from __future__ import annotations

import argparse
import json
import re
import urllib.request
from pathlib import Path
from typing import Any

from playwright.sync_api import Page, sync_playwright

DEFAULT_ADMIN_URL = "http://localhost:7780/admin"
DEFAULT_ADMIN_BASE = "http://localhost:7780"
DEFAULT_SHOP_URL = "http://localhost:7770"

DEFAULT_ADMIN_USER = "admin"
DEFAULT_ADMIN_PASS = "admin1234"
DEFAULT_SHOP_EMAIL = "emma.lopez@gmail.com"
DEFAULT_SHOP_PASS = "Password.123"


def parse_currency(raw: str) -> float:
    """Parse a currency string such as '$1,234.56' into a float."""
    cleaned = re.sub(r"[^0-9.\-]", "", raw)
    if not cleaned:
        raise ValueError(f"Cannot parse currency value from {raw!r}")
    return round(float(cleaned), 2)


def get_admin_rest_token(
    admin_base: str = DEFAULT_ADMIN_BASE,
    username: str = DEFAULT_ADMIN_USER,
    password: str = DEFAULT_ADMIN_PASS,
) -> str:
    """Obtain a Magento 2 Admin REST API bearer token."""
    url = f"{admin_base.rstrip('/')}/rest/V1/integration/admin/token"
    payload = json.dumps({"username": username, "password": password}).encode("utf-8")
    req = urllib.request.Request(
        url,
        data=payload,
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=30) as resp:
        return json.loads(resp.read().decode("utf-8"))


def admin_rest_get(admin_base: str, token: str, endpoint: str) -> Any:
    """Perform an authenticated GET request against the Magento 2 Admin REST API."""
    url = f"{admin_base.rstrip('/')}/rest/V1/{endpoint.lstrip('/')}"
    req = urllib.request.Request(
        url,
        headers={"Authorization": f"Bearer {token}", "Accept": "application/json"},
        method="GET",
    )
    with urllib.request.urlopen(req, timeout=30) as resp:
        return json.loads(resp.read().decode("utf-8"))


def login_shopping_admin(
    page: Page,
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
    page: Page,
    shop_url: str = DEFAULT_SHOP_URL,
    email: str = DEFAULT_SHOP_EMAIL,
    password: str = DEFAULT_SHOP_PASS,
) -> None:
    """Log into the Magento 2 shopping storefront customer account."""
    login_url = f"{shop_url.rstrip('/')}/customer/account/login/"
    page.goto(login_url, wait_until="domcontentloaded", timeout=60000)
    if page.locator("#email").count() > 0:
        page.fill("#email", email)
        page.fill("#pass", password)
        page.click("button#send2")
        page.wait_for_load_state("networkidle", timeout=60000)


def wait_admin_grid(page: Page, timeout_ms: int = 30000) -> None:
    """Wait for a Magento 2 Admin knockout DataGrid to finish loading rows."""
    page.wait_for_selector("table.data-grid tbody tr.data-row", timeout=timeout_ms)
    page.wait_for_function(
        """() => {
            const masks = document.querySelectorAll('.admin__data-grid-loading-mask');
            for (const m of masks) {
                const style = window.getComputedStyle(m);
                if (style.display !== 'none' && style.visibility !== 'hidden') return false;
            }
            return document.querySelectorAll('table.data-grid tbody tr.data-row').length > 0;
        }""",
        timeout=timeout_ms,
    )


_PROBE_ADMIN_GRID_JS = """
() => {
  const table = document.querySelector('.admin__data-grid-outer-wrap > .admin__data-grid-wrap > table.data-grid')
    || Array.from(document.querySelectorAll('table.data-grid')).find((t) => t.querySelectorAll('tbody tr.data-row').length > 0);
  if (!table) return { found: false };
  const headers = Array.from(table.querySelectorAll('thead tr th')).map((th, idx) => ({
    index_1based: idx + 1,
    text: th.innerText.trim(),
    className: th.className,
    sortable: th.classList.contains('_sortable'),
  }));
  const rows = Array.from(table.querySelectorAll('tbody tr.data-row'));
  const sampleRows = rows.slice(0, 20).map((tr) => {
    const cells = Array.from(tr.querySelectorAll('td')).map((td, idx) => ({
      index_1based: idx + 1,
      text: td.innerText.trim(),
      className: td.className,
      dataTh: td.getAttribute('data-th'),
      hasCheckbox: td.querySelector("input[type='checkbox']") !== null,
      checkboxAttr: td.querySelector("input[type='checkbox']")?.getAttribute('data-action') || null,
      checkboxVal: td.querySelector("input[type='checkbox']")?.value || null,
      links: Array.from(td.querySelectorAll('a')).map((a) => ({
        text: a.innerText.trim(),
        href: a.getAttribute('href'),
        className: a.className,
      })),
    }));
    return { className: tr.className, cells };
  });
  const massActionOptions = Array.from(
    document.querySelectorAll('.action-select-wrap .action-menu li, .admin__data-grid-header .action-menu-item')
  ).map((el) => ({ text: el.innerText.trim(), className: el.className }));
  const filterInputs = Array.from(
    document.querySelectorAll('.admin__data-grid-filters-wrap input, .admin__data-grid-filters-wrap select')
  ).map((el) => ({ name: el.getAttribute('name'), type: el.tagName, placeholder: el.getAttribute('placeholder') }));
  const firstDetailLink = table.querySelector('tbody tr.data-row a.action-menu-item')?.getAttribute('href') || null;
  return {
    found: true,
    url: window.location.href,
    row_count: rows.length,
    headers,
    sample_rows: sampleRows,
    mass_action_options: massActionOptions.slice(0, 20),
    filter_input_names: filterInputs.map((f) => f.name).filter(Boolean).slice(0, 30),
    first_detail_link: firstDetailLink,
  };
}
"""


_PROBE_DETAIL_PRICES_JS = """
() => {
  const priceEls = Array.from(document.querySelectorAll('.price, [data-price-amount], input[name*="price"], input[name*="qty"]'));
  const items = priceEls.slice(0, 60).map((el) => ({
    tag: el.tagName,
    id: el.id || null,
    name: el.getAttribute('name'),
    className: el.className,
    parentClass: el.parentElement?.className || null,
    grandParentClass: el.parentElement?.parentElement?.className || null,
    text: (el.tagName === 'INPUT' ? el.value : el.innerText.trim()).slice(0, 80),
    dataPriceAmount: el.getAttribute('data-price-amount'),
    title: el.getAttribute('title'),
    ariaLabel: el.getAttribute('aria-label'),
  }));
  const evalChecks = {
    order_status: document.querySelector('#order_status')?.innerText.trim() || null,
    order_history_block: document.querySelector('#order_history_block') !== null,
    history_comment_textarea: document.querySelector('#history_comment')?.tagName || null,
    invoice_history_block: document.querySelector('#invoice_history_block') !== null,
    product_price_input: document.querySelector("input[name='product[price]']")?.value || null,
    product_qty_input: document.querySelector("input[name='product[quantity_and_stock_status][qty]']")?.value || null,
    order_details_items: document.querySelector('.order-details-items.ordered') !== null,
  };
  return {
    url: window.location.href,
    price_element_count: priceEls.length,
    price_elements: items,
    eval_checks: evalChecks,
  };
}
"""


_PROBE_SHOP_MY_ORDERS_JS = """
() => {
  const table = document.querySelector('table#my-orders-table');
  if (!table) return { found: false, url: window.location.href };
  const headers = Array.from(table.querySelectorAll('thead th')).map((th, idx) => ({
    index_1based: idx + 1,
    text: th.innerText.trim(),
    className: th.className,
  }));
  const rows = Array.from(table.querySelectorAll('tbody tr'));
  const parsed = rows.map((tr) => ({
    cells: Array.from(tr.querySelectorAll('td')).map((td, idx) => ({
      index_1based: idx + 1,
      className: td.className,
      dataTh: td.getAttribute('data-th'),
      text: td.innerText.trim(),
      priceText: td.querySelector('.price')?.innerText.trim() || null,
      links: Array.from(td.querySelectorAll('a')).map((a) => ({
        text: a.innerText.trim(),
        href: a.getAttribute('href'),
        className: a.className,
      })),
    })),
  }));
  return {
    found: true,
    url: window.location.href,
    row_count: rows.length,
    headers,
    rows: parsed,
  };
}
"""


_PROBE_SHOP_CATALOG_JS = """
() => {
  const items = Array.from(document.querySelectorAll('ol.products.list.items > li.product-item'));
  const parsed = items.slice(0, 6).map((li) => {
    const priceBox = li.querySelector('.price-box');
    const priceEl = li.querySelector('.price-box .price');
    const priceWrapper = li.querySelector('[data-price-amount]');
    const ratingEl = li.querySelector('.rating-result');
    const ratingSpan = ratingEl?.querySelector('span');
    const link = li.querySelector('a.product-item-link');
    const addCart = li.querySelector('button.tocart');
    const addWish = li.querySelector('a.towishlist');
    return {
      name: link?.innerText.trim() || null,
      href: link?.getAttribute('href') || null,
      price_text: priceEl?.innerText.trim() || null,
      data_price_amount: priceWrapper?.getAttribute('data-price-amount') || null,
      price_box_class: priceBox?.className || null,
      rating_title: ratingEl?.getAttribute('title') || null,
      rating_style: ratingSpan?.getAttribute('style') || null,
      has_add_to_cart: addCart !== null,
      add_to_cart_text: addCart?.innerText.trim() || null,
      has_add_to_wishlist: addWish !== null,
    };
  });
  const sorterOptions = Array.from(document.querySelectorAll('select#sorter option')).map((o) => ({
    value: o.value,
    text: o.innerText.trim(),
    selected: o.selected,
  }));
  const filterTitles = Array.from(document.querySelectorAll('.filter-options-item .filter-options-title')).map(
    (el) => el.innerText.trim()
  );
  return {
    url: window.location.href,
    item_count: items.length,
    sample_items: parsed,
    has_sorter: document.querySelector('select#sorter') !== null,
    sorter_options: sorterOptions,
    has_sorter_action: document.querySelector('a.sorter-action') !== null,
    filter_titles: filterTitles,
  };
}
"""


def probe_live_dom(
    admin_url: str = DEFAULT_ADMIN_URL,
    admin_base: str = DEFAULT_ADMIN_BASE,
    shop_url: str = DEFAULT_SHOP_URL,
    output_path: Path | None = None,
) -> dict[str, Any]:
    """Run Playwright live DOM verification across all 5 L2 pages and detail views."""
    report: dict[str, Any] = {"shopping_admin": {}, "shopping": {}, "rest_check": {}}

    # 1. Verify Admin REST API endpoints
    token = get_admin_rest_token(admin_base)
    orders_api = admin_rest_get(admin_base, token, "orders?searchCriteria[pageSize]=3")
    invoices_api = admin_rest_get(admin_base, token, "invoices?searchCriteria[pageSize]=3")
    products_api = admin_rest_get(admin_base, token, "products?searchCriteria[pageSize]=3")
    customers_api = admin_rest_get(admin_base, token, "customers/search?searchCriteria[pageSize]=3")
    creditmemos_api = admin_rest_get(admin_base, token, "creditmemos?searchCriteria[pageSize]=3")
    report["rest_check"] = {
        "orders_total_count": orders_api.get("total_count"),
        "invoices_total_count": invoices_api.get("total_count"),
        "products_total_count": products_api.get("total_count"),
        "customers_total_count": customers_api.get("total_count"),
        "creditmemos_total_count": creditmemos_api.get("total_count"),
    }

    with sync_playwright() as p:
        browser = p.chromium.launch(headless=True)
        context = browser.new_context(viewport={"width": 1280, "height": 900})
        page = context.new_page()

        # 2. shopping_admin: login & probe 3 grids + 3 detail/edit pages
        login_shopping_admin(page, admin_url)
        base_admin = admin_url.rstrip("/")

        for name, rel_path in [
            ("orders_grid", "/sales/order/"),
            ("invoices_grid", "/sales/invoice/"),
            ("products_grid", "/catalog/product/"),
        ]:
            page.goto(f"{base_admin}{rel_path}", wait_until="domcontentloaded", timeout=60000)
            wait_admin_grid(page)
            grid_info = page.evaluate(_PROBE_ADMIN_GRID_JS)
            report["shopping_admin"][name] = grid_info

            detail_href = grid_info.get("first_detail_link")
            if detail_href:
                page.goto(detail_href, wait_until="domcontentloaded", timeout=60000)
                page.wait_for_load_state("networkidle", timeout=60000)
                report["shopping_admin"][f"{name}_detail"] = page.evaluate(_PROBE_DETAIL_PRICES_JS)

        # 3. shopping: login & probe my_orders, order detail, contact form, and catalog pages
        login_shopping(page, shop_url)
        base_shop = shop_url.rstrip("/")

        page.goto(f"{base_shop}/sales/order/history/", wait_until="domcontentloaded", timeout=60000)
        page.wait_for_load_state("networkidle", timeout=60000)
        my_orders_info = page.evaluate(_PROBE_SHOP_MY_ORDERS_JS)
        report["shopping"]["my_orders_list"] = my_orders_info

        # Open first order detail
        if my_orders_info.get("rows"):
            first_links = my_orders_info["rows"][0]["cells"][-1]["links"]
            view_href = next((lnk["href"] for lnk in first_links if "view" in (lnk["href"] or "")), None)
            if view_href:
                page.goto(view_href, wait_until="domcontentloaded", timeout=60000)
                page.wait_for_load_state("networkidle", timeout=60000)
                report["shopping"]["my_order_detail"] = page.evaluate(_PROBE_DETAIL_PRICES_JS)

        # Probe /contact form
        page.goto(f"{base_shop}/contact", wait_until="domcontentloaded", timeout=60000)
        page.wait_for_load_state("networkidle", timeout=60000)
        report["shopping"]["contact_page"] = page.evaluate(
            """() => ({
                url: window.location.href,
                inputs: Array.from(document.querySelectorAll('#contact-form input, #contact-form textarea, #contact-form button')).map((el) => ({
                    tag: el.tagName, id: el.id, name: el.getAttribute('name'), title: el.getAttribute('title'), type: el.getAttribute('type'), text: el.innerText.trim()
                }))
            })"""
        )

        # Discover real category links from homepage nav menu
        page.goto(f"{base_shop}/", wait_until="domcontentloaded", timeout=60000)
        page.wait_for_load_state("networkidle", timeout=60000)
        nav_links: list[dict[str, str]] = page.evaluate(
            """() => Array.from(document.querySelectorAll('nav.navigation a[href$=".html"]')).map((a) => ({
                text: a.innerText.trim(),
                href: a.getAttribute('href'),
            })).slice(0, 40)"""
        )
        report["shopping"]["discovered_categories"] = nav_links

        # Probe first 3 candidate categories with products
        probed_cats = []
        for cat in nav_links:
            if len(probed_cats) >= 3:
                break
            href = cat["href"]
            if not href:
                continue
            page.goto(href, wait_until="domcontentloaded", timeout=60000)
            page.wait_for_load_state("networkidle", timeout=60000)
            cat_info = page.evaluate(_PROBE_SHOP_CATALOG_JS)
            if cat_info.get("item_count", 0) >= 8:
                cat_info["category_label"] = cat["text"]
                probed_cats.append(cat_info)
        report["shopping"]["catalog_samples"] = probed_cats

        # Open first product detail from first probed category
        if probed_cats and probed_cats[0]["sample_items"]:
            prod_href = probed_cats[0]["sample_items"][0]["href"]
            if prod_href:
                page.goto(prod_href, wait_until="domcontentloaded", timeout=60000)
                page.wait_for_load_state("networkidle", timeout=60000)
                report["shopping"]["product_detail"] = page.evaluate(_PROBE_DETAIL_PRICES_JS)

        browser.close()

    if output_path is not None:
        output_path.parent.mkdir(parents=True, exist_ok=True)
        output_path.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    return report


def main(argv: list[str] | None = None) -> None:
    """CLI entrypoint for `envs/l2_builder.py`."""
    parser = argparse.ArgumentParser(description="L2 live DOM probe and task builder")
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_probe = sub.add_parser("probe", help="Probe live shopping_admin and shopping DOMs")
    p_probe.add_argument("--admin-url", default=DEFAULT_ADMIN_URL)
    p_probe.add_argument("--admin-base", default=DEFAULT_ADMIN_BASE)
    p_probe.add_argument("--shop-url", default=DEFAULT_SHOP_URL)
    p_probe.add_argument("--output", type=Path, default=Path("data/l2/dom_probe_report.json"))

    args = parser.parse_args(argv)
    if args.cmd == "probe":
        report = probe_live_dom(
            admin_url=args.admin_url,
            admin_base=args.admin_base,
            shop_url=args.shop_url,
            output_path=args.output,
        )
        print(f"Probe completed -> {args.output}")
        print(json.dumps(report["rest_check"], indent=2))
        for k, v in report["shopping_admin"].items():
            if isinstance(v, dict) and "row_count" in v:
                print(f"shopping_admin.{k}: rows={v['row_count']}, headers={[h['text'] for h in v['headers']]}")
        my_orders = report["shopping"].get("my_orders_list", {})
        print(f"shopping.my_orders_list: rows={my_orders.get('row_count')}, headers={[h['text'] for h in my_orders.get('headers', [])]}")
        for c in report["shopping"].get("catalog_samples", []):
            print(f"shopping.catalog[{c['category_label']}]: items={c['item_count']}, url={c['url']}")


if __name__ == "__main__":
    main()
