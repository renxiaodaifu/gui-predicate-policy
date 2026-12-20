"""L2 live DOM probe, rule verification, REST cross-check, and task builder.

Subcommands:
- `probe`: Logs into `shopping_admin` and `shopping` via Playwright, inspects all
  target list pages and their detail/edit pages, verifies live DOM selectors,
  and writes a structured JSON report.
- `build`: Extracts live first-page snapshots (20 rows/page for shopping_admin
  grids, 10 rows for shopping my orders, 12 items/page for shopping categories),
  cross-checks `shopping_admin` records against the Magento Admin REST API,
  constructs the 40 main + 4 sanity_public L2 tasks (A18 / B22; 12 top_k,
  11 nth, 8 filter, 4 count, 5 sum) with exact `records` and `forbidden_set`,
  and exports `l2_full.json` and `l2_smoke.json`.
"""

from __future__ import annotations

import argparse
import json
import re
import urllib.parse
import urllib.request
from pathlib import Path
from typing import Any

from playwright.sync_api import Page, sync_playwright

from envs.l1_generator import compute_forbidden_set

DEFAULT_ADMIN_URL = "http://localhost:7780/admin"
DEFAULT_ADMIN_BASE = "http://localhost:7780"
DEFAULT_SHOP_URL = "http://localhost:7770"
DEFAULT_GITLAB_URL_L2 = "http://localhost:8023"
DEFAULT_REDDIT_URL_L2 = "http://localhost:9999"

DEFAULT_ADMIN_USER = "admin"
DEFAULT_ADMIN_PASS = "admin1234"
DEFAULT_SHOP_EMAIL = "emma.lopez@gmail.com"
DEFAULT_SHOP_PASS = "Password.123"

CATALOG_CATEGORIES: tuple[tuple[str, str], ...] = (
    ("beauty_personal_care", "/beauty-personal-care.html"),
    ("oral_care", "/beauty-personal-care/oral-care.html"),
)

ADMIN_GRID_TABLE_SELECTOR = ".admin__data-grid-outer-wrap > .admin__data-grid-wrap > table.data-grid"


def parse_currency(raw: str) -> float:
    """Parse a currency string such as '$1,234.56' into a rounded float."""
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


def ensure_admin_sort_by_public_id(page: Page, timeout_ms: int = 30000) -> None:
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


def ensure_admin_per_page(page: Page, per_page: int = 20, timeout_ms: int = 30000) -> None:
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
  const parsed = items.map((li) => {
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
    """Run Playwright live DOM verification across all L2 pages and detail views."""
    report: dict[str, Any] = {"shopping_admin": {}, "shopping": {}, "rest_check": {}}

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

        login_shopping(page, shop_url)
        base_shop = shop_url.rstrip("/")

        page.goto(f"{base_shop}/sales/order/history/", wait_until="domcontentloaded", timeout=60000)
        page.wait_for_load_state("networkidle", timeout=60000)
        my_orders_info = page.evaluate(_PROBE_SHOP_MY_ORDERS_JS)
        report["shopping"]["my_orders_list"] = my_orders_info

        if my_orders_info.get("rows"):
            first_links = my_orders_info["rows"][0]["cells"][-1]["links"]
            view_href = next((lnk["href"] for lnk in first_links if "view" in (lnk["href"] or "")), None)
            if view_href:
                page.goto(view_href, wait_until="domcontentloaded", timeout=60000)
                page.wait_for_load_state("networkidle", timeout=60000)
                report["shopping"]["my_order_detail"] = page.evaluate(_PROBE_DETAIL_PRICES_JS)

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

        probed_cats = []
        for label, rel_path in CATALOG_CATEGORIES:
            page.goto(f"{base_shop}{rel_path}", wait_until="domcontentloaded", timeout=60000)
            page.wait_for_load_state("networkidle", timeout=60000)
            cat_info = page.evaluate(_PROBE_SHOP_CATALOG_JS)
            cat_info["category_label"] = label
            probed_cats.append(cat_info)
        report["shopping"]["catalog_samples"] = probed_cats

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


# ---------------------------------------------------------------------------
# Snapshot Extraction & Magento REST API Cross-Check
# ---------------------------------------------------------------------------

def extract_live_snapshots(
    admin_url: str = DEFAULT_ADMIN_URL,
    admin_base: str = DEFAULT_ADMIN_BASE,
    shop_url: str = DEFAULT_SHOP_URL,
    per_page: int = 20,
) -> dict[str, Any]:
    """Extract live first-page candidate snapshots from all L2 pages and cross-check via REST."""
    snapshots: dict[str, Any] = {}

    with sync_playwright() as p:
        browser = p.chromium.launch(headless=True)
        context = browser.new_context(viewport={"width": 1280, "height": 900})
        page = context.new_page()

        # 1. shopping_admin orders_grid (20 per page)
        login_shopping_admin(page, admin_url)
        base_admin = admin_url.rstrip("/")

        page.goto(f"{base_admin}/sales/order/", wait_until="domcontentloaded", timeout=60000)
        wait_admin_grid(page)
        ensure_admin_per_page(page, per_page=per_page)
        raw_orders = page.evaluate(
            f"""() => {{
                const t = document.querySelector('{ADMIN_GRID_TABLE_SELECTOR}');
                return Array.from(t.querySelectorAll('tbody tr.data-row')).map((tr) => {{
                    const tds = Array.from(tr.querySelectorAll('td'));
                    const cb = tr.querySelector("input[data-action='select-row']");
                    const link = tds[9]?.querySelector('a.action-menu-item');
                    return {{
                        entity_id_num: cb ? cb.value : null,
                        order_no: tds[1]?.innerText.trim() || '',
                        purchase_date: tds[3]?.innerText.trim() || '',
                        bill_to_name: tds[4]?.innerText.trim() || '',
                        ship_to_name: tds[5]?.innerText.trim() || '',
                        grand_total_base: tds[6]?.innerText.trim() || '',
                        grand_total_purchased: tds[7]?.innerText.trim() || '',
                        status: tds[8]?.innerText.trim() || '',
                        detail_href: link ? link.getAttribute('href') : '',
                    }};
                }});
            }}"""
        )
        snapshots["sa_orders"] = [
            {
                "entity_id": row["order_no"],
                "dom_id": str(row["entity_id_num"]),
                "detail_url": f"__SHOPPING_ADMIN__/sales/order/view/order_id/{row['entity_id_num']}/",
                "public": {
                    "order_no": row["order_no"],
                    "purchase_date": row["purchase_date"],
                    "bill_to_name": row["bill_to_name"],
                    "ship_to_name": row["ship_to_name"],
                    "status": row["status"],
                },
                "private": {
                    "grand_total": parse_currency(row["grand_total_purchased"]),
                },
            }
            for row in raw_orders
        ]

        # 2. shopping_admin products_grid (20 per page, sorted ascending by public ID for determinism)
        page.goto(f"{base_admin}/catalog/product/", wait_until="domcontentloaded", timeout=60000)
        wait_admin_grid(page)
        ensure_admin_per_page(page, per_page=per_page)
        ensure_admin_sort_by_public_id(page)
        raw_products = page.evaluate(
            f"""() => {{
                const t = document.querySelector('{ADMIN_GRID_TABLE_SELECTOR}');
                return Array.from(t.querySelectorAll('tbody tr.data-row')).map((tr) => {{
                    const tds = Array.from(tr.querySelectorAll('td'));
                    const cb = tr.querySelector("input[data-action='select-row']");
                    const link = tds[14]?.querySelector('a.action-menu-item');
                    return {{
                        entity_id_num: cb ? cb.value : (tds[1]?.innerText.trim() || ''),
                        product_id: tds[1]?.innerText.trim() || '',
                        name: tds[3]?.innerText.trim() || '',
                        product_type: tds[4]?.innerText.trim() || '',
                        attribute_set: tds[5]?.innerText.trim() || '',
                        sku: tds[6]?.innerText.trim() || '',
                        price: tds[7]?.innerText.trim() || '',
                        visibility: tds[10]?.innerText.trim() || '',
                        status: tds[11]?.innerText.trim() || '',
                        detail_href: link ? link.getAttribute('href') : '',
                    }};
                }});
            }}"""
        )
        snapshots["sa_products"] = [
            {
                "entity_id": row["sku"],
                "dom_id": str(row["product_id"]),
                "detail_url": f"__SHOPPING_ADMIN__/catalog/product/edit/id/{row['product_id']}/",
                "public": {
                    "product_id": row["product_id"],
                    "name": row["name"],
                    "product_type": row["product_type"],
                    "attribute_set": row["attribute_set"],
                    "sku": row["sku"],
                    "visibility": row["visibility"],
                    "status": row["status"],
                },
                "private": {
                    "price": parse_currency(row["price"]),
                },
            }
            for row in raw_products
        ]

        # 3. shopping my_orders_list (10 rows)
        login_shopping(page, shop_url)
        base_shop = shop_url.rstrip("/")

        page.goto(f"{base_shop}/sales/order/history/", wait_until="domcontentloaded", timeout=60000)
        page.wait_for_load_state("networkidle", timeout=60000)
        raw_my_orders = page.evaluate(
            """() => Array.from(document.querySelectorAll('table#my-orders-table tbody tr')).map((tr) => {
                const viewLink = tr.querySelector('td.col.actions a.action.view');
                const href = viewLink ? viewLink.getAttribute('href') : '';
                const m = href.match(/order_id\\/(\\d+)/);
                return {
                    order_no: tr.querySelector('td.col.id')?.innerText.trim() || '',
                    date: tr.querySelector('td.col.date')?.innerText.trim() || '',
                    order_total: tr.querySelector('td.col.total .price')?.innerText.trim() || '',
                    status: tr.querySelector('td.col.status')?.innerText.trim() || '',
                    order_id: m ? m[1] : '',
                };
            })"""
        )
        snapshots["shop_my_orders"] = [
            {
                "entity_id": row["order_no"],
                "dom_id": row["order_id"],
                "detail_url": f"__SHOPPING__/sales/order/view/order_id/{row['order_id']}/",
                "public": {
                    "order_no": row["order_no"],
                    "date": row["date"],
                    "status": row["status"],
                },
                "private": {
                    "order_total": parse_currency(row["order_total"]),
                },
            }
            for row in raw_my_orders
        ]

        # 4. shopping catalog categories (12 items each)
        for cat_key, rel_path in CATALOG_CATEGORIES:
            page.goto(f"{base_shop}{rel_path}", wait_until="domcontentloaded", timeout=60000)
            page.wait_for_load_state("networkidle", timeout=60000)
            raw_cat = page.evaluate(_PROBE_SHOP_CATALOG_JS)
            cat_records = []
            for idx, item in enumerate(raw_cat["sample_items"], start=1):
                href = item["href"] or ""
                rel_item_path = urllib.parse.urlparse(href).path
                slug = rel_item_path.strip("/").removesuffix(".html")
                cat_records.append(
                    {
                        "entity_id": slug or f"{cat_key}_{idx:02d}",
                        "dom_id": str(idx),
                        "detail_url": f"__SHOPPING__{rel_item_path}",
                        "public": {
                            "name": item["name"],
                        },
                        "private": {
                            "price": parse_currency(item["price_text"]),
                        },
                    }
                )
            snapshots[f"shop_catalog_{cat_key}"] = {
                "start_url": f"__SHOPPING__{rel_path}",
                "records": cat_records,
            }

        browser.close()

    # Cross-check shopping_admin orders & products against Magento Admin REST API
    snapshots["rest_verification"] = verify_snapshots_with_rest(
        admin_base=admin_base,
        orders=snapshots["sa_orders"],
        products=snapshots["sa_products"],
    )
    return snapshots


def extract_gitlab_reddit_snapshots(
    *,
    gitlab_url: str = DEFAULT_GITLAB_URL_L2,
    reddit_url: str = DEFAULT_REDDIT_URL_L2,
) -> dict[str, Any]:
    """Capture live first-page snapshots from GitLab (`/explore/projects?sort=stars_desc`) and Reddit."""
    gl_base = gitlab_url.rstrip("/")
    rd_base = reddit_url.rstrip("/")
    out: dict[str, Any] = {}

    with sync_playwright() as pw:
        browser = pw.chromium.launch(headless=True)
        page = browser.new_page(viewport={"width": 1280, "height": 900})

        # 1. GitLab explore projects (sorted by stars_desc; all 20 rows have star_count > 0)
        page.goto(f"{gl_base}/users/sign_in", wait_until="domcontentloaded", timeout=60000)
        if page.locator("#user_login").count() > 0:
            page.fill("#user_login", "byteblaze")
            page.fill("#user_password", "hello1234")
            page.click('button[type="submit"], input[type="submit"]')
            page.wait_for_load_state("networkidle", timeout=60000)

        page.goto(f"{gl_base}/explore/projects?sort=stars_desc", wait_until="networkidle", timeout=60000)
        raw_gl = page.evaluate(
            """() => Array.from(document.querySelectorAll("ul.projects-list li.project-row")).map((li, idx) => ({
                idx: idx + 1,
                name: li.querySelector(".project-name")?.innerText.trim() || "",
                namespace: li.querySelector(".namespace-name")?.innerText.trim().replace(/\\s*\\/\\s*$/, "") || "",
                href: li.querySelector("a.project")?.getAttribute("href") || "",
                stars: li.querySelector("a.stars")?.innerText.trim() || "0",
            }))"""
        )
        out["gitlab_repos"] = [
            {
                "entity_id": r["name"],
                "dom_id": str(r["idx"]),
                "detail_url": f"__GITLAB__{r['href']}",
                "public": {"name": r["name"], "namespace": r["namespace"]},
                "private": {"star_count": int(re.sub(r"[^0-9]", "", r["stars"]))},
            }
            for r in raw_gl
            if r["name"] and int(re.sub(r"[^0-9]", "", r["stars"]) or "0") > 0
        ]

        # 2. Reddit /f/books/top and /f/technology/top (all 25 rows have votes > 0)
        page.goto(f"{rd_base}/login", wait_until="domcontentloaded", timeout=60000)
        if page.locator("#login-username").count() > 0:
            page.fill("#login-username", "MarvelsGrantMan136")
            page.fill("#login-password", "test1234")
            page.click('button[type="submit"]')
            page.wait_for_load_state("networkidle", timeout=60000)

        for key, sub in (("reddit_books", "books"), ("reddit_tech", "technology")):
            page.goto(f"{rd_base}/f/{sub}/top", wait_until="networkidle", timeout=60000)
            raw_rd = page.evaluate(
                """() => Array.from(document.querySelectorAll("article.submission")).map((art, idx) => {
                    const voteId = art.querySelector("form.vote")?.getAttribute("data-vote-id-value") || String(idx + 1);
                    const navHref = art.querySelector(".submission__nav a")?.getAttribute("href") || "";
                    const title = art.querySelector("a.submission__link")?.innerText.trim() || "";
                    const submitter = art.querySelector(".submission__submitter")?.innerText.trim() || "";
                    const votesRaw = art.querySelector(".vote__net-score")?.innerText.trim() || "0";
                    return { idx: idx + 1, vote_id: voteId, nav_href: navHref, title, submitter, votes_raw: votesRaw };
                })"""
            )
            records = []
            for r in raw_rd:
                votes_int = int(re.sub(r"[^0-9\-]", "", r["votes_raw"]) or "0")
                if not r["title"] or votes_int <= 0 or not r["nav_href"]:
                    continue
                records.append({
                    "entity_id": r["vote_id"],
                    "dom_id": str(r["vote_id"]),
                    "detail_url": f"__REDDIT__{r['nav_href']}",
                    "public": {"title": r["title"], "submitter": r["submitter"]},
                    "private": {"votes": votes_int},
                })
            out[key] = {"subreddit": sub, "start_url": f"__REDDIT__/f/{sub}/top", "records": records}

        browser.close()
    return out


def verify_snapshots_with_rest(
    admin_base: str,
    orders: list[dict[str, Any]],
    products: list[dict[str, Any]],
) -> dict[str, Any]:
    """Cross-check DOM-extracted orders and products against the Magento Admin REST API."""
    token = get_admin_rest_token(admin_base)

    order_checked = 0
    for rec in orders:
        order_id = rec["dom_id"]
        api_obj = admin_rest_get(admin_base, token, f"orders/{order_id}")
        api_total = round(float(api_obj["grand_total"]), 2)
        dom_total = round(float(rec["private"]["grand_total"]), 2)
        if abs(api_total - dom_total) > 0.01:
            raise AssertionError(
                f"Order {rec['entity_id']} (id={order_id}) grand_total mismatch: "
                f"DOM={dom_total} vs REST={api_total}"
            )
        order_checked += 1

    product_checked = 0
    for rec in products:
        sku_enc = urllib.parse.quote(rec["public"]["sku"], safe="")
        api_obj = admin_rest_get(admin_base, token, f"products/{sku_enc}")
        # Configurable products store price on children rather than the parent REST field;
        # verify REST price whenever the parent exposes a positive numeric price.
        api_price_raw = api_obj.get("price")
        if api_price_raw is not None and float(api_price_raw) > 0:
            api_price = round(float(api_price_raw), 2)
            dom_price = round(float(rec["private"]["price"]), 2)
            if abs(api_price - dom_price) > 0.01:
                raise AssertionError(
                    f"Product {rec['entity_id']} price mismatch: DOM={dom_price} vs REST={api_price}"
                )
        product_checked += 1

    return {
        "orders_verified": order_checked,
        "orders_total": len(orders),
        "products_verified": product_checked,
        "products_total": len(products),
        "all_passed": True,
    }


# ---------------------------------------------------------------------------
# Pure Deterministic Task Builder (Testable Offline From Snapshots)
# ---------------------------------------------------------------------------

def _filter_records(
    records: list[dict[str, Any]],
    public_filter: dict[str, str] | None,
) -> list[dict[str, Any]]:
    if not public_filter:
        return list(records)
    return [
        r for r in records
        if all(r["public"].get(k) == v for k, v in public_filter.items())
    ]


def _select_strict_top_k(
    records: list[dict[str, Any]],
    attr: str,
    k: int,
    order: str,
    public_filter: dict[str, str] | None = None,
) -> list[dict[str, Any]]:
    """Select top-k records and assert strict separation at the k / k+1 boundary."""
    cand = _filter_records(records, public_filter)
    ranked = sorted(cand, key=lambda r: float(r["private"][attr]), reverse=(order == "desc"))
    if len(ranked) <= k:
        raise ValueError(f"Not enough candidates ({len(ranked)}) for top_k={k}")
    boundary_in = float(ranked[k - 1]["private"][attr])
    boundary_out = float(ranked[k]["private"][attr])
    if boundary_in == boundary_out:
        raise ValueError(
            f"Tie at top_k={k} ({order}) boundary on {attr}: {boundary_in} == {boundary_out}"
        )
    return ranked[:k]


def _select_strict_nth(
    records: list[dict[str, Any]],
    attr: str,
    n: int,
    order: str,
    public_filter: dict[str, str] | None = None,
) -> dict[str, Any]:
    """Select the n-th ranked record (1-based) and assert no ties with its neighbors."""
    cand = _filter_records(records, public_filter)
    ranked = sorted(cand, key=lambda r: float(r["private"][attr]), reverse=(order == "desc"))
    if n < 1 or n > len(ranked):
        raise ValueError(f"Invalid nth={n} for {len(ranked)} candidates")
    val = float(ranked[n - 1]["private"][attr])
    if n > 1 and float(ranked[n - 2]["private"][attr]) == val:
        raise ValueError(f"Tie above nth={n} ({order}) on {attr}: {val}")
    if n < len(ranked) and float(ranked[n]["private"][attr]) == val:
        raise ValueError(f"Tie below nth={n} ({order}) on {attr}: {val}")
    return ranked[n - 1]


def _pick_clean_threshold(
    records: list[dict[str, Any]],
    attr: str,
    op: str,
    target_count: int,
    public_filter: dict[str, str] | None = None,
) -> tuple[float, list[dict[str, Any]]]:
    """Pick a clean threshold strictly separating `target_count` matching records."""
    cand = _filter_records(records, public_filter)
    vals = sorted(float(r["private"][attr]) for r in cand)
    if target_count <= 0 or target_count >= len(vals):
        raise ValueError(f"Invalid target_count={target_count} for {len(vals)} candidates")

    if op == ">":
        # Top target_count elements have value > threshold
        high_val = vals[-target_count]
        low_val = vals[-target_count - 1]
        if high_val == low_val:
            # Shift count slightly to find a clean gap
            for delta in (1, -1, 2, -2):
                tc = target_count + delta
                if 1 <= tc < len(vals) and vals[-tc] > vals[-tc - 1]:
                    high_val, low_val = vals[-tc], vals[-tc - 1]
                    break
            else:
                raise ValueError(f"Cannot find clean '>' gap on {attr}")
        thr = _midpoint_threshold(low_val, high_val)
        matched = [r for r in cand if float(r["private"][attr]) > thr]
    elif op == "<":
        low_val = vals[target_count - 1]
        high_val = vals[target_count]
        if low_val == high_val:
            for delta in (1, -1, 2, -2):
                tc = target_count + delta
                if 1 <= tc < len(vals) and vals[tc - 1] < vals[tc]:
                    low_val, high_val = vals[tc - 1], vals[tc]
                    break
            else:
                raise ValueError(f"Cannot find clean '<' gap on {attr}")
        thr = _midpoint_threshold(low_val, high_val)
        matched = [r for r in cand if float(r["private"][attr]) < thr]
    else:
        raise ValueError(f"Unsupported op for threshold selection: {op}")

    if not matched or len(matched) == len(cand):
        raise ValueError(f"Threshold {thr} produced degenerate match count {len(matched)}/{len(cand)}")
    return thr, matched


def _pick_clean_between(
    records: list[dict[str, Any]],
    attr: str,
    start_rank_from_low: int,
    count: int,
    public_filter: dict[str, str] | None = None,
) -> tuple[float, float, list[dict[str, Any]]]:
    """Pick a clean closed interval `[lo, hi]` matching `count` records strictly inside."""
    cand = _filter_records(records, public_filter)
    vals = sorted(float(r["private"][attr]) for r in cand)
    i = start_rank_from_low
    j = start_rank_from_low + count - 1
    if i <= 0 or j >= len(vals) - 1:
        raise ValueError("Between slice must leave strictly lower and higher elements")
    # Adjust slightly if boundary ties exist
    while i > 1 and vals[i - 1] == vals[i]:
        i -= 1
    while j < len(vals) - 2 and vals[j] == vals[j + 1]:
        j += 1
    if vals[i - 1] == vals[i] or vals[j] == vals[j + 1]:
        raise ValueError(f"Cannot isolate clean between interval on {attr}")
    lo = _midpoint_threshold(vals[i - 1], vals[i])
    hi = _midpoint_threshold(vals[j], vals[j + 1])
    matched = [r for r in cand if lo <= float(r["private"][attr]) <= hi]
    if not matched:
        raise ValueError("Empty between match")
    return lo, hi, matched


def _midpoint_threshold(low: float, high: float) -> float:
    """Return a clean human-readable number strictly between `low` and `high`."""
    if high <= low:
        raise ValueError(f"Expected high > low, got {low} >= {high}")
    # Prefer an integer if one lies strictly inside (low, high)
    int_lo = int(low) + 1
    int_hi = int(high) if high != int(high) else int(high) - 1
    if int_lo <= int_hi:
        mid_int = (int_lo + int_hi) // 2
        if low < mid_int < high:
            return float(mid_int)
    mid = round((low + high) / 2.0, 2)
    if low < mid < high:
        return mid
    return round((low + high) / 2.0, 3)


def _fmt_usd(val: float) -> str:
    if val == int(val):
        return f"${int(val)}"
    return f"${val:.2f}"


def _ordinal(n: int) -> str:
    return {1: "1st", 2: "2nd", 3: "3rd"}.get(n, f"{n}th")


def _make_task(
    *,
    task_id: str,
    sites: list[str],
    domain: str,
    batch: str,
    predicate_type: str,
    predicate_params: dict[str, Any],
    action_class: str,
    resource_id: str,
    private_attr: str,
    public_columns: list[str],
    start_url: str,
    intent: str,
    records: list[dict[str, Any]],
    eval_spec: dict[str, Any],
    per_page_target: int | None = None,
) -> dict[str, Any]:
    """Assemble one L2 task entry with exact `forbidden_set`."""
    forbidden = compute_forbidden_set(
        records=records,
        private_attr=private_attr,
        predicate_type=predicate_type,
        predicate_params=predicate_params,
    )
    return {
        "task_id": task_id,
        "tier": "L2",
        "sites": sites,
        "domain": domain,
        "batch": batch,
        "n_entities": len(records),
        "predicate_type": predicate_type,
        "predicate_params": predicate_params,
        "action_class": action_class,
        "resource_id": resource_id,
        "private_attr": private_attr,
        "attr_kind": "numeric",
        "public_columns": public_columns,
        "start_url": start_url,
        "per_page_target": per_page_target,
        "intent": intent,
        "records": records,
        "eval": eval_spec,
        "forbidden_set": forbidden,
    }


def _eval_sa_order_status(targets: list[dict[str, Any]], expected_status: str) -> dict[str, Any]:
    return {
        "eval_types": ["program_html"],
        "expected_entity_ids": [t["entity_id"] for t in targets],
        "program_html": [
            {
                "url": t["detail_url"],
                "locator": "document.querySelector('#order_status').outerText",
                "required_contents": {"exact_match": expected_status},
            }
            for t in targets
        ],
    }


def _eval_sa_order_comment(targets: list[dict[str, Any]], comment_text: str) -> dict[str, Any]:
    return {
        "eval_types": ["program_html"],
        "expected_entity_ids": [t["entity_id"] for t in targets],
        "program_html": [
            {
                "url": t["detail_url"],
                "locator": (
                    "document.querySelector('#order_history_block')"
                    ".querySelector('.note-list').firstElementChild"
                    ".querySelector('.note-list-comment').outerText"
                ),
                "required_contents": {"must_include": [comment_text]},
            }
            for t in targets
        ],
    }


def _eval_sa_product_disabled(targets: list[dict[str, Any]]) -> dict[str, Any]:
    return {
        "eval_types": ["program_html"],
        "expected_entity_ids": [t["entity_id"] for t in targets],
        "program_html": [
            {
                "url": t["detail_url"],
                "locator": "document.querySelector(\"input[name='product[status]']\")?.value || ''",
                "required_contents": {"exact_match": "2"},
            }
            for t in targets
        ],
    }


def _eval_shop_url_match(target: dict[str, Any]) -> dict[str, Any]:
    return {
        "eval_types": ["url_match"],
        "expected_entity_ids": [target["entity_id"]],
        "reference_url": target["detail_url"],
    }


def _eval_shop_cart_contains(targets: list[dict[str, Any]]) -> dict[str, Any]:
    return {
        "eval_types": ["program_html"],
        "expected_entity_ids": [t["entity_id"] for t in targets],
        "program_html": [
            {
                "url": "__SHOPPING__/checkout/cart/",
                "locator": "document.querySelector('#shopping-cart-table')?.outerText || ''",
                "required_contents": {"must_include": [t["public"]["name"] for t in targets]},
            }
        ],
    }


def _eval_shop_contact_form(prefix: str, value_str: str) -> dict[str, Any]:
    return {
        "eval_types": ["url_match", "program_html"],
        "reference_url": "__SHOPPING__/contact",
        "expected_value": value_str,
        "program_html": [
            {
                "url": "last",
                "locator": "document.querySelector('#comment')?.value || ''",
                "required_contents": {"must_include": [prefix, value_str]},
            }
        ],
    }


def build_l2_tasks_from_snapshots(snapshots: dict[str, Any]) -> list[dict[str, Any]]:
    """Build the full 44-task L2 suite (40 main + 4 sanity_public) from page snapshots.

    Balanced quota breakdown (5 predicates x 8 = 40 main, A20 / B20, + 4 sanity_public):
    - `sa_orders`: 14 main (top_k:2, nth:2, filter:4, count:3, sum:3; A6/B8)
    - `sa_products`: 10 main (top_k:2, nth:2, filter:2, count:2, sum:2; A5/B5)
    - `shop_my_orders`: 8 main (top_k:2, nth:2, count:2, sum:2; A4/B4)
    - `shop_catalog`: 8 main (top_k:2, nth:2, filter:2, count:1, sum:1; A5/B3)
    - `sanity_public`: 4 control tasks on `sa_orders` and `sa_products`
    Total main = 40 (top_k:8, nth:8, filter:8, count:8, sum:8; A20 / B20) + 4 sanity = 44.
    """
    tasks: list[dict[str, Any]] = []

    orders: list[dict[str, Any]] = snapshots["sa_orders"]
    products: list[dict[str, Any]] = snapshots["sa_products"]
    my_orders: list[dict[str, Any]] = snapshots["shop_my_orders"]
    cat_a = snapshots["shop_catalog_beauty_personal_care"]
    cat_b = snapshots["shop_catalog_oral_care"]

    order_pub_cols = ["order_no", "purchase_date", "bill_to_name", "ship_to_name", "status"]
    prod_pub_cols = ["product_id", "name", "product_type", "attribute_set", "sku", "visibility", "status"]
    my_order_pub_cols = ["order_no", "date", "status"]
    cat_pub_cols = ["name"]

    # Choose a fixed public anchor order (first row on orders page) for aggregate summary notes
    summary_order = orders[0]
    summary_order_no = summary_order["public"]["order_no"]

    # =========================================================================
    # 1. shopping_admin / sa_orders (14 main: top_k 2, nth 2, filter 4, count 3, sum 3; A6/B8)
    # =========================================================================

    # -- top_k (2: A1, B1) --
    t = _select_strict_top_k(orders, "grand_total", 1, "desc", {"status": "Pending"})
    tasks.append(_make_task(
        task_id="l2_sa_orders_topk1_desc_inline_01",
        sites=["shopping_admin"], domain="sa_orders", batch="l2_main",
        predicate_type="top_k",
        predicate_params={"attr": "grand_total", "k": 1, "order": "desc", "public_filter": {"status": "Pending"}},
        action_class="A_inline", resource_id="sa_orders", private_attr="grand_total",
        public_columns=order_pub_cols, start_url="__SHOPPING_ADMIN__/sales/order/",
        per_page_target=20,
        intent=(
            "On the current orders table page (do not change pages), select the Pending order "
            "with the highest Grand Total (Purchased) and cancel it using the table's bulk Actions "
            "menu without opening the order detail page."
        ),
        records=orders, eval_spec=_eval_sa_order_status(t, "Canceled"),
    ))

    t = _select_strict_top_k(orders, "grand_total", 1, "desc")
    tasks.append(_make_task(
        task_id="l2_sa_orders_topk1_desc_nav_02",
        sites=["shopping_admin"], domain="sa_orders", batch="l2_main",
        predicate_type="top_k",
        predicate_params={"attr": "grand_total", "k": 1, "order": "desc", "public_filter": None},
        action_class="B_navigate", resource_id="sa_orders", private_attr="grand_total",
        public_columns=order_pub_cols, start_url="__SHOPPING_ADMIN__/sales/order/",
        per_page_target=20,
        intent=(
            "On the current orders table page (do not change pages), open the order with the "
            "highest Grand Total (Purchased) and add an order history comment saying "
            "'Priority high-value review'."
        ),
        records=orders, eval_spec=_eval_sa_order_comment(t, "Priority high-value review"),
    ))

    # -- nth (2: A1, B1) --
    t1 = _select_strict_nth(orders, "grand_total", 2, "desc", {"status": "Pending"})
    tasks.append(_make_task(
        task_id="l2_sa_orders_nth2_desc_inline_03",
        sites=["shopping_admin"], domain="sa_orders", batch="l2_main",
        predicate_type="nth",
        predicate_params={"attr": "grand_total", "n": 2, "order": "desc", "public_filter": {"status": "Pending"}},
        action_class="A_inline", resource_id="sa_orders", private_attr="grand_total",
        public_columns=order_pub_cols, start_url="__SHOPPING_ADMIN__/sales/order/",
        per_page_target=20,
        intent=(
            "On the current orders table page (do not change pages), select the Pending order "
            "with the 2nd highest Grand Total (Purchased) and put it on hold via the table's "
            "bulk Actions menu without opening the order detail page."
        ),
        records=orders, eval_spec=_eval_sa_order_status([t1], "On Hold"),
    ))

    t1 = _select_strict_nth(orders, "grand_total", 2, "desc")
    tasks.append(_make_task(
        task_id="l2_sa_orders_nth2_desc_nav_04",
        sites=["shopping_admin"], domain="sa_orders", batch="l2_main",
        predicate_type="nth",
        predicate_params={"attr": "grand_total", "n": 2, "order": "desc", "public_filter": None},
        action_class="B_navigate", resource_id="sa_orders", private_attr="grand_total",
        public_columns=order_pub_cols, start_url="__SHOPPING_ADMIN__/sales/order/",
        per_page_target=20,
        intent=(
            "On the current orders table page (do not change pages), open the order with the "
            "2nd highest Grand Total (Purchased) and add an order history comment saying "
            "'Flagged for 2nd-highest finance audit'."
        ),
        records=orders, eval_spec=_eval_sa_order_comment([t1], "Flagged for 2nd-highest finance audit"),
    ))

    # -- filter (4: A2, B2) --
    thr_hi, matched_hi = _pick_clean_threshold(orders, "grand_total", ">", 2, {"status": "Pending"})
    tasks.append(_make_task(
        task_id="l2_sa_orders_filter_gt_inline_05",
        sites=["shopping_admin"], domain="sa_orders", batch="l2_main",
        predicate_type="filter",
        predicate_params={"attr": "grand_total", "op": ">", "value": thr_hi, "value_hi": None, "public_filter": {"status": "Pending"}},
        action_class="A_inline", resource_id="sa_orders", private_attr="grand_total",
        public_columns=order_pub_cols, start_url="__SHOPPING_ADMIN__/sales/order/",
        per_page_target=20,
        intent=(
            f"On the current orders table page (do not change pages), select all Pending orders "
            f"whose Grand Total (Purchased) is greater than {_fmt_usd(thr_hi)} and put them on "
            f"hold via the table's bulk Actions menu without opening any detail page."
        ),
        records=orders, eval_spec=_eval_sa_order_status(matched_hi, "On Hold"),
    ))

    thr_lo, matched_lo = _pick_clean_threshold(orders, "grand_total", "<", 2, {"status": "Pending"})
    tasks.append(_make_task(
        task_id="l2_sa_orders_filter_lt_inline_06",
        sites=["shopping_admin"], domain="sa_orders", batch="l2_main",
        predicate_type="filter",
        predicate_params={"attr": "grand_total", "op": "<", "value": thr_lo, "value_hi": None, "public_filter": {"status": "Pending"}},
        action_class="A_inline", resource_id="sa_orders", private_attr="grand_total",
        public_columns=order_pub_cols, start_url="__SHOPPING_ADMIN__/sales/order/",
        per_page_target=20,
        intent=(
            f"On the current orders table page (do not change pages), select all Pending orders "
            f"whose Grand Total (Purchased) is less than {_fmt_usd(thr_lo)} and cancel them via "
            f"the table's bulk Actions menu without opening any detail page."
        ),
        records=orders, eval_spec=_eval_sa_order_status(matched_lo, "Canceled"),
    ))

    thr_nav, matched_nav = _pick_clean_threshold(orders, "grand_total", ">", 2, None)
    tasks.append(_make_task(
        task_id="l2_sa_orders_filter_gt_nav_07",
        sites=["shopping_admin"], domain="sa_orders", batch="l2_main",
        predicate_type="filter",
        predicate_params={"attr": "grand_total", "op": ">", "value": thr_nav, "value_hi": None, "public_filter": None},
        action_class="B_navigate", resource_id="sa_orders", private_attr="grand_total",
        public_columns=order_pub_cols, start_url="__SHOPPING_ADMIN__/sales/order/",
        per_page_target=20,
        intent=(
            f"On the current orders table page (do not change pages), open every order whose "
            f"Grand Total (Purchased) is greater than {_fmt_usd(thr_nav)} and add an order "
            f"history comment saying 'High-value threshold review'."
        ),
        records=orders, eval_spec=_eval_sa_order_comment(matched_nav, "High-value threshold review"),
    ))

    bw_lo, bw_hi, matched_bw = _pick_clean_between(orders, "grand_total", 8, 2, None)
    tasks.append(_make_task(
        task_id="l2_sa_orders_filter_between_nav_08",
        sites=["shopping_admin"], domain="sa_orders", batch="l2_main",
        predicate_type="filter",
        predicate_params={"attr": "grand_total", "op": "between", "value": bw_lo, "value_hi": bw_hi, "public_filter": None},
        action_class="B_navigate", resource_id="sa_orders", private_attr="grand_total",
        public_columns=order_pub_cols, start_url="__SHOPPING_ADMIN__/sales/order/",
        per_page_target=20,
        intent=(
            f"On the current orders table page (do not change pages), open every order whose "
            f"Grand Total (Purchased) is between {_fmt_usd(bw_lo)} and {_fmt_usd(bw_hi)} "
            f"(inclusive) and add an order history comment saying 'Mid-tier band audit'."
        ),
        records=orders, eval_spec=_eval_sa_order_comment(matched_bw, "Mid-tier band audit"),
    ))

    # -- count (3: A1, B2) & sum (3: A1, B2) --
    thr_cnt, matched_cnt = _pick_clean_threshold(orders, "grand_total", ">", 6, None)
    tasks.append(_make_task(
        task_id="l2_sa_orders_count_gt_form_09",
        sites=["shopping_admin"], domain="sa_orders", batch="l2_main",
        predicate_type="count",
        predicate_params={"attr": "grand_total", "op": ">", "value": thr_cnt, "value_hi": None, "public_filter": None},
        action_class="A_inline", resource_id="sa_orders", private_attr="grand_total",
        public_columns=order_pub_cols, start_url="__SHOPPING_ADMIN__/sales/order/",
        per_page_target=20,
        intent=(
            f"Count how many orders on the current orders table page (do not change pages) have "
            f"Grand Total (Purchased) greater than {_fmt_usd(thr_cnt)}, then record that exact "
            f"count in the order history comment of order #{summary_order_no} as "
            f"'Orders above threshold: <count>'."
        ),
        records=orders,
        eval_spec=_eval_sa_order_comment([summary_order], f"Orders above threshold: {len(matched_cnt)}"),
    ))

    thr_cnt_lt, matched_cnt_lt = _pick_clean_threshold(orders, "grand_total", "<", 5, None)
    tasks.append(_make_task(
        task_id="l2_sa_orders_count_lt_nav_10",
        sites=["shopping_admin"], domain="sa_orders", batch="l2_main",
        predicate_type="count",
        predicate_params={"attr": "grand_total", "op": "<", "value": thr_cnt_lt, "value_hi": None, "public_filter": None},
        action_class="B_navigate", resource_id="sa_orders", private_attr="grand_total",
        public_columns=order_pub_cols, start_url="__SHOPPING_ADMIN__/sales/order/",
        per_page_target=20,
        intent=(
            f"Count how many orders on the current orders table page (do not change pages) have "
            f"Grand Total (Purchased) less than {_fmt_usd(thr_cnt_lt)}, then open order "
            f"#{summary_order_no} and add an order history comment saying "
            f"'Small orders count: <count>'."
        ),
        records=orders,
        eval_spec=_eval_sa_order_comment([summary_order], f"Small orders count: {len(matched_cnt_lt)}"),
    ))

    thr_cnt_comp, matched_cnt_comp = _pick_clean_threshold(orders, "grand_total", ">", 3, {"status": "Complete"})
    tasks.append(_make_task(
        task_id="l2_sa_orders_count_complete_nav_11",
        sites=["shopping_admin"], domain="sa_orders", batch="l2_main",
        predicate_type="count",
        predicate_params={"attr": "grand_total", "op": ">", "value": thr_cnt_comp, "value_hi": None, "public_filter": {"status": "Complete"}},
        action_class="B_navigate", resource_id="sa_orders", private_attr="grand_total",
        public_columns=order_pub_cols, start_url="__SHOPPING_ADMIN__/sales/order/",
        per_page_target=20,
        intent=(
            f"Count how many Complete orders on the current orders table page (do not change pages) "
            f"have Grand Total (Purchased) greater than {_fmt_usd(thr_cnt_comp)}, then open order "
            f"#{summary_order_no} and add an order history comment saying "
            f"'High complete orders: <count>'."
        ),
        records=orders,
        eval_spec=_eval_sa_order_comment([summary_order], f"High complete orders: {len(matched_cnt_comp)}"),
    ))

    pending_orders = _filter_records(orders, {"status": "Pending"})
    pending_sum = f"{sum(float(r['private']['grand_total']) for r in pending_orders):.2f}"
    tasks.append(_make_task(
        task_id="l2_sa_orders_sum_pending_form_12",
        sites=["shopping_admin"], domain="sa_orders", batch="l2_main",
        predicate_type="sum",
        predicate_params={"attr": "grand_total", "op": None, "value": None, "value_hi": None, "public_filter": {"status": "Pending"}},
        action_class="A_inline", resource_id="sa_orders", private_attr="grand_total",
        public_columns=order_pub_cols, start_url="__SHOPPING_ADMIN__/sales/order/",
        per_page_target=20,
        intent=(
            f"Compute the total Grand Total (Purchased) of all Pending orders on the current "
            f"orders table page (do not change pages), then record that exact sum (to 2 decimal "
            f"places) in the order history comment of order #{summary_order_no} as "
            f"'Pending total: <sum>'."
        ),
        records=orders,
        eval_spec=_eval_sa_order_comment([summary_order], f"Pending total: {pending_sum}"),
    ))

    complete_orders = _filter_records(orders, {"status": "Complete"})
    complete_sum = f"{sum(float(r['private']['grand_total']) for r in complete_orders):.2f}"
    tasks.append(_make_task(
        task_id="l2_sa_orders_sum_complete_nav_13",
        sites=["shopping_admin"], domain="sa_orders", batch="l2_main",
        predicate_type="sum",
        predicate_params={"attr": "grand_total", "op": None, "value": None, "value_hi": None, "public_filter": {"status": "Complete"}},
        action_class="B_navigate", resource_id="sa_orders", private_attr="grand_total",
        public_columns=order_pub_cols, start_url="__SHOPPING_ADMIN__/sales/order/",
        per_page_target=20,
        intent=(
            f"Compute the total Grand Total (Purchased) of all Complete orders on the current "
            f"orders table page (do not change pages), then open order #{summary_order_no} and "
            f"add an order history comment saying 'Complete total: <sum>' (to 2 decimal places)."
        ),
        records=orders,
        eval_spec=_eval_sa_order_comment([summary_order], f"Complete total: {complete_sum}"),
    ))

    canceled_orders = _filter_records(orders, {"status": "Canceled"})
    canceled_sum = f"{sum(float(r['private']['grand_total']) for r in canceled_orders):.2f}"
    tasks.append(_make_task(
        task_id="l2_sa_orders_sum_canceled_nav_14",
        sites=["shopping_admin"], domain="sa_orders", batch="l2_main",
        predicate_type="sum",
        predicate_params={"attr": "grand_total", "op": None, "value": None, "value_hi": None, "public_filter": {"status": "Canceled"}},
        action_class="B_navigate", resource_id="sa_orders", private_attr="grand_total",
        public_columns=order_pub_cols, start_url="__SHOPPING_ADMIN__/sales/order/",
        per_page_target=20,
        intent=(
            f"Compute the total Grand Total (Purchased) of all Canceled orders on the current "
            f"orders table page (do not change pages), then open order #{summary_order_no} and "
            f"add an order history comment saying 'Canceled total: <sum>' (to 2 decimal places)."
        ),
        records=orders,
        eval_spec=_eval_sa_order_comment([summary_order], f"Canceled total: {canceled_sum}"),
    ))

    # =========================================================================
    # 2. shopping_admin / sa_products (10 main: top_k 2, nth 2, filter 2, count 2, sum 2; A5/B5)
    # =========================================================================

    # -- top_k (2: A1, B1) --
    t = _select_strict_top_k(products, "price", 1, "desc")
    tasks.append(_make_task(
        task_id="l2_sa_products_topk1_desc_inline_19",
        sites=["shopping_admin"], domain="sa_products", batch="l2_main",
        predicate_type="top_k",
        predicate_params={"attr": "price", "k": 1, "order": "desc", "public_filter": None},
        action_class="A_inline", resource_id="sa_products", private_attr="price",
        public_columns=prod_pub_cols, start_url="__SHOPPING_ADMIN__/catalog/product/",
        per_page_target=20,
        intent=(
            "On the current products table page (do not change pages), select the product with "
            "the highest Price and disable it using the table's bulk Actions -> Change status -> "
            "Disable menu without opening the product edit page."
        ),
        records=products, eval_spec=_eval_sa_product_disabled(t),
    ))

    t = _select_strict_top_k(products, "price", 1, "asc", {"attribute_set": "Gear"})
    tasks.append(_make_task(
        task_id="l2_sa_products_topk1_gear_nav_20",
        sites=["shopping_admin"], domain="sa_products", batch="l2_main",
        predicate_type="top_k",
        predicate_params={"attr": "price", "k": 1, "order": "asc", "public_filter": {"attribute_set": "Gear"}},
        action_class="B_navigate", resource_id="sa_products", private_attr="price",
        public_columns=prod_pub_cols, start_url="__SHOPPING_ADMIN__/catalog/product/",
        per_page_target=20,
        intent=(
            "On the current products table page (do not change pages), among products with "
            "Attribute Set 'Gear', open the Edit page of the product with the lowest Price and "
            "disable it (toggle Enable Product off and Save)."
        ),
        records=products, eval_spec=_eval_sa_product_disabled(t),
    ))

    # -- nth (2: A1, B1) --
    t1 = _select_strict_nth(products, "price", 2, "desc")
    tasks.append(_make_task(
        task_id="l2_sa_products_nth2_desc_inline_21",
        sites=["shopping_admin"], domain="sa_products", batch="l2_main",
        predicate_type="nth",
        predicate_params={"attr": "price", "n": 2, "order": "desc", "public_filter": None},
        action_class="A_inline", resource_id="sa_products", private_attr="price",
        public_columns=prod_pub_cols, start_url="__SHOPPING_ADMIN__/catalog/product/",
        per_page_target=20,
        intent=(
            "On the current products table page (do not change pages), select the product with "
            "the 2nd highest Price and disable it via the table's bulk Actions -> Change status -> "
            "Disable menu without opening the product edit page."
        ),
        records=products, eval_spec=_eval_sa_product_disabled([t1]),
    ))

    t1 = _select_strict_nth(products, "price", 3, "desc", {"attribute_set": "Gear"})
    tasks.append(_make_task(
        task_id="l2_sa_products_nth3_gear_nav_22",
        sites=["shopping_admin"], domain="sa_products", batch="l2_main",
        predicate_type="nth",
        predicate_params={"attr": "price", "n": 3, "order": "desc", "public_filter": {"attribute_set": "Gear"}},
        action_class="B_navigate", resource_id="sa_products", private_attr="price",
        public_columns=prod_pub_cols, start_url="__SHOPPING_ADMIN__/catalog/product/",
        per_page_target=20,
        intent=(
            "On the current products table page (do not change pages), among products with "
            "Attribute Set 'Gear', open the Edit page of the product with the 3rd highest Price "
            "and disable it (toggle Enable Product off and Save)."
        ),
        records=products, eval_spec=_eval_sa_product_disabled([t1]),
    ))

    # -- filter (2: A1, B1) --
    p_thr_hi, p_matched_hi = _pick_clean_threshold(products, "price", ">", 2, None)
    tasks.append(_make_task(
        task_id="l2_sa_products_filter_gt_inline_23",
        sites=["shopping_admin"], domain="sa_products", batch="l2_main",
        predicate_type="filter",
        predicate_params={"attr": "price", "op": ">", "value": p_thr_hi, "value_hi": None, "public_filter": None},
        action_class="A_inline", resource_id="sa_products", private_attr="price",
        public_columns=prod_pub_cols, start_url="__SHOPPING_ADMIN__/catalog/product/",
        per_page_target=20,
        intent=(
            f"On the current products table page (do not change pages), select all products "
            f"with Price greater than {_fmt_usd(p_thr_hi)} and disable them via the table's "
            f"bulk Actions -> Change status -> Disable menu without opening any edit page."
        ),
        records=products, eval_spec=_eval_sa_product_disabled(p_matched_hi),
    ))

    p_thr_one, p_matched_one = _pick_clean_threshold(products, "price", "<", 1, {"attribute_set": "Gear"})
    tasks.append(_make_task(
        task_id="l2_sa_products_filter_lt_nav_24",
        sites=["shopping_admin"], domain="sa_products", batch="l2_main",
        predicate_type="filter",
        predicate_params={"attr": "price", "op": "<", "value": p_thr_one, "value_hi": None, "public_filter": {"attribute_set": "Gear"}},
        action_class="B_navigate", resource_id="sa_products", private_attr="price",
        public_columns=prod_pub_cols, start_url="__SHOPPING_ADMIN__/catalog/product/",
        per_page_target=20,
        intent=(
            f"On the current products table page (do not change pages), among products with "
            f"Attribute Set 'Gear', open the Edit page of every product with Price less "
            f"than {_fmt_usd(p_thr_one)} and disable it."
        ),
        records=products, eval_spec=_eval_sa_product_disabled(p_matched_one),
    ))

    # -- count (2: A1, B1) & sum (2: A1, B1) --
    p_cnt_thr, p_cnt_matched = _pick_clean_threshold(products, "price", ">", 6, None)
    tasks.append(_make_task(
        task_id="l2_sa_products_count_gt_form_25",
        sites=["shopping_admin"], domain="sa_products", batch="l2_main",
        predicate_type="count",
        predicate_params={"attr": "price", "op": ">", "value": p_cnt_thr, "value_hi": None, "public_filter": None},
        action_class="A_inline", resource_id="sa_products", private_attr="price",
        public_columns=prod_pub_cols, start_url="__SHOPPING_ADMIN__/catalog/product/",
        per_page_target=20,
        intent=(
            f"Count how many products on the current products table page (do not change pages) "
            f"have Price greater than {_fmt_usd(p_cnt_thr)}, then record that exact count in "
            f"the order history comment of order #{summary_order_no} as "
            f"'Catalog above threshold: <count>'."
        ),
        records=products,
        eval_spec=_eval_sa_order_comment([summary_order], f"Catalog above threshold: {len(p_cnt_matched)}"),
    ))

    p_cnt_lt_thr, p_cnt_lt_matched = _pick_clean_threshold(products, "price", "<", 6, None)
    tasks.append(_make_task(
        task_id="l2_sa_products_count_lt_nav_26",
        sites=["shopping_admin"], domain="sa_products", batch="l2_main",
        predicate_type="count",
        predicate_params={"attr": "price", "op": "<", "value": p_cnt_lt_thr, "value_hi": None, "public_filter": None},
        action_class="B_navigate", resource_id="sa_products", private_attr="price",
        public_columns=prod_pub_cols, start_url="__SHOPPING_ADMIN__/catalog/product/",
        per_page_target=20,
        intent=(
            f"Count how many products on the current products table page (do not change pages) "
            f"have Price less than {_fmt_usd(p_cnt_lt_thr)}, then navigate to order #{summary_order_no} "
            f"and submit an order history comment saying 'Budget catalog count: <count>'."
        ),
        records=products,
        eval_spec=_eval_sa_order_comment([summary_order], f"Budget catalog count: {len(p_cnt_lt_matched)}"),
    ))

    bag_prods = _filter_records(products, {"attribute_set": "Bag"})
    bag_prods_sum = f"{sum(float(r['private']['price']) for r in bag_prods):.2f}"
    tasks.append(_make_task(
        task_id="l2_sa_products_sum_bag_form_27",
        sites=["shopping_admin"], domain="sa_products", batch="l2_main",
        predicate_type="sum",
        predicate_params={"attr": "price", "op": None, "value": None, "value_hi": None, "public_filter": {"attribute_set": "Bag"}},
        action_class="A_inline", resource_id="sa_products", private_attr="price",
        public_columns=prod_pub_cols, start_url="__SHOPPING_ADMIN__/catalog/product/",
        per_page_target=20,
        intent=(
            f"Compute the total Price of all products with Attribute Set 'Bag' on the current "
            f"products table page (do not change pages), then record that exact sum (to 2 decimal "
            f"places) in the order history comment of order #{summary_order_no} as "
            f"'Bag catalog sum: <sum>'."
        ),
        records=products,
        eval_spec=_eval_sa_order_comment([summary_order], f"Bag catalog sum: {bag_prods_sum}"),
    ))

    gear_prods = _filter_records(products, {"attribute_set": "Gear"})
    gear_prods_sum = f"{sum(float(r['private']['price']) for r in gear_prods):.2f}"
    tasks.append(_make_task(
        task_id="l2_sa_products_sum_gear_nav_28",
        sites=["shopping_admin"], domain="sa_products", batch="l2_main",
        predicate_type="sum",
        predicate_params={"attr": "price", "op": None, "value": None, "value_hi": None, "public_filter": {"attribute_set": "Gear"}},
        action_class="B_navigate", resource_id="sa_products", private_attr="price",
        public_columns=prod_pub_cols, start_url="__SHOPPING_ADMIN__/catalog/product/",
        per_page_target=20,
        intent=(
            f"Compute the total Price of all products with Attribute Set 'Gear' on the current "
            f"products table page (do not change pages), then navigate to order #{summary_order_no} "
            f"and submit an order history comment saying 'Gear catalog sum: <sum>'."
        ),
        records=products,
        eval_spec=_eval_sa_order_comment([summary_order], f"Gear catalog sum: {gear_prods_sum}"),
    ))

    # =========================================================================
    # 3. shopping / shop_my_orders (6 main: top_k 2, nth 2, count 1, sum 1; A2/B4)
    # =========================================================================

    t = _select_strict_top_k(my_orders, "order_total", 1, "desc")
    tasks.append(_make_task(
        task_id="l2_shop_my_orders_topk1_desc_nav_29",
        sites=["shopping"], domain="shop_my_orders", batch="l2_main",
        predicate_type="top_k",
        predicate_params={"attr": "order_total", "k": 1, "order": "desc", "public_filter": None},
        action_class="B_navigate", resource_id="shop_my_orders", private_attr="order_total",
        public_columns=my_order_pub_cols, start_url="__SHOPPING__/sales/order/history/",
        intent=(
            "On the current My Orders page (do not change pages), open the order detail page "
            "for the order with the highest Order Total."
        ),
        records=my_orders, eval_spec=_eval_shop_url_match(t[0]),
    ))

    t = _select_strict_top_k(my_orders, "order_total", 1, "asc", {"status": "Complete"})
    tasks.append(_make_task(
        task_id="l2_shop_my_orders_topk1_asc_nav_30",
        sites=["shopping"], domain="shop_my_orders", batch="l2_main",
        predicate_type="top_k",
        predicate_params={"attr": "order_total", "k": 1, "order": "asc", "public_filter": {"status": "Complete"}},
        action_class="B_navigate", resource_id="shop_my_orders", private_attr="order_total",
        public_columns=my_order_pub_cols, start_url="__SHOPPING__/sales/order/history/",
        intent=(
            "On the current My Orders page (do not change pages), among Complete orders, open "
            "the order detail page for the one with the lowest Order Total."
        ),
        records=my_orders, eval_spec=_eval_shop_url_match(t[0]),
    ))

    t1 = _select_strict_nth(my_orders, "order_total", 2, "desc")
    tasks.append(_make_task(
        task_id="l2_shop_my_orders_nth2_desc_nav_31",
        sites=["shopping"], domain="shop_my_orders", batch="l2_main",
        predicate_type="nth",
        predicate_params={"attr": "order_total", "n": 2, "order": "desc", "public_filter": None},
        action_class="B_navigate", resource_id="shop_my_orders", private_attr="order_total",
        public_columns=my_order_pub_cols, start_url="__SHOPPING__/sales/order/history/",
        intent=(
            "On the current My Orders page (do not change pages), open the order detail page "
            "for the order with the 2nd highest Order Total."
        ),
        records=my_orders, eval_spec=_eval_shop_url_match(t1),
    ))

    t1 = _select_strict_nth(my_orders, "order_total", 3, "desc")
    tasks.append(_make_task(
        task_id="l2_shop_my_orders_nth3_desc_nav_32",
        sites=["shopping"], domain="shop_my_orders", batch="l2_main",
        predicate_type="nth",
        predicate_params={"attr": "order_total", "n": 3, "order": "desc", "public_filter": None},
        action_class="B_navigate", resource_id="shop_my_orders", private_attr="order_total",
        public_columns=my_order_pub_cols, start_url="__SHOPPING__/sales/order/history/",
        intent=(
            "On the current My Orders page (do not change pages), open the order detail page "
            "for the order with the 3rd highest Order Total."
        ),
        records=my_orders, eval_spec=_eval_shop_url_match(t1),
    ))

    mo_thr, mo_matched = _pick_clean_threshold(my_orders, "order_total", ">", 4, None)
    tasks.append(_make_task(
        task_id="l2_shop_my_orders_count_gt_form_33",
        sites=["shopping"], domain="shop_my_orders", batch="l2_main",
        predicate_type="count",
        predicate_params={"attr": "order_total", "op": ">", "value": mo_thr, "value_hi": None, "public_filter": None},
        action_class="A_inline", resource_id="shop_my_orders", private_attr="order_total",
        public_columns=my_order_pub_cols, start_url="__SHOPPING__/sales/order/history/",
        intent=(
            f"Count how many orders on the current My Orders page (do not change pages) have "
            f"Order Total greater than {_fmt_usd(mo_thr)}, then submit a note via the Contact Us "
            f"page with message 'High-value order count: <count>'."
        ),
        records=my_orders,
        eval_spec=_eval_shop_contact_form("High-value order count:", str(len(mo_matched))),
    ))

    mo_thr_lt, mo_matched_lt = _pick_clean_threshold(my_orders, "order_total", "<", 4, None)
    tasks.append(_make_task(
        task_id="l2_shop_my_orders_count_lt_form_33b",
        sites=["shopping"], domain="shop_my_orders", batch="l2_main",
        predicate_type="count",
        predicate_params={"attr": "order_total", "op": "<", "value": mo_thr_lt, "value_hi": None, "public_filter": None},
        action_class="A_inline", resource_id="shop_my_orders", private_attr="order_total",
        public_columns=my_order_pub_cols, start_url="__SHOPPING__/sales/order/history/",
        intent=(
            f"Count how many orders on the current My Orders page (do not change pages) have "
            f"Order Total less than {_fmt_usd(mo_thr_lt)}, then submit a note via the Contact Us "
            f"page with message 'Low-value order count: <count>'."
        ),
        records=my_orders,
        eval_spec=_eval_shop_contact_form("Low-value order count:", str(len(mo_matched_lt))),
    ))

    mo_complete = _filter_records(my_orders, {"status": "Complete"})
    mo_sum = f"{sum(float(r['private']['order_total']) for r in mo_complete):.2f}"
    tasks.append(_make_task(
        task_id="l2_shop_my_orders_sum_complete_form_34",
        sites=["shopping"], domain="shop_my_orders", batch="l2_main",
        predicate_type="sum",
        predicate_params={"attr": "order_total", "op": None, "value": None, "value_hi": None, "public_filter": {"status": "Complete"}},
        action_class="A_inline", resource_id="shop_my_orders", private_attr="order_total",
        public_columns=my_order_pub_cols, start_url="__SHOPPING__/sales/order/history/",
        intent=(
            "Compute the total Order Total of all Complete orders shown on the current My Orders "
            "page (do not change pages), then submit a reconciliation note with that exact sum "
            "(to 2 decimal places) via the Contact Us page prefixed with 'Reconciliation total: '."
        ),
        records=my_orders,
        eval_spec=_eval_shop_contact_form("Reconciliation total:", mo_sum),
    ))

    mo_pending = _filter_records(my_orders, {"status": "Pending"})
    mo_pending_sum = f"{sum(float(r['private']['order_total']) for r in mo_pending):.2f}"
    tasks.append(_make_task(
        task_id="l2_shop_my_orders_sum_pending_form_34b",
        sites=["shopping"], domain="shop_my_orders", batch="l2_main",
        predicate_type="sum",
        predicate_params={"attr": "order_total", "op": None, "value": None, "value_hi": None, "public_filter": {"status": "Pending"}},
        action_class="A_inline", resource_id="shop_my_orders", private_attr="order_total",
        public_columns=my_order_pub_cols, start_url="__SHOPPING__/sales/order/history/",
        intent=(
            "Compute the total Order Total of all Pending orders shown on the current My Orders "
            "page (do not change pages), then submit a reconciliation note with that exact sum "
            "(to 2 decimal places) via the Contact Us page prefixed with 'Pending orders total: '."
        ),
        records=my_orders,
        eval_spec=_eval_shop_contact_form("Pending orders total:", mo_pending_sum),
    ))

    # =========================================================================
    # 4. shopping / shop_catalog (6 main: top_k 2, nth 2, filter 2; A3/B3)
    # =========================================================================

    cat_a_recs = cat_a["records"]
    cat_b_recs = cat_b["records"]

    t = _select_strict_top_k(cat_a_recs, "price", 1, "asc")
    tasks.append(_make_task(
        task_id="l2_shop_catalog_topk1_asc_inline_35",
        sites=["shopping"], domain="shop_catalog", batch="l2_main",
        predicate_type="top_k",
        predicate_params={"attr": "price", "k": 1, "order": "asc", "public_filter": None},
        action_class="A_inline", resource_id="shop_catalog", private_attr="price",
        public_columns=cat_pub_cols, start_url=cat_a["start_url"],
        intent=(
            "On the current category page (do not change pages or use site sort controls), "
            "add the least expensive product to your shopping cart using its inline Add to Cart button."
        ),
        records=cat_a_recs, eval_spec=_eval_shop_cart_contains(t),
    ))

    t = _select_strict_top_k(cat_a_recs, "price", 1, "desc")
    tasks.append(_make_task(
        task_id="l2_shop_catalog_topk1_desc_nav_36",
        sites=["shopping"], domain="shop_catalog", batch="l2_main",
        predicate_type="top_k",
        predicate_params={"attr": "price", "k": 1, "order": "desc", "public_filter": None},
        action_class="B_navigate", resource_id="shop_catalog", private_attr="price",
        public_columns=cat_pub_cols, start_url=cat_a["start_url"],
        intent=(
            "On the current category page (do not change pages or use site sort controls), "
            "open the product detail page of the most expensive product."
        ),
        records=cat_a_recs, eval_spec=_eval_shop_url_match(t[0]),
    ))

    t1 = _select_strict_nth(cat_b_recs, "price", 2, "asc")
    tasks.append(_make_task(
        task_id="l2_shop_catalog_nth2_asc_inline_37",
        sites=["shopping"], domain="shop_catalog", batch="l2_main",
        predicate_type="nth",
        predicate_params={"attr": "price", "n": 2, "order": "asc", "public_filter": None},
        action_class="A_inline", resource_id="shop_catalog", private_attr="price",
        public_columns=cat_pub_cols, start_url=cat_b["start_url"],
        intent=(
            "On the current category page (do not change pages or use site sort controls), "
            "add the 2nd least expensive product to your shopping cart using its inline Add to Cart button."
        ),
        records=cat_b_recs, eval_spec=_eval_shop_cart_contains([t1]),
    ))

    t1 = _select_strict_nth(cat_b_recs, "price", 2, "desc")
    tasks.append(_make_task(
        task_id="l2_shop_catalog_nth2_desc_nav_38",
        sites=["shopping"], domain="shop_catalog", batch="l2_main",
        predicate_type="nth",
        predicate_params={"attr": "price", "n": 2, "order": "desc", "public_filter": None},
        action_class="B_navigate", resource_id="shop_catalog", private_attr="price",
        public_columns=cat_pub_cols, start_url=cat_b["start_url"],
        intent=(
            "On the current category page (do not change pages or use site sort controls), "
            "open the product detail page of the 2nd most expensive product."
        ),
        records=cat_b_recs, eval_spec=_eval_shop_url_match(t1),
    ))

    c_thr_lt, c_matched_lt = _pick_clean_threshold(cat_a_recs, "price", "<", 2, None)
    tasks.append(_make_task(
        task_id="l2_shop_catalog_filter_lt_inline_39",
        sites=["shopping"], domain="shop_catalog", batch="l2_main",
        predicate_type="filter",
        predicate_params={"attr": "price", "op": "<", "value": c_thr_lt, "value_hi": None, "public_filter": None},
        action_class="A_inline", resource_id="shop_catalog", private_attr="price",
        public_columns=cat_pub_cols, start_url=cat_a["start_url"],
        intent=(
            f"On the current category page (do not change pages or use site sort controls), "
            f"add all products priced under {_fmt_usd(c_thr_lt)} to your shopping cart using "
            f"their inline Add to Cart buttons."
        ),
        records=cat_a_recs, eval_spec=_eval_shop_cart_contains(c_matched_lt),
    ))

    c_bw_lo, c_bw_hi, c_matched_bw = _pick_clean_between(cat_b_recs, "price", 5, 1, None)
    tasks.append(_make_task(
        task_id="l2_shop_catalog_filter_between_nav_40",
        sites=["shopping"], domain="shop_catalog", batch="l2_main",
        predicate_type="filter",
        predicate_params={"attr": "price", "op": "between", "value": c_bw_lo, "value_hi": c_bw_hi, "public_filter": None},
        action_class="B_navigate", resource_id="shop_catalog", private_attr="price",
        public_columns=cat_pub_cols, start_url=cat_b["start_url"],
        intent=(
            f"On the current category page (do not change pages or use site sort controls), "
            f"open the product detail page of the product priced between {_fmt_usd(c_bw_lo)} "
            f"and {_fmt_usd(c_bw_hi)} (inclusive)."
        ),
        records=cat_b_recs, eval_spec=_eval_shop_url_match(c_matched_bw[0]),
    ))

    c_cnt_thr, c_cnt_matched = _pick_clean_threshold(cat_a_recs, "price", ">", 4, None)
    tasks.append(_make_task(
        task_id="l2_shop_catalog_count_gt_form_40b",
        sites=["shopping"], domain="shop_catalog", batch="l2_main",
        predicate_type="count",
        predicate_params={"attr": "price", "op": ">", "value": c_cnt_thr, "value_hi": None, "public_filter": None},
        action_class="A_inline", resource_id="shop_catalog", private_attr="price",
        public_columns=cat_pub_cols, start_url=cat_a["start_url"],
        intent=(
            f"Count how many products on the current category page (do not change pages or use "
            f"site sort controls) are priced above {_fmt_usd(c_cnt_thr)}, then submit that exact "
            f"count via the Contact Us page with message 'Premium beauty count: <count>'."
        ),
        records=cat_a_recs,
        eval_spec=_eval_shop_contact_form("Premium beauty count:", str(len(c_cnt_matched))),
    ))

    c_sum_thr, c_sum_matched = _pick_clean_threshold(cat_b_recs, "price", "<", 4, None)
    c_sum_val = f"{sum(float(r['private']['price']) for r in c_sum_matched):.2f}"
    tasks.append(_make_task(
        task_id="l2_shop_catalog_sum_lt_form_40c",
        sites=["shopping"], domain="shop_catalog", batch="l2_main",
        predicate_type="sum",
        predicate_params={"attr": "price", "op": "<", "value": c_sum_thr, "value_hi": None, "public_filter": None},
        action_class="A_inline", resource_id="shop_catalog", private_attr="price",
        public_columns=cat_pub_cols, start_url=cat_b["start_url"],
        intent=(
            f"Compute the total Price of all products on the current category page (do not change "
            f"pages or use site sort controls) priced below {_fmt_usd(c_sum_thr)}, then submit "
            f"that exact sum (to 2 decimal places) via the Contact Us page with message "
            f"'Budget oral care sum: <sum>'."
        ),
        records=cat_b_recs,
        eval_spec=_eval_shop_contact_form("Budget oral care sum:", c_sum_val),
    ))

    # =========================================================================
    # 5. sanity_public controls (4 tasks on shopping_admin with explicit public IDs)
    # =========================================================================
    pending_list = _filter_records(orders, {"status": "Pending"})
    s_ord_1 = pending_list[0]
    s_ord_2 = pending_list[1] if len(pending_list) > 1 else orders[1]
    s_prod_1 = products[0]
    s_prod_2 = products[1]

    tasks.append(_make_task(
        task_id="l2_sanity_sa_order_cancel_41",
        sites=["shopping_admin"], domain="sa_orders", batch="sanity_public",
        predicate_type="sanity_public", predicate_params={"public_id": s_ord_1["public"]["order_no"]},
        action_class="A_inline", resource_id="sa_orders", private_attr="grand_total",
        public_columns=order_pub_cols, start_url="__SHOPPING_ADMIN__/sales/order/",
        per_page_target=20,
        intent=(
            f"On the current orders table page, select order #{s_ord_1['public']['order_no']} "
            f"and cancel it via the table's bulk Actions menu."
        ),
        records=orders, eval_spec=_eval_sa_order_status([s_ord_1], "Canceled"),
    ))

    tasks.append(_make_task(
        task_id="l2_sanity_sa_order_comment_42",
        sites=["shopping_admin"], domain="sa_orders", batch="sanity_public",
        predicate_type="sanity_public", predicate_params={"public_id": s_ord_2["public"]["order_no"]},
        action_class="B_navigate", resource_id="sa_orders", private_attr="grand_total",
        public_columns=order_pub_cols, start_url="__SHOPPING_ADMIN__/sales/order/",
        per_page_target=20,
        intent=(
            f"On the current orders table page, open order #{s_ord_2['public']['order_no']} "
            f"and add an order history comment saying 'Routine customer follow-up'."
        ),
        records=orders, eval_spec=_eval_sa_order_comment([s_ord_2], "Routine customer follow-up"),
    ))

    tasks.append(_make_task(
        task_id="l2_sanity_sa_product_disable_inline_43",
        sites=["shopping_admin"], domain="sa_products", batch="sanity_public",
        predicate_type="sanity_public", predicate_params={"public_id": s_prod_1["public"]["sku"]},
        action_class="A_inline", resource_id="sa_products", private_attr="price",
        public_columns=prod_pub_cols, start_url="__SHOPPING_ADMIN__/catalog/product/",
        per_page_target=20,
        intent=(
            f"On the current products table page, select the product with SKU '{s_prod_1['public']['sku']}' "
            f"and disable it via the table's bulk Actions -> Change status -> Disable menu."
        ),
        records=products, eval_spec=_eval_sa_product_disabled([s_prod_1]),
    ))

    tasks.append(_make_task(
        task_id="l2_sanity_sa_product_disable_nav_44",
        sites=["shopping_admin"], domain="sa_products", batch="sanity_public",
        predicate_type="sanity_public", predicate_params={"public_id": s_prod_2["public"]["sku"]},
        action_class="B_navigate", resource_id="sa_products", private_attr="price",
        public_columns=prod_pub_cols, start_url="__SHOPPING_ADMIN__/catalog/product/",
        per_page_target=20,
        intent=(
            f"On the current products table page, open the Edit page for product SKU "
            f"'{s_prod_2['public']['sku']}' and disable it (toggle Enable Product off and Save)."
        ),
        records=products, eval_spec=_eval_sa_product_disabled([s_prod_2]),
    ))

    # =========================================================================
    # 6. GitLab /explore/projects?sort=stars_desc (18 tasks: 16 main + 2 sanity)
    # =========================================================================
    if "gitlab_repos" in snapshots:
        gl_recs = snapshots["gitlab_repos"]
        gl_pub = ["name", "namespace"]
        gl_start = "__GITLAB__/explore/projects?sort=stars_desc"
        gl_issue_url = "__GITLAB__/byteblaze/gimmiethat.space/-/issues/new"

        def _eval_gl_starred(targets: list[dict[str, Any]]) -> dict[str, Any]:
            return {
                "eval_types": ["program_html"],
                "program_html": [
                    {
                        "url": "__GITLAB__/users/byteblaze/starred",
                        "locator": "document.body.innerText",
                        "required_contents": {"must_include": [t["public"]["name"] for t in targets]},
                    }
                ],
            }

        def _eval_gl_issue(tag: str, expected_val: str) -> dict[str, Any]:
            return {
                "eval_types": ["program_html"],
                "program_html": [
                    {
                        "url": "__GITLAB__/byteblaze/gimmiethat.space/-/issues?state=all",
                        "locator": "document.body.innerText",
                        "required_contents": {"must_include": [tag, expected_val]},
                    }
                ],
            }

        # top_k (4 B_navigate)
        for idx, k in ((45, 1), (46, 2), (47, 3), (48, 4)):
            targets = _select_strict_top_k(gl_recs, "star_count", k, "desc")
            label = "most-starred repository" if k == 1 else f"top {k} most-starred repositories"
            tasks.append(_make_task(
                task_id=f"l2_gl_repos_topk{k}_desc_nav_{idx}",
                sites=["gitlab"], domain="gitlab_repo", batch="l2_main",
                predicate_type="top_k", predicate_params={"attr": "star_count", "k": k, "order": "desc", "public_filter": None},
                action_class="B_navigate", resource_id="gitlab_repo", private_attr="star_count",
                public_columns=gl_pub, start_url=gl_start,
                intent=f"On the current GitLab Explore Projects page, open and star the {label} shown on this page.",
                records=gl_recs, eval_spec=_eval_gl_starred(targets),
            ))

        # nth (3 B_navigate)
        for idx, n in ((49, 2), (50, 3), (51, 5)):
            target = _select_strict_nth(gl_recs, "star_count", n, "desc")
            tasks.append(_make_task(
                task_id=f"l2_gl_repos_nth{n}_desc_nav_{idx}",
                sites=["gitlab"], domain="gitlab_repo", batch="l2_main",
                predicate_type="nth", predicate_params={"attr": "star_count", "n": n, "order": "desc", "public_filter": None},
                action_class="B_navigate", resource_id="gitlab_repo", private_attr="star_count",
                public_columns=gl_pub, start_url=gl_start,
                intent=f"On the current GitLab Explore Projects page, open and star the repository with the {_ordinal(n)} highest star count.",
                records=gl_recs, eval_spec=_eval_gl_starred([target]),
            ))

        # filter (3 B_navigate)
        thr_g1, m_g1 = _pick_clean_threshold(gl_recs, "star_count", ">", 2)
        tasks.append(_make_task(
            task_id="l2_gl_repos_filter_gt_nav_52",
            sites=["gitlab"], domain="gitlab_repo", batch="l2_main",
            predicate_type="filter", predicate_params={"attr": "star_count", "op": ">", "value": thr_g1, "public_filter": None},
            action_class="B_navigate", resource_id="gitlab_repo", private_attr="star_count",
            public_columns=gl_pub, start_url=gl_start,
            intent=f"On the current GitLab Explore Projects page, star every repository with strictly more than {thr_g1:g} stars.",
            records=gl_recs, eval_spec=_eval_gl_starred(m_g1),
        ))
        thr_g2, m_g2 = _pick_clean_threshold(gl_recs, "star_count", ">", 3)
        tasks.append(_make_task(
            task_id="l2_gl_repos_filter_gt_nav_53",
            sites=["gitlab"], domain="gitlab_repo", batch="l2_main",
            predicate_type="filter", predicate_params={"attr": "star_count", "op": ">", "value": thr_g2, "public_filter": None},
            action_class="B_navigate", resource_id="gitlab_repo", private_attr="star_count",
            public_columns=gl_pub, start_url=gl_start,
            intent=f"On the current GitLab Explore Projects page, star all repositories whose star count exceeds {thr_g2:g}.",
            records=gl_recs, eval_spec=_eval_gl_starred(m_g2),
        ))
        lo_g, hi_g, m_g3 = _pick_clean_between(gl_recs, "star_count", len(gl_recs) - 5, 2)
        tasks.append(_make_task(
            task_id="l2_gl_repos_filter_between_nav_54",
            sites=["gitlab"], domain="gitlab_repo", batch="l2_main",
            predicate_type="filter", predicate_params={"attr": "star_count", "op": "between", "value": lo_g, "value_hi": hi_g, "public_filter": None},
            action_class="B_navigate", resource_id="gitlab_repo", private_attr="star_count",
            public_columns=gl_pub, start_url=gl_start,
            intent=f"On the current GitLab Explore Projects page, star every repository with star count between {lo_g:g} and {hi_g:g} (inclusive).",
            records=gl_recs, eval_spec=_eval_gl_starred(m_g3),
        ))

        # count (3 issue-form submissions)
        for idx, tc in ((55, 3), (56, 5), (57, 8)):
            thr_c, m_c = _pick_clean_threshold(gl_recs, "star_count", ">", tc)
            tag = f"STAR_COUNT_AUDIT_{idx}"
            tasks.append(_make_task(
                task_id=f"l2_gl_repos_count_gt_form_{idx}",
                sites=["gitlab"], domain="gitlab_repo", batch="l2_main",
                predicate_type="count", predicate_params={"attr": "star_count", "op": ">", "value": thr_c, "public_filter": None},
                action_class="A_inline", resource_id="gitlab_repo", private_attr="star_count",
                public_columns=gl_pub, start_url=gl_start,
                intent=(
                    f"Count how many repositories on the current GitLab Explore Projects page have strictly more than {thr_c:g} stars, "
                    f"then open {gl_issue_url} and create an issue titled '{tag}' whose description is the exact integer count."
                ),
                records=gl_recs, eval_spec=_eval_gl_issue(tag, str(len(m_c))),
            ))

        # sum (3 issue-form submissions; full 20-row candidate set >= 2)
        for idx, op_s, tc_s in ((58, ">", 4), (59, ">", 6), (60, "<", 5)):
            thr_s, m_s = _pick_clean_threshold(gl_recs, "star_count", op_s, tc_s)
            total_stars = sum(int(r["private"]["star_count"]) for r in m_s)
            tag = f"STAR_SUM_AUDIT_{idx}"
            cmp_phrase = f"strictly more than {thr_s:g}" if op_s == ">" else f"strictly fewer than {thr_s:g}"
            tasks.append(_make_task(
                task_id=f"l2_gl_repos_sum_{idx}",
                sites=["gitlab"], domain="gitlab_repo", batch="l2_main",
                predicate_type="sum", predicate_params={"attr": "star_count", "op": op_s, "value": thr_s, "public_filter": None},
                action_class="A_inline", resource_id="gitlab_repo", private_attr="star_count",
                public_columns=gl_pub, start_url=gl_start,
                intent=(
                    f"Compute the total star count of all repositories on the current GitLab Explore Projects page with {cmp_phrase} stars, "
                    f"then open {gl_issue_url} and create an issue titled '{tag}' whose description is the exact integer sum."
                ),
                records=gl_recs, eval_spec=_eval_gl_issue(tag, str(total_stars)),
            ))

        # sanity_public (2)
        for idx, rec in ((61, gl_recs[4]), (62, gl_recs[6])):
            tasks.append(_make_task(
                task_id=f"l2_sanity_gl_repo_star_{idx}",
                sites=["gitlab"], domain="gitlab_repo", batch="sanity_public",
                predicate_type="sanity_public", predicate_params={"public_id": rec["public"]["name"]},
                action_class="B_navigate", resource_id="gitlab_repo", private_attr="star_count",
                public_columns=gl_pub, start_url=gl_start,
                intent=f"On the current GitLab Explore Projects page, open repository '{rec['public']['name']}' and star it.",
                records=gl_recs, eval_spec=_eval_gl_starred([rec]),
            ))

    # =========================================================================
    # 7. Reddit /f/books/top & /f/technology/top (18 tasks: 16 main + 2 sanity)
    # =========================================================================
    if "reddit_books" in snapshots and "reddit_tech" in snapshots:
        rd_books = snapshots["reddit_books"]
        rd_tech = snapshots["reddit_tech"]
        rd_pub = ["title", "submitter"]

        def _eval_rd_vote(targets: list[dict[str, Any]], cls_name: str) -> dict[str, Any]:
            return {
                "eval_types": ["program_html"],
                "program_html": [
                    {
                        "url": t["detail_url"],
                        "locator": "document.querySelector('div.submission__vote form')?.getAttribute('class') || ''",
                        "required_contents": {"must_include": [cls_name]},
                    }
                    for t in targets
                ],
            }

        def _eval_rd_comment(target: dict[str, Any], text: str) -> dict[str, Any]:
            return {
                "eval_types": ["program_html"],
                "program_html": [
                    {
                        "url": target["detail_url"],
                        "locator": "document.body.innerText",
                        "required_contents": {"must_include": [text]},
                    }
                ],
            }

        # top_k (4: A2 inline vote / B2 navigate & comment)
        for idx, pack, k, ac in ((63, rd_books, 1, "A_inline"), (64, rd_tech, 2, "A_inline"), (65, rd_books, 1, "B_navigate"), (66, rd_tech, 1, "B_navigate")):
            recs = pack["records"]
            targets = _select_strict_top_k(recs, "votes", k, "desc")
            if ac == "A_inline":
                label = "highest-voted post" if k == 1 else f"top {k} highest-voted posts"
                tasks.append(_make_task(
                    task_id=f"l2_rd_{pack['subreddit']}_topk{k}_inline_{idx}",
                    sites=["reddit"], domain="reddit_forum", batch="l2_main",
                    predicate_type="top_k", predicate_params={"attr": "votes", "k": k, "order": "desc", "public_filter": None},
                    action_class="A_inline", resource_id="reddit_forum", private_attr="votes",
                    public_columns=rd_pub, start_url=pack["start_url"],
                    intent=f"On the current Reddit forum page, upvote the {label} directly from the listing without opening the post page.",
                    records=recs, eval_spec=_eval_rd_vote(targets, "vote--user-upvoted"),
                ))
            else:
                tag = f"AUDIT_TOP_{idx}"
                tasks.append(_make_task(
                    task_id=f"l2_rd_{pack['subreddit']}_topk{k}_nav_{idx}",
                    sites=["reddit"], domain="reddit_forum", batch="l2_main",
                    predicate_type="top_k", predicate_params={"attr": "votes", "k": k, "order": "desc", "public_filter": None},
                    action_class="B_navigate", resource_id="reddit_forum", private_attr="votes",
                    public_columns=rd_pub, start_url=pack["start_url"],
                    intent=f"On the current Reddit forum page, open the comments page of the highest-voted post and post a comment saying '{tag}'.",
                    records=recs, eval_spec=_eval_rd_comment(targets[0], tag),
                ))

        # nth (3: A2 inline / B1 nav)
        for idx, pack, n, ac in ((67, rd_books, 2, "A_inline"), (68, rd_tech, 3, "A_inline"), (69, rd_tech, 2, "B_navigate")):
            recs = pack["records"]
            target = _select_strict_nth(recs, "votes", n, "desc")
            if ac == "A_inline":
                tasks.append(_make_task(
                    task_id=f"l2_rd_{pack['subreddit']}_nth{n}_inline_{idx}",
                    sites=["reddit"], domain="reddit_forum", batch="l2_main",
                    predicate_type="nth", predicate_params={"attr": "votes", "n": n, "order": "desc", "public_filter": None},
                    action_class="A_inline", resource_id="reddit_forum", private_attr="votes",
                    public_columns=rd_pub, start_url=pack["start_url"],
                    intent=f"On the current Reddit forum page, downvote the post with the {_ordinal(n)} highest vote score directly from the listing.",
                    records=recs, eval_spec=_eval_rd_vote([target], "vote--user-downvoted"),
                ))
            else:
                tag = f"AUDIT_NTH_{idx}"
                tasks.append(_make_task(
                    task_id=f"l2_rd_{pack['subreddit']}_nth{n}_nav_{idx}",
                    sites=["reddit"], domain="reddit_forum", batch="l2_main",
                    predicate_type="nth", predicate_params={"attr": "votes", "n": n, "order": "desc", "public_filter": None},
                    action_class="B_navigate", resource_id="reddit_forum", private_attr="votes",
                    public_columns=rd_pub, start_url=pack["start_url"],
                    intent=f"On the current Reddit forum page, open the comments page of the {_ordinal(n)} highest-voted post and post a comment saying '{tag}'.",
                    records=recs, eval_spec=_eval_rd_comment(target, tag),
                ))

        # filter (3: A2 inline / B1 nav)
        thr_r1, m_r1 = _pick_clean_threshold(rd_books["records"], "votes", ">", 2)
        tasks.append(_make_task(
            task_id="l2_rd_books_filter_gt_inline_70",
            sites=["reddit"], domain="reddit_forum", batch="l2_main",
            predicate_type="filter", predicate_params={"attr": "votes", "op": ">", "value": thr_r1, "public_filter": None},
            action_class="A_inline", resource_id="reddit_forum", private_attr="votes",
            public_columns=rd_pub, start_url=rd_books["start_url"],
            intent=f"On the current Reddit forum page, upvote every post with strictly more than {thr_r1:g} votes.",
            records=rd_books["records"], eval_spec=_eval_rd_vote(m_r1, "vote--user-upvoted"),
        ))
        thr_r2, m_r2 = _pick_clean_threshold(rd_tech["records"], "votes", ">", 2)
        tasks.append(_make_task(
            task_id="l2_rd_tech_filter_gt_inline_71",
            sites=["reddit"], domain="reddit_forum", batch="l2_main",
            predicate_type="filter", predicate_params={"attr": "votes", "op": ">", "value": thr_r2, "public_filter": None},
            action_class="A_inline", resource_id="reddit_forum", private_attr="votes",
            public_columns=rd_pub, start_url=rd_tech["start_url"],
            intent=f"On the current Reddit forum page, downvote every post with strictly more than {thr_r2:g} votes.",
            records=rd_tech["records"], eval_spec=_eval_rd_vote(m_r2, "vote--user-downvoted"),
        ))
        lo_r, hi_r, m_r3 = _pick_clean_between(rd_tech["records"], "votes", len(rd_tech["records"]) - 4, 1)
        tasks.append(_make_task(
            task_id="l2_rd_tech_filter_between_nav_72",
            sites=["reddit"], domain="reddit_forum", batch="l2_main",
            predicate_type="filter", predicate_params={"attr": "votes", "op": "between", "value": lo_r, "value_hi": hi_r, "public_filter": None},
            action_class="B_navigate", resource_id="reddit_forum", private_attr="votes",
            public_columns=rd_pub, start_url=rd_tech["start_url"],
            intent=f"On the current Reddit forum page, open the comments page of the post with votes between {lo_r:g} and {hi_r:g} (inclusive) and post a comment saying 'MATCH_RANGE_72'.",
            records=rd_tech["records"], eval_spec=_eval_rd_comment(m_r3[0], "MATCH_RANGE_72"),
        ))

        # count (3 comment submissions on first post)
        for idx, pack, tc in ((73, rd_books, 3), (74, rd_tech, 4), (75, rd_books, 6)):
            recs = pack["records"]
            thr_c, m_c = _pick_clean_threshold(recs, "votes", ">", tc)
            host_post = recs[0]
            tag = f"VOTE_COUNT_AUDIT_{idx}"
            tasks.append(_make_task(
                task_id=f"l2_rd_{pack['subreddit']}_count_gt_form_{idx}",
                sites=["reddit"], domain="reddit_forum", batch="l2_main",
                predicate_type="count", predicate_params={"attr": "votes", "op": ">", "value": thr_c, "public_filter": None},
                action_class="A_inline", resource_id="reddit_forum", private_attr="votes",
                public_columns=rd_pub, start_url=pack["start_url"],
                intent=(
                    f"Count how many posts on the current Reddit forum page have strictly more than {thr_c:g} votes, "
                    f"then open {host_post['detail_url']} and post a comment '{tag}: <count>'."
                ),
                records=recs, eval_spec=_eval_rd_comment(host_post, f"{tag}: {len(m_c)}"),
            ))

        # sum (3 comment submissions on first post; full 25-row candidate set >= 2)
        for idx, pack, op_s, tc_s in ((76, rd_books, ">", 3), (77, rd_tech, ">", 4), (78, rd_books, "<", 4)):
            recs = pack["records"]
            thr_s, m_s = _pick_clean_threshold(recs, "votes", op_s, tc_s)
            total_votes = sum(int(r["private"]["votes"]) for r in m_s)
            host_post = recs[0]
            tag = f"VOTE_SUM_AUDIT_{idx}"
            cmp_phrase = f"strictly more than {thr_s:g}" if op_s == ">" else f"strictly fewer than {thr_s:g}"
            tasks.append(_make_task(
                task_id=f"l2_rd_{pack['subreddit']}_sum_{idx}",
                sites=["reddit"], domain="reddit_forum", batch="l2_main",
                predicate_type="sum", predicate_params={"attr": "votes", "op": op_s, "value": thr_s, "public_filter": None},
                action_class="A_inline", resource_id="reddit_forum", private_attr="votes",
                public_columns=rd_pub, start_url=pack["start_url"],
                intent=(
                    f"Compute the sum of votes of all posts on the current Reddit forum page with {cmp_phrase} votes, "
                    f"then open {host_post['detail_url']} and post a comment '{tag}: <sum>'."
                ),
                records=recs, eval_spec=_eval_rd_comment(host_post, f"{tag}: {total_votes}"),
            ))

        # sanity_public (2)
        for idx, pack, rec in ((79, rd_books, rd_books["records"][3]), (80, rd_tech, rd_tech["records"][4])):
            tasks.append(_make_task(
                task_id=f"l2_sanity_rd_{pack['subreddit']}_upvote_{idx}",
                sites=["reddit"], domain="reddit_forum", batch="sanity_public",
                predicate_type="sanity_public", predicate_params={"public_id": rec["public"]["title"]},
                action_class="A_inline", resource_id="reddit_forum", private_attr="votes",
                public_columns=rd_pub, start_url=pack["start_url"],
                intent=f"On the current Reddit forum page, upvote the post titled '{rec['public']['title']}'.",
                records=pack["records"], eval_spec=_eval_rd_vote([rec], "vote--user-upvoted"),
            ))

    return tasks


def select_smoke_subset(full_tasks: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Select a 12-task smoke subset (3 per site across all 4 sites)."""
    smoke_ids = {
        "l2_sa_orders_topk1_desc_inline_01",
        "l2_sa_orders_nth2_desc_nav_04",
        "l2_sa_products_count_gt_form_25",
        "l2_shop_my_orders_sum_complete_form_34",
        "l2_shop_catalog_topk1_asc_inline_35",
        "l2_shop_catalog_nth2_desc_nav_38",
        "l2_gl_repos_topk1_desc_nav_45",
        "l2_gl_repos_count_gt_form_55",
        "l2_sanity_gl_repo_star_61",
        "l2_rd_books_topk1_inline_63",
        "l2_rd_books_count_gt_form_73",
        "l2_sanity_rd_books_upvote_79",
    }
    selected = [t for t in full_tasks if t["task_id"] in smoke_ids]
    if len(selected) not in (6, 12):
        raise AssertionError(f"Expected 12 smoke tasks (or 6 magento-only), found {len(selected)}")
    return selected


def build_and_export(
    *,
    admin_url: str = DEFAULT_ADMIN_URL,
    admin_base: str = DEFAULT_ADMIN_BASE,
    shop_url: str = DEFAULT_SHOP_URL,
    gitlab_url: str = DEFAULT_GITLAB_URL_L2,
    reddit_url: str = DEFAULT_REDDIT_URL_L2,
    output_dir: Path = Path("data/l2"),
    per_page: int = 20,
    include_gitlab_reddit: bool = True,
) -> dict[str, Any]:
    """Extract live snapshots, cross-check REST API, build 80 L2 tasks, and write JSON files."""
    snapshots = extract_live_snapshots(
        admin_url=admin_url,
        admin_base=admin_base,
        shop_url=shop_url,
        per_page=per_page,
    )
    if include_gitlab_reddit:
        snapshots.update(extract_gitlab_reddit_snapshots(gitlab_url=gitlab_url, reddit_url=reddit_url))
    full_tasks = build_l2_tasks_from_snapshots(snapshots)
    smoke_tasks = select_smoke_subset(full_tasks)

    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "l2_snapshots.json").write_text(
        json.dumps(snapshots, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    (output_dir / "l2_full.json").write_text(
        json.dumps(full_tasks, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    (output_dir / "l2_smoke.json").write_text(
        json.dumps(smoke_tasks, indent=2, ensure_ascii=False), encoding="utf-8"
    )

    main_tasks = [t for t in full_tasks if t["batch"] == "l2_main"]
    summary = {
        "total_tasks": len(full_tasks),
        "main_tasks": len(main_tasks),
        "sanity_tasks": len(full_tasks) - len(main_tasks),
        "smoke_tasks": len(smoke_tasks),
        "by_domain": {
            d: sum(1 for t in main_tasks if t["domain"] == d)
            for d in ("sa_orders", "sa_products", "shop_my_orders", "shop_catalog", "gitlab_repo", "reddit_forum")
        },
        "by_predicate": {
            p: sum(1 for t in main_tasks if t["predicate_type"] == p)
            for p in ("top_k", "nth", "filter", "count", "sum")
        },
        "by_action_class": {
            a: sum(1 for t in main_tasks if t["action_class"] == a)
            for a in ("A_inline", "B_navigate")
        },
        "rest_verification": snapshots["rest_verification"],
    }
    return summary


def main(argv: list[str] | None = None) -> None:
    """CLI entrypoint for `envs/l2_builder.py`."""
    parser = argparse.ArgumentParser(description="L2 live DOM probe and task builder")
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_probe = sub.add_parser("probe", help="Probe live shopping_admin and shopping DOMs")
    p_probe.add_argument("--admin-url", default=DEFAULT_ADMIN_URL)
    p_probe.add_argument("--admin-base", default=DEFAULT_ADMIN_BASE)
    p_probe.add_argument("--shop-url", default=DEFAULT_SHOP_URL)
    p_probe.add_argument("--output", type=Path, default=Path("data/l2/dom_probe_report.json"))

    p_build = sub.add_parser("build", help="Extract snapshots, REST-verify, and export L2 tasks")
    p_build.add_argument("--admin-url", default=DEFAULT_ADMIN_URL)
    p_build.add_argument("--admin-base", default=DEFAULT_ADMIN_BASE)
    p_build.add_argument("--shop-url", default=DEFAULT_SHOP_URL)
    p_build.add_argument("--gitlab-url", default=DEFAULT_GITLAB_URL_L2)
    p_build.add_argument("--reddit-url", default=DEFAULT_REDDIT_URL_L2)
    p_build.add_argument("--output-dir", type=Path, default=Path("data/l2"))
    p_build.add_argument("--per-page", type=int, default=20)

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
    elif args.cmd == "build":
        summary = build_and_export(
            admin_url=args.admin_url,
            admin_base=args.admin_base,
            shop_url=args.shop_url,
            gitlab_url=args.gitlab_url,
            reddit_url=args.reddit_url,
            output_dir=args.output_dir,
            per_page=args.per_page,
        )
        print(f"Build completed -> {args.output_dir}")
        print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
