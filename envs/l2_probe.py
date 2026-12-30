"""Live WebArena DOM probing, first-page snapshot extraction, and Magento REST verification.

Separates Playwright/network scraping concerns from the offline deterministic L2 task
builder in `envs.l2_builder`.
"""

from __future__ import annotations

import json
import re
import urllib.parse
import urllib.request
from pathlib import Path
from typing import Any

from playwright.sync_api import sync_playwright

from envs.webarena_sites import (
    ADMIN_GRID_TABLE_SELECTOR,
    DEFAULT_ADMIN_BASE,
    DEFAULT_ADMIN_PASS,
    DEFAULT_ADMIN_URL,
    DEFAULT_ADMIN_USER,
    DEFAULT_GITLAB_URL,
    DEFAULT_REDDIT_URL,
    DEFAULT_SHOP_URL,
    ensure_admin_per_page,
    ensure_admin_sort_by_public_id,
    login_gitlab,
    login_reddit,
    login_shopping,
    login_shopping_admin,
    parse_currency,
    wait_admin_grid,
)

CATALOG_CATEGORIES: tuple[tuple[str, str], ...] = (
    ("beauty_personal_care", "/beauty-personal-care.html"),
    ("oral_care", "/beauty-personal-care/oral-care.html"),
    ("office_products", "/office-products.html"),
    ("health_household", "/health-household.html"),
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


def probe_live_dom(
    admin_url: str = DEFAULT_ADMIN_URL,
    admin_base: str = DEFAULT_ADMIN_BASE,
    shop_url: str = DEFAULT_SHOP_URL,
    output_path: Path | None = None,
) -> dict[str, Any]:
    """Run Playwright live DOM verification across Magento list pages and detail views."""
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


def extract_live_snapshots(
    admin_url: str = DEFAULT_ADMIN_URL,
    admin_base: str = DEFAULT_ADMIN_BASE,
    shop_url: str = DEFAULT_SHOP_URL,
    per_page: int = 20,
) -> dict[str, Any]:
    """Extract live first-page candidate snapshots from Magento pages and cross-check via REST."""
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

    snapshots["rest_verification"] = verify_snapshots_with_rest(
        admin_base=admin_base,
        orders=snapshots["sa_orders"],
        products=snapshots["sa_products"],
    )
    return snapshots


def extract_gitlab_reddit_snapshots(
    *,
    gitlab_url: str = DEFAULT_GITLAB_URL,
    reddit_url: str = DEFAULT_REDDIT_URL,
) -> dict[str, Any]:
    """Capture live first-page snapshots from GitLab (`/explore/projects?sort=stars_desc`) and Reddit."""
    gl_base = gitlab_url.rstrip("/")
    rd_base = reddit_url.rstrip("/")
    out: dict[str, Any] = {}

    with sync_playwright() as pw:
        browser = pw.chromium.launch(headless=True)
        page = browser.new_page(viewport={"width": 1280, "height": 900})

        login_gitlab(page, gitlab_url=gl_base)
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

        login_reddit(page, reddit_url=rd_base)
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

        for key, sub in (("reddit_relationship_advice", "relationship_advice"), ("reddit_movies", "movies")):
            page.goto(f"{rd_base}/f/{sub}/top", wait_until="networkidle", timeout=60000)
            raw_rd_cc = page.evaluate(
                """() => Array.from(document.querySelectorAll("article.submission")).map((art, idx) => {
                    const voteId = art.querySelector("form.vote")?.getAttribute("data-vote-id-value") || String(idx + 1);
                    const navHref = art.querySelector(".submission__nav a")?.getAttribute("href") || "";
                    const title = art.querySelector("a.submission__link")?.innerText.trim() || "";
                    const submitter = art.querySelector(".submission__submitter")?.innerText.trim() || "";
                    const ccRaw = art.querySelector(".submission__nav a strong")?.innerText.trim() || "";
                    return { idx: idx + 1, vote_id: voteId, nav_href: navHref, title, submitter, cc_raw: ccRaw };
                })"""
            )
            records_cc = []
            for r in raw_rd_cc:
                cc_int = int(re.sub(r"[^0-9]", "", r["cc_raw"]) or "0")
                if not r["title"] or cc_int <= 0 or not r["nav_href"]:
                    continue
                records_cc.append({
                    "entity_id": r["vote_id"],
                    "dom_id": str(r["vote_id"]),
                    "detail_url": f"__REDDIT__{r['nav_href']}",
                    "public": {"title": r["title"], "submitter": r["submitter"]},
                    "private": {"comment_count": cc_int},
                })
            out[key] = {"subreddit": sub, "start_url": f"__REDDIT__/f/{sub}/top", "records": records_cc}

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
