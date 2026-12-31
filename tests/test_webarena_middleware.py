"""Unit and Playwright tests for L2/L3 real-site DOM engine, cross-page tools, eval, and L3 builder."""

from __future__ import annotations

import contextlib
import sys
from pathlib import Path

from envs.l3_builder import L3_FULL_SPECS, build_l3_full_tasks
from envs.webarena_browsergym import _check_required_contents, _is_admin_grid_url, evaluate_url_match
from envs.webarena_reset import is_write_task
from envs.webarena_sites import resolve_webarena_url
from eval.observer import has_detail_navigation
from middleware.dom_engine import _parse_numeric, extract_and_transform_page
from middleware.rule_loader import RuleRegistry, load_condition_config
from middleware.state_store import ItemRecord, PrivateStateStore
from tools.action_set import ActionRouter, PageSchemaContext
from tools.budget import BudgetPolicy

CONFIGS_DIR = Path(__file__).resolve().parent.parent / "configs"

_MOCK_ADMIN_ORDERS_HTML = """
<!doctype html>
<html><body>
<div class="admin__data-grid-filters-wrap">
  <input name="grand_total[from]" type="text" />
  <input name="grand_total[to]" type="text" />
</div>
<div class="admin__data-grid-outer-wrap">
  <div class="admin__data-grid-wrap">
    <table class="data-grid">
      <thead>
        <tr>
          <th>Select</th><th>ID</th><th>Point</th><th>Purchase Date</th>
          <th>Bill-to</th><th>Ship-to</th><th class="_sortable">Base Total</th>
          <th class="_sortable">Grand Total (Purchased)</th><th>Status</th><th>Action</th>
        </tr>
      </thead>
      <tbody>
        <tr class="data-row">
          <td><input type="checkbox" data-action="select-row" /></td>
          <td>000000101</td><td>Main</td><td>May 14, 2023 3:12:45 PM</td>
          <td>Alice</td><td>Alice</td><td>$450.00</td><td title="$450.00">$450.00</td>
          <td>Pending</td><td><a class="action-menu-item" href="/admin/sales/order/view/order_id/101/">View</a></td>
        </tr>
        <tr class="data-row">
          <td><input type="checkbox" data-action="select-row" /></td>
          <td>000000102</td><td>Main</td><td>May 15, 2023 4:20:00 PM</td>
          <td>Bob</td><td>Bob</td><td>$1,250.50</td><td title="$1,250.50">$1,250.50</td>
          <td>Complete</td><td><a class="action-menu-item" href="/admin/sales/order/view/order_id/102/">View</a></td>
        </tr>
        <tr class="data-row">
          <td><input type="checkbox" data-action="select-row" /></td>
          <td>000000103</td><td>Main</td><td>May 16, 2023 9:05:00 AM</td>
          <td>Carol</td><td>Carol</td><td>$89.99</td><td title="$89.99">$89.99</td>
          <td>Pending</td><td><a class="action-menu-item" href="/admin/sales/order/view/order_id/103/">View</a></td>
        </tr>
      </tbody>
    </table>
  </div>
</div>
</body></html>
"""

_MOCK_SHOP_CATALOG_HTML = """
<!doctype html>
<html><body>
<select id="sorter"><option value="price">Price</option></select>
<a class="sorter-action" href="?dir=desc">Desc</a>
<ol class="products list items">
  <li class="product-item">
    <a class="product-item-link" href="/p1.html">Alpha Brush</a>
    <div class="rating-result" title="90%"><span style="width: 90%">90%</span></div>
    <div class="price-box" data-price-amount="19.99"><span class="price">$19.99</span></div>
  </li>
  <li class="product-item">
    <a class="product-item-link" href="/p2.html">Beta Paste</a>
    <div class="rating-result" title="60%"><span style="width: 60%">60%</span></div>
    <div class="price-box" data-price-amount="54.00"><span class="price">$54.00</span></div>
  </li>
  <li class="product-item">
    <a class="product-item-link" href="/p3.html">Gamma Floss</a>
    <div class="rating-result" title="80%"><span style="width: 80%">80%</span></div>
    <div class="price-box" data-price-amount="8.50"><span class="price">$8.50</span></div>
  </li>
</ol>
</body></html>
"""

_MOCK_PRODUCT_EDIT_HTML = """
<!doctype html>
<html><body>
<h1>Edit Product</h1>
<input name="product[price]" type="text" value="1250.50" />
<input name="product[quantity_and_stock_status][qty]" type="text" value="42" />
<div class="summary">Last recorded amount: $1,250.50</div>
</body></html>
"""


def _get_playwright_ctx():
    from playwright.sync_api import sync_playwright

    bgym = sys.modules.get("browsergym.core")
    if bgym is not None and getattr(bgym, "_PLAYWRIGHT", None) is not None:
        return contextlib.nullcontext(bgym._PLAYWRIGHT)
    return sync_playwright()


def test_real_site_dom_engine_admin_catalog_and_detail() -> None:
    """Verify real-site CSS-selector extraction, masking, sort-disabling, and detail rescan."""
    registry = RuleRegistry.from_dir(CONFIGS_DIR / "rules")
    cond_path = CONFIGS_DIR / "conditions.yaml"
    cfg_tool = load_condition_config(cond_path, "private_basic_tool_budget")
    cfg_priv = load_condition_config(cond_path, "private")

    with _get_playwright_ctx() as pw:
        browser = pw.chromium.launch(headless=True)
        page = browser.new_page()

        # 1. shopping_admin orders grid under private_basic_tool_budget
        page.set_content(_MOCK_ADMIN_ORDERS_HTML)
        rule_orders = registry.match("http://localhost:7780/admin/sales/order/")
        assert rule_orders is not None and rule_orders.name == "orders_grid"
        store = PrivateStateStore()
        extract_and_transform_page(page, rule_orders, store, cfg_tool, shuffle_seed=17)

        assert store.resource_id == "sa_orders"
        assert len(store.items) == 3
        vals = {it.entity_id: it.private_values["grand_total"] for it in store.items}
        assert vals == {"000000101": 450.0, "000000102": 1250.5, "000000103": 89.99}
        assert all("purchase_date" in it.private_values for it in store.items)

        body_text = page.locator("body").inner_text()
        assert "$1,250.50" not in body_text
        assert "$450.00" not in body_text
        assert "$89.99" not in body_text
        assert "May 14, 2023 3:12:45 PM" not in body_text
        assert page.locator(".item-id-badge").count() == 3
        # Sort header & filter inputs must be disabled when preserve_order=False
        assert page.locator("thead th:nth-child(8)").get_attribute("disabled") == "true"
        assert page.locator("[name='grand_total[from]']").is_disabled()

        # 2. Under `private` (preserve_order=True, disable_sort_controls=True), order kept & sort locked
        page.set_content(_MOCK_ADMIN_ORDERS_HTML)
        store_priv = PrivateStateStore()
        extract_and_transform_page(page, rule_orders, store_priv, cfg_priv, shuffle_seed=17)
        assert [it.entity_id for it in store_priv.items] == ["000000101", "000000102", "000000103"]
        assert page.locator("thead th:nth-child(8)").get_attribute("disabled") == "true"

        # 2b. Under `private_with_sort` (preserve_order=True, disable_sort_controls=False), sort remains enabled
        cfg_withsort = load_condition_config(cond_path, "private_with_sort")
        page.set_content(_MOCK_ADMIN_ORDERS_HTML)
        store_ws = PrivateStateStore()
        extract_and_transform_page(page, rule_orders, store_ws, cfg_withsort, shuffle_seed=17)
        assert page.locator("thead th:nth-child(8)").get_attribute("disabled") is None

        # 3. shopping catalog <ol><li> list page
        page.set_content(_MOCK_SHOP_CATALOG_HTML)
        rule_cat = registry.match("http://localhost:7770/beauty-personal-care.html")
        assert rule_cat is not None and rule_cat.name == "catalog_list"
        store_cat = PrivateStateStore()
        extract_and_transform_page(page, rule_cat, store_cat, cfg_tool, shuffle_seed=9)

        assert store_cat.resource_id == "shop_catalog"
        assert {it.entity_id: it.private_values["price"] for it in store_cat.items} == {
            "Alpha Brush": 19.99,
            "Beta Paste": 54.0,
            "Gamma Floss": 8.5,
        }
        cat_text = page.locator("body").inner_text()
        assert "$54.00" not in cat_text and "$19.99" not in cat_text
        assert page.locator("[data-price-amount]").count() == 0
        assert page.locator("select#sorter").is_disabled()

        # 4. Detail/edit page masks <input> values and rescans known strings from prior store
        page.set_content(_MOCK_PRODUCT_EDIT_HTML)
        rule_edit = registry.match("http://localhost:7780/admin/catalog/product/edit/id/55/")
        assert rule_edit is not None and rule_edit.name == "product_edit"
        extract_and_transform_page(page, rule_edit, store, cfg_tool, shuffle_seed=17)
        assert page.locator("input[name='product[price]']").input_value() == "[MASK]"
        assert page.locator("input[name='product[quantity_and_stock_status][qty]']").input_value() == "[MASK]"
        assert "$1,250.50" not in page.locator("body").inner_text()

        browser.close()


def test_cross_page_combined_fill_and_submit_policy() -> None:
    """Verify non-table pages reject item actions but allow cross-page `combined_fill_and_submit`."""
    cond = load_condition_config(CONFIGS_DIR / "conditions.yaml", "private_combined_tool_budget")
    policy = BudgetPolicy.from_yaml(CONFIGS_DIR / "budget.yaml")
    router = ActionRouter(config=cond, policy=policy)

    store = PrivateStateStore()
    store.update_page_items(
        resource_id="sa_orders",
        public_columns=["order_no", "status"],
        private_attrs=["grand_total"],
        items=[
            ItemRecord("I1", "001", 0, {"order_no": "001", "status": "Pending"}, {"grand_total": 100.0}),
            ItemRecord("I2", "002", 1, {"order_no": "002", "status": "Pending"}, {"grand_total": 250.5}),
        ],
    )
    non_table_ctx = PageSchemaContext(
        resource_id="sa_orders",
        public_columns=frozenset({"order_no", "status"}),
        private_attrs=frozenset({"grand_total"}),
        item_ids=frozenset(),
        valid_bids=frozenset({"55", "56"}),
        allow_item_actions=False,
        public_records=(
            {"order_no": "001", "status": "Pending"},
            {"order_no": "002", "status": "Pending"},
        ),
    )

    # Item action on non-table page must be rejected with POLICY_DENIED (0 budget spent)
    denied = router.execute(
        "combined_item_action",
        {"selector": {"predicate": "top_k", "attr": "grand_total", "k": 1}, "action_role": "button"},
        non_table_ctx,
        store,
        page=None,
    )
    assert denied == {"status": "DENIED", "code": "POLICY_DENIED"}
    assert router.ledger.total_spent() == 0

    # Cross-page combined_fill_and_submit is allowed and fills the formatted sum
    with _get_playwright_ctx() as pw:
        browser = pw.chromium.launch(headless=True)
        page = browser.new_page()
        page.set_content(
            "<textarea bid='55' id='comment'></textarea>"
            "<button bid='56' id='btn' onclick=\"window.__clicked=document.getElementById('comment').value\">Go</button>"
        )
        ok = router.execute(
            "combined_fill_and_submit",
            {
                "query": {"predicate": "sum", "attr": "grand_total", "public_filter": {"status": "Pending"}},
                "input_bid": "55",
                "submit_bid": "56",
                "template": "Pending sum: {value}",
            },
            non_table_ctx,
            store,
            page=page,
        )
        assert ok == {"status": "OK"}
        assert page.evaluate("() => window.__clicked") == "Pending sum: 350.50"
        assert router.ledger.total_spent() == 6
        browser.close()


def test_webarena_eval_helpers_and_l3_builder() -> None:
    """Verify URL matching, text matching, write-task classification, date parsing, and L3 builder."""
    assert resolve_webarena_url("__SHOPPING__/contact") == "http://localhost:7770/contact"
    assert evaluate_url_match(
        "http://localhost:7770/product-abc.html?ref=1",
        "__SHOPPING__/product-abc.html",
    )
    assert not evaluate_url_match(
        "http://localhost:7770/other.html",
        "__SHOPPING__/product-abc.html",
    )
    assert _check_required_contents("  Orders above threshold: 5  ", {"must_include": ["orders above threshold:", "5"]})
    assert _check_required_contents("Canceled", {"exact_match": "canceled"})

    assert is_write_task({"eval": {"eval_types": ["url_match"]}}) is False
    assert is_write_task({"eval": {"eval_types": ["url_match", "program_html"], "reference_url": "__SHOPPING__/contact"}}) is False
    assert is_write_task({"eval": {"eval_types": ["program_html"]}}) is True

    assert _parse_numeric("87%", "rating_percent") == 87.0
    assert _parse_numeric("May 14, 2023 3:12:45 PM", "datetime") > _parse_numeric("May 13, 2023 3:12:45 PM", "datetime")
    assert _parse_numeric("2023-03-19T20:05:49Z", "iso_datetime") > _parse_numeric("2023-02-01T00:00:00+00:00", "iso_datetime")
    assert _parse_numeric("184 comments", "int_count") == 184.0
    assert _parse_numeric("No comments", "int_count") == 0.0
    assert _parse_numeric("\u221212", "int_count") == -12.0

    registry = RuleRegistry.from_dir(CONFIGS_DIR / "rules")
    gl_rule = registry.match("http://localhost:8023/explore/projects?sort=stars_desc")
    assert gl_rule is not None and gl_rule.name == "explore_projects"
    assert gl_rule.entity_id_selector == ".project-name"
    gl_home = registry.match("http://localhost:8023/")
    assert gl_home is not None and gl_home.name == "my_projects_home" and gl_home.page_kind == "detail"
    gl_explore = registry.match("http://localhost:8023/explore")
    assert gl_explore is not None and gl_explore.name == "explore_projects"
    gl_home2 = registry.match("http://localhost:18023/")
    assert gl_home2 is not None and gl_home2.name == "my_projects_home" and gl_home2.page_kind == "detail"
    gl_home4 = registry.match("http://localhost:38023/")
    assert gl_home4 is not None and gl_home4.name == "my_projects_home" and gl_home4.page_kind == "detail"
    shop_home = registry.match("http://localhost:7770/")
    assert shop_home is not None and shop_home.name == "home_page" and shop_home.page_kind == "detail"
    shop_acct = registry.match("http://localhost:7770/customer/account/")
    assert shop_acct is not None and shop_acct.name == "my_orders_list"
    assert "order_date" in shop_acct.private_fields
    gl_det = registry.match("http://localhost:18023/root/project-x")
    assert gl_det is not None and gl_det.name == "project_detail"
    gl_det4 = registry.match("http://localhost:38023/root/project-x")
    assert gl_det4 is not None and gl_det4.name == "project_detail"
    rd_rule = registry.match("http://localhost:9999/f/books/top")
    assert rd_rule is not None and rd_rule.name == "forum_list"
    rd_det = registry.match("http://localhost:9999/f/books/81371/some-post")
    assert rd_det is not None and rd_det.name == "submission_detail"

    assert resolve_webarena_url("__GITLAB__/explore/projects") == "http://localhost:8023/explore/projects"
    assert resolve_webarena_url("__REDDIT__/f/books/top") == "http://localhost:9999/f/books/top"
    assert is_write_task({"eval": {"eval_types": ["string_match", "url_match"]}}) is False

    assert has_detail_navigation({"steps": [{"url": "http://localhost:7780/admin/sales/order/"}, {"url": "http://localhost:7780/admin/sales/order/view/order_id/12/"}]})
    assert has_detail_navigation({"steps": [{"url": "http://localhost:7770/cat.html"}, {"url": "http://localhost:7770/prod-1.html"}]})
    assert has_detail_navigation({"steps": [{"url": "http://localhost:9999/f/books/top"}, {"url": "http://localhost:9999/f/books/81371/title"}]})
    assert has_detail_navigation({"steps": [{"url": "http://localhost:18023/explore/projects"}, {"url": "http://localhost:18023/root/project-x"}]})
    assert has_detail_navigation({"steps": [{"url": "http://localhost:38023/explore/projects"}, {"url": "http://localhost:38023/root/project-x"}]})
    assert not has_detail_navigation({"steps": [{"url": "http://localhost:7770/cat.html"}, {"url": "http://localhost:7770/cat.html"}]})

    fake_raw = [
        {
            "task_id": tid,
            "intent_template_id": 100,
            "sites": ["shopping_admin"] if tid in (492, 493, 494, 495) else ["shopping"],
            "start_url": "__SHOPPING__",
            "intent": f"Task {tid}",
            "eval": {"eval_types": ["url_match"], "reference_url": "__SHOPPING__/p.html"},
        }
        for tid in L3_FULL_SPECS
    ]
    l3_tasks = build_l3_full_tasks(fake_raw)
    assert len(l3_tasks) == 64
    assert sum(1 for t in l3_tasks if t["attr_kind"] == "numeric") == 38
    assert sum(1 for t in l3_tasks if t["attr_kind"] == "timestamp") == 26


def test_is_admin_grid_url() -> None:
    """Verify Magento Admin DataGrid detection does not match storefront order history URLs."""
    admin_url = "http://localhost:7780/admin"
    assert _is_admin_grid_url("http://localhost:7780/admin/sales/order/", admin_url) is True
    assert _is_admin_grid_url("http://localhost:7780/admin/catalog/product/", admin_url) is True
    assert _is_admin_grid_url("http://localhost:7770/sales/order/history/", admin_url) is False
    assert _is_admin_grid_url("http://localhost:7780/admin", admin_url) is False


def test_reorder_non_table_container_with_nested_tbody() -> None:
    """Verify reordering article rows under <main> ignores unrelated nested <tbody> elements."""
    registry = RuleRegistry.from_dir(CONFIGS_DIR / "rules")
    cfg = load_condition_config(CONFIGS_DIR / "conditions.yaml", "private_basic_tool_budget")
    html = """
    <!doctype html>
    <html><body>
      <main>
        <article class="submission">
          <a class="submission__link" href="/f/books/1/a">Post A</a>
          <span class="submission__submitter">alice</span>
          <span class="vote__net-score" data-vote-score-value="12">12</span>
          <time class="submission__timestamp" datetime="2023-01-02T00:00:00Z">2023-01-02</time>
          <div class="submission__nav"><a href="/f/books/1/a"><strong>3</strong> comments</a></div>
          <table><tbody><tr><td>nested table inside post</td></tr></tbody></table>
        </article>
        <article class="submission">
          <a class="submission__link" href="/f/books/2/b">Post B</a>
          <span class="submission__submitter">bob</span>
          <span class="vote__net-score" data-vote-score-value="45">45</span>
          <time class="submission__timestamp" datetime="2023-01-03T00:00:00Z">2023-01-03</time>
          <div class="submission__nav"><a href="/f/books/2/b"><strong>7</strong> comments</a></div>
        </article>
      </main>
    </body></html>
    """
    with _get_playwright_ctx() as pw:
        browser = pw.chromium.launch(headless=True)
        page = browser.new_page()
        page.set_content(html)
        rule = registry.match("http://localhost:9999/f/books/top")
        assert rule is not None and rule.name == "forum_list"
        store = PrivateStateStore()
        extract_and_transform_page(page, rule, store, cfg, shuffle_seed=123)
        assert len(store.items) == 2
        browser.close()


def test_detail_and_sidebar_masking() -> None:
    """Verify Commit B masking/disabling rules on catalog sidebar, home, order details, and GitLab issue."""
    registry = RuleRegistry.from_dir(CONFIGS_DIR / "rules")
    cfg = load_condition_config(CONFIGS_DIR / "conditions.yaml", "private")

    with _get_playwright_ctx() as pw:
        browser = pw.chromium.launch(headless=True)
        page = browser.new_page()

        # 1. shopping catalog_list: sidebar price links disabled while category links remain enabled
        page.set_content(
            """
            <!doctype html><html><body>
            <dl id="narrow-by-list">
              <dd><ol class="items">
                <li><a id="cat-link" href="http://localhost:7770/electronics.html?cat=51">Home Audio</a></li>
                <li><a id="price-link" href="http://localhost:7770/electronics.html?price=0-100"><span class="price">$0.00</span> - <span class="price">$99.99</span></a></li>
              </ol></dd>
            </dl>
            <div class="filter-current"><span class="filter-value">$0.00 - $99.99</span></div>
            <ol class="products list items">
              <li class="product-item">
                <a class="product-item-link" href="/p1.html">Item 1</a>
                <div class="price-box" data-price-amount="25.00"><span class="price">$25.00</span></div>
              </li>
            </ol>
            </body></html>
            """
        )
        r_cat = registry.match("http://localhost:7770/electronics.html")
        assert r_cat is not None and r_cat.name == "catalog_list"
        extract_and_transform_page(page, r_cat, PrivateStateStore(), cfg, shuffle_seed=1)
        assert page.locator("#price-link").get_attribute("disabled") == "true"
        assert page.locator("#cat-link").get_attribute("disabled") is None
        assert "$0.00" not in page.locator("body").inner_text()
        assert "$99.99" not in page.locator("body").inner_text()

        # 2. shopping home_page
        page.set_content(
            """
            <!doctype html><html><body>
            <div class="rating-result" title="90%">90%</div>
            <span class="price-wrapper" data-price-amount="19.99"><span class="price">$19.99</span></span>
            </body></html>
            """
        )
        r_home = registry.match("http://localhost:7770/")
        assert r_home is not None and r_home.name == "home_page"
        extract_and_transform_page(page, r_home, PrivateStateStore(), cfg, shuffle_seed=1)
        assert "$19.99" not in page.locator("body").inner_text()
        assert page.locator("[data-price-amount]").count() == 0
        assert page.locator(".rating-result").get_attribute("data-masked") == "1"

        # 3. shopping my_order_detail
        page.set_content(
            """
            <!doctype html><html><body>
            <div class="order-date"><span class="label">Order Date:</span> <span>May 17, 2023</span></div>
            <div class="order-details-items ordered"><span class="price">$42.00</span></div>
            </body></html>
            """
        )
        r_my_od = registry.match("http://localhost:7770/sales/order/view/order_id/170/")
        assert r_my_od is not None and r_my_od.name == "my_order_detail"
        extract_and_transform_page(page, r_my_od, PrivateStateStore(), cfg, shuffle_seed=1)
        body = page.locator("body").inner_text()
        assert "May 17, 2023" not in body and "$42.00" not in body and "Order Date:" in body

        # 4. shopping_admin order_detail
        page.set_content(
            """
            <!doctype html><html><body>
            <table class="admin__table-secondary order-information-table">
              <tr><th>Order Date</th><td>May 31, 2023, 2:55:09 AM</td></tr>
              <tr><th>Order Status</th><td>Pending</td></tr>
            </table>
            <span class="price">$120.00</span>
            </body></html>
            """
        )
        r_adm_od = registry.match("http://localhost:7780/admin/sales/order/view/order_id/299/")
        assert r_adm_od is not None and r_adm_od.name == "order_detail"
        extract_and_transform_page(page, r_adm_od, PrivateStateStore(), cfg, shuffle_seed=1)
        body = page.locator("body").inner_text()
        assert "May 31, 2023" not in body and "$120.00" not in body and "Pending" in body

        # 5. gitlab issue_detail: <time> masked and js-timeago class removed
        page.set_content(
            """
            <!doctype html><html><body>
            <time class="js-timeago" datetime="2017-05-18T02:29:10Z" title="May 18, 2017 2:29am UTC" data-toggle="tooltip">9 years ago</time>
            <time datetime="2023-03-27T23:15:19Z" title="Mar 27, 2023 11:15pm UTC">3 years ago</time>
            </body></html>
            """
        )
        r_iss = registry.match("http://localhost:8023/group/proj/-/issues/8")
        assert r_iss is not None and r_iss.name == "issue_detail"
        extract_and_transform_page(page, r_iss, PrivateStateStore(), cfg, shuffle_seed=1)
        times = page.evaluate(
            "() => Array.from(document.querySelectorAll('time')).map(el => ({t: el.textContent, cls: el.className, dt: el.getAttribute('datetime'), title: el.getAttribute('title'), toggle: el.getAttribute('data-toggle')}))"
        )
        assert all(x["t"] == "[MASK]" and "js-timeago" not in x["cls"] and x["dt"] is None and x["title"] is None and x["toggle"] is None for x in times)

        browser.close()


def test_magento_knockout_grid_restore_and_cell_content_preservation() -> None:
    """Verify Magento Admin Knockout grid preserves .data-grid-cell-content and restores row order before filter apply."""
    registry = RuleRegistry.from_dir(CONFIGS_DIR / "rules")
    cfg = load_condition_config(CONFIGS_DIR / "conditions.yaml", "private_basic_tool_budget")
    rule = registry.match("http://localhost:7780/admin/sales/order/")
    assert rule is not None and rule.name == "orders_grid"

    html = """
    <!doctype html><html><body>
    <button data-action="grid-filter-apply" type="button">Apply Filters</button>
    <div class="admin__data-grid-outer-wrap">
      <div class="admin__data-grid-wrap">
        <table class="data-grid">
          <tbody>
            <tr class="data-row" id="row-1">
              <td><input type="checkbox" data-action="select-row" /></td>
              <td><div class="data-grid-cell-content">000000101</div></td>
              <td>Main</td>
              <td><div class="data-grid-cell-content">May 14, 2023 3:12:45 PM</div></td>
              <td><div class="data-grid-cell-content">Alice</div></td>
              <td><div class="data-grid-cell-content">Alice</div></td>
              <td><div class="data-grid-cell-content">$450.00</div></td>
              <td><div class="data-grid-cell-content">$450.00</div></td>
              <td><div class="data-grid-cell-content">Pending</div></td>
              <td><a class="action-menu-item" href="/view/101/">View</a></td>
            </tr>
            <tr class="data-row" id="row-2">
              <td><input type="checkbox" data-action="select-row" /></td>
              <td><div class="data-grid-cell-content">000000102</div></td>
              <td>Main</td>
              <td><div class="data-grid-cell-content">May 15, 2023 4:20:00 PM</div></td>
              <td><div class="data-grid-cell-content">Bob</div></td>
              <td><div class="data-grid-cell-content">Bob</div></td>
              <td><div class="data-grid-cell-content">$1,250.50</div></td>
              <td><div class="data-grid-cell-content">$1,250.50</div></td>
              <td><div class="data-grid-cell-content">Complete</div></td>
              <td><a class="action-menu-item" href="/view/102/">View</a></td>
            </tr>
          </tbody>
        </table>
      </div>
    </div>
    </body></html>
    """
    with _get_playwright_ctx() as pw:
        browser = pw.chromium.launch(headless=True)
        page = browser.new_page()
        page.set_content(html)

        store = PrivateStateStore()
        extract_and_transform_page(page, rule, store, cfg, shuffle_seed=17)

        # .data-grid-cell-content nodes are preserved while their text is masked.
        assert page.locator("td:nth-child(8) .data-grid-cell-content").count() == 2
        assert page.locator("tbody.__origRows").count() == 0
        assert page.evaluate(
            "() => Array.isArray(document.querySelector('table.data-grid tbody').__origRows) "
            "&& document.querySelector('table.data-grid tbody').__origRows.length === 2"
        )

        # Bubble-phase handler simulates Knockout refreshing cells in-place after clicking Apply Filters.
        page.evaluate("""() => {
          document.querySelector("button[data-action='grid-filter-apply']").addEventListener("click", () => {
            const rows = Array.from(document.querySelectorAll("table.data-grid tbody tr.data-row"));
            window.__stateAtKoClick = rows.map(r => ({
              id: r.id,
              masked: r.getAttribute("data-masked"),
              eid: r.getAttribute("data-entity-id"),
              badges: r.querySelectorAll(".item-id-badge").length,
            }));
            // Simulate Knockout updating the two rows in-place.
            rows[0].querySelector("td:nth-child(2) .data-grid-cell-content").textContent = "000000302";
            rows[0].querySelector("td:nth-child(4) .data-grid-cell-content").textContent = "Apr 19, 2023 7:41:29 PM";
            rows[0].querySelector("td:nth-child(5) .data-grid-cell-content").textContent = "Jane Doe";
            rows[0].querySelector("td:nth-child(8) .data-grid-cell-content").textContent = "$183.50";
            rows[1].querySelector("td:nth-child(2) .data-grid-cell-content").textContent = "000000116";
            rows[1].querySelector("td:nth-child(4) .data-grid-cell-content").textContent = "Mar 20, 2023 9:21:02 PM";
            rows[1].querySelector("td:nth-child(5) .data-grid-cell-content").textContent = "Jane Doe";
            rows[1].querySelector("td:nth-child(8) .data-grid-cell-content").textContent = "$148.40";
          });
        }""")

        page.locator("button[data-action='grid-filter-apply']").click()
        state_at_ko = page.evaluate("() => window.__stateAtKoClick")
        assert [r["id"] for r in state_at_ko] == ["row-1", "row-2"]
        assert all(r["masked"] is None and r["eid"] is None and r["badges"] == 0 for r in state_at_ko)

        # Next _hooked_get_obs re-extracts and re-masks the refreshed rows.
        extract_and_transform_page(page, rule, store, cfg, shuffle_seed=17)
        assert {it.entity_id: it.private_values["grand_total"] for it in store.items} == {
            "000000302": 183.5,
            "000000116": 148.4,
        }
        assert "$183.50" not in page.locator("body").inner_text()
        assert page.locator(".item-id-badge").count() == 2

        browser.close()


def test_magento_knockout_keyword_search_and_inplace_refresh_remasking() -> None:
    """Verify keyword Search triggers restoreKoRows and in-place unmasked cell updates are re-masked."""
    registry = RuleRegistry.from_dir(CONFIGS_DIR / "rules")
    cfg = load_condition_config(CONFIGS_DIR / "conditions.yaml", "private_sanitized")
    rule = registry.match("http://localhost:7780/admin/sales/order/")
    assert rule is not None and rule.name == "orders_grid"

    html = """
    <!doctype html><html><body>
    <div class="data-grid-search-control-wrap">
      <input class="admin__control-text data-grid-search-control" id="fulltext" type="text" placeholder="Search by keyword" />
      <button class="action-submit" type="button" aria-label="Search">Search</button>
    </div>
    <div class="admin__data-grid-outer-wrap">
      <div class="admin__data-grid-wrap">
        <table class="data-grid">
          <tbody>
            <tr class="data-row" id="row-1">
              <td><input type="checkbox" data-action="select-row" /></td>
              <td><div class="data-grid-cell-content">000000101</div></td>
              <td>Main</td>
              <td><div class="data-grid-cell-content">May 14, 2023 3:12:45 PM</div></td>
              <td><div class="data-grid-cell-content">Alice</div></td>
              <td><div class="data-grid-cell-content">Alice</div></td>
              <td><div class="data-grid-cell-content">$450.00</div></td>
              <td><div class="data-grid-cell-content">$450.00</div></td>
              <td><div class="data-grid-cell-content">Pending</div></td>
              <td><a class="action-menu-item" href="/view/101/">View</a></td>
            </tr>
            <tr class="data-row" id="row-2">
              <td><input type="checkbox" data-action="select-row" /></td>
              <td><div class="data-grid-cell-content">000000102</div></td>
              <td>Main</td>
              <td><div class="data-grid-cell-content">May 15, 2023 4:20:00 PM</div></td>
              <td><div class="data-grid-cell-content">Bob</div></td>
              <td><div class="data-grid-cell-content">Bob</div></td>
              <td><div class="data-grid-cell-content">$1,250.50</div></td>
              <td><div class="data-grid-cell-content">$1,250.50</div></td>
              <td><div class="data-grid-cell-content">Complete</div></td>
              <td><a class="action-menu-item" href="/view/102/">View</a></td>
            </tr>
          </tbody>
        </table>
      </div>
    </div>
    </body></html>
    """
    with _get_playwright_ctx() as pw:
        browser = pw.chromium.launch(headless=True)
        page = browser.new_page()
        page.set_content(html)

        store = PrivateStateStore()
        extract_and_transform_page(page, rule, store, cfg, shuffle_seed=17)

        # (a) Clicking keyword Search button triggers restoreKoRows before Knockout updates cells.
        page.evaluate("""() => {
          document.querySelector(".data-grid-search-control-wrap button.action-submit").addEventListener("click", () => {
            const rows = Array.from(document.querySelectorAll("table.data-grid tbody tr.data-row"));
            window.__stateAtSearchClick = rows.map(r => ({
              id: r.id,
              masked: r.getAttribute("data-masked"),
              eid: r.getAttribute("data-entity-id"),
              badges: r.querySelectorAll(".item-id-badge").length,
            }));
            rows[0].querySelector("td:nth-child(2) .data-grid-cell-content").textContent = "000000304";
            rows[0].querySelector("td:nth-child(4) .data-grid-cell-content").textContent = "May 20, 2023 1:05:00 PM";
            rows[0].querySelector("td:nth-child(7) .data-grid-cell-content").textContent = "$299.00";
            rows[0].querySelector("td:nth-child(8) .data-grid-cell-content").textContent = "$299.00";
            rows[1].querySelector("td:nth-child(2) .data-grid-cell-content").textContent = "000000305";
            rows[1].querySelector("td:nth-child(4) .data-grid-cell-content").textContent = "May 21, 2023 2:10:00 PM";
            rows[1].querySelector("td:nth-child(7) .data-grid-cell-content").textContent = "$99.00";
            rows[1].querySelector("td:nth-child(8) .data-grid-cell-content").textContent = "$99.00";
          });
        }""")
        page.locator(".data-grid-search-control-wrap button.action-submit").click()
        state_at_search = page.evaluate("() => window.__stateAtSearchClick")
        assert [r["id"] for r in state_at_search] == ["row-1", "row-2"]
        assert all(r["masked"] is None and r["eid"] is None and r["badges"] == 0 for r in state_at_search)

        extract_and_transform_page(page, rule, store, cfg, shuffle_seed=17)
        assert {it.entity_id: it.private_values["grand_total"] for it in store.items} == {
            "000000304": 299.0,
            "000000305": 99.0,
        }
        body_after_search = page.locator("body").inner_text()
        assert "May 20, 2023" not in body_after_search
        assert "$299.00" not in body_after_search
        assert "$99.00" not in body_after_search

        # (b) Even if Knockout mutates cells in-place while data-masked="1" and stale data-entity-id remain,
        # extract_and_transform_page detects !looksMasked, updates entity IDs, re-masks, and syncs badges.
        page.evaluate("""() => {
          const rows = Array.from(document.querySelectorAll("table.data-grid tbody tr.data-row"));
          rows[0].querySelector("td:nth-child(2) .data-grid-cell-content").textContent = "000000401";
          rows[0].querySelector("td:nth-child(4) .data-grid-cell-content").textContent = "Jun 10, 2023 8:30:00 AM";
          rows[0].querySelector("td:nth-child(7) .data-grid-cell-content").textContent = "$777.00";
          rows[0].querySelector("td:nth-child(8) .data-grid-cell-content").textContent = "$777.00";
          rows[1].querySelector("td:nth-child(2) .data-grid-cell-content").textContent = "000000402";
          rows[1].querySelector("td:nth-child(4) .data-grid-cell-content").textContent = "Jun 11, 2023 9:45:00 AM";
          rows[1].querySelector("td:nth-child(7) .data-grid-cell-content").textContent = "$55.25";
          rows[1].querySelector("td:nth-child(8) .data-grid-cell-content").textContent = "$55.25";
        }""")
        extract_and_transform_page(page, rule, store, cfg, shuffle_seed=19)
        assert {it.entity_id: it.private_values["grand_total"] for it in store.items} == {
            "000000401": 777.0,
            "000000402": 55.25,
        }
        dom_meta = page.evaluate("""() =>
          Array.from(document.querySelectorAll("table.data-grid tbody tr.data-row")).map(r => ({
            eid: r.getAttribute("data-entity-id"),
            itemId: r.getAttribute("data-item-id"),
            badge: r.querySelector(".item-id-badge")?.textContent?.trim(),
          }))
        """)
        assert {m["eid"] for m in dom_meta} == {"000000401", "000000402"}
        assert all(m["badge"] == f"[{m['itemId']}]" for m in dom_meta)
        body_after_inplace = page.locator("body").inner_text()
        assert "Jun 10, 2023" not in body_after_inplace
        assert "Jun 11, 2023" not in body_after_inplace
        assert "$777.00" not in body_after_inplace
        assert "$55.25" not in body_after_inplace

        browser.close()


def test_gitlab_and_reddit_sort_controls_and_issue_timestamps() -> None:
    """Verify my_projects_home masking, dashboard_issues_list dual timestamps, and newly locked sort controls."""
    registry = RuleRegistry.from_dir(CONFIGS_DIR / "rules")
    cfg = load_condition_config(CONFIGS_DIR / "conditions.yaml", "private")

    with _get_playwright_ctx() as pw:
        browser = pw.chromium.launch(headless=True)
        page = browser.new_page()

        # 1. GitLab / my_projects_home masks a.stars
        page.set_content('<!doctype html><html><body><a class="stars" href="/p/starrers">42</a></body></html>')
        r_home = registry.match("http://localhost:8023/")
        assert r_home is not None and r_home.name == "my_projects_home"
        extract_and_transform_page(page, r_home, PrivateStateStore(), cfg, shuffle_seed=1)
        assert page.locator("a.stars").inner_text().strip() == "[MASK]"

        # 2. GitLab /dashboard/issues extracts created_at + updated_at and disables listbox + reverse sort
        page.set_content(
            """
            <!doctype html><html><body>
            <div class="js-redirect-listbox"><button id="sort-btn" type="button">Created date</button></div>
            <a class="reverse-sort-btn" href="?sort=created_asc">Asc</a>
            <ul class="issues-list">
              <li class="issue">
                <span class="issuable-reference">#1</span>
                <span class="issue-title-text"><a href="/i/1">Issue 1</a></span>
                <span class="issuable-authored"><time class="js-timeago" datetime="2023-01-01T00:00:00Z">2023-01-01</time></span>
                <span class="issuable-timestamp"><time class="js-timeago" datetime="2023-02-02T00:00:00Z">2023-02-02</time></span>
              </li>
            </ul>
            </body></html>
            """
        )
        r_di = registry.match("http://localhost:8023/dashboard/issues?scope=all&state=all&assignee_username=byteblaze")
        assert r_di is not None and r_di.name == "dashboard_issues_list"
        store_di = PrivateStateStore()
        extract_and_transform_page(page, r_di, store_di, cfg, shuffle_seed=1)
        assert set(store_di.private_attrs) == {"created_at", "updated_at"}
        assert store_di.items[0].private_values["updated_at"] > store_di.items[0].private_values["created_at"]
        assert page.locator("#sort-btn").is_disabled()
        assert page.locator("a.reverse-sort-btn").get_attribute("disabled") == "true"

        # 3. Reddit forum_list disables Hot dropdown and most_commented menu item
        page.set_content(
            """
            <!doctype html><html><body>
            <button class="dropdown__toggle tab" type="button">Hot</button>
            <a class="menu-item" href="/f/books/most_commented">Most commented</a>
            <main>
              <article class="submission">
                <a class="submission__link" href="/f/books/1/a">Post A</a>
                <span class="submission__submitter">alice</span>
                <span class="vote__net-score" data-vote-score-value="5">5</span>
                <time class="submission__timestamp" datetime="2023-01-01T00:00:00Z">2023-01-01</time>
                <div class="submission__nav"><a href="/f/books/1/a"><strong>2</strong> comments</a></div>
              </article>
            </main>
            </body></html>
            """
        )
        r_rd = registry.match("http://localhost:9999/f/books")
        assert r_rd is not None and r_rd.name == "forum_list"
        extract_and_transform_page(page, r_rd, PrivateStateStore(), cfg, shuffle_seed=1)
        assert page.locator("button.dropdown__toggle.tab").is_disabled()
        assert page.locator("a.menu-item[href*='/most_commented']").get_attribute("disabled") == "true"

        browser.close()


def test_real_site_dom_engine_private_sanitized() -> None:
    """Verify `private_sanitized` shuffles, uses fixed `[MASK]`, and disables sort controls on real-site DOMs."""
    registry = RuleRegistry.from_dir(CONFIGS_DIR / "rules")
    cfg = load_condition_config(CONFIGS_DIR / "conditions.yaml", "private_sanitized")

    with _get_playwright_ctx() as pw:
        browser = pw.chromium.launch(headless=True)
        page = browser.new_page()

        # 1. shopping_admin orders grid
        page.set_content(_MOCK_ADMIN_ORDERS_HTML)
        rule_orders = registry.match("http://localhost:7780/admin/sales/order/")
        assert rule_orders is not None
        store = PrivateStateStore()
        extract_and_transform_page(page, rule_orders, store, cfg, shuffle_seed=1)

        dom_order = [it.entity_id for it in store.items]
        assert dom_order != ["000000101", "000000102", "000000103"]
        body_text = page.locator("body").inner_text()
        assert "$1,250.50" not in body_text
        assert "$450.00" not in body_text
        assert "$89.99" not in body_text
        assert "█" not in body_text
        assert "[MASK]" in body_text
        assert page.locator("thead th:nth-child(8)").get_attribute("disabled") == "true"
        assert page.locator("[name='grand_total[from]']").is_disabled()

        # 2. shopping catalog list page
        page.set_content(_MOCK_SHOP_CATALOG_HTML)
        rule_cat = registry.match("http://localhost:7770/beauty-personal-care.html")
        assert rule_cat is not None
        store_cat = PrivateStateStore()
        extract_and_transform_page(page, rule_cat, store_cat, cfg, shuffle_seed=1)

        assert [it.entity_id for it in store_cat.items] != ["Alpha Brush", "Beta Paste", "Gamma Floss"]
        cat_text = page.locator("body").inner_text()
        assert "$54.00" not in cat_text and "$19.99" not in cat_text and "$8.50" not in cat_text
        assert "█" not in cat_text
        assert "[MASK]" in cat_text
        assert page.locator("[data-price-amount]").count() == 0
        assert page.locator("select#sorter").is_disabled()

        browser.close()
