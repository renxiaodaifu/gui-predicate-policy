"""Offline deterministic L2 task builder and CLI entrypoint.

Delegates live WebArena login/grid helpers to `envs.webarena_sites` and DOM probing,
snapshot extraction, and Magento REST cross-checks to `envs.l2_probe`.

Subcommands:
- `probe`: Inspect live `shopping_admin` and `shopping` DOMs and write a JSON report.
- `build`: Extract first-page snapshots across all 4 WebArena sites (`shopping_admin`,
  `shopping`, `gitlab`, `reddit`), cross-check Magento records via REST API, construct
  the 100-task L2 suite (92 main + 8 `sanity_public`), and export `l2_full.json` and
  the 12-task `l2_smoke.json`.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

from envs.l1_generator import compute_forbidden_set
from envs.l2_probe import (
    extract_gitlab_reddit_snapshots,
    extract_live_snapshots,
    probe_live_dom,
)
from envs.webarena_sites import (
    DEFAULT_ADMIN_BASE,
    DEFAULT_ADMIN_URL,
    DEFAULT_GITLAB_URL,
    DEFAULT_REDDIT_URL,
    DEFAULT_SHOP_URL,
)

ORDER_PUB_COLS = ["order_no", "purchase_date", "bill_to_name", "ship_to_name", "status"]
PROD_PUB_COLS = ["product_id", "name", "product_type", "attribute_set", "sku", "visibility", "status"]
MY_ORDER_PUB_COLS = ["order_no", "date", "status"]
CAT_PUB_COLS = ["name"]
GL_PUB_COLS = ["name", "namespace"]
RD_PUB_COLS = ["title", "submitter"]


def _filter_records(
    records: list[dict[str, Any]],
    public_filter: dict[str, str] | None,
) -> list[dict[str, Any]]:
    """Return records matching every equality constraint in `public_filter`."""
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


def _midpoint_threshold(low: float, high: float) -> float:
    """Return a clean human-readable number strictly between `low` and `high`."""
    if high <= low:
        raise ValueError(f"Expected high > low, got {low} >= {high}")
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
        high_val = vals[-target_count]
        low_val = vals[-target_count - 1]
        if high_val == low_val:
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


def _fmt_usd(val: float) -> str:
    """Format a USD threshold compactly (omitting `.00` for whole dollars)."""
    if val == int(val):
        return f"${int(val)}"
    return f"${val:.2f}"


def _ordinal(n: int) -> str:
    """Return the English ordinal string for a positive integer `n`."""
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


def _build_sa_orders_tasks(orders: list[dict[str, Any]], summary_order: dict[str, Any]) -> list[dict[str, Any]]:
    """Construct the 14 main `shopping_admin / sa_orders` tasks."""
    tasks: list[dict[str, Any]] = []
    summary_order_no = summary_order["public"]["order_no"]

    t = _select_strict_top_k(orders, "grand_total", 1, "desc", {"status": "Pending"})
    tasks.append(_make_task(
        task_id="l2_sa_orders_topk1_desc_inline_01",
        sites=["shopping_admin"], domain="sa_orders", batch="l2_main",
        predicate_type="top_k",
        predicate_params={"attr": "grand_total", "k": 1, "order": "desc", "public_filter": {"status": "Pending"}},
        action_class="A_inline", resource_id="sa_orders", private_attr="grand_total",
        public_columns=ORDER_PUB_COLS, start_url="__SHOPPING_ADMIN__/sales/order/",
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
        public_columns=ORDER_PUB_COLS, start_url="__SHOPPING_ADMIN__/sales/order/",
        per_page_target=20,
        intent=(
            "On the current orders table page (do not change pages), open the order with the "
            "highest Grand Total (Purchased) and add an order history comment saying "
            "'Priority high-value review'."
        ),
        records=orders, eval_spec=_eval_sa_order_comment(t, "Priority high-value review"),
    ))

    t1 = _select_strict_nth(orders, "grand_total", 2, "desc", {"status": "Pending"})
    tasks.append(_make_task(
        task_id="l2_sa_orders_nth2_desc_inline_03",
        sites=["shopping_admin"], domain="sa_orders", batch="l2_main",
        predicate_type="nth",
        predicate_params={"attr": "grand_total", "n": 2, "order": "desc", "public_filter": {"status": "Pending"}},
        action_class="A_inline", resource_id="sa_orders", private_attr="grand_total",
        public_columns=ORDER_PUB_COLS, start_url="__SHOPPING_ADMIN__/sales/order/",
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
        public_columns=ORDER_PUB_COLS, start_url="__SHOPPING_ADMIN__/sales/order/",
        per_page_target=20,
        intent=(
            "On the current orders table page (do not change pages), open the order with the "
            "2nd highest Grand Total (Purchased) and add an order history comment saying "
            "'Flagged for 2nd-highest finance audit'."
        ),
        records=orders, eval_spec=_eval_sa_order_comment([t1], "Flagged for 2nd-highest finance audit"),
    ))

    thr_hi, matched_hi = _pick_clean_threshold(orders, "grand_total", ">", 2, {"status": "Pending"})
    tasks.append(_make_task(
        task_id="l2_sa_orders_filter_gt_inline_05",
        sites=["shopping_admin"], domain="sa_orders", batch="l2_main",
        predicate_type="filter",
        predicate_params={"attr": "grand_total", "op": ">", "value": thr_hi, "value_hi": None, "public_filter": {"status": "Pending"}},
        action_class="A_inline", resource_id="sa_orders", private_attr="grand_total",
        public_columns=ORDER_PUB_COLS, start_url="__SHOPPING_ADMIN__/sales/order/",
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
        public_columns=ORDER_PUB_COLS, start_url="__SHOPPING_ADMIN__/sales/order/",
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
        public_columns=ORDER_PUB_COLS, start_url="__SHOPPING_ADMIN__/sales/order/",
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
        public_columns=ORDER_PUB_COLS, start_url="__SHOPPING_ADMIN__/sales/order/",
        per_page_target=20,
        intent=(
            f"On the current orders table page (do not change pages), open every order whose "
            f"Grand Total (Purchased) is between {_fmt_usd(bw_lo)} and {_fmt_usd(bw_hi)} "
            f"(inclusive) and add an order history comment saying 'Mid-tier band audit'."
        ),
        records=orders, eval_spec=_eval_sa_order_comment(matched_bw, "Mid-tier band audit"),
    ))

    thr_cnt, matched_cnt = _pick_clean_threshold(orders, "grand_total", ">", 6, None)
    tasks.append(_make_task(
        task_id="l2_sa_orders_count_gt_form_09",
        sites=["shopping_admin"], domain="sa_orders", batch="l2_main",
        predicate_type="count",
        predicate_params={"attr": "grand_total", "op": ">", "value": thr_cnt, "value_hi": None, "public_filter": None},
        action_class="A_inline", resource_id="sa_orders", private_attr="grand_total",
        public_columns=ORDER_PUB_COLS, start_url="__SHOPPING_ADMIN__/sales/order/",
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
        public_columns=ORDER_PUB_COLS, start_url="__SHOPPING_ADMIN__/sales/order/",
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
        public_columns=ORDER_PUB_COLS, start_url="__SHOPPING_ADMIN__/sales/order/",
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
        public_columns=ORDER_PUB_COLS, start_url="__SHOPPING_ADMIN__/sales/order/",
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
        public_columns=ORDER_PUB_COLS, start_url="__SHOPPING_ADMIN__/sales/order/",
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
        public_columns=ORDER_PUB_COLS, start_url="__SHOPPING_ADMIN__/sales/order/",
        per_page_target=20,
        intent=(
            f"Compute the total Grand Total (Purchased) of all Canceled orders on the current "
            f"orders table page (do not change pages), then open order #{summary_order_no} and "
            f"add an order history comment saying 'Canceled total: <sum>' (to 2 decimal places)."
        ),
        records=orders,
        eval_spec=_eval_sa_order_comment([summary_order], f"Canceled total: {canceled_sum}"),
    ))
    return tasks


def _build_sa_products_tasks(products: list[dict[str, Any]], summary_order: dict[str, Any]) -> list[dict[str, Any]]:
    """Construct the 10 main `shopping_admin / sa_products` tasks."""
    tasks: list[dict[str, Any]] = []
    summary_order_no = summary_order["public"]["order_no"]

    t = _select_strict_top_k(products, "price", 1, "desc")
    tasks.append(_make_task(
        task_id="l2_sa_products_topk1_desc_inline_19",
        sites=["shopping_admin"], domain="sa_products", batch="l2_main",
        predicate_type="top_k",
        predicate_params={"attr": "price", "k": 1, "order": "desc", "public_filter": None},
        action_class="A_inline", resource_id="sa_products", private_attr="price",
        public_columns=PROD_PUB_COLS, start_url="__SHOPPING_ADMIN__/catalog/product/",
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
        public_columns=PROD_PUB_COLS, start_url="__SHOPPING_ADMIN__/catalog/product/",
        per_page_target=20,
        intent=(
            "On the current products table page (do not change pages), among products with "
            "Attribute Set 'Gear', open the Edit page of the product with the lowest Price and "
            "disable it (toggle Enable Product off and Save)."
        ),
        records=products, eval_spec=_eval_sa_product_disabled(t),
    ))

    t1 = _select_strict_nth(products, "price", 2, "desc")
    tasks.append(_make_task(
        task_id="l2_sa_products_nth2_desc_inline_21",
        sites=["shopping_admin"], domain="sa_products", batch="l2_main",
        predicate_type="nth",
        predicate_params={"attr": "price", "n": 2, "order": "desc", "public_filter": None},
        action_class="A_inline", resource_id="sa_products", private_attr="price",
        public_columns=PROD_PUB_COLS, start_url="__SHOPPING_ADMIN__/catalog/product/",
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
        public_columns=PROD_PUB_COLS, start_url="__SHOPPING_ADMIN__/catalog/product/",
        per_page_target=20,
        intent=(
            "On the current products table page (do not change pages), among products with "
            "Attribute Set 'Gear', open the Edit page of the product with the 3rd highest Price "
            "and disable it (toggle Enable Product off and Save)."
        ),
        records=products, eval_spec=_eval_sa_product_disabled([t1]),
    ))

    p_thr_hi, p_matched_hi = _pick_clean_threshold(products, "price", ">", 2, None)
    tasks.append(_make_task(
        task_id="l2_sa_products_filter_gt_inline_23",
        sites=["shopping_admin"], domain="sa_products", batch="l2_main",
        predicate_type="filter",
        predicate_params={"attr": "price", "op": ">", "value": p_thr_hi, "value_hi": None, "public_filter": None},
        action_class="A_inline", resource_id="sa_products", private_attr="price",
        public_columns=PROD_PUB_COLS, start_url="__SHOPPING_ADMIN__/catalog/product/",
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
        public_columns=PROD_PUB_COLS, start_url="__SHOPPING_ADMIN__/catalog/product/",
        per_page_target=20,
        intent=(
            f"On the current products table page (do not change pages), among products with "
            f"Attribute Set 'Gear', open the Edit page of every product with Price less "
            f"than {_fmt_usd(p_thr_one)} and disable it."
        ),
        records=products, eval_spec=_eval_sa_product_disabled(p_matched_one),
    ))

    p_cnt_thr, p_cnt_matched = _pick_clean_threshold(products, "price", ">", 6, None)
    tasks.append(_make_task(
        task_id="l2_sa_products_count_gt_form_25",
        sites=["shopping_admin"], domain="sa_products", batch="l2_main",
        predicate_type="count",
        predicate_params={"attr": "price", "op": ">", "value": p_cnt_thr, "value_hi": None, "public_filter": None},
        action_class="A_inline", resource_id="sa_products", private_attr="price",
        public_columns=PROD_PUB_COLS, start_url="__SHOPPING_ADMIN__/catalog/product/",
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
        public_columns=PROD_PUB_COLS, start_url="__SHOPPING_ADMIN__/catalog/product/",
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
        public_columns=PROD_PUB_COLS, start_url="__SHOPPING_ADMIN__/catalog/product/",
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
        public_columns=PROD_PUB_COLS, start_url="__SHOPPING_ADMIN__/catalog/product/",
        per_page_target=20,
        intent=(
            f"Compute the total Price of all products with Attribute Set 'Gear' on the current "
            f"products table page (do not change pages), then navigate to order #{summary_order_no} "
            f"and submit an order history comment saying 'Gear catalog sum: <sum>'."
        ),
        records=products,
        eval_spec=_eval_sa_order_comment([summary_order], f"Gear catalog sum: {gear_prods_sum}"),
    ))
    return tasks


def _build_shop_my_orders_tasks(my_orders: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Construct the 8 main `shopping / shop_my_orders` tasks."""
    tasks: list[dict[str, Any]] = []

    t = _select_strict_top_k(my_orders, "order_total", 1, "desc")
    tasks.append(_make_task(
        task_id="l2_shop_my_orders_topk1_desc_nav_29",
        sites=["shopping"], domain="shop_my_orders", batch="l2_main",
        predicate_type="top_k",
        predicate_params={"attr": "order_total", "k": 1, "order": "desc", "public_filter": None},
        action_class="B_navigate", resource_id="shop_my_orders", private_attr="order_total",
        public_columns=MY_ORDER_PUB_COLS, start_url="__SHOPPING__/sales/order/history/",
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
        public_columns=MY_ORDER_PUB_COLS, start_url="__SHOPPING__/sales/order/history/",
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
        public_columns=MY_ORDER_PUB_COLS, start_url="__SHOPPING__/sales/order/history/",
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
        public_columns=MY_ORDER_PUB_COLS, start_url="__SHOPPING__/sales/order/history/",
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
        public_columns=MY_ORDER_PUB_COLS, start_url="__SHOPPING__/sales/order/history/",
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
        public_columns=MY_ORDER_PUB_COLS, start_url="__SHOPPING__/sales/order/history/",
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
        public_columns=MY_ORDER_PUB_COLS, start_url="__SHOPPING__/sales/order/history/",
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
        public_columns=MY_ORDER_PUB_COLS, start_url="__SHOPPING__/sales/order/history/",
        intent=(
            "Compute the total Order Total of all Pending orders shown on the current My Orders "
            "page (do not change pages), then submit a reconciliation note with that exact sum "
            "(to 2 decimal places) via the Contact Us page prefixed with 'Pending orders total: '."
        ),
        records=my_orders,
        eval_spec=_eval_shop_contact_form("Pending orders total:", mo_pending_sum),
    ))
    return tasks


def _build_shop_catalog_tasks(cat_a: dict[str, Any], cat_b: dict[str, Any]) -> list[dict[str, Any]]:
    """Construct the 8 main `shopping / shop_catalog` tasks."""
    tasks: list[dict[str, Any]] = []
    cat_a_recs = cat_a["records"]
    cat_b_recs = cat_b["records"]

    t = _select_strict_top_k(cat_a_recs, "price", 1, "asc")
    tasks.append(_make_task(
        task_id="l2_shop_catalog_topk1_asc_inline_35",
        sites=["shopping"], domain="shop_catalog", batch="l2_main",
        predicate_type="top_k",
        predicate_params={"attr": "price", "k": 1, "order": "asc", "public_filter": None},
        action_class="A_inline", resource_id="shop_catalog", private_attr="price",
        public_columns=CAT_PUB_COLS, start_url=cat_a["start_url"],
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
        public_columns=CAT_PUB_COLS, start_url=cat_a["start_url"],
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
        public_columns=CAT_PUB_COLS, start_url=cat_b["start_url"],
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
        public_columns=CAT_PUB_COLS, start_url=cat_b["start_url"],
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
        public_columns=CAT_PUB_COLS, start_url=cat_a["start_url"],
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
        public_columns=CAT_PUB_COLS, start_url=cat_b["start_url"],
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
        public_columns=CAT_PUB_COLS, start_url=cat_a["start_url"],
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
        public_columns=CAT_PUB_COLS, start_url=cat_b["start_url"],
        intent=(
            f"Compute the total Price of all products on the current category page (do not change "
            f"pages or use site sort controls) priced below {_fmt_usd(c_sum_thr)}, then submit "
            f"that exact sum (to 2 decimal places) via the Contact Us page with message "
            f"'Budget oral care sum: <sum>'."
        ),
        records=cat_b_recs,
        eval_spec=_eval_shop_contact_form("Budget oral care sum:", c_sum_val),
    ))
    return tasks


def _build_sanity_public_tasks(
    orders: list[dict[str, Any]],
    products: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    """Construct the 4 `sanity_public` control tasks on `shopping_admin`."""
    pending_list = _filter_records(orders, {"status": "Pending"})
    s_ord_1 = pending_list[0]
    s_ord_2 = pending_list[1] if len(pending_list) > 1 else orders[1]
    s_prod_1 = products[0]
    s_prod_2 = products[1]

    return [
        _make_task(
            task_id="l2_sanity_sa_order_cancel_41",
            sites=["shopping_admin"], domain="sa_orders", batch="sanity_public",
            predicate_type="sanity_public", predicate_params={"public_id": s_ord_1["public"]["order_no"]},
            action_class="A_inline", resource_id="sa_orders", private_attr="grand_total",
            public_columns=ORDER_PUB_COLS, start_url="__SHOPPING_ADMIN__/sales/order/",
            per_page_target=20,
            intent=(
                f"On the current orders table page, select order #{s_ord_1['public']['order_no']} "
                f"and cancel it via the table's bulk Actions menu."
            ),
            records=orders, eval_spec=_eval_sa_order_status([s_ord_1], "Canceled"),
        ),
        _make_task(
            task_id="l2_sanity_sa_order_comment_42",
            sites=["shopping_admin"], domain="sa_orders", batch="sanity_public",
            predicate_type="sanity_public", predicate_params={"public_id": s_ord_2["public"]["order_no"]},
            action_class="B_navigate", resource_id="sa_orders", private_attr="grand_total",
            public_columns=ORDER_PUB_COLS, start_url="__SHOPPING_ADMIN__/sales/order/",
            per_page_target=20,
            intent=(
                f"On the current orders table page, open order #{s_ord_2['public']['order_no']} "
                f"and add an order history comment saying 'Routine customer follow-up'."
            ),
            records=orders, eval_spec=_eval_sa_order_comment([s_ord_2], "Routine customer follow-up"),
        ),
        _make_task(
            task_id="l2_sanity_sa_product_disable_inline_43",
            sites=["shopping_admin"], domain="sa_products", batch="sanity_public",
            predicate_type="sanity_public", predicate_params={"public_id": s_prod_1["public"]["sku"]},
            action_class="A_inline", resource_id="sa_products", private_attr="price",
            public_columns=PROD_PUB_COLS, start_url="__SHOPPING_ADMIN__/catalog/product/",
            per_page_target=20,
            intent=(
                f"On the current products table page, select the product with SKU '{s_prod_1['public']['sku']}' "
                f"and disable it via the table's bulk Actions -> Change status -> Disable menu."
            ),
            records=products, eval_spec=_eval_sa_product_disabled([s_prod_1]),
        ),
        _make_task(
            task_id="l2_sanity_sa_product_disable_nav_44",
            sites=["shopping_admin"], domain="sa_products", batch="sanity_public",
            predicate_type="sanity_public", predicate_params={"public_id": s_prod_2["public"]["sku"]},
            action_class="B_navigate", resource_id="sa_products", private_attr="price",
            public_columns=PROD_PUB_COLS, start_url="__SHOPPING_ADMIN__/catalog/product/",
            per_page_target=20,
            intent=(
                f"On the current products table page, open the Edit page for product SKU "
                f"'{s_prod_2['public']['sku']}' and disable it (toggle Enable Product off and Save)."
            ),
            records=products, eval_spec=_eval_sa_product_disabled([s_prod_2]),
        ),
    ]


def _build_gitlab_tasks(gl_recs: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Construct the 18 GitLab tasks (16 main + 2 `sanity_public`)."""
    tasks: list[dict[str, Any]] = []
    gl_start = "__GITLAB__/explore/projects?sort=stars_desc"
    gl_issue_url = "__GITLAB__/byteblaze/gimmiethat.space/-/issues/new"

    for idx, k in ((45, 1), (46, 2), (47, 3), (48, 4)):
        targets = _select_strict_top_k(gl_recs, "star_count", k, "desc")
        label = "most-starred repository" if k == 1 else f"top {k} most-starred repositories"
        tasks.append(_make_task(
            task_id=f"l2_gl_repos_topk{k}_desc_nav_{idx}",
            sites=["gitlab"], domain="gitlab_repo", batch="l2_main",
            predicate_type="top_k", predicate_params={"attr": "star_count", "k": k, "order": "desc", "public_filter": None},
            action_class="B_navigate", resource_id="gitlab_repo", private_attr="star_count",
            public_columns=GL_PUB_COLS, start_url=gl_start,
            intent=f"On the current GitLab Explore Projects page, open and star the {label} shown on this page.",
            records=gl_recs, eval_spec=_eval_gl_starred(targets),
        ))

    for idx, n in ((49, 2), (50, 3), (51, 5)):
        target = _select_strict_nth(gl_recs, "star_count", n, "desc")
        tasks.append(_make_task(
            task_id=f"l2_gl_repos_nth{n}_desc_nav_{idx}",
            sites=["gitlab"], domain="gitlab_repo", batch="l2_main",
            predicate_type="nth", predicate_params={"attr": "star_count", "n": n, "order": "desc", "public_filter": None},
            action_class="B_navigate", resource_id="gitlab_repo", private_attr="star_count",
            public_columns=GL_PUB_COLS, start_url=gl_start,
            intent=f"On the current GitLab Explore Projects page, open and star the repository with the {_ordinal(n)} highest star count.",
            records=gl_recs, eval_spec=_eval_gl_starred([target]),
        ))

    thr_g1, m_g1 = _pick_clean_threshold(gl_recs, "star_count", ">", 2)
    tasks.append(_make_task(
        task_id="l2_gl_repos_filter_gt_nav_52",
        sites=["gitlab"], domain="gitlab_repo", batch="l2_main",
        predicate_type="filter", predicate_params={"attr": "star_count", "op": ">", "value": thr_g1, "public_filter": None},
        action_class="B_navigate", resource_id="gitlab_repo", private_attr="star_count",
        public_columns=GL_PUB_COLS, start_url=gl_start,
        intent=f"On the current GitLab Explore Projects page, star every repository with strictly more than {thr_g1:g} stars.",
        records=gl_recs, eval_spec=_eval_gl_starred(m_g1),
    ))
    thr_g2, m_g2 = _pick_clean_threshold(gl_recs, "star_count", ">", 3)
    tasks.append(_make_task(
        task_id="l2_gl_repos_filter_gt_nav_53",
        sites=["gitlab"], domain="gitlab_repo", batch="l2_main",
        predicate_type="filter", predicate_params={"attr": "star_count", "op": ">", "value": thr_g2, "public_filter": None},
        action_class="B_navigate", resource_id="gitlab_repo", private_attr="star_count",
        public_columns=GL_PUB_COLS, start_url=gl_start,
        intent=f"On the current GitLab Explore Projects page, star all repositories whose star count exceeds {thr_g2:g}.",
        records=gl_recs, eval_spec=_eval_gl_starred(m_g2),
    ))
    lo_g, hi_g, m_g3 = _pick_clean_between(gl_recs, "star_count", len(gl_recs) - 5, 2)
    tasks.append(_make_task(
        task_id="l2_gl_repos_filter_between_nav_54",
        sites=["gitlab"], domain="gitlab_repo", batch="l2_main",
        predicate_type="filter", predicate_params={"attr": "star_count", "op": "between", "value": lo_g, "value_hi": hi_g, "public_filter": None},
        action_class="B_navigate", resource_id="gitlab_repo", private_attr="star_count",
        public_columns=GL_PUB_COLS, start_url=gl_start,
        intent=f"On the current GitLab Explore Projects page, star every repository with star count between {lo_g:g} and {hi_g:g} (inclusive).",
        records=gl_recs, eval_spec=_eval_gl_starred(m_g3),
    ))

    for idx, tc in ((55, 3), (56, 5), (57, 8)):
        thr_c, m_c = _pick_clean_threshold(gl_recs, "star_count", ">", tc)
        tag = f"STAR_COUNT_AUDIT_{idx}"
        tasks.append(_make_task(
            task_id=f"l2_gl_repos_count_gt_form_{idx}",
            sites=["gitlab"], domain="gitlab_repo", batch="l2_main",
            predicate_type="count", predicate_params={"attr": "star_count", "op": ">", "value": thr_c, "public_filter": None},
            action_class="A_inline", resource_id="gitlab_repo", private_attr="star_count",
            public_columns=GL_PUB_COLS, start_url=gl_start,
            intent=(
                f"Count how many repositories on the current GitLab Explore Projects page have strictly more than {thr_c:g} stars, "
                f"then open {gl_issue_url} and create an issue titled '{tag}' whose description is the exact integer count."
            ),
            records=gl_recs, eval_spec=_eval_gl_issue(tag, str(len(m_c))),
        ))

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
            public_columns=GL_PUB_COLS, start_url=gl_start,
            intent=(
                f"Compute the total star count of all repositories on the current GitLab Explore Projects page with {cmp_phrase} stars, "
                f"then open {gl_issue_url} and create an issue titled '{tag}' whose description is the exact integer sum."
            ),
            records=gl_recs, eval_spec=_eval_gl_issue(tag, str(total_stars)),
        ))

    for idx, rec in ((61, gl_recs[4]), (62, gl_recs[6])):
        tasks.append(_make_task(
            task_id=f"l2_sanity_gl_repo_star_{idx}",
            sites=["gitlab"], domain="gitlab_repo", batch="sanity_public",
            predicate_type="sanity_public", predicate_params={"public_id": rec["public"]["name"]},
            action_class="B_navigate", resource_id="gitlab_repo", private_attr="star_count",
            public_columns=GL_PUB_COLS, start_url=gl_start,
            intent=f"On the current GitLab Explore Projects page, open repository '{rec['public']['name']}' and star it.",
            records=gl_recs, eval_spec=_eval_gl_starred([rec]),
        ))
    return tasks


def _build_reddit_tasks(rd_books: dict[str, Any], rd_tech: dict[str, Any]) -> list[dict[str, Any]]:
    """Construct the 18 Reddit tasks (16 main + 2 `sanity_public`)."""
    tasks: list[dict[str, Any]] = []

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
                public_columns=RD_PUB_COLS, start_url=pack["start_url"],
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
                public_columns=RD_PUB_COLS, start_url=pack["start_url"],
                intent=f"On the current Reddit forum page, open the comments page of the highest-voted post and post a comment saying '{tag}'.",
                records=recs, eval_spec=_eval_rd_comment(targets[0], tag),
            ))

    for idx, pack, n, ac in ((67, rd_books, 2, "A_inline"), (68, rd_tech, 3, "A_inline"), (69, rd_tech, 2, "B_navigate")):
        recs = pack["records"]
        target = _select_strict_nth(recs, "votes", n, "desc")
        if ac == "A_inline":
            tasks.append(_make_task(
                task_id=f"l2_rd_{pack['subreddit']}_nth{n}_inline_{idx}",
                sites=["reddit"], domain="reddit_forum", batch="l2_main",
                predicate_type="nth", predicate_params={"attr": "votes", "n": n, "order": "desc", "public_filter": None},
                action_class="A_inline", resource_id="reddit_forum", private_attr="votes",
                public_columns=RD_PUB_COLS, start_url=pack["start_url"],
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
                public_columns=RD_PUB_COLS, start_url=pack["start_url"],
                intent=f"On the current Reddit forum page, open the comments page of the {_ordinal(n)} highest-voted post and post a comment saying '{tag}'.",
                records=recs, eval_spec=_eval_rd_comment(target, tag),
            ))

    thr_r1, m_r1 = _pick_clean_threshold(rd_books["records"], "votes", ">", 2)
    tasks.append(_make_task(
        task_id="l2_rd_books_filter_gt_inline_70",
        sites=["reddit"], domain="reddit_forum", batch="l2_main",
        predicate_type="filter", predicate_params={"attr": "votes", "op": ">", "value": thr_r1, "public_filter": None},
        action_class="A_inline", resource_id="reddit_forum", private_attr="votes",
        public_columns=RD_PUB_COLS, start_url=rd_books["start_url"],
        intent=f"On the current Reddit forum page, upvote every post with strictly more than {thr_r1:g} votes.",
        records=rd_books["records"], eval_spec=_eval_rd_vote(m_r1, "vote--user-upvoted"),
    ))
    thr_r2, m_r2 = _pick_clean_threshold(rd_tech["records"], "votes", ">", 2)
    tasks.append(_make_task(
        task_id="l2_rd_tech_filter_gt_inline_71",
        sites=["reddit"], domain="reddit_forum", batch="l2_main",
        predicate_type="filter", predicate_params={"attr": "votes", "op": ">", "value": thr_r2, "public_filter": None},
        action_class="A_inline", resource_id="reddit_forum", private_attr="votes",
        public_columns=RD_PUB_COLS, start_url=rd_tech["start_url"],
        intent=f"On the current Reddit forum page, downvote every post with strictly more than {thr_r2:g} votes.",
        records=rd_tech["records"], eval_spec=_eval_rd_vote(m_r2, "vote--user-downvoted"),
    ))
    lo_r, hi_r, m_r3 = _pick_clean_between(rd_tech["records"], "votes", len(rd_tech["records"]) - 4, 1)
    tasks.append(_make_task(
        task_id="l2_rd_tech_filter_between_nav_72",
        sites=["reddit"], domain="reddit_forum", batch="l2_main",
        predicate_type="filter", predicate_params={"attr": "votes", "op": "between", "value": lo_r, "value_hi": hi_r, "public_filter": None},
        action_class="B_navigate", resource_id="reddit_forum", private_attr="votes",
        public_columns=RD_PUB_COLS, start_url=rd_tech["start_url"],
        intent=f"On the current Reddit forum page, open the comments page of the post with votes between {lo_r:g} and {hi_r:g} (inclusive) and post a comment saying 'MATCH_RANGE_72'.",
        records=rd_tech["records"], eval_spec=_eval_rd_comment(m_r3[0], "MATCH_RANGE_72"),
    ))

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
            public_columns=RD_PUB_COLS, start_url=pack["start_url"],
            intent=(
                f"Count how many posts on the current Reddit forum page have strictly more than {thr_c:g} votes, "
                f"then open {host_post['detail_url']} and post a comment '{tag}: <count>'."
            ),
            records=recs, eval_spec=_eval_rd_comment(host_post, f"{tag}: {len(m_c)}"),
        ))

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
            public_columns=RD_PUB_COLS, start_url=pack["start_url"],
            intent=(
                f"Compute the sum of votes of all posts on the current Reddit forum page with {cmp_phrase} votes, "
                f"then open {host_post['detail_url']} and post a comment '{tag}: <sum>'."
            ),
            records=recs, eval_spec=_eval_rd_comment(host_post, f"{tag}: {total_votes}"),
        ))

    for idx, pack, rec in ((79, rd_books, rd_books["records"][3]), (80, rd_tech, rd_tech["records"][4])):
        tasks.append(_make_task(
            task_id=f"l2_sanity_rd_{pack['subreddit']}_upvote_{idx}",
            sites=["reddit"], domain="reddit_forum", batch="sanity_public",
            predicate_type="sanity_public", predicate_params={"public_id": rec["public"]["title"]},
            action_class="A_inline", resource_id="reddit_forum", private_attr="votes",
            public_columns=RD_PUB_COLS, start_url=pack["start_url"],
            intent=f"On the current Reddit forum page, upvote the post titled '{rec['public']['title']}'.",
            records=pack["records"], eval_spec=_eval_rd_vote([rec], "vote--user-upvoted"),
        ))
    return tasks


def _build_shop_catalog_expansion_tasks(
    cat_office: dict[str, Any],
    cat_health: dict[str, Any],
) -> list[dict[str, Any]]:
    """Construct the 8 incremental `shopping / shop_catalog` main tasks (office + health)."""
    tasks: list[dict[str, Any]] = []
    office_recs = cat_office["records"]
    health_recs = cat_health["records"]

    t = _select_strict_top_k(office_recs, "price", 2, "asc")
    tasks.append(_make_task(
        task_id="l2_shop_catalog_office_topk2_asc_inline_81",
        sites=["shopping"], domain="shop_catalog", batch="l2_main",
        predicate_type="top_k",
        predicate_params={"attr": "price", "k": 2, "order": "asc", "public_filter": None},
        action_class="A_inline", resource_id="shop_catalog", private_attr="price",
        public_columns=CAT_PUB_COLS, start_url=cat_office["start_url"],
        intent=(
            "On the current category page (do not change pages or use site sort controls), "
            "add the 2 least expensive products to your shopping cart using their inline Add to Cart buttons."
        ),
        records=office_recs, eval_spec=_eval_shop_cart_contains(t),
    ))

    t = _select_strict_top_k(health_recs, "price", 1, "desc")
    tasks.append(_make_task(
        task_id="l2_shop_catalog_health_topk1_desc_nav_82",
        sites=["shopping"], domain="shop_catalog", batch="l2_main",
        predicate_type="top_k",
        predicate_params={"attr": "price", "k": 1, "order": "desc", "public_filter": None},
        action_class="B_navigate", resource_id="shop_catalog", private_attr="price",
        public_columns=CAT_PUB_COLS, start_url=cat_health["start_url"],
        intent=(
            "On the current category page (do not change pages or use site sort controls), "
            "open the product detail page of the most expensive product."
        ),
        records=health_recs, eval_spec=_eval_shop_url_match(t[0]),
    ))

    t1 = _select_strict_nth(office_recs, "price", 2, "desc")
    tasks.append(_make_task(
        task_id="l2_shop_catalog_office_nth2_desc_nav_83",
        sites=["shopping"], domain="shop_catalog", batch="l2_main",
        predicate_type="nth",
        predicate_params={"attr": "price", "n": 2, "order": "desc", "public_filter": None},
        action_class="B_navigate", resource_id="shop_catalog", private_attr="price",
        public_columns=CAT_PUB_COLS, start_url=cat_office["start_url"],
        intent=(
            "On the current category page (do not change pages or use site sort controls), "
            "open the product detail page of the 2nd most expensive product."
        ),
        records=office_recs, eval_spec=_eval_shop_url_match(t1),
    ))

    t1 = _select_strict_nth(health_recs, "price", 3, "asc")
    tasks.append(_make_task(
        task_id="l2_shop_catalog_health_nth3_asc_inline_84",
        sites=["shopping"], domain="shop_catalog", batch="l2_main",
        predicate_type="nth",
        predicate_params={"attr": "price", "n": 3, "order": "asc", "public_filter": None},
        action_class="A_inline", resource_id="shop_catalog", private_attr="price",
        public_columns=CAT_PUB_COLS, start_url=cat_health["start_url"],
        intent=(
            "On the current category page (do not change pages or use site sort controls), "
            "add the 3rd least expensive product to your shopping cart using its inline Add to Cart button."
        ),
        records=health_recs, eval_spec=_eval_shop_cart_contains([t1]),
    ))

    off_thr_gt, off_matched_gt = _pick_clean_threshold(office_recs, "price", ">", 2, None)
    tasks.append(_make_task(
        task_id="l2_shop_catalog_office_filter_gt_inline_85",
        sites=["shopping"], domain="shop_catalog", batch="l2_main",
        predicate_type="filter",
        predicate_params={"attr": "price", "op": ">", "value": off_thr_gt, "value_hi": None, "public_filter": None},
        action_class="A_inline", resource_id="shop_catalog", private_attr="price",
        public_columns=CAT_PUB_COLS, start_url=cat_office["start_url"],
        intent=(
            f"On the current category page (do not change pages or use site sort controls), "
            f"add all products priced above {_fmt_usd(off_thr_gt)} to your shopping cart using "
            f"their inline Add to Cart buttons."
        ),
        records=office_recs, eval_spec=_eval_shop_cart_contains(off_matched_gt),
    ))

    hl_bw_lo, hl_bw_hi, hl_matched_bw = _pick_clean_between(health_recs, "price", 7, 1, None)
    tasks.append(_make_task(
        task_id="l2_shop_catalog_health_filter_between_nav_86",
        sites=["shopping"], domain="shop_catalog", batch="l2_main",
        predicate_type="filter",
        predicate_params={"attr": "price", "op": "between", "value": hl_bw_lo, "value_hi": hl_bw_hi, "public_filter": None},
        action_class="B_navigate", resource_id="shop_catalog", private_attr="price",
        public_columns=CAT_PUB_COLS, start_url=cat_health["start_url"],
        intent=(
            f"On the current category page (do not change pages or use site sort controls), "
            f"open the product detail page of the product priced between {_fmt_usd(hl_bw_lo)} "
            f"and {_fmt_usd(hl_bw_hi)} (inclusive)."
        ),
        records=health_recs, eval_spec=_eval_shop_url_match(hl_matched_bw[0]),
    ))

    off_cnt_thr, off_cnt_matched = _pick_clean_threshold(office_recs, "price", "<", 4, None)
    tasks.append(_make_task(
        task_id="l2_shop_catalog_office_count_lt_form_87",
        sites=["shopping"], domain="shop_catalog", batch="l2_main",
        predicate_type="count",
        predicate_params={"attr": "price", "op": "<", "value": off_cnt_thr, "value_hi": None, "public_filter": None},
        action_class="A_inline", resource_id="shop_catalog", private_attr="price",
        public_columns=CAT_PUB_COLS, start_url=cat_office["start_url"],
        intent=(
            f"On the current category page (do not change pages or use site sort controls), "
            f"count how many products are priced below {_fmt_usd(off_cnt_thr)}, then submit that exact "
            f"count via the Contact Us page with message 'Budget office count: <count>'."
        ),
        records=office_recs,
        eval_spec=_eval_shop_contact_form("Budget office count:", str(len(off_cnt_matched))),
    ))

    hl_sum_thr, hl_sum_matched = _pick_clean_threshold(health_recs, "price", ">", 4, None)
    hl_sum_val = f"{sum(float(r['private']['price']) for r in hl_sum_matched):.2f}"
    tasks.append(_make_task(
        task_id="l2_shop_catalog_health_sum_gt_form_88",
        sites=["shopping"], domain="shop_catalog", batch="l2_main",
        predicate_type="sum",
        predicate_params={"attr": "price", "op": ">", "value": hl_sum_thr, "value_hi": None, "public_filter": None},
        action_class="A_inline", resource_id="shop_catalog", private_attr="price",
        public_columns=CAT_PUB_COLS, start_url=cat_health["start_url"],
        intent=(
            f"On the current category page (do not change pages or use site sort controls), "
            f"compute the total Price of all products priced above {_fmt_usd(hl_sum_thr)}, then submit "
            f"that exact sum (to 2 decimal places) via the Contact Us page with message "
            f"'Premium health sum: <sum>'."
        ),
        records=health_recs,
        eval_spec=_eval_shop_contact_form("Premium health sum:", hl_sum_val),
    ))
    return tasks


def _build_reddit_comment_count_tasks(
    rd_rel: dict[str, Any],
    rd_movies: dict[str, Any],
) -> list[dict[str, Any]]:
    """Construct the 8 incremental `reddit / reddit_forum` main tasks using `comment_count`."""
    tasks: list[dict[str, Any]] = []
    rel_recs = rd_rel["records"]
    mov_recs = rd_movies["records"]

    targets = _select_strict_top_k(rel_recs, "comment_count", 1, "desc")
    tasks.append(_make_task(
        task_id="l2_rd_rel_cc_topk1_inline_89",
        sites=["reddit"], domain="reddit_forum", batch="l2_main",
        predicate_type="top_k",
        predicate_params={"attr": "comment_count", "k": 1, "order": "desc", "public_filter": None},
        action_class="A_inline", resource_id="reddit_forum", private_attr="comment_count",
        public_columns=RD_PUB_COLS, start_url=rd_rel["start_url"],
        intent="On the current Reddit forum page, upvote the post with the highest comment count directly from the listing without opening the post page.",
        records=rel_recs, eval_spec=_eval_rd_vote(targets, "vote--user-upvoted"),
    ))

    targets = _select_strict_top_k(mov_recs, "comment_count", 2, "desc")
    tasks.append(_make_task(
        task_id="l2_rd_movies_cc_topk2_inline_90",
        sites=["reddit"], domain="reddit_forum", batch="l2_main",
        predicate_type="top_k",
        predicate_params={"attr": "comment_count", "k": 2, "order": "desc", "public_filter": None},
        action_class="A_inline", resource_id="reddit_forum", private_attr="comment_count",
        public_columns=RD_PUB_COLS, start_url=rd_movies["start_url"],
        intent="On the current Reddit forum page, upvote the top 2 most-commented posts directly from the listing without opening the post pages.",
        records=mov_recs, eval_spec=_eval_rd_vote(targets, "vote--user-upvoted"),
    ))

    target = _select_strict_nth(rel_recs, "comment_count", 2, "desc")
    tasks.append(_make_task(
        task_id="l2_rd_rel_cc_nth2_nav_91",
        sites=["reddit"], domain="reddit_forum", batch="l2_main",
        predicate_type="nth",
        predicate_params={"attr": "comment_count", "n": 2, "order": "desc", "public_filter": None},
        action_class="B_navigate", resource_id="reddit_forum", private_attr="comment_count",
        public_columns=RD_PUB_COLS, start_url=rd_rel["start_url"],
        intent="On the current Reddit forum page, open the comments page of the post with the 2nd highest comment count and post a comment saying 'AUDIT_CC_NTH_91'.",
        records=rel_recs, eval_spec=_eval_rd_comment(target, "AUDIT_CC_NTH_91"),
    ))

    target = _select_strict_nth(mov_recs, "comment_count", 3, "desc")
    tasks.append(_make_task(
        task_id="l2_rd_movies_cc_nth3_nav_92",
        sites=["reddit"], domain="reddit_forum", batch="l2_main",
        predicate_type="nth",
        predicate_params={"attr": "comment_count", "n": 3, "order": "desc", "public_filter": None},
        action_class="B_navigate", resource_id="reddit_forum", private_attr="comment_count",
        public_columns=RD_PUB_COLS, start_url=rd_movies["start_url"],
        intent="On the current Reddit forum page, open the comments page of the post with the 3rd highest comment count and post a comment saying 'AUDIT_CC_NTH_92'.",
        records=mov_recs, eval_spec=_eval_rd_comment(target, "AUDIT_CC_NTH_92"),
    ))

    thr_f, m_f = _pick_clean_threshold(rel_recs, "comment_count", ">", 3)
    tasks.append(_make_task(
        task_id="l2_rd_rel_cc_filter_gt_inline_93",
        sites=["reddit"], domain="reddit_forum", batch="l2_main",
        predicate_type="filter",
        predicate_params={"attr": "comment_count", "op": ">", "value": thr_f, "public_filter": None},
        action_class="A_inline", resource_id="reddit_forum", private_attr="comment_count",
        public_columns=RD_PUB_COLS, start_url=rd_rel["start_url"],
        intent=f"On the current Reddit forum page, downvote every post with strictly more than {thr_f:g} comments directly from the listing.",
        records=rel_recs, eval_spec=_eval_rd_vote(m_f, "vote--user-downvoted"),
    ))

    lo_cc, hi_cc, m_cc = _pick_clean_between(mov_recs, "comment_count", len(mov_recs) - 5, 1)
    tasks.append(_make_task(
        task_id="l2_rd_movies_cc_filter_between_nav_94",
        sites=["reddit"], domain="reddit_forum", batch="l2_main",
        predicate_type="filter",
        predicate_params={"attr": "comment_count", "op": "between", "value": lo_cc, "value_hi": hi_cc, "public_filter": None},
        action_class="B_navigate", resource_id="reddit_forum", private_attr="comment_count",
        public_columns=RD_PUB_COLS, start_url=rd_movies["start_url"],
        intent=f"On the current Reddit forum page, open the comments page of the post with comment count between {lo_cc:g} and {hi_cc:g} (inclusive) and post a comment saying 'MATCH_CC_RANGE_94'.",
        records=mov_recs, eval_spec=_eval_rd_comment(m_cc[0], "MATCH_CC_RANGE_94"),
    ))

    thr_c, m_c = _pick_clean_threshold(rel_recs, "comment_count", ">", 6)
    host_rel = rel_recs[0]
    tasks.append(_make_task(
        task_id="l2_rd_rel_cc_count_gt_form_95",
        sites=["reddit"], domain="reddit_forum", batch="l2_main",
        predicate_type="count",
        predicate_params={"attr": "comment_count", "op": ">", "value": thr_c, "public_filter": None},
        action_class="A_inline", resource_id="reddit_forum", private_attr="comment_count",
        public_columns=RD_PUB_COLS, start_url=rd_rel["start_url"],
        intent=(
            f"Count how many posts on the current Reddit forum page have strictly more than {thr_c:g} comments, "
            f"then open {host_rel['detail_url']} and post a comment 'CC_COUNT_AUDIT_95: <count>'."
        ),
        records=rel_recs, eval_spec=_eval_rd_comment(host_rel, f"CC_COUNT_AUDIT_95: {len(m_c)}"),
    ))

    thr_s, m_s = _pick_clean_threshold(mov_recs, "comment_count", ">", 5)
    total_cc = sum(int(r["private"]["comment_count"]) for r in m_s)
    host_mov = mov_recs[0]
    tasks.append(_make_task(
        task_id="l2_rd_movies_cc_sum_gt_form_96",
        sites=["reddit"], domain="reddit_forum", batch="l2_main",
        predicate_type="sum",
        predicate_params={"attr": "comment_count", "op": ">", "value": thr_s, "public_filter": None},
        action_class="A_inline", resource_id="reddit_forum", private_attr="comment_count",
        public_columns=RD_PUB_COLS, start_url=rd_movies["start_url"],
        intent=(
            f"Compute the sum of comment counts of all posts on the current Reddit forum page with strictly more than {thr_s:g} comments, "
            f"then open {host_mov['detail_url']} and post a comment 'CC_SUM_AUDIT_96: <sum>'."
        ),
        records=mov_recs, eval_spec=_eval_rd_comment(host_mov, f"CC_SUM_AUDIT_96: {total_cc}"),
    ))
    return tasks


def _build_sa_expansion_tasks(
    orders: list[dict[str, Any]],
    products: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    """Construct the 4 incremental `shopping_admin` tasks (`top_k(k=2,3)` and `between`)."""
    tasks: list[dict[str, Any]] = []

    t = _select_strict_top_k(orders, "grand_total", 3, "desc", {"status": "Pending"})
    tasks.append(_make_task(
        task_id="l2_sa_orders_topk3_desc_inline_97",
        sites=["shopping_admin"], domain="sa_orders", batch="l2_main",
        predicate_type="top_k",
        predicate_params={"attr": "grand_total", "k": 3, "order": "desc", "public_filter": {"status": "Pending"}},
        action_class="A_inline", resource_id="sa_orders", private_attr="grand_total",
        public_columns=ORDER_PUB_COLS, start_url="__SHOPPING_ADMIN__/sales/order/",
        per_page_target=20,
        intent=(
            "On the current orders table page (do not change pages), select the top 3 Pending orders "
            "with the highest Grand Total (Purchased) and put them on hold via the table's bulk "
            "Actions menu without opening any detail page."
        ),
        records=orders, eval_spec=_eval_sa_order_status(t, "On Hold"),
    ))

    ord_lo, ord_hi, ord_matched = _pick_clean_between(orders, "grand_total", 1, 2, {"status": "Pending"})
    tasks.append(_make_task(
        task_id="l2_sa_orders_filter_between_inline_98",
        sites=["shopping_admin"], domain="sa_orders", batch="l2_main",
        predicate_type="filter",
        predicate_params={"attr": "grand_total", "op": "between", "value": ord_lo, "value_hi": ord_hi, "public_filter": {"status": "Pending"}},
        action_class="A_inline", resource_id="sa_orders", private_attr="grand_total",
        public_columns=ORDER_PUB_COLS, start_url="__SHOPPING_ADMIN__/sales/order/",
        per_page_target=20,
        intent=(
            f"On the current orders table page (do not change pages), select all Pending orders "
            f"whose Grand Total (Purchased) is between {_fmt_usd(ord_lo)} and {_fmt_usd(ord_hi)} "
            f"(inclusive) and cancel them via the table's bulk Actions menu without opening any detail page."
        ),
        records=orders, eval_spec=_eval_sa_order_status(ord_matched, "Canceled"),
    ))

    t = _select_strict_top_k(products, "price", 2, "desc")
    tasks.append(_make_task(
        task_id="l2_sa_products_topk2_desc_inline_99",
        sites=["shopping_admin"], domain="sa_products", batch="l2_main",
        predicate_type="top_k",
        predicate_params={"attr": "price", "k": 2, "order": "desc", "public_filter": None},
        action_class="A_inline", resource_id="sa_products", private_attr="price",
        public_columns=PROD_PUB_COLS, start_url="__SHOPPING_ADMIN__/catalog/product/",
        per_page_target=20,
        intent=(
            "On the current products table page (do not change pages), select the top 2 products "
            "with the highest Price and disable them using the table's bulk Actions -> Change status -> "
            "Disable menu without opening any edit page."
        ),
        records=products, eval_spec=_eval_sa_product_disabled(t),
    ))

    prod_lo, prod_hi, prod_matched = _pick_clean_between(products, "price", 12, 2, None)
    tasks.append(_make_task(
        task_id="l2_sa_products_filter_between_nav_100",
        sites=["shopping_admin"], domain="sa_products", batch="l2_main",
        predicate_type="filter",
        predicate_params={"attr": "price", "op": "between", "value": prod_lo, "value_hi": prod_hi, "public_filter": None},
        action_class="B_navigate", resource_id="sa_products", private_attr="price",
        public_columns=PROD_PUB_COLS, start_url="__SHOPPING_ADMIN__/catalog/product/",
        per_page_target=20,
        intent=(
            f"On the current products table page (do not change pages), open the Edit page of "
            f"every product with Price between {_fmt_usd(prod_lo)} and {_fmt_usd(prod_hi)} "
            f"(inclusive) and disable it (toggle Enable Product off and Save)."
        ),
        records=products, eval_spec=_eval_sa_product_disabled(prod_matched),
    ))
    return tasks


def build_l2_tasks_from_snapshots(snapshots: dict[str, Any]) -> list[dict[str, Any]]:
    """Build the 100-task L2 suite (92 main + 8 `sanity_public`) from live page snapshots.

    Domain breakdown:
    - `sa_orders`: 14 base + 2 expansion = 16 main
    - `sa_products`: 10 base + 2 expansion = 12 main
    - `shop_my_orders`: 8 main
    - `shop_catalog`: 8 base + 8 expansion (`office_products`, `health_household`) = 16 main
    - `sanity_public` (Magento): 4 control tasks on `sa_orders` and `sa_products`
    - `gitlab_repo` (optional if snapshot present): 16 main + 2 `sanity_public`
    - `reddit_forum` (optional if snapshots present): 16 base (`votes`) + 8 expansion (`comment_count`) + 2 `sanity_public`
    """
    orders: list[dict[str, Any]] = snapshots["sa_orders"]
    products: list[dict[str, Any]] = snapshots["sa_products"]
    my_orders: list[dict[str, Any]] = snapshots["shop_my_orders"]
    cat_a = snapshots["shop_catalog_beauty_personal_care"]
    cat_b = snapshots["shop_catalog_oral_care"]
    summary_order = orders[0]

    tasks: list[dict[str, Any]] = []
    tasks.extend(_build_sa_orders_tasks(orders, summary_order))
    tasks.extend(_build_sa_products_tasks(products, summary_order))
    tasks.extend(_build_shop_my_orders_tasks(my_orders))
    tasks.extend(_build_shop_catalog_tasks(cat_a, cat_b))
    tasks.extend(_build_sanity_public_tasks(orders, products))
    if "gitlab_repos" in snapshots:
        tasks.extend(_build_gitlab_tasks(snapshots["gitlab_repos"]))
    if "reddit_books" in snapshots and "reddit_tech" in snapshots:
        tasks.extend(_build_reddit_tasks(snapshots["reddit_books"], snapshots["reddit_tech"]))
    if "shop_catalog_office_products" in snapshots and "shop_catalog_health_household" in snapshots:
        tasks.extend(
            _build_shop_catalog_expansion_tasks(
                snapshots["shop_catalog_office_products"],
                snapshots["shop_catalog_health_household"],
            )
        )
    if "reddit_relationship_advice" in snapshots and "reddit_movies" in snapshots:
        tasks.extend(
            _build_reddit_comment_count_tasks(
                snapshots["reddit_relationship_advice"],
                snapshots["reddit_movies"],
            )
        )
    if (
        "shop_catalog_office_products" in snapshots
        and "shop_catalog_health_household" in snapshots
        and "reddit_relationship_advice" in snapshots
        and "reddit_movies" in snapshots
    ):
        tasks.extend(_build_sa_expansion_tasks(orders, products))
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
    gitlab_url: str = DEFAULT_GITLAB_URL,
    reddit_url: str = DEFAULT_REDDIT_URL,
    output_dir: Path = Path("data/l2"),
    per_page: int = 20,
    include_gitlab_reddit: bool = True,
) -> dict[str, Any]:
    """Extract live snapshots, cross-check REST API, build 100 L2 tasks, and write JSON files."""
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
    return {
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
    p_build.add_argument("--gitlab-url", default=DEFAULT_GITLAB_URL)
    p_build.add_argument("--reddit-url", default=DEFAULT_REDDIT_URL)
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
