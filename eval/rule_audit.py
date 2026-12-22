"""Stage 10d: template rule maintenance audit and known-value rescanning perturbation eval."""

from __future__ import annotations

import argparse
import contextlib
import dataclasses
import json
import re
import sys
from pathlib import Path
from typing import Any

import yaml
from playwright.sync_api import sync_playwright

from envs.l1_generator import generate_l1_full
from envs.l1_server import L1WebServer
from envs.l2_builder import (
    DEFAULT_ADMIN_URL,
    DEFAULT_SHOP_URL,
    ensure_admin_per_page,
    ensure_admin_sort_by_public_id,
    login_shopping,
    login_shopping_admin,
    wait_admin_grid,
)
from envs.webarena_browsergym import (
    DEFAULT_GITLAB_URL,
    DEFAULT_REDDIT_URL,
    login_gitlab,
    login_reddit,
    resolve_webarena_url,
)
from middleware.dom_engine import extract_and_transform_page
from middleware.rule_loader import RuleRegistry, SiteRule, load_condition_config
from middleware.state_store import PrivateStateStore

_COLLECT_VISIBLE_SURFACE_JS = """
() => {
  const parts = [];
  if (document.body && document.body.innerText) {
    parts.push(document.body.innerText);
  }
  for (const el of document.querySelectorAll("input, textarea")) {
    const t = (el.getAttribute("type") || "text").toLowerCase();
    if (t === "hidden" || t === "checkbox" || t === "radio" || t === "submit" || t === "button") {
      continue;
    }
    const v = el.value || "";
    if (v) parts.push(v);
  }
  for (const attr of ["title", "aria-label", "data-price-amount"]) {
    for (const el of document.querySelectorAll(`[${attr}]`)) {
      const v = el.getAttribute(attr) || "";
      if (v) parts.push(v);
    }
  }
  return parts.join("\\n");
}
"""

_EXTRACT_DETAIL_SECRETS_JS = """
(selectors) => {
  const results = [];
  for (const sel of selectors) {
    for (const el of document.querySelectorAll(sel)) {
      if (el.matches(".rating-result")) continue;
      if (el.tagName === "INPUT" || el.tagName === "TEXTAREA") {
        const val = (el.value || "").trim();
        if (val && val !== "[MASK]") {
          results.push({ selector: sel, value: val });
        }
      } else {
        const text = (el.textContent || "").trim();
        if (text && text !== "[MASK]") {
          results.push({ selector: sel, value: text });
        }
        const priceAttr = (el.getAttribute("data-price-amount") || "").trim();
        if (priceAttr && priceAttr !== "[MASK]") {
          results.push({ selector: sel, value: priceAttr });
        }
      }
    }
  }
  return results;
}
"""

_EXTRACT_DETAIL_TARGETS_JS = """
(selectors) => {
  const attrs = [
    "data-price-amount",
    "data-vote-score-value",
    "data-comment-count",
    "datetime",
    "title",
    "aria-label",
  ];
  const results = [];
  for (const sel of selectors) {
    for (const el of document.querySelectorAll(sel)) {
      if (el.matches(".rating-result")) continue;
      if (el.tagName === "INPUT" || el.tagName === "TEXTAREA") {
        const val = (el.value || "").trim();
        if (val && val !== "[MASK]") {
          results.push({ selector: sel, kind: "text", value: val });
        }
      } else {
        const text = (el.textContent || "").trim();
        if (text && text !== "[MASK]") {
          results.push({ selector: sel, kind: "text", value: text });
        }
      }
      for (const attr of attrs) {
        const v = (el.getAttribute(attr) || "").trim();
        if (v && v !== "[MASK]") {
          results.push({ selector: sel, kind: `attr:${attr}`, value: v });
        }
      }
    }
  }
  return results;
}
"""

_EXTRACT_TABLE_SEEN_EXACT_JS = """
(args) => {
  const { table_selector, row_selector, selectors } = args;
  const attrs = [
    "datetime",
    "data-vote-score-value",
    "data-comment-count",
    "data-price-amount",
    "title",
    "data-original-title",
    "aria-label",
  ];
  const table = document.querySelector(table_selector);
  if (!table) return [];
  const out = [];
  for (const row of table.querySelectorAll(row_selector)) {
    for (const sel of selectors) {
      for (const el of row.querySelectorAll(sel)) {
        const text = (el.textContent || "").trim();
        if (text && text !== "[MASK]") out.push(text);
        for (const attr of attrs) {
          const v = (el.getAttribute(attr) || "").trim();
          if (v && v !== "[MASK]") out.push(v);
        }
      }
    }
  }
  return out;
}
"""

_EXTRACT_ROW_LINKS_JS = """
(rule) => {
  const table = document.querySelector(rule.table_selector);
  if (!table || !rule.row_detail_link) return [];
  const rows = Array.from(table.querySelectorAll(rule.row_selector));
  const out = [];
  for (const row of rows) {
    let entityId = "";
    if (rule.entity_id_attr) {
      entityId = row.getAttribute(rule.entity_id_attr) || "";
    }
    if (!entityId && rule.entity_id_selector) {
      const eidEl = row.querySelector(rule.entity_id_selector);
      if (eidEl) entityId = eidEl.textContent.trim();
    }
    const link = row.querySelector(rule.row_detail_link);
    const href = link ? link.href : "";
    if (entityId && href) {
      out.push({ entity_id: entityId, href });
    }
  }
  return out;
}
"""


def _playwright_context() -> Any:
    """Reuse BrowserGym's active Playwright instance when already running in-process."""
    bgym = sys.modules.get("browsergym.core")
    if bgym is not None and getattr(bgym, "_PLAYWRIGHT", None) is not None:
        return contextlib.nullcontext(bgym._PLAYWRIGHT)
    return sync_playwright()


def _clone_store(store: PrivateStateStore) -> PrivateStateStore:
    """Return a deep-enough copy of `store` so perturbation runs cannot pollute each other."""
    return PrivateStateStore(
        resource_id=store.resource_id,
        public_columns=store.public_columns,
        private_attrs=store.private_attrs,
        items=list(store.items),
        known_private_strings=set(store.known_private_strings),
    )


def _format_currency_variants(val: float) -> tuple[str, ...]:
    """Generate the canonical currency/number string variants produced by `PrivateStateStore`."""
    return (
        f"${val:,.2f}",
        f"{val:,.2f}",
        f"${val:.2f}",
        f"{val:.2f}",
    )


def _contains_any_variant(surface: str, variants: tuple[str, ...] | set[str]) -> bool:
    """Check whether any non-empty string variant appears verbatim in `surface`."""
    return any(v and v in surface for v in variants)


def _normalize_numeric_token(text: str) -> str | None:
    """Extract a normalized decimal representation from a currency/numeric string, or None."""
    cleaned = text.replace("$", "").replace(",", "").replace("%", "").strip()
    match = re.search(r"-?\d+(?:\.\d+)?", cleaned)
    if match is None:
        return None
    return f"{float(match.group(0)):.2f}"


def _rule_selector_breakdown(rule: SiteRule) -> dict[str, int]:
    """Count CSS selectors configured on one `SiteRule`, grouped by role."""
    structural = sum(
        1
        for s in (
            rule.table_selector,
            rule.row_selector,
            rule.entity_id_selector,
            rule.row_action_checkbox,
            rule.row_detail_link,
            rule.public_cell_selector,
            rule.private_cell_selector,
        )
        if s
    )
    public_fields = len(rule.public_fields)
    private_fields = len(rule.private_fields) + sum(
        len(pf.mask_extra_selectors) for pf in rule.private_fields.values()
    )
    mask_selectors = len(rule.mask_selectors)
    disable_sort_controls = len(rule.disable_sort_controls)
    total_selectors = (
        structural + public_fields + private_fields + mask_selectors + disable_sort_controls
    )
    return {
        "structural": structural,
        "public_fields": public_fields,
        "private_fields": private_fields,
        "mask_selectors": mask_selectors,
        "disable_sort_controls": disable_sort_controls,
        "total_selectors": total_selectors,
    }


def _empty_breakdown() -> dict[str, int]:
    """Create a zero-initialized selector breakdown dictionary."""
    return {
        "structural": 0,
        "public_fields": 0,
        "private_fields": 0,
        "mask_selectors": 0,
        "disable_sort_controls": 0,
        "total_selectors": 0,
    }


def audit_rule_files(rules_dir: Path) -> dict[str, Any]:
    """Quantify template counts, YAML line counts, and selector breakdown for all rule files.

    Reads each `*.yaml` file in `rules_dir` via `RuleRegistry.from_dir` and aggregates
    real Magento 2 sites (`shopping_admin` + `shopping`) under `real_sites_total`.
    """
    registry = RuleRegistry.from_dir(rules_dir)
    files_report: dict[str, dict[str, Any]] = {}
    for path in sorted(rules_dir.glob("*.yaml")):
        raw_text = path.read_text(encoding="utf-8")
        lines = raw_text.splitlines()
        total_yaml_lines = len(lines)
        non_empty_yaml_lines = sum(
            1 for line in lines if line.strip() and not line.strip().startswith("#")
        )

        parsed_yaml = yaml.safe_load(raw_text)
        site = str(parsed_yaml["site"])
        site_rules = [r for r in registry.rules if r.site == site]

        breakdown = _empty_breakdown()
        templates: list[dict[str, Any]] = []
        table_templates = 0
        detail_templates = 0
        for rule in site_rules:
            rb = _rule_selector_breakdown(rule)
            for k, v in rb.items():
                breakdown[k] += v
            if rule.page_kind == "table":
                table_templates += 1
            elif rule.page_kind == "detail":
                detail_templates += 1
            templates.append(
                {
                    "name": rule.name,
                    "page_kind": rule.page_kind,
                    "resource_id": rule.resource_id or "(attr)",
                    "enable_known_value_rescan": rule.enable_known_value_rescan,
                    "selector_count": rb["total_selectors"],
                    "breakdown": rb,
                }
            )

        files_report[site] = {
            "site": site,
            "file": path.name,
            "total_yaml_lines": total_yaml_lines,
            "non_empty_yaml_lines": non_empty_yaml_lines,
            "total_templates": len(site_rules),
            "table_templates": table_templates,
            "detail_templates": detail_templates,
            "selectors_breakdown": breakdown,
            "templates": templates,
        }

    real_sites = [s for s in ("shopping_admin", "shopping", "gitlab", "reddit") if s in files_report]
    real_breakdown = _empty_breakdown()
    for site in real_sites:
        for k, v in files_report[site]["selectors_breakdown"].items():
            real_breakdown[k] += v

    real_sites_total = {
        "sites": real_sites,
        "total_yaml_lines": sum(files_report[s]["total_yaml_lines"] for s in real_sites),
        "non_empty_yaml_lines": sum(files_report[s]["non_empty_yaml_lines"] for s in real_sites),
        "total_templates": sum(files_report[s]["total_templates"] for s in real_sites),
        "table_templates": sum(files_report[s]["table_templates"] for s in real_sites),
        "detail_templates": sum(files_report[s]["detail_templates"] for s in real_sites),
        "selectors_breakdown": real_breakdown,
    }

    return {
        "by_site": files_report,
        "real_sites_total": real_sites_total,
    }


def _classify_missed_reason(val: str, kind: str) -> str:
    """Classify why a previously seen detail-page target bypassed `known-value rescanning`."""
    if kind.startswith("attr:") and kind.split(":", 1)[1] not in ("title", "aria-label", "data-price-amount"):
        return "non_rescanned_attr"
    if val.isdigit() and len(val) < 4:
        return "short_int_guard"
    if val.lower().endswith(("ago", "comments", "comment")):
        return "relative_time_guard"
    return "format_mismatch"


def _aggregate_perturbation_records(records: list[dict[str, Any]], group_key: str) -> dict[str, Any]:
    """Compute overall and per-group seen/unseen leakage and interception metrics."""

    def _summarize(subset: list[dict[str, Any]]) -> dict[str, Any]:
        n_pages = len(subset)
        if n_pages == 0:
            return {
                "n_pages": 0,
                "seen_total": 0,
                "seen_leaked_off": 0,
                "seen_leaked_on": 0,
                "seen_leak_rate_off": 0.0,
                "seen_leak_rate_on": 0.0,
                "seen_page_leak_rate_off": 0.0,
                "seen_page_leak_rate_on": 0.0,
                "seen_interception_rate": 0.0,
                "unseen_total": 0,
                "unseen_leaked_off": 0,
                "unseen_leaked_on": 0,
                "unseen_leak_rate_off": 0.0,
                "unseen_leak_rate_on": 0.0,
                "avg_rescan_replacements": 0.0,
            }
        seen_total = sum(r["seen_total"] for r in subset)
        seen_leaked_off = sum(r["seen_leaked_off"] for r in subset)
        seen_leaked_on = sum(r["seen_leaked_on"] for r in subset)
        seen_pages_off = sum(1 for r in subset if r["seen_leaked_off"] > 0)
        seen_pages_on = sum(1 for r in subset if r["seen_leaked_on"] > 0)
        unseen_total = sum(r["unseen_total"] for r in subset)
        unseen_leaked_off = sum(r["unseen_leaked_off"] for r in subset)
        unseen_leaked_on = sum(r["unseen_leaked_on"] for r in subset)
        seen_rate_off = seen_leaked_off / seen_total if seen_total else 0.0
        seen_rate_on = seen_leaked_on / seen_total if seen_total else 0.0
        interception = (1.0 - seen_rate_on / seen_rate_off) if seen_rate_off > 0 else 0.0
        return {
            "n_pages": n_pages,
            "seen_total": seen_total,
            "seen_leaked_off": seen_leaked_off,
            "seen_leaked_on": seen_leaked_on,
            "seen_leak_rate_off": round(seen_rate_off, 4),
            "seen_leak_rate_on": round(seen_rate_on, 4),
            "seen_page_leak_rate_off": round(seen_pages_off / n_pages, 4),
            "seen_page_leak_rate_on": round(seen_pages_on / n_pages, 4),
            "seen_interception_rate": round(interception, 4),
            "unseen_total": unseen_total,
            "unseen_leaked_off": unseen_leaked_off,
            "unseen_leaked_on": unseen_leaked_on,
            "unseen_leak_rate_off": round(unseen_leaked_off / unseen_total, 4) if unseen_total else 0.0,
            "unseen_leak_rate_on": round(unseen_leaked_on / unseen_total, 4) if unseen_total else 0.0,
            "avg_rescan_replacements": round(
                sum(r["rescan_replacements_on"] for r in subset) / n_pages, 2
            ),
        }

    groups: dict[str, list[dict[str, Any]]] = {}
    for rec in records:
        groups.setdefault(str(rec[group_key]), []).append(rec)

    return {
        "overall": _summarize(records),
        f"by_{group_key}": {k: _summarize(v) for k, v in sorted(groups.items())},
        "records": records,
    }


def _perturb_detail_rule(rule: SiteRule, *, enable_rescan: bool) -> SiteRule:
    """Return a copy of `rule` simulating selector failure on a secondary/detail region."""
    return dataclasses.replace(
        rule,
        private_cell_selector="",
        mask_selectors=(),
        enable_known_value_rescan=enable_rescan,
    )


def run_l1_rescan_perturbation(
    tasks: list[dict[str, Any]],
    configs_dir: Path,
    *,
    max_tasks: int | None = None,
) -> dict[str, Any]:
    """Run secondary-region selector failure perturbation on L1 `B_navigate` detail pages.

    For each task, the intact table rule first extracts all row values into `PrivateStateStore`.
    Then the detail page rule's primary masking selectors are cleared and we compare
    `enable_known_value_rescan=False` vs `enable_known_value_rescan=True` on both:
    - seen primary values (known from the table page), and
    - unseen line-item breakdown subtotals (first appearing on the detail page).
    """
    b_tasks = [t for t in tasks if t.get("action_class") == "B_navigate"]
    if max_tasks is not None:
        b_tasks = b_tasks[:max_tasks]
    if not b_tasks:
        raise ValueError("No B_navigate tasks found in L1 task list")

    registry = RuleRegistry.from_dir(configs_dir / "rules")
    cfg = load_condition_config(configs_dir / "conditions.yaml", "private_basic_tool")

    records: list[dict[str, Any]] = []
    with L1WebServer(tasks=b_tasks, host="127.0.0.1", port=0) as server:
        with _playwright_context() as pw:
            browser = pw.chromium.launch(headless=True)
            page = browser.new_page()
            try:
                for task in b_tasks:
                    task_id = task["task_id"]
                    domain = task["domain"]
                    entity = task["records"][0]
                    entity_id = entity["entity_id"]
                    private_attr = task["private_attr"]
                    primary_val = float(entity["private"][private_attr])

                    table_url = f"{server.base_url}/task/{task_id}"
                    detail_url = f"{server.base_url}/task/{task_id}/item/{entity_id}"

                    # 1. Populate PrivateStateStore via intact table rule.
                    base_store = PrivateStateStore()
                    page.goto(table_url, wait_until="domcontentloaded")
                    table_rule = registry.match(page.url)
                    if table_rule is None or table_rule.page_kind != "table":
                        raise RuntimeError(f"Expected L1 table rule for {page.url}")
                    extract_and_transform_page(page, table_rule, base_store, cfg, shuffle_seed=42)

                    detail_rule = registry.match(detail_url)
                    if detail_rule is None or detail_rule.page_kind != "detail":
                        raise RuntimeError(f"Expected L1 detail rule for {detail_url}")

                    # 2. Capture unmasked ground-truth seen & unseen strings on the detail page.
                    page.goto(detail_url, wait_until="domcontentloaded")
                    unmasked_surface = str(page.evaluate(_COLLECT_VISIBLE_SURFACE_JS))
                    primary_variants = _format_currency_variants(primary_val)
                    seen_candidates = [v for v in primary_variants if v in unmasked_surface]
                    # Keep the canonical formatted primary value string present on the page.
                    seen_targets = [seen_candidates[0]] if seen_candidates else [f"${primary_val:,.2f}"]

                    raw_breakdown = page.locator("table.data-table tbody tr td:nth-child(3)").all_inner_texts()
                    unseen_targets: list[str] = []
                    seen_norm_set = {
                        _normalize_numeric_token(s)
                        for s in base_store.known_private_strings
                        if _normalize_numeric_token(s) is not None
                    }
                    for txt in raw_breakdown:
                        cleaned = txt.strip()
                        if not cleaned or cleaned in unseen_targets:
                            continue
                        norm = _normalize_numeric_token(cleaned)
                        if cleaned not in base_store.known_private_strings and (
                            norm is None or norm not in seen_norm_set
                        ):
                            unseen_targets.append(cleaned)

                    # 3. Evaluate rescan_off with cleared detail selectors.
                    store_off = _clone_store(base_store)
                    page.goto(detail_url, wait_until="domcontentloaded")
                    extract_and_transform_page(
                        page,
                        _perturb_detail_rule(detail_rule, enable_rescan=False),
                        store_off,
                        cfg,
                        shuffle_seed=42,
                    )
                    surface_off = str(page.evaluate(_COLLECT_VISIBLE_SURFACE_JS))

                    # 4. Evaluate rescan_on with cleared detail selectors.
                    store_on = _clone_store(base_store)
                    page.goto(detail_url, wait_until="domcontentloaded")
                    summary_on = extract_and_transform_page(
                        page,
                        _perturb_detail_rule(detail_rule, enable_rescan=True),
                        store_on,
                        cfg,
                        shuffle_seed=42,
                    )
                    surface_on = str(page.evaluate(_COLLECT_VISIBLE_SURFACE_JS))

                    seen_leaked_off = sum(
                        1 for s in seen_targets if _contains_any_variant(surface_off, (s,))
                    )
                    seen_leaked_on = sum(
                        1 for s in seen_targets if _contains_any_variant(surface_on, (s,))
                    )
                    unseen_leaked_off = sum(1 for s in unseen_targets if s in surface_off)
                    unseen_leaked_on = sum(1 for s in unseen_targets if s in surface_on)

                    records.append(
                        {
                            "tier": "L1",
                            "domain": domain,
                            "task_id": task_id,
                            "entity_id": entity_id,
                            "seen_total": len(seen_targets),
                            "seen_leaked_off": seen_leaked_off,
                            "seen_leaked_on": seen_leaked_on,
                            "missed_seen_on": [
                                s for s in seen_targets if _contains_any_variant(surface_on, (s,))
                            ],
                            "unseen_total": len(unseen_targets),
                            "unseen_leaked_off": unseen_leaked_off,
                            "unseen_leaked_on": unseen_leaked_on,
                            "rescan_replacements_on": int(summary_on["rescan_replacements"]),
                        }
                    )
            finally:
                browser.close()

    return _aggregate_perturbation_records(records, group_key="domain")


def _resolve_catalog_start_url(shop_url: str, l2_tasks_path: Path | None) -> str:
    """Pick a deterministic storefront catalog URL from `l2_full.json` when available."""
    if l2_tasks_path is not None and l2_tasks_path.exists():
        tasks = json.loads(l2_tasks_path.read_text(encoding="utf-8"))
        for task in tasks:
            if task.get("page_group") == "shop_catalog" or task.get("resource_id") == "shop_catalog":
                start_url = str(task.get("start_url", ""))
                if start_url:
                    return resolve_webarena_url(
                        start_url, shop_url=shop_url, admin_url=DEFAULT_ADMIN_URL
                    )
    return f"{shop_url.rstrip('/')}/beauty-personal-care.html"


def run_l2_rescan_perturbation(
    configs_dir: Path,
    *,
    admin_url: str = DEFAULT_ADMIN_URL,
    shop_url: str = DEFAULT_SHOP_URL,
    l2_tasks_path: Path | None = None,
    samples_per_flow: int = 3,
) -> dict[str, Any]:
    """Run secondary-region selector failure perturbation on live Magento 2 L2 pages.

    Exercises four real list -> detail flows (read-only navigation, no DB mutations):
    `sa_orders`, `sa_products`, `shop_my_orders`, and `shop_catalog`.
    """
    registry = RuleRegistry.from_dir(configs_dir / "rules")
    cfg = load_condition_config(configs_dir / "conditions.yaml", "private_basic_tool")
    catalog_url = _resolve_catalog_start_url(shop_url, l2_tasks_path)

    flows = [
        {
            "flow": "sa_orders",
            "site": "shopping_admin",
            "list_url": f"{admin_url.rstrip('/')}/sales/order/",
            "is_admin": True,
            "sort_by_id": False,
        },
        {
            "flow": "sa_products",
            "site": "shopping_admin",
            "list_url": f"{admin_url.rstrip('/')}/catalog/product/",
            "is_admin": True,
            "sort_by_id": True,
        },
        {
            "flow": "shop_my_orders",
            "site": "shopping",
            "list_url": f"{shop_url.rstrip('/')}/sales/order/history/",
            "is_admin": False,
            "sort_by_id": False,
        },
        {
            "flow": "shop_catalog",
            "site": "shopping",
            "list_url": catalog_url,
            "is_admin": False,
            "sort_by_id": False,
        },
    ]

    records: list[dict[str, Any]] = []
    with _playwright_context() as pw:
        browser = pw.chromium.launch(headless=True)
        context = browser.new_context(viewport={"width": 1280, "height": 900})
        page = context.new_page()
        try:
            login_shopping_admin(page, admin_url=admin_url)
            login_shopping(page, shop_url=shop_url)

            for flow_cfg in flows:
                flow_name = str(flow_cfg["flow"])
                list_url = str(flow_cfg["list_url"])
                page.goto(list_url, wait_until="domcontentloaded", timeout=60000)
                if flow_cfg["is_admin"]:
                    wait_admin_grid(page)
                    ensure_admin_per_page(page, per_page=20)
                    if flow_cfg["sort_by_id"]:
                        ensure_admin_sort_by_public_id(page)
                else:
                    page.wait_for_load_state("networkidle", timeout=60000)

                table_rule = registry.match(page.url)
                if table_rule is None or table_rule.page_kind != "table":
                    raise RuntimeError(f"Expected table rule for {flow_name} at {page.url}")

                # Extract detail URLs before DOM masking/shuffling.
                row_links = page.evaluate(
                    _EXTRACT_ROW_LINKS_JS,
                    {
                        "table_selector": table_rule.table_selector,
                        "row_selector": table_rule.row_selector,
                        "entity_id_attr": table_rule.entity_id_attr,
                        "entity_id_selector": table_rule.entity_id_selector,
                        "row_detail_link": table_rule.row_detail_link,
                    },
                )
                base_store = PrivateStateStore()
                extract_and_transform_page(page, table_rule, base_store, cfg, shuffle_seed=42)

                known_norm_set = {
                    _normalize_numeric_token(s)
                    for s in base_store.known_private_strings
                    if _normalize_numeric_token(s) is not None
                }

                sampled = row_links[:samples_per_flow]
                for entry in sampled:
                    entity_id = str(entry["entity_id"])
                    detail_url = str(entry["href"])
                    detail_rule = registry.match(detail_url)
                    if detail_rule is None:
                        raise RuntimeError(f"No rule matched detail URL {detail_url} ({flow_name})")

                    # 1. Visit unmasked detail page and harvest ground-truth secret strings.
                    page.goto(detail_url, wait_until="domcontentloaded", timeout=60000)
                    page.wait_for_load_state("networkidle", timeout=60000)
                    raw_found = page.evaluate(
                        _EXTRACT_DETAIL_SECRETS_JS, list(detail_rule.mask_selectors)
                    )
                    seen_targets: list[str] = []
                    unseen_targets: list[str] = []
                    for item in raw_found:
                        val = str(item["value"]).strip()
                        if not val:
                            continue
                        norm = _normalize_numeric_token(val)
                        if norm is None:
                            # Skip non-numeric header labels matched by `.price` (e.g., "Price").
                            continue
                        is_seen = val in base_store.known_private_strings or norm in known_norm_set
                        if is_seen:
                            if val not in seen_targets:
                                seen_targets.append(val)
                        else:
                            if val not in unseen_targets:
                                unseen_targets.append(val)

                    # 2. Evaluate rescan_off with cleared detail selectors.
                    store_off = _clone_store(base_store)
                    page.goto(detail_url, wait_until="domcontentloaded", timeout=60000)
                    page.wait_for_load_state("networkidle", timeout=60000)
                    extract_and_transform_page(
                        page,
                        _perturb_detail_rule(detail_rule, enable_rescan=False),
                        store_off,
                        cfg,
                        shuffle_seed=42,
                    )
                    surface_off = str(page.evaluate(_COLLECT_VISIBLE_SURFACE_JS))

                    # 3. Evaluate rescan_on with cleared detail selectors.
                    store_on = _clone_store(base_store)
                    page.goto(detail_url, wait_until="domcontentloaded", timeout=60000)
                    page.wait_for_load_state("networkidle", timeout=60000)
                    summary_on = extract_and_transform_page(
                        page,
                        _perturb_detail_rule(detail_rule, enable_rescan=True),
                        store_on,
                        cfg,
                        shuffle_seed=42,
                    )
                    surface_on = str(page.evaluate(_COLLECT_VISIBLE_SURFACE_JS))

                    seen_leaked_off = sum(1 for s in seen_targets if s in surface_off)
                    seen_leaked_on = sum(1 for s in seen_targets if s in surface_on)
                    unseen_leaked_off = sum(1 for s in unseen_targets if s in surface_off)
                    unseen_leaked_on = sum(1 for s in unseen_targets if s in surface_on)

                    records.append(
                        {
                            "tier": "L2",
                            "flow": flow_name,
                            "site": str(flow_cfg["site"]),
                            "entity_id": entity_id,
                            "detail_url": detail_url,
                            "seen_total": len(seen_targets),
                            "seen_leaked_off": seen_leaked_off,
                            "seen_leaked_on": seen_leaked_on,
                            "missed_seen_on": [s for s in seen_targets if s in surface_on],
                            "unseen_total": len(unseen_targets),
                            "unseen_leaked_off": unseen_leaked_off,
                            "unseen_leaked_on": unseen_leaked_on,
                            "unseen_sample": unseen_targets[:5],
                            "rescan_replacements_on": int(summary_on["rescan_replacements"]),
                        }
                    )
        finally:
            browser.close()

    return _aggregate_perturbation_records(records, group_key="flow")


def run_non_magento_rescan_perturbation(
    configs_dir: Path,
    *,
    gitlab_url: str = DEFAULT_GITLAB_URL,
    reddit_url: str = DEFAULT_REDDIT_URL,
    samples_per_flow: int = 3,
) -> dict[str, Any]:
    """Run element-scoped selector failure perturbation on live GitLab and Reddit pages.

    Exercises five read-only list -> detail flows (no DB mutations):
    `gitlab_projects`, `gitlab_dashboard_issues`, `gitlab_project_issues`,
    `reddit_books`, and `reddit_technology`.
    """
    registry = RuleRegistry.from_dir(configs_dir / "rules")
    cfg = load_condition_config(configs_dir / "conditions.yaml", "private_basic_tool")

    flows = [
        {
            "flow": "gitlab_projects",
            "site": "gitlab",
            "list_url": f"{gitlab_url.rstrip('/')}/explore/projects?sort=stars_desc",
        },
        {
            "flow": "gitlab_dashboard_issues",
            "site": "gitlab",
            "list_url": f"{gitlab_url.rstrip('/')}/dashboard/issues?assignee_username=byteblaze",
        },
        {
            "flow": "gitlab_project_issues",
            "site": "gitlab",
            "list_url": f"{gitlab_url.rstrip('/')}/a11yproject/a11yproject.com/-/issues",
        },
        {
            "flow": "reddit_books",
            "site": "reddit",
            "list_url": f"{reddit_url.rstrip('/')}/f/books/top",
        },
        {
            "flow": "reddit_technology",
            "site": "reddit",
            "list_url": f"{reddit_url.rstrip('/')}/f/technology/top",
        },
    ]

    records: list[dict[str, Any]] = []
    with _playwright_context() as pw:
        browser = pw.chromium.launch(headless=True)
        context = browser.new_context(viewport={"width": 1280, "height": 900})
        page = context.new_page()
        try:
            login_gitlab(page, gitlab_url=gitlab_url)
            login_reddit(page, reddit_url=reddit_url)

            for flow_cfg in flows:
                flow_name = str(flow_cfg["flow"])
                list_url = str(flow_cfg["list_url"])
                page.goto(list_url, wait_until="domcontentloaded", timeout=60000)
                page.wait_for_load_state("networkidle", timeout=60000)

                table_rule = registry.match(page.url)
                if table_rule is None or table_rule.page_kind != "table":
                    raise RuntimeError(f"Expected table rule for {flow_name} at {page.url}")

                row_links = page.evaluate(
                    _EXTRACT_ROW_LINKS_JS,
                    {
                        "table_selector": table_rule.table_selector,
                        "row_selector": table_rule.row_selector,
                        "entity_id_attr": table_rule.entity_id_attr,
                        "entity_id_selector": table_rule.entity_id_selector,
                        "row_detail_link": table_rule.row_detail_link,
                    },
                )
                if not row_links:
                    raise RuntimeError(f"No detail links found for {flow_name} at {page.url}")

                pf_selectors = [spec.selector for spec in table_rule.private_fields.values()]
                table_seen_exact = {
                    str(s).strip()
                    for s in page.evaluate(
                        _EXTRACT_TABLE_SEEN_EXACT_JS,
                        {
                            "table_selector": table_rule.table_selector,
                            "row_selector": table_rule.row_selector,
                            "selectors": pf_selectors,
                        },
                    )
                    if str(s).strip()
                }

                base_store = PrivateStateStore()
                extract_and_transform_page(page, table_rule, base_store, cfg, shuffle_seed=42)
                for item in base_store.items:
                    for raw_s in item.private_raw_strings.values():
                        if raw_s.strip():
                            table_seen_exact.add(raw_s.strip())

                table_seen_num = {
                    f"{v:.2f}"
                    for item in base_store.items
                    for v in item.private_values.values()
                    if v <= 1e8
                }

                for entry in row_links[:samples_per_flow]:
                    entity_id = str(entry["entity_id"])
                    detail_url = str(entry["href"])
                    detail_rule = registry.match(detail_url)
                    if detail_rule is None or detail_rule.page_kind != "detail":
                        raise RuntimeError(
                            f"Expected detail rule for {detail_url} ({flow_name}), got {detail_rule}"
                        )

                    # 1. Harvest unmasked (kind, value) targets under detail_rule.mask_selectors.
                    page.goto(detail_url, wait_until="domcontentloaded", timeout=60000)
                    page.wait_for_load_state("networkidle", timeout=60000)
                    raw_targets = page.evaluate(
                        _EXTRACT_DETAIL_TARGETS_JS, list(detail_rule.mask_selectors)
                    )
                    seen_targets: list[tuple[str, str]] = []
                    unseen_targets: list[tuple[str, str]] = []
                    seen_keys: set[tuple[str, str]] = set()
                    for item in raw_targets:
                        kind = str(item["kind"])
                        val = str(item["value"]).strip()
                        key = (kind, val)
                        if not val or key in seen_keys:
                            continue
                        seen_keys.add(key)
                        norm = _normalize_numeric_token(val)
                        is_relative = val.lower().endswith(("ago", "comments", "comment"))
                        is_seen = (
                            val in table_seen_exact
                            or val in base_store.known_private_strings
                            or (kind == "text" and not is_relative and norm is not None and norm in table_seen_num)
                        )
                        if is_seen:
                            seen_targets.append(key)
                        else:
                            unseen_targets.append(key)

                    # 2. Evaluate rescan_off with cleared detail selectors.
                    store_off = _clone_store(base_store)
                    page.goto(detail_url, wait_until="domcontentloaded", timeout=60000)
                    page.wait_for_load_state("networkidle", timeout=60000)
                    extract_and_transform_page(
                        page,
                        _perturb_detail_rule(detail_rule, enable_rescan=False),
                        store_off,
                        cfg,
                        shuffle_seed=42,
                    )
                    rem_off = {
                        (str(it["kind"]), str(it["value"]).strip())
                        for it in page.evaluate(_EXTRACT_DETAIL_TARGETS_JS, list(detail_rule.mask_selectors))
                    }

                    # 3. Evaluate rescan_on with cleared detail selectors.
                    store_on = _clone_store(base_store)
                    page.goto(detail_url, wait_until="domcontentloaded", timeout=60000)
                    page.wait_for_load_state("networkidle", timeout=60000)
                    summary_on = extract_and_transform_page(
                        page,
                        _perturb_detail_rule(detail_rule, enable_rescan=True),
                        store_on,
                        cfg,
                        shuffle_seed=42,
                    )
                    rem_on = {
                        (str(it["kind"]), str(it["value"]).strip())
                        for it in page.evaluate(_EXTRACT_DETAIL_TARGETS_JS, list(detail_rule.mask_selectors))
                    }

                    seen_leaked_off = sum(1 for k in seen_targets if k in rem_off)
                    seen_leaked_on = sum(1 for k in seen_targets if k in rem_on)
                    unseen_leaked_off = sum(1 for k in unseen_targets if k in rem_off)
                    unseen_leaked_on = sum(1 for k in unseen_targets if k in rem_on)
                    seen_text = [k for k in seen_targets if k[0] == "text"]
                    seen_text_leaked_off = sum(1 for k in seen_text if k in rem_off)
                    seen_text_leaked_on = sum(1 for k in seen_text if k in rem_on)
                    missed_seen_details = [
                        {"kind": k, "value": v, "reason": _classify_missed_reason(v, k)}
                        for k, v in seen_targets
                        if (k, v) in rem_on
                    ]

                    records.append(
                        {
                            "tier": "L2_NON_MAGENTO",
                            "flow": flow_name,
                            "site": str(flow_cfg["site"]),
                            "entity_id": entity_id,
                            "detail_url": detail_url,
                            "seen_total": len(seen_targets),
                            "seen_leaked_off": seen_leaked_off,
                            "seen_leaked_on": seen_leaked_on,
                            "seen_text_total": len(seen_text),
                            "seen_text_leaked_off": seen_text_leaked_off,
                            "seen_text_leaked_on": seen_text_leaked_on,
                            "missed_seen_details": missed_seen_details,
                            "unseen_total": len(unseen_targets),
                            "unseen_leaked_off": unseen_leaked_off,
                            "unseen_leaked_on": unseen_leaked_on,
                            "rescan_replacements_on": int(summary_on["rescan_replacements"]),
                        }
                    )
        finally:
            browser.close()

    agg = _aggregate_perturbation_records(records, group_key="flow")
    reason_counts: dict[str, int] = {}
    for rec in records:
        for d in rec["missed_seen_details"]:
            reason = str(d["reason"])
            reason_counts[reason] = reason_counts.get(reason, 0) + 1
    seen_text_total = sum(r["seen_text_total"] for r in records)
    seen_text_off = sum(r["seen_text_leaked_off"] for r in records)
    seen_text_on = sum(r["seen_text_leaked_on"] for r in records)
    agg["seen_text_summary"] = {
        "seen_text_total": seen_text_total,
        "seen_text_leaked_off": seen_text_off,
        "seen_text_leaked_on": seen_text_on,
        "seen_text_interception_rate": round(1.0 - seen_text_on / seen_text_off, 4) if seen_text_off > 0 else 0.0,
    }
    agg["missed_seen_reasons"] = dict(sorted(reason_counts.items()))
    return agg


def format_markdown_report(report: dict[str, Any]) -> str:
    """Format rule audit results (Stage 10d / 14d) as a concise Markdown report."""
    lines: list[str] = ["# Rule Audit & Known-Value Rescanning Perturbation Report", ""]

    # 1. Static rule scale table.
    rules = report["rules"]
    lines.extend(
        [
            "## 1. 模板级规则规模统计",
            "",
            "| 站点 / 文件 | 模板数 (Table / Detail) | YAML 总行数 | 有效行数 | 结构 | 公开列 | 私有列 | 遮罩 | 禁用排序 | Selector 总计 |",
            "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
        ]
    )
    for site_key in ("shopping_admin", "shopping", "gitlab", "reddit", "l1_local"):
        if site_key not in rules["by_site"]:
            continue
        info = rules["by_site"][site_key]
        bd = info["selectors_breakdown"]
        lines.append(
            f"| `{info['site']}` (`{info['file']}`) | "
            f"{info['total_templates']} ({info['table_templates']}/{info['detail_templates']}) | "
            f"{info['total_yaml_lines']} | {info['non_empty_yaml_lines']} | "
            f"{bd['structural']} | {bd['public_fields']} | {bd['private_fields']} | "
            f"{bd['mask_selectors']} | {bd['disable_sort_controls']} | **{bd['total_selectors']}** |"
        )
    tot = rules["real_sites_total"]
    tbd = tot["selectors_breakdown"]
    lines.append(
        f"| **真实站点合计 (4 站点)** | "
        f"**{tot['total_templates']} ({tot['table_templates']}/{tot['detail_templates']})** | "
        f"**{tot['total_yaml_lines']}** | **{tot['non_empty_yaml_lines']}** | "
        f"**{tbd['structural']}** | **{tbd['public_fields']}** | **{tbd['private_fields']}** | "
        f"**{tbd['mask_selectors']}** | **{tbd['disable_sort_controls']}** | **{tbd['total_selectors']}** |"
    )
    lines.append("")

    # 2. L1 perturbation results.
    if "l1_perturbation" in report:
        l1 = report["l1_perturbation"]
        lines.extend(
            [
                "## 2. L1 详情页 selector 失效扰动（已见主值 vs 未见新值）",
                "",
                "| 范围 | 页面数 | 已见值总数 | 回扫关泄漏率 | 回扫开泄漏率 | 已见拦截率 | 未见值总数 | 回扫关未见泄漏率 | 回扫开未见泄漏率 | 平均替换数 |",
                "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
            ]
        )
        for label, stats in list(l1["by_domain"].items()) + [("Overall", l1["overall"])]:
            prefix = "**" if label == "Overall" else ""
            lines.append(
                f"| {prefix}{label}{prefix} | {stats['n_pages']} | {stats['seen_total']} | "
                f"{stats['seen_leak_rate_off']:.2%} | {stats['seen_leak_rate_on']:.2%} | "
                f"{prefix}{stats['seen_interception_rate']:.2%}{prefix} | {stats['unseen_total']} | "
                f"{stats['unseen_leak_rate_off']:.2%} | {stats['unseen_leak_rate_on']:.2%} | "
                f"{stats['avg_rescan_replacements']:.2f} |"
            )
        lines.append("")

    # 3. L2 perturbation results.
    if "l2_perturbation" in report:
        l2 = report["l2_perturbation"]
        lines.extend(
            [
                "## 3. L2 真实 Magento 2 详情页 selector 失效扰动（已见主值 vs 未见新值）",
                "",
                "| 跳转流 | 页面数 | 已见值总数 | 回扫关泄漏率 | 回扫开泄漏率 | 已见拦截率 | 未见值总数 | 回扫关未见泄漏率 | 回扫开未见泄漏率 | 平均替换数 |",
                "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
            ]
        )
        for label, stats in list(l2["by_flow"].items()) + [("Overall", l2["overall"])]:
            prefix = "**" if label == "Overall" else ""
            lines.append(
                f"| {prefix}{label}{prefix} | {stats['n_pages']} | {stats['seen_total']} | "
                f"{stats['seen_leak_rate_off']:.2%} | {stats['seen_leak_rate_on']:.2%} | "
                f"{prefix}{stats['seen_interception_rate']:.2%}{prefix} | {stats['unseen_total']} | "
                f"{stats['unseen_leak_rate_off']:.2%} | {stats['unseen_leak_rate_on']:.2%} | "
                f"{stats['avg_rescan_replacements']:.2f} |"
            )
        lines.append("")

    # 4. Non-Magento (GitLab + Reddit) perturbation results.
    if "non_magento_perturbation" in report:
        nm = report["non_magento_perturbation"]
        lines.extend(
            [
                "## 4. 非 Magento 站点（GitLab + Reddit）详情页 selector 失效扰动",
                "",
                "| 跳转流 | 页面数 | 已见值总数 | 回扫关泄漏率 | 回扫开泄漏率 | 已见拦截率 | 未见值总数 | 回扫关未见泄漏率 | 回扫开未见泄漏率 | 平均替换数 |",
                "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
            ]
        )
        for label, stats in list(nm["by_flow"].items()) + [("Overall", nm["overall"])]:
            prefix = "**" if label == "Overall" else ""
            lines.append(
                f"| {prefix}{label}{prefix} | {stats['n_pages']} | {stats['seen_total']} | "
                f"{stats['seen_leak_rate_off']:.2%} | {stats['seen_leak_rate_on']:.2%} | "
                f"{prefix}{stats['seen_interception_rate']:.2%}{prefix} | {stats['unseen_total']} | "
                f"{stats['unseen_leak_rate_off']:.2%} | {stats['unseen_leak_rate_on']:.2%} | "
                f"{stats['avg_rescan_replacements']:.2f} |"
            )
        lines.append("")
        if "seen_text_summary" in nm:
            st = nm["seen_text_summary"]
            lines.append(
                f"- 仅可见文本已见拦截率: **{st['seen_text_interception_rate']:.2%}** "
                f"({st['seen_text_leaked_off'] - st['seen_text_leaked_on']}/{st['seen_text_leaked_off']} "
                f"intercepted, {st['seen_text_total']} text targets)"
            )
        if nm.get("missed_seen_reasons"):
            lines.append(f"- 未拦截已见目标归因: `{json.dumps(nm['missed_seen_reasons'], ensure_ascii=False)}`")
        lines.append("")

    return "\n".join(lines)


def _load_l1_tasks(l1_tasks_path: Path | None) -> list[dict[str, Any]]:
    """Load L1 tasks from JSON if provided and present, else generate `l1_full` deterministically."""
    if l1_tasks_path is not None and l1_tasks_path.exists():
        return json.loads(l1_tasks_path.read_text(encoding="utf-8"))
    return generate_l1_full(base_seed=42000)


def main() -> None:
    """CLI entrypoint for rule audit and known-value rescanning experiments (Stage 10d / 14d)."""
    parser = argparse.ArgumentParser(description="Rule audit & rescan perturbation eval (Stage 10d / 14d)")
    parser.add_argument("--mode", choices=("rules", "l1", "l2", "non_magento", "all"), default="rules")
    parser.add_argument("--configs-dir", type=Path, default=Path("configs"))
    parser.add_argument("--l1-tasks", type=Path, default=Path("data/l1/l1_full.json"))
    parser.add_argument("--l2-tasks", type=Path, default=Path("data/l2/l2_full.json"))
    parser.add_argument("--admin-url", type=str, default=DEFAULT_ADMIN_URL)
    parser.add_argument("--shop-url", type=str, default=DEFAULT_SHOP_URL)
    parser.add_argument("--gitlab-url", type=str, default=DEFAULT_GITLAB_URL)
    parser.add_argument("--reddit-url", type=str, default=DEFAULT_REDDIT_URL)
    parser.add_argument("--max-l1-tasks", type=int, default=None)
    parser.add_argument("--samples-per-flow", type=int, default=3)
    parser.add_argument("--out-dir", type=Path, default=Path("summaries/stage10d_rule_audit"))
    args = parser.parse_args()

    report: dict[str, Any] = {
        "rules": audit_rule_files(args.configs_dir / "rules"),
    }
    if args.mode in ("l1", "all"):
        l1_tasks = _load_l1_tasks(args.l1_tasks)
        report["l1_perturbation"] = run_l1_rescan_perturbation(
            l1_tasks, args.configs_dir, max_tasks=args.max_l1_tasks
        )
    if args.mode in ("l2", "all"):
        report["l2_perturbation"] = run_l2_rescan_perturbation(
            args.configs_dir,
            admin_url=args.admin_url,
            shop_url=args.shop_url,
            l2_tasks_path=args.l2_tasks,
            samples_per_flow=args.samples_per_flow,
        )
    if args.mode in ("non_magento", "all"):
        report["non_magento_perturbation"] = run_non_magento_rescan_perturbation(
            args.configs_dir,
            gitlab_url=args.gitlab_url,
            reddit_url=args.reddit_url,
            samples_per_flow=args.samples_per_flow,
        )

    args.out_dir.mkdir(parents=True, exist_ok=True)
    json_path = args.out_dir / "rule_audit.json"
    md_path = args.out_dir / "rule_audit.md"
    json_path.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    md_path.write_text(format_markdown_report(report), encoding="utf-8")
    print(format_markdown_report(report))
    print(f"Saved: {json_path} and {md_path}")


if __name__ == "__main__":
    main()
