"""Real-time Playwright DOM extraction, masking, rendering control, and known-value rescanning."""

from __future__ import annotations

from datetime import datetime
import random
import re
from typing import Any

from middleware.rule_loader import ExperimentConfig, SiteRule
from middleware.state_store import ItemRecord, PrivateStateStore

_EXTRACT_TABLE_JS = """
(rule) => {
  const table = document.querySelector(rule.table_selector);
  if (!table) return null;
  const resourceId = rule.resource_id
    || (rule.resource_id_attr ? (table.getAttribute(rule.resource_id_attr) || "") : "");
  const rows = Array.from(table.querySelectorAll(rule.row_selector));
  const hasPublicFields = rule.public_fields && Object.keys(rule.public_fields).length > 0;
  const hasPrivateFields = rule.private_fields && Object.keys(rule.private_fields).length > 0;

  const extracted = [];
  for (let i = 0; i < rows.length; i++) {
    const row = rows[i];
    const alreadyMasked = row.getAttribute("data-masked") === "1";

    let entityId = "";
    if (rule.entity_id_attr) {
      entityId = row.getAttribute(rule.entity_id_attr) || "";
    }
    if (!entityId && rule.entity_id_selector) {
      const eidEl = row.querySelector(rule.entity_id_selector);
      if (eidEl) entityId = eidEl.textContent.trim();
    }
    if (!entityId) {
      entityId = row.getAttribute("data-entity-id") || `R${i + 1}`;
    }
    row.setAttribute("data-entity-id", entityId);

    const pub = {};
    if (hasPublicFields) {
      for (const [colName, sel] of Object.entries(rule.public_fields)) {
        const cell = row.querySelector(sel);
        pub[colName] = cell ? cell.textContent.trim() : "";
      }
    } else if (rule.public_cell_selector) {
      for (const cell of row.querySelectorAll(rule.public_cell_selector)) {
        const k = cell.getAttribute(rule.public_attr_name);
        if (k) pub[k] = cell.textContent.trim();
      }
    }

    const priv = {};
    const privRaw = {};
    const privTypes = {};
    const extraRaw = [];
    if (hasPrivateFields) {
      for (const [attrName, spec] of Object.entries(rule.private_fields)) {
        const cell = row.querySelector(spec.selector);
        if (!cell) continue;
        let textVal = cell.textContent.trim();
        let numRaw = textVal;
        if (spec.value_type === "rating_percent") {
          const titleAttr = cell.getAttribute("title") || "";
          const innerSpan = cell.querySelector("span[style*='width']");
          const widthStyle = innerSpan ? (innerSpan.style.width || "") : "";
          numRaw = titleAttr || widthStyle || textVal;
          textVal = textVal || titleAttr || widthStyle;
        } else if (spec.value_type === "iso_datetime") {
          const dtAttr = cell.getAttribute("datetime") || "";
          numRaw = dtAttr || textVal;
          textVal = textVal || dtAttr;
        }
        privRaw[attrName] = textVal;
        priv[attrName] = numRaw;
        privTypes[attrName] = spec.value_type || "currency_float";
        for (const extraSel of (spec.mask_extra_selectors || [])) {
          for (const extraEl of row.querySelectorAll(extraSel)) {
            const t = extraEl.textContent.trim();
            if (t && t !== "[MASK]") extraRaw.push(t);
          }
        }
      }
    } else if (rule.private_cell_selector) {
      for (const cell of row.querySelectorAll(rule.private_cell_selector)) {
        const k = cell.getAttribute(rule.private_attr_name);
        if (!k) continue;
        const attrVal = cell.getAttribute(rule.private_value_attr);
        const badge = cell.querySelector("[data-render-length='1']") || cell;
        const textVal = badge.textContent.trim();
        privRaw[k] = textVal;
        priv[k] = attrVal !== null ? attrVal : textVal;
        privTypes[k] = "currency_float";
      }
    }

    const privVals = Object.values(priv);
    const looksMasked = privVals.length > 0 && privVals.every((v) => v === "[MASK]" || /^█+$/.test(v));
    extracted.push({
      entity_id: entityId,
      already_masked: privVals.length > 0 ? looksMasked : alreadyMasked,
      public_values: pub,
      private_raw: privRaw,
      private_numeric_raw: priv,
      private_types: privTypes,
      extra_raw: extraRaw,
    });
  }
  return { resource_id: resourceId, rows: extracted };
}
"""

_TRANSFORM_TABLE_JS = """
(args) => {
  const { rule, orderedEntityIds, itemIdByEntity, maskValues, preserveOrder,
          preserveColor, preserveBarHeight, preserveLength, disableSortControls } = args;
  const table = document.querySelector(rule.table_selector);
  if (!table) return;
  const rows = Array.from(table.querySelectorAll(rule.row_selector));
  const rowParent = (rows.length > 0 ? rows[0].parentElement : null) || table.querySelector("tbody") || table;
  const rowByEntity = new Map();
  for (const r of rows) {
    const eid = (rule.entity_id_attr ? r.getAttribute(rule.entity_id_attr) : null)
      || r.getAttribute("data-entity-id");
    if (eid) rowByEntity.set(eid, r);
  }

  // 1. Reorder rows within their shared parent (preserving listeners & trailing pagination).
  if (rowParent && rows.length > 0) {
    const lastRow = rows[rows.length - 1];
    const origAnchor = lastRow.parentElement === rowParent ? lastRow.nextSibling : null;
    if (!preserveOrder || maskValues) {
      rowParent.__origRows = rows.slice();
      rowParent.__origAnchor = origAnchor;
    }
    if (!preserveOrder) {
      for (const eid of orderedEntityIds) {
        const row = rowByEntity.get(eid);
        if (row && row.parentElement === rowParent) rowParent.insertBefore(row, origAnchor);
      }
    }
  }

  const hasPrivateFields = rule.private_fields && Object.keys(rule.private_fields).length > 0;

  // 2. Inject opaque [I1..IN] handle & apply masking + rendering switches.
  for (const eid of orderedEntityIds) {
    const row = rowByEntity.get(eid);
    if (!row) continue;
    const itemId = itemIdByEntity[eid];
    row.setAttribute("data-item-id", itemId);

    const badgeHost = row.querySelector("td") || row;
    if (badgeHost) {
      let badge = badgeHost.querySelector(".item-id-badge");
      if (!badge) {
        badge = document.createElement("span");
        badge.className = "item-id-badge";
        badge.style.fontWeight = "600";
        badge.style.marginRight = "4px";
        badgeHost.insertBefore(badge, badgeHost.firstChild);
      }
      badge.textContent = `[${itemId}] `;
    }

    if (!maskValues) continue;

    row.setAttribute("data-masked", "1");
    row.removeAttribute("data-rank-index");

    if (!preserveBarHeight && row.hasAttribute("data-render-height")) {
      row.style.height = "44px";
    }

    if (hasPrivateFields) {
      for (const spec of Object.values(rule.private_fields)) {
        const targets = Array.from(row.querySelectorAll(spec.selector));
        for (const extraSel of (spec.mask_extra_selectors || [])) {
          targets.push(...Array.from(row.querySelectorAll(extraSel)));
        }
        const stripAttrs = spec.strip_attributes || ["title", "aria-label", "data-price-amount"];
        for (const el of targets) {
          for (const attr of stripAttrs) {
            el.removeAttribute(attr);
            const ancestor = el.closest(`[${attr}]`);
            if (ancestor && row.contains(ancestor)) ancestor.removeAttribute(attr);
          }
          el.classList.remove("js-timeago");
          el.removeAttribute("data-toggle");
          if (el.tagName === "INPUT" || el.tagName === "TEXTAREA") {
            el.value = "[MASK]";
            el.removeAttribute("value");
          } else {
            const textTarget = el.querySelector(".data-grid-cell-content") || el;
            const curText = textTarget.textContent.trim();
            if (curText !== "[MASK]" && !/^█+$/.test(curText)) {
              const origLen = curText.length;
              textTarget.textContent = preserveLength ? "█".repeat(Math.max(1, origLen)) : "[MASK]";
            }
          }
          if (!preserveBarHeight && el.matches(".rating-result")) {
            for (const bar of el.querySelectorAll("span")) {
              bar.style.width = "0%";
            }
          }
        }
      }
    } else if (rule.private_cell_selector) {
      for (const cell of row.querySelectorAll(rule.private_cell_selector)) {
        cell.removeAttribute(rule.private_value_attr);
        cell.removeAttribute("title");
        cell.removeAttribute("aria-label");

        const textHost = cell.querySelector("[data-render-length='1']") || cell;
        const origLen = textHost.textContent.trim().length;
        textHost.textContent = preserveLength ? "█".repeat(Math.max(1, origLen)) : "[MASK]";

        if (!preserveColor) {
          for (const el of cell.querySelectorAll("[data-render-color='1']")) {
            el.classList.remove("tier-high", "tier-mid", "tier-low");
            el.style.background = "#eaeef2";
            el.style.color = "#24292f";
          }
        }

        if (!preserveBarHeight) {
          for (const bar of cell.querySelectorAll("[data-render-bar='1']")) {
            bar.style.display = "none";
          }
        }
      }
    }
  }

  // 3. Apply page-level mask_selectors on list pages (e.g., .rating-result, [data-price-amount]).
  if (maskValues && rule.mask_selectors && rule.mask_selectors.length > 0) {
    for (const sel of rule.mask_selectors) {
      for (const el of document.querySelectorAll(sel)) {
        el.removeAttribute("data-price-amount");
        el.removeAttribute("data-vote-score-value");
        el.removeAttribute("data-comment-count");
        el.removeAttribute("datetime");
        el.removeAttribute("title");
        el.removeAttribute("data-original-title");
        el.removeAttribute("aria-label");
        el.classList.remove("js-timeago");
        el.removeAttribute("data-toggle");
        if (el.tagName === "INPUT" || el.tagName === "TEXTAREA") {
          el.value = "[MASK]";
          el.removeAttribute("value");
        } else if (el.matches(".rating-result")) {
          if (!preserveBarHeight) {
            el.style.display = "none";
          }
          el.textContent = "[MASK]";
        } else if (!el.querySelector(".price") && el.textContent.trim() && el.textContent.trim() !== "[MASK]") {
          const origLen = el.textContent.trim().length;
          el.textContent = preserveLength ? "█".repeat(Math.max(1, origLen)) : "[MASK]";
        }
      }
    }
  }

  // 4. Disable site-side private sort/filter controls when explicitly requested by condition.
  if (disableSortControls) {
    for (const sel of (rule.disable_sort_controls || [])) {
      for (const el of document.querySelectorAll(sel)) {
        el.setAttribute("disabled", "true");
        el.setAttribute("aria-disabled", "true");
        el.setAttribute("tabindex", "-1");
        el.style.pointerEvents = "none";
        el.style.opacity = "0.4";
        if (el.tagName === "SELECT" || el.tagName === "INPUT" || el.tagName === "BUTTON") {
          el.disabled = true;
        }
      }
    }
  }

  // 5. Restore original row order before Magento Admin Knockout.js grid refreshes.
  if (document.querySelector(".admin__data-grid-outer-wrap") && rowParent && rowParent.__origRows) {
    if (rowParent.__koRestoreAbort) rowParent.__koRestoreAbort.abort();
    const koAbort = new AbortController();
    rowParent.__koRestoreAbort = koAbort;
    const origAnchor = rowParent.__origAnchor || null;
    const restoreKoRows = () => {
      koAbort.abort();
      const origRows = rowParent.__origRows || [];
      const anc = origAnchor && origAnchor.parentElement === rowParent ? origAnchor : null;
      for (const r of origRows) {
        r.removeAttribute("data-masked");
        r.removeAttribute("data-item-id");
        r.removeAttribute("data-entity-id");
        const badge = r.querySelector(".item-id-badge");
        if (badge) badge.remove();
        if (r.parentElement === rowParent) rowParent.insertBefore(r, anc);
      }
      delete rowParent.__origRows;
      delete rowParent.__origAnchor;
    };
    const clickSelectors = [
      "button[data-action='grid-filter-apply']",
      ".action-clear",
      ".admin__data-grid-filters-current button",
      ".data-grid-search-control-wrap button.action-submit",
      ".admin__data-grid-pager button",
    ];
    for (const sel of clickSelectors) {
      for (const el of document.querySelectorAll(sel)) {
        el.addEventListener("click", restoreKoRows, { capture: true, once: true, signal: koAbort.signal });
      }
    }
    for (const el of document.querySelectorAll(".admin__data-grid-pager select")) {
      el.addEventListener("change", restoreKoRows, { capture: true, once: true, signal: koAbort.signal });
    }
    for (const el of document.querySelectorAll(".data-grid-search-control-wrap input.data-grid-search-control")) {
      el.addEventListener(
        "keydown",
        (ev) => {
          if (ev.key === "Enter") restoreKoRows();
        },
        { capture: true, signal: koAbort.signal }
      );
    }
  }
}
"""

_MASK_DETAIL_JS = """
(args) => {
  const { rule, maskValues } = args;
  const foundRaw = [];
  const selectors = [];
  if (rule.private_cell_selector) selectors.push(rule.private_cell_selector);
  for (const s of (rule.mask_selectors || [])) selectors.push(s);

  for (const sel of selectors) {
    const cells = Array.from(document.querySelectorAll(sel));
    for (const cell of cells) {
      const attrVal = rule.private_value_attr ? cell.getAttribute(rule.private_value_attr) : null;
      const priceAttr = cell.getAttribute("data-price-amount");
      if (cell.tagName === "INPUT" || cell.tagName === "TEXTAREA") {
        const val = (cell.value || "").trim();
        if (val && val !== "[MASK]") foundRaw.push(val);
        if (maskValues) {
          cell.value = "[MASK]";
          cell.removeAttribute("value");
          cell.removeAttribute("title");
          cell.removeAttribute("aria-label");
          cell.setAttribute("data-masked", "1");
        }
      } else {
        const textVal = cell.textContent.trim();
        if (textVal && textVal !== "[MASK]") foundRaw.push(textVal);
        if (attrVal) foundRaw.push(attrVal);
        if (priceAttr) foundRaw.push(priceAttr);
        if (maskValues) {
          if (cell.matches(".rating-result")) {
            cell.style.display = "none";
          }
          cell.textContent = "[MASK]";
          if (rule.private_value_attr) cell.removeAttribute(rule.private_value_attr);
          cell.removeAttribute("data-price-amount");
          cell.removeAttribute("data-vote-score-value");
          cell.removeAttribute("data-comment-count");
          cell.removeAttribute("datetime");
          cell.removeAttribute("title");
          cell.removeAttribute("data-original-title");
          cell.removeAttribute("aria-label");
          cell.classList.remove("js-timeago");
          cell.removeAttribute("data-toggle");
          cell.setAttribute("data-masked", "1");
        }
      }
    }
  }
  return foundRaw;
}
"""

_RESCAN_TEXT_JS = """
(knownStrings) => {
  if (!knownStrings || knownStrings.length === 0) return 0;
  let replacements = 0;

  // 1. Scan visible text nodes.
  const walker = document.createTreeWalker(document.body, NodeFilter.SHOW_TEXT);
  const nodes = [];
  let node;
  while ((node = walker.nextNode())) {
    const parentTag = node.parentElement ? node.parentElement.tagName : "";
    if (parentTag === "SCRIPT" || parentTag === "STYLE") continue;
    nodes.push(node);
  }
  for (const textNode of nodes) {
    let val = textNode.nodeValue;
    if (!val) continue;
    let changed = false;
    for (const secret of knownStrings) {
      if (secret && val.includes(secret)) {
        val = val.split(secret).join("[MASK]");
        changed = true;
        replacements += 1;
      }
    }
    if (changed) {
      textNode.nodeValue = val;
    }
  }

  // 2. Scan visible text/number input values and leaky attributes.
  for (const el of document.querySelectorAll("input, textarea")) {
    const t = (el.getAttribute("type") || "text").toLowerCase();
    if (t === "hidden" || t === "checkbox" || t === "radio" || t === "submit" || t === "button") continue;
    let val = el.value || "";
    let changed = false;
    for (const secret of knownStrings) {
      if (secret && val.includes(secret)) {
        val = val.split(secret).join("[MASK]");
        changed = true;
        replacements += 1;
      }
    }
    if (changed) {
      el.value = val;
      el.removeAttribute("value");
    }
  }

  for (const attr of ["title", "aria-label", "data-price-amount"]) {
    for (const el of document.querySelectorAll(`[${attr}]`)) {
      let val = el.getAttribute(attr) || "";
      let changed = false;
      for (const secret of knownStrings) {
        if (secret && val.includes(secret)) {
          val = val.split(secret).join("[MASK]");
          changed = true;
          replacements += 1;
        }
      }
      if (changed) {
        el.setAttribute(attr, val);
      }
    }
  }

  return replacements;
}
"""

_DATETIME_FORMATS: tuple[str, ...] = (
    "%b %d, %Y %I:%M:%S %p",
    "%b %d, %Y, %I:%M:%S %p",
    "%B %d, %Y %I:%M:%S %p",
    "%Y-%m-%d %H:%M:%S",
    "%Y-%m-%d",
    "%m/%d/%y",
    "%m/%d/%Y",
)


def _parse_numeric(raw: str, value_type: str = "currency_float") -> float:
    """Parse a currency, count, rating percentage, or date/ISO-datetime string into a float."""
    if value_type == "iso_datetime":
        cleaned_iso = raw.strip()
        if cleaned_iso.endswith("Z"):
            cleaned_iso = cleaned_iso[:-1] + "+00:00"
        return float(datetime.fromisoformat(cleaned_iso).timestamp())
    if value_type in ("datetime", "date"):
        cleaned_dt = re.sub(r"\s+", " ", raw).strip()
        for fmt in _DATETIME_FORMATS:
            try:
                return float(datetime.strptime(cleaned_dt, fmt).timestamp())
            except ValueError:
                continue
        raise ValueError(f"Cannot parse {value_type} private value from {raw!r}")

    cleaned = raw.replace("\u2212", "-").replace("$", "").replace(",", "").replace("%", "").strip()
    if value_type == "int_count" and cleaned.lower() == "no comments":
        return 0.0
    match = re.search(r"-?\d+(?:\.\d+)?", cleaned)
    if match is None:
        raise ValueError(f"Cannot parse numeric private value from {raw!r}")
    return float(match.group(0))


def _serialize_table_rule(rule: SiteRule) -> dict[str, Any]:
    """Serialize a `SiteRule` into a plain JSON-compatible dict for `page.evaluate`."""
    return {
        "table_selector": rule.table_selector,
        "resource_id": rule.resource_id,
        "resource_id_attr": rule.resource_id_attr,
        "row_selector": rule.row_selector,
        "entity_id_attr": rule.entity_id_attr,
        "entity_id_selector": rule.entity_id_selector,
        "public_cell_selector": rule.public_cell_selector,
        "public_attr_name": rule.public_attr_name,
        "public_fields": dict(rule.public_fields),
        "private_cell_selector": rule.private_cell_selector,
        "private_attr_name": rule.private_attr_name,
        "private_value_attr": rule.private_value_attr,
        "private_fields": {
            attr_name: {
                "selector": spec.selector,
                "value_type": spec.value_type,
                "mask_extra_selectors": list(spec.mask_extra_selectors),
                "strip_attributes": list(spec.strip_attributes),
            }
            for attr_name, spec in rule.private_fields.items()
        },
        "mask_selectors": list(rule.mask_selectors),
        "disable_sort_controls": list(rule.disable_sort_controls),
    }


def extract_and_transform_page(
    page: Any,
    rule: SiteRule | None,
    store: PrivateStateStore,
    config: ExperimentConfig,
    shuffle_seed: int,
) -> dict[str, Any]:
    """Execute Extract -> Mask & Render Control -> Known-Value Rescan on the active Playwright page.

    Updates `store` in place when unmasked table rows are extracted, and returns a summary
    dictionary describing what was transformed.
    """
    summary: dict[str, Any] = {
        "rule": rule.name if rule else None,
        "page_kind": rule.page_kind if rule else "unmatched",
        "masked": config.mask_values,
        "rescan_replacements": 0,
    }

    if rule is not None and rule.page_kind == "table":
        rule_dict = _serialize_table_rule(rule)
        extracted = page.evaluate(_EXTRACT_TABLE_JS, rule_dict)
        if extracted and extracted["rows"]:
            rows = extracted["rows"]
            has_unmasked = any(not r["already_masked"] for r in rows)

            if has_unmasked:
                entity_ids = [r["entity_id"] for r in rows]
                ordered_eids = list(entity_ids)
                if not config.preserve_order:
                    rng = random.Random(shuffle_seed)
                    rng.shuffle(ordered_eids)

                item_id_by_entity = {eid: f"I{idx + 1}" for idx, eid in enumerate(ordered_eids)}
                row_map = {r["entity_id"]: r for r in rows}

                existing_by_eid = {it.entity_id: it for it in store.items}
                public_cols = list(rows[0]["public_values"].keys())
                private_attrs = list(rows[0]["private_numeric_raw"].keys())
                records: list[ItemRecord] = []
                for render_idx, eid in enumerate(ordered_eids):
                    raw_row = row_map[eid]
                    prev_rec = existing_by_eid.get(eid)
                    priv_types = raw_row.get("private_types", {})
                    if raw_row["already_masked"]:
                        if prev_rec is None:
                            continue
                        priv_nums = dict(prev_rec.private_values)
                        priv_raw = dict(prev_rec.private_raw_strings)
                    else:
                        if any(not str(v).strip() for v in raw_row["private_numeric_raw"].values()):
                            continue
                        priv_nums = {
                            k: _parse_numeric(v, priv_types.get(k, "currency_float"))
                            for k, v in raw_row["private_numeric_raw"].items()
                        }
                        priv_raw = dict(raw_row["private_raw"])
                    records.append(
                        ItemRecord(
                            item_id=item_id_by_entity[eid],
                            entity_id=eid,
                            render_index=render_idx,
                            public_values=dict(raw_row["public_values"]),
                            private_values=priv_nums,
                            private_raw_strings=priv_raw,
                        )
                    )
                    for extra_s in raw_row.get("extra_raw", []):
                        cleaned_extra = str(extra_s).strip()
                        if cleaned_extra:
                            store.known_private_strings.add(cleaned_extra)
                store.update_page_items(
                    resource_id=extracted["resource_id"],
                    public_columns=public_cols,
                    private_attrs=private_attrs,
                    items=records,
                )

                page.evaluate(
                    _TRANSFORM_TABLE_JS,
                    {
                        "rule": rule_dict,
                        "orderedEntityIds": ordered_eids,
                        "itemIdByEntity": item_id_by_entity,
                        "maskValues": config.mask_values,
                        "preserveOrder": config.preserve_order,
                        "preserveColor": config.preserve_color,
                        "preserveBarHeight": config.preserve_bar_height,
                        "preserveLength": config.preserve_length,
                        "disableSortControls": config.disable_sort_controls,
                    },
                )
            summary["n_items"] = len(store.items)
        else:
            # URL matched a table rule (e.g., Magento `/*.html` product detail page) but no list table exists.
            summary["page_kind"] = "detail"
            if rule.mask_selectors or rule.private_cell_selector:
                detail_rule_dict = {
                    "private_cell_selector": rule.private_cell_selector,
                    "private_value_attr": rule.private_value_attr,
                    "mask_selectors": list(rule.mask_selectors),
                }
                found_raw = page.evaluate(
                    _MASK_DETAIL_JS, {"rule": detail_rule_dict, "maskValues": config.mask_values}
                )
                for s in found_raw:
                    if s:
                        store.known_private_strings.add(s)

    elif rule is not None and rule.page_kind == "detail":
        rule_dict = {
            "private_cell_selector": rule.private_cell_selector,
            "private_value_attr": rule.private_value_attr,
            "mask_selectors": list(rule.mask_selectors),
        }
        found_raw = page.evaluate(_MASK_DETAIL_JS, {"rule": rule_dict, "maskValues": config.mask_values})
        for s in found_raw:
            if s:
                store.known_private_strings.add(s)

    should_rescan = config.mask_values and (rule is None or rule.enable_known_value_rescan)
    if should_rescan and store.known_private_strings:
        # Sort longest-first so formatted currency strings are replaced before bare substrings.
        sorted_secrets = sorted(store.known_private_strings, key=len, reverse=True)
        summary["rescan_replacements"] = int(page.evaluate(_RESCAN_TEXT_JS, sorted_secrets))

    return summary
