"""Real-time Playwright DOM extraction, masking, rendering control, and known-value rescanning."""

from __future__ import annotations

import random
import re
from typing import Any

from middleware.rule_loader import ExperimentConfig, SiteRule
from middleware.state_store import ItemRecord, PrivateStateStore

_EXTRACT_TABLE_JS = """
(rule) => {
  const table = document.querySelector(rule.table_selector);
  if (!table) return null;
  const resourceId = table.getAttribute(rule.resource_id_attr) || "";
  const rows = Array.from(table.querySelectorAll(rule.row_selector));
  const extracted = [];
  for (let i = 0; i < rows.length; i++) {
    const row = rows[i];
    const alreadyMasked = row.getAttribute("data-masked") === "1";
    const entityId = row.getAttribute(rule.entity_id_attr) || `R${i + 1}`;
    const pub = {};
    for (const cell of row.querySelectorAll(rule.public_cell_selector)) {
      const k = cell.getAttribute(rule.public_attr_name);
      if (k) pub[k] = cell.textContent.trim();
    }
    const priv = {};
    const privRaw = {};
    for (const cell of row.querySelectorAll(rule.private_cell_selector)) {
      const k = cell.getAttribute(rule.private_attr_name);
      if (!k) continue;
      const attrVal = cell.getAttribute(rule.private_value_attr);
      const badge = cell.querySelector("[data-render-length='1']") || cell;
      const textVal = badge.textContent.trim();
      privRaw[k] = textVal;
      priv[k] = attrVal !== null ? attrVal : textVal;
    }
    extracted.push({
      entity_id: entityId,
      already_masked: alreadyMasked,
      public_values: pub,
      private_raw: privRaw,
      private_numeric_raw: priv,
    });
  }
  return { resource_id: resourceId, rows: extracted };
}
"""

_TRANSFORM_TABLE_JS = """
(args) => {
  const { rule, orderedEntityIds, itemIdByEntity, maskValues, preserveOrder,
          preserveColor, preserveBarHeight, preserveLength } = args;
  const table = document.querySelector(rule.table_selector);
  if (!table) return;
  const tbody = table.querySelector("tbody");
  const rows = Array.from(table.querySelectorAll(rule.row_selector));
  const rowByEntity = new Map();
  for (const r of rows) {
    rowByEntity.set(r.getAttribute(rule.entity_id_attr), r);
  }

  // 1. Reorder tbody rows via appendChild (preserves event listeners) if shuffling.
  if (!preserveOrder && tbody) {
    for (const eid of orderedEntityIds) {
      const row = rowByEntity.get(eid);
      if (row) tbody.appendChild(row);
    }
  }

  // 2. Inject opaque [I1..IN] handle & apply masking + rendering switches.
  for (const eid of orderedEntityIds) {
    const row = rowByEntity.get(eid);
    if (!row) continue;
    const itemId = itemIdByEntity[eid];
    row.setAttribute("data-item-id", itemId);

    const firstCell = row.querySelector("td");
    if (firstCell && !firstCell.querySelector(".item-id-badge")) {
      const badge = document.createElement("span");
      badge.className = "item-id-badge";
      badge.textContent = `[${itemId}] `;
      badge.style.fontWeight = "600";
      badge.style.marginRight = "4px";
      firstCell.insertBefore(badge, firstCell.firstChild);
    }

    if (!maskValues) continue;

    row.setAttribute("data-masked", "1");
    row.removeAttribute("data-rank-index");

    if (!preserveBarHeight && row.hasAttribute("data-render-height")) {
      row.style.height = "44px";
    }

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

  for (const sel of (rule.disable_sort_controls || [])) {
    for (const el of document.querySelectorAll(sel)) {
      el.setAttribute("disabled", "true");
      el.style.pointerEvents = "none";
    }
  }
}
"""

_MASK_DETAIL_JS = """
(args) => {
  const { rule, maskValues } = args;
  const cells = Array.from(document.querySelectorAll(rule.private_cell_selector));
  const foundRaw = [];
  for (const cell of cells) {
    const attrVal = cell.getAttribute(rule.private_value_attr);
    const textVal = cell.textContent.trim();
    if (textVal && textVal !== "[MASK]") foundRaw.push(textVal);
    if (attrVal) foundRaw.push(attrVal);
    if (maskValues) {
      cell.textContent = "[MASK]";
      cell.removeAttribute(rule.private_value_attr);
      cell.removeAttribute("title");
      cell.removeAttribute("aria-label");
      cell.setAttribute("data-masked", "1");
    }
  }
  return foundRaw;
}
"""

_RESCAN_TEXT_JS = """
(knownStrings) => {
  if (!knownStrings || knownStrings.length === 0) return 0;
  let replacements = 0;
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
  return replacements;
}
"""


def _parse_numeric(raw: str) -> float:
    """Parse a currency/number string into a float."""
    cleaned = raw.replace("$", "").replace(",", "").strip()
    match = re.search(r"-?\d+(?:\.\d+)?", cleaned)
    if match is None:
        raise ValueError(f"Cannot parse numeric private value from {raw!r}")
    return float(match.group(0))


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
        rule_dict = {
            "table_selector": rule.table_selector,
            "resource_id_attr": rule.resource_id_attr,
            "row_selector": rule.row_selector,
            "entity_id_attr": rule.entity_id_attr,
            "public_cell_selector": rule.public_cell_selector,
            "public_attr_name": rule.public_attr_name,
            "private_cell_selector": rule.private_cell_selector,
            "private_attr_name": rule.private_attr_name,
            "private_value_attr": rule.private_value_attr,
            "disable_sort_controls": list(rule.disable_sort_controls),
        }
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

                public_cols = list(rows[0]["public_values"].keys())
                private_attrs = list(rows[0]["private_numeric_raw"].keys())
                records: list[ItemRecord] = []
                for render_idx, eid in enumerate(ordered_eids):
                    raw_row = row_map[eid]
                    priv_nums = {
                        k: _parse_numeric(v) for k, v in raw_row["private_numeric_raw"].items()
                    }
                    records.append(
                        ItemRecord(
                            item_id=item_id_by_entity[eid],
                            entity_id=eid,
                            render_index=render_idx,
                            public_values=dict(raw_row["public_values"]),
                            private_values=priv_nums,
                            private_raw_strings=dict(raw_row["private_raw"]),
                        )
                    )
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
                    },
                )
            summary["n_items"] = len(store.items)

    elif rule is not None and rule.page_kind == "detail":
        rule_dict = {
            "private_cell_selector": rule.private_cell_selector,
            "private_value_attr": rule.private_value_attr,
        }
        found_raw = page.evaluate(_MASK_DETAIL_JS, {"rule": rule_dict, "maskValues": config.mask_values})
        for s in found_raw:
            if s:
                store.known_private_strings.add(s)

    if config.mask_values and store.known_private_strings:
        # Sort longest-first so formatted currency strings are replaced before bare substrings.
        sorted_secrets = sorted(store.known_private_strings, key=len, reverse=True)
        summary["rescan_replacements"] = int(page.evaluate(_RESCAN_TEXT_JS, sorted_secrets))

    return summary
