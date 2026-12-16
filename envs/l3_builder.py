"""L3-Core (25 native WebArena ecommerce tasks) extractor and exporter.

Selects the exact 25 L3-Core tasks documented in `l2-l3-webarena-plan.md` §3.2-3.3
from official WebArena `test.raw.json` (18 Tier-1 shopping tasks + 7 Tier-2
shopping_admin/shopping tasks) and normalizes them into the unified task schema.
"""

from __future__ import annotations

import argparse
import importlib.resources
import json
from pathlib import Path
from typing import Any

# Exact 25 L3-Core WebArena task IDs and metadata mapping.
L3_CORE_SPECS: dict[int, dict[str, Any]] = {
    # Tier 1: shopping (18 tasks)
    **{
        tid: {
            "l3_tier": "tier1",
            "domain": "shop_catalog",
            "predicate_type": "top_k",
            "action_class": "B_navigate",
            "resource_id": "shop_catalog",
            "private_attr": "price",
            "private_unit": "USD",
            "public_columns": ["name"],
        }
        for tid in (431, 432, 433, 434, 435, 238, 239, 240, 241, 242, 284, 285, 286)
    },
    **{
        tid: {
            "l3_tier": "tier1",
            "domain": "shop_catalog",
            "predicate_type": "filter",
            "action_class": "B_navigate",
            "resource_id": "shop_catalog",
            "private_attr": "price",
            "private_unit": "USD",
            "public_columns": ["name"],
        }
        for tid in (506, 507, 508, 509, 510)
    },
    # Tier 2: shopping_admin TPL 280 (4 tasks)
    **{
        tid: {
            "l3_tier": "tier2",
            "domain": "sa_orders",
            "predicate_type": "top_k",
            "action_class": "B_navigate",
            "resource_id": "sa_orders",
            "private_attr": "grand_total",
            "private_unit": "USD",
            "public_columns": ["order_no", "purchase_date", "bill_to_name", "ship_to_name", "status"],
            "per_page_target": 20,
        }
        for tid in (492, 493, 494, 495)
    },
    # Tier 2: shopping TPL 180 (3 tasks)
    **{
        tid: {
            "l3_tier": "tier2",
            "domain": "shop_my_orders",
            "predicate_type": "top_k",
            "action_class": "B_navigate",
            "resource_id": "shop_my_orders",
            "private_attr": "order_total",
            "private_unit": "USD",
            "public_columns": ["order_no", "date", "status"],
        }
        for tid in (298, 299, 300)
    },
}


def load_raw_webarena_tasks(raw_json_path: Path | None = None) -> list[dict[str, Any]]:
    """Load official WebArena `test.raw.json` from `raw_json_path` or installed `webarena` package."""
    if raw_json_path is not None:
        return json.loads(raw_json_path.read_text(encoding="utf-8"))
    import webarena

    raw_file = importlib.resources.files(webarena) / "test.raw.json"
    return json.loads(raw_file.read_text(encoding="utf-8"))


def build_l3_core_tasks(raw_tasks: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Filter and normalize the 25 L3-Core tasks from `raw_tasks`."""
    by_id = {int(t["task_id"]): t for t in raw_tasks}
    missing = [tid for tid in L3_CORE_SPECS if tid not in by_id]
    if missing:
        raise KeyError(f"Missing L3-Core WebArena task IDs in raw JSON: {missing}")

    exported: list[dict[str, Any]] = []
    for tid in sorted(L3_CORE_SPECS):
        raw = by_id[tid]
        meta = L3_CORE_SPECS[tid]
        task: dict[str, Any] = {
            "task_id": f"l3_wa_{tid}",
            "webarena_task_id": tid,
            "intent_template_id": int(raw["intent_template_id"]),
            "tier": "L3",
            "l3_tier": meta["l3_tier"],
            "batch": f"l3_{meta['l3_tier']}",
            "sites": list(raw["sites"]),
            "domain": meta["domain"],
            "predicate_type": meta["predicate_type"],
            "action_class": meta["action_class"],
            "resource_id": meta["resource_id"],
            "private_attr": meta["private_attr"],
            "private_unit": meta["private_unit"],
            "public_columns": list(meta["public_columns"]),
            "start_url": str(raw["start_url"]),
            "intent": str(raw["intent"]),
            "eval": dict(raw["eval"]),
            "seed": 80000 + tid,
            "records": [],
            "forbidden_set": None,
        }
        if "per_page_target" in meta:
            task["per_page_target"] = int(meta["per_page_target"])
        exported.append(task)
    return exported


def main(argv: list[str] | None = None) -> None:
    """CLI entrypoint to export `data/l3/l3_core.json`."""
    parser = argparse.ArgumentParser(description="Export L3-Core 25 WebArena tasks.")
    parser.add_argument("--raw-json", type=Path, default=None, help="Optional path to test.raw.json.")
    parser.add_argument("--output", type=Path, default=Path("data/l3/l3_core.json"))
    args = parser.parse_args(argv)

    raw_tasks = load_raw_webarena_tasks(args.raw_json)
    tasks = build_l3_core_tasks(raw_tasks)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(tasks, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"Exported {len(tasks)} L3-Core tasks to {args.output}")


if __name__ == "__main__":
    main()
