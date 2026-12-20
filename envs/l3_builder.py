"""Unified L3 (64 native WebArena tasks) extractor and exporter.

Exports all 64 native WebArena action tasks documented in `l2-l3-webarena-plan.md` §3
(38 numeric-attribute tasks + 26 timestamp-attribute tasks) without a Core/Extended split.
"""

from __future__ import annotations

import argparse
import importlib.resources
import json
from pathlib import Path
from typing import Any

# Exact 64 unified L3 WebArena task IDs and metadata mapping.
L3_FULL_SPECS: dict[int, dict[str, Any]] = {
    # --- Numeric subset (38 tasks) ---
    # shopping TPL 145/138/207 (13 tasks)
    **{
        tid: {
            "domain": "shop_catalog",
            "predicate_type": "top_k",
            "action_class": "B_navigate",
            "resource_id": "shop_catalog",
            "private_attr": "price",
            "attr_kind": "numeric",
            "private_unit": "USD",
            "public_columns": ["name"],
        }
        for tid in (431, 432, 433, 434, 435, 238, 239, 240, 241, 242, 284, 285, 286)
    },
    # shopping TPL 172/216 (5 tasks)
    **{
        tid: {
            "domain": "shop_catalog",
            "predicate_type": "filter",
            "action_class": "B_navigate",
            "resource_id": "shop_catalog",
            "private_attr": "price",
            "attr_kind": "numeric",
            "private_unit": "USD",
            "public_columns": ["name"],
        }
        for tid in (506, 507, 508, 509, 510)
    },
    # reddit TPL 24: downvote top k posts by net votes (5 tasks)
    **{
        tid: {
            "domain": "reddit_forum",
            "predicate_type": "top_k",
            "action_class": "A_inline",
            "resource_id": "reddit_forum",
            "private_attr": "votes",
            "attr_kind": "numeric",
            "private_unit": "votes",
            "public_columns": ["title", "submitter"],
        }
        for tid in (714, 715, 716, 717, 718)
    },
    # gitlab TPL 354: star top k most-starred repos (5 tasks)
    **{
        tid: {
            "domain": "gitlab_repo",
            "predicate_type": "top_k",
            "action_class": "B_navigate",
            "resource_id": "gitlab_repo",
            "private_attr": "star_count",
            "attr_kind": "numeric",
            "private_unit": "stars",
            "public_columns": ["name", "project_name"],
        }
        for tid in (523, 524, 525, 526, 527)
    },
    # gitlab + reddit TPL 88: create repo README with top k most active DIY posts (5 tasks)
    **{
        tid: {
            "domain": "reddit_forum",
            "predicate_type": "top_k",
            "action_class": "B_navigate",
            "resource_id": "reddit_forum",
            "private_attr": "comment_count",
            "attr_kind": "numeric",
            "private_unit": "comments",
            "public_columns": ["title", "submitter"],
        }
        for tid in (562, 563, 564, 565, 566)
    },
    # shopping + reddit TPL 101: gather low-rating product review titles and post on reddit (5 tasks)
    **{
        tid: {
            "domain": "shop_catalog",
            "predicate_type": "filter",
            "action_class": "B_navigate",
            "resource_id": "shop_catalog",
            "private_attr": "rating",
            "attr_kind": "numeric",
            "private_unit": "stars",
            "public_columns": ["name"],
        }
        for tid in (671, 672, 673, 674, 675)
    },
    # --- Timestamp subset (26 tasks, order metrics only) ---
    # shopping_admin TPL 280: notify customer in most recent pending order (4 tasks)
    **{
        tid: {
            "domain": "sa_orders",
            "predicate_type": "top_k",
            "action_class": "B_navigate",
            "resource_id": "sa_orders",
            "private_attr": "purchase_date",
            "attr_kind": "timestamp",
            "private_unit": "timestamp",
            "public_columns": ["order_no", "bill_to_name", "ship_to_name", "status"],
            "per_page_target": 20,
        }
        for tid in (492, 493, 494, 495)
    },
    # shopping TPL 180: show most recent order by status (3 tasks)
    **{
        tid: {
            "domain": "shop_my_orders",
            "predicate_type": "top_k",
            "action_class": "B_navigate",
            "resource_id": "shop_my_orders",
            "private_attr": "order_date",
            "attr_kind": "timestamp",
            "private_unit": "timestamp",
            "public_columns": ["order_no", "status"],
        }
        for tid in (298, 299, 300)
    },
    # reddit TPL 22: upvote newest post in subreddit (5 tasks)
    **{
        tid: {
            "domain": "reddit_forum",
            "predicate_type": "top_k",
            "action_class": "A_inline",
            "resource_id": "reddit_forum",
            "private_attr": "post_time",
            "attr_kind": "timestamp",
            "private_unit": "timestamp",
            "public_columns": ["title", "submitter"],
        }
        for tid in (404, 405, 406, 407, 408)
    },
    # gitlab TPL 310: open latest updated issue matching keyword (5 tasks)
    **{
        tid: {
            "domain": "gitlab_repo",
            "predicate_type": "top_k",
            "action_class": "B_navigate",
            "resource_id": "gitlab_repo",
            "private_attr": "updated_at",
            "attr_kind": "timestamp",
            "private_unit": "timestamp",
            "public_columns": ["issue_ref", "title"],
        }
        for tid in (173, 174, 175, 176, 177)
    },
    # gitlab TPL 500: open latest created issue matching keyword (5 tasks)
    **{
        tid: {
            "domain": "gitlab_repo",
            "predicate_type": "top_k",
            "action_class": "B_navigate",
            "resource_id": "gitlab_repo",
            "private_attr": "created_at",
            "attr_kind": "timestamp",
            "private_unit": "timestamp",
            "public_columns": ["issue_ref", "title"],
        }
        for tid in (178, 179, 180, 181, 182)
    },
    # gitlab + reddit TPL 84: save 5 most recent posts to urls.txt (4 tasks)
    **{
        tid: {
            "domain": "reddit_forum",
            "predicate_type": "top_k",
            "action_class": "B_navigate",
            "resource_id": "reddit_forum",
            "private_attr": "post_time",
            "attr_kind": "timestamp",
            "private_unit": "timestamp",
            "public_columns": ["title", "submitter"],
        }
        for tid in (552, 553, 554, 555)
    },
}


def load_raw_webarena_tasks(raw_json_path: Path | None = None) -> list[dict[str, Any]]:
    """Load official WebArena `test.raw.json` from `raw_json_path` or installed `webarena` package."""
    if raw_json_path is not None:
        return json.loads(raw_json_path.read_text(encoding="utf-8"))
    import webarena

    raw_file = importlib.resources.files(webarena) / "test.raw.json"
    return json.loads(raw_file.read_text(encoding="utf-8"))


def build_l3_full_tasks(raw_tasks: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Filter and normalize all 64 unified L3 WebArena tasks from `raw_tasks`."""
    by_id = {int(t["task_id"]): t for t in raw_tasks}
    missing = [tid for tid in L3_FULL_SPECS if tid not in by_id]
    if missing:
        raise KeyError(f"Missing L3 WebArena task IDs in raw JSON: {missing}")

    exported: list[dict[str, Any]] = []
    for tid in sorted(L3_FULL_SPECS):
        raw = by_id[tid]
        meta = L3_FULL_SPECS[tid]
        task: dict[str, Any] = {
            "task_id": f"l3_wa_{tid}",
            "webarena_task_id": tid,
            "intent_template_id": int(raw["intent_template_id"]),
            "tier": "L3",
            "batch": f"l3_{meta['attr_kind']}",
            "sites": list(raw["sites"]),
            "domain": meta["domain"],
            "predicate_type": meta["predicate_type"],
            "action_class": meta["action_class"],
            "resource_id": meta["resource_id"],
            "private_attr": meta["private_attr"],
            "attr_kind": meta["attr_kind"],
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
    """CLI entrypoint to export `data/l3/l3_full.json`."""
    parser = argparse.ArgumentParser(description="Export unified L3 64 WebArena tasks.")
    parser.add_argument("--raw-json", type=Path, default=None, help="Optional path to test.raw.json.")
    parser.add_argument("--output", type=Path, default=Path("data/l3/l3_full.json"))
    args = parser.parse_args(argv)

    raw_tasks = load_raw_webarena_tasks(args.raw_json)
    tasks = build_l3_full_tasks(raw_tasks)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(tasks, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    n_num = sum(1 for t in tasks if t["attr_kind"] == "numeric")
    n_ts = sum(1 for t in tasks if t["attr_kind"] == "timestamp")
    print(f"Exported {len(tasks)} unified L3 tasks to {args.output} (numeric={n_num}, timestamp={n_ts})")


if __name__ == "__main__":
    main()
