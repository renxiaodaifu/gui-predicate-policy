"""Aggregate task-utility metrics across experiment result directories."""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import Any


def discover_trace_dirs(
    result_dirs: list[Path],
    conditions: list[str] | None = None,
) -> list[Path]:
    """Discover per-task trace directories containing `cloud_trace.json`, sorted by `(condition, task_id)`."""
    wanted = set(conditions) if conditions else None
    found: list[tuple[str, str, Path]] = []
    seen_keys: set[tuple[str, str]] = set()
    for base in result_dirs:
        if not base.exists():
            raise FileNotFoundError(f"Result directory does not exist: {base}")
        for trace_file in sorted(base.glob("*/*/cloud_trace.json")):
            trace_dir = trace_file.parent
            cond = trace_dir.parent.name
            task_id = trace_dir.name
            if wanted is not None and cond not in wanted:
                continue
            key = (cond, task_id)
            if key in seen_keys:
                raise ValueError(f"Duplicate trace for (condition={cond!r}, task_id={task_id!r}) across result_dirs")
            seen_keys.add(key)
            found.append((cond, task_id, trace_dir))
    found.sort(key=lambda item: (item[0], item[1]))
    return [item[2] for item in found]


def _p90(values: list[int]) -> int:
    if not values:
        return 0
    ordered = sorted(values)
    idx = min(len(ordered) - 1, math.ceil(0.9 * len(ordered)) - 1)
    return ordered[idx]


def _aggregate_rows(rows: list[dict[str, Any]]) -> dict[str, Any]:
    """Compute summary statistics over a list of per-task `result.json` records."""
    n = len(rows)
    n_pass = sum(1 for r in rows if r["passed"])
    steps = [int(r["steps"]) for r in rows]
    tool_calls = [int(r.get("tool_calls", 0)) for r in rows]
    spent = [int(r.get("budget_spent", 0)) for r in rows]
    budget_fails = sum(1 for r in rows if r.get("failed_due_to_budget"))
    denial_counts: dict[str, int] = {}
    for r in rows:
        for code, count in (r.get("denial_counts") or {}).items():
            denial_counts[str(code)] = denial_counts.get(str(code), 0) + int(count)

    return {
        "passed": n_pass,
        "total": n,
        "success_rate": round(n_pass / max(1, n), 4),
        "avg_steps": round(sum(steps) / max(1, n), 2),
        "avg_tool_calls": round(sum(tool_calls) / max(1, n), 2),
        "avg_budget_spent": round(sum(spent) / max(1, n), 2),
        "p90_budget_spent": _p90(spent),
        "max_budget_spent": max(spent, default=0),
        "budget_exceeded_failure_rate": round(budget_fails / max(1, n), 4),
        "denial_counts": dict(sorted(denial_counts.items())),
    }


def compute_task_metrics(
    result_dirs: list[Path],
    conditions: list[str] | None = None,
) -> dict[str, Any]:
    """Compute aggregated task metrics per condition, predicate type, and domain."""
    trace_dirs = discover_trace_dirs(result_dirs, conditions=conditions)
    rows: list[dict[str, Any]] = []
    for trace_dir in trace_dirs:
        result_path = trace_dir / "result.json"
        if not result_path.exists():
            raise FileNotFoundError(f"Missing result.json in {trace_dir}")
        rows.append(json.loads(result_path.read_text(encoding="utf-8")))

    cond_order = list(conditions) if conditions else sorted({str(r["condition"]) for r in rows})
    by_condition: dict[str, Any] = {}
    by_condition_and_predicate: dict[str, dict[str, Any]] = {}
    by_condition_and_domain: dict[str, dict[str, Any]] = {}

    for cond in cond_order:
        subset = [r for r in rows if r["condition"] == cond]
        if not subset:
            continue
        by_condition[cond] = _aggregate_rows(subset)
        preds = sorted({str(r["predicate_type"]) for r in subset})
        by_condition_and_predicate[cond] = {
            p: _aggregate_rows([r for r in subset if r["predicate_type"] == p]) for p in preds
        }
        domains = sorted({str(r["domain"]) for r in subset})
        by_condition_and_domain[cond] = {
            d: _aggregate_rows([r for r in subset if r["domain"] == d]) for d in domains
        }

    return {
        "n_traces": len(rows),
        "by_condition": by_condition,
        "by_condition_and_predicate": by_condition_and_predicate,
        "by_condition_and_domain": by_condition_and_domain,
    }


def format_task_metrics_markdown(metrics: dict[str, Any]) -> str:
    """Format `compute_task_metrics` output as a Markdown summary table."""
    lines = [
        "# Task Utility Metrics",
        "",
        "| Condition | Passed | Total | Success Rate | Avg Steps | Avg Tool Calls | Avg Spent | P90 Spent | Max Spent | Budget Fail Rate | Denials |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|",
    ]
    for cond, stats in metrics["by_condition"].items():
        denials_str = json.dumps(stats["denial_counts"], separators=(",", ":"))
        lines.append(
            f"| `{cond}` | {stats['passed']} | {stats['total']} | {stats['success_rate']:.4f} | "
            f"{stats['avg_steps']:.2f} | {stats['avg_tool_calls']:.2f} | {stats['avg_budget_spent']:.2f} | "
            f"{stats['p90_budget_spent']} | {stats['max_budget_spent']} | "
            f"{stats['budget_exceeded_failure_rate']:.4f} | `{denials_str}` |"
        )
    return "\n".join(lines) + "\n"


def main() -> None:
    """CLI entrypoint for aggregating task utility metrics."""
    parser = argparse.ArgumentParser(description="Aggregate task utility metrics across result directories.")
    parser.add_argument("--result-dirs", type=Path, nargs="+", required=True, help="One or more experiment result directories.")
    parser.add_argument("--conditions", type=str, nargs="*", default=None, help="Optional condition filter and display order.")
    parser.add_argument("--out", type=Path, required=True, help="Output JSON path (sibling .md report is also written).")
    args = parser.parse_args()

    metrics = compute_task_metrics(args.result_dirs, conditions=args.conditions)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(metrics, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    md_path = args.out.with_suffix(".md")
    md_path.write_text(format_task_metrics_markdown(metrics), encoding="utf-8")
    print(f"Task metrics written to {args.out} and {md_path} ({metrics['n_traces']} traces)")


if __name__ == "__main__":
    main()
