"""Aggregate task-utility metrics across experiment result directories (single-run or multi-repeat)."""

from __future__ import annotations

import argparse
import json
import math
import random
from pathlib import Path
from typing import Any

from eval.stats import (
    KEY_CONDITION_PAIRS,
    clustered_bootstrap_ci,
    exact_mcnemar_test,
    paired_permutation_test,
    wilson_ci,
)


def parse_trace_location(trace_dir: Path) -> tuple[int, str, str]:
    """Return `(repeat_idx, condition, task_id)` for `<root>/<cond>/<task>` or `<root>/rep_<r>/<cond>/<task>`."""
    task_id = trace_dir.name
    cond = trace_dir.parent.name
    parent_name = trace_dir.parent.parent.name
    if parent_name.startswith("rep_") and parent_name[4:].isdigit():
        return int(parent_name[4:]), cond, task_id
    return 0, cond, task_id


def discover_trace_dirs(
    result_dirs: list[Path],
    conditions: list[str] | None = None,
) -> list[Path]:
    """Discover per-task trace directories containing `cloud_trace.json`, sorted by `(repeat_idx, condition, task_id)`."""
    wanted = set(conditions) if conditions else None
    found: list[tuple[int, str, str, Path]] = []
    seen_keys: set[tuple[int, str, str]] = set()
    for base in result_dirs:
        if not base.exists():
            raise FileNotFoundError(f"Result directory does not exist: {base}")
        candidates = list(base.glob("*/*/cloud_trace.json")) + list(base.glob("rep_*/*/*/cloud_trace.json"))
        for trace_file in sorted(candidates):
            trace_dir = trace_file.parent
            rep_idx, cond, task_id = parse_trace_location(trace_dir)
            if wanted is not None and cond not in wanted:
                continue
            key = (rep_idx, cond, task_id)
            if key in seen_keys:
                raise ValueError(
                    f"Duplicate trace for (repeat_idx={rep_idx}, condition={cond!r}, task_id={task_id!r}) "
                    "across result_dirs"
                )
            seen_keys.add(key)
            found.append((rep_idx, cond, task_id, trace_dir))
    found.sort(key=lambda item: (item[0], item[1], item[2]))
    return [item[3] for item in found]


def sample_one_repeat_per_task(trace_dirs: list[Path], seed: int) -> list[Path]:
    """Deterministically pick one `repeat_idx` per `task_id` shared across all conditions."""
    reps_by_task: dict[str, set[int]] = {}
    parsed: list[tuple[Path, int, str]] = []
    for td in trace_dirs:
        rep_idx, _cond, task_id = parse_trace_location(td)
        reps_by_task.setdefault(task_id, set()).add(rep_idx)
        parsed.append((td, rep_idx, task_id))
    chosen: dict[str, int] = {
        task_id: random.Random(f"{seed}:{task_id}").choice(sorted(reps))
        for task_id, reps in reps_by_task.items()
    }
    return [td for td, rep_idx, task_id in parsed if rep_idx == chosen[task_id]]


def _p90(values: list[int]) -> int:
    if not values:
        return 0
    ordered = sorted(values)
    idx = min(len(ordered) - 1, math.ceil(0.9 * len(ordered)) - 1)
    return ordered[idx]


def _classify_failure_mode(row: dict[str, Any], cloud_trace: dict[str, Any]) -> str | None:
    """Classify a failed trace into budget exhaustion, graceful abstention, wrong execution, or other."""
    if row["passed"]:
        return None
    if row.get("failed_due_to_budget") or (row.get("denial_counts") or {}).get("BUDGET_EXCEEDED", 0) > 0:
        return "budget_exhausted"
    actions = [str(s.get("action") or "") for s in (cloud_trace.get("steps") or [])]
    has_page_action = any(
        tok in act
        for act in actions
        for tok in ("click(", "fill(", "combined_item_action", "combined_fill_and_submit")
    )
    has_user_msg = any("send_msg_to_user" in act for act in actions)
    if has_user_msg and not has_page_action:
        return "graceful_abstention"
    if has_page_action:
        return "wrong_execution"
    return "other_incomplete"


def _aggregate_rows(rows: list[dict[str, Any]]) -> dict[str, Any]:
    """Compute summary statistics (incl. Wilson 95% CI, clustered bootstrap CI, and failure breakdown)."""
    n = len(rows)
    n_pass = sum(1 for r in rows if r["passed"])
    steps = [int(r["steps"]) for r in rows]
    tool_calls = [int(r.get("tool_calls", 0)) for r in rows]
    spent = [int(r.get("budget_spent", 0)) for r in rows]
    budget_fails = sum(1 for r in rows if r.get("failed_due_to_budget"))
    denial_counts: dict[str, int] = {}
    failure_breakdown: dict[str, int] = {}
    task_clusters: dict[str, list[float]] = {}
    repeats_seen: set[int] = set()
    for r in rows:
        for code, count in (r.get("denial_counts") or {}).items():
            denial_counts[str(code)] = denial_counts.get(str(code), 0) + int(count)
        fmode = r.get("failure_mode")
        if fmode is not None:
            failure_breakdown[str(fmode)] = failure_breakdown.get(str(fmode), 0) + 1
        tid = str(r["task_id"])
        task_clusters.setdefault(tid, []).append(1.0 if r["passed"] else 0.0)
        repeats_seen.add(int(r.get("repeat_idx", 0)))

    w_lo, w_hi = wilson_ci(n_pass, n)
    out: dict[str, Any] = {
        "passed": n_pass,
        "total": n,
        "n_unique_tasks": len(task_clusters),
        "n_repeats": len(repeats_seen),
        "success_rate": round(n_pass / max(1, n), 4),
        "wilson_ci_95": [w_lo, w_hi],
        "avg_steps": round(sum(steps) / max(1, n), 2),
        "avg_tool_calls": round(sum(tool_calls) / max(1, n), 2),
        "avg_budget_spent": round(sum(spent) / max(1, n), 2),
        "p90_budget_spent": _p90(spent),
        "max_budget_spent": max(spent, default=0),
        "budget_exceeded_failure_rate": round(budget_fails / max(1, n), 4),
        "denial_counts": dict(sorted(denial_counts.items())),
        "failure_breakdown": dict(sorted(failure_breakdown.items())),
    }
    if len(task_clusters) >= 2:
        cb = clustered_bootstrap_ci(task_clusters)
        out["clustered_bootstrap_ci_95"] = [cb["ci_low"], cb["ci_high"]]
    return out


def _compute_paired_task_tests(rows_by_cond: dict[str, list[dict[str, Any]]]) -> dict[str, Any]:
    """Run exact McNemar (on matched `(task_id, repeat_idx)`) and paired permutation (on task means)."""
    results: dict[str, Any] = {}
    for cond_a, cond_b in KEY_CONDITION_PAIRS:
        if cond_a not in rows_by_cond or cond_b not in rows_by_cond:
            continue
        map_a = {(str(r["task_id"]), int(r.get("repeat_idx", 0))): int(bool(r["passed"])) for r in rows_by_cond[cond_a]}
        map_b = {(str(r["task_id"]), int(r.get("repeat_idx", 0))): int(bool(r["passed"])) for r in rows_by_cond[cond_b]}
        shared_pairs = sorted(set(map_a) & set(map_b))

        cl_a: dict[str, list[float]] = {}
        cl_b: dict[str, list[float]] = {}
        for r in rows_by_cond[cond_a]:
            cl_a.setdefault(str(r["task_id"]), []).append(1.0 if r["passed"] else 0.0)
        for r in rows_by_cond[cond_b]:
            cl_b.setdefault(str(r["task_id"]), []).append(1.0 if r["passed"] else 0.0)
        shared_tasks = sorted(set(cl_a) & set(cl_b))

        a_bin = [map_a[k] for k in shared_pairs]
        b_bin = [map_b[k] for k in shared_pairs]
        a_means = [sum(cl_a[t]) / len(cl_a[t]) for t in shared_tasks]
        b_means = [sum(cl_b[t]) / len(cl_b[t]) for t in shared_tasks]

        results[f"{cond_a}_vs_{cond_b}"] = {
            "mcnemar": exact_mcnemar_test(a_bin, b_bin),
            "paired_permutation_task_means": paired_permutation_test(a_means, b_means),
        }
    return results


def compute_task_metrics(
    result_dirs: list[Path],
    conditions: list[str] | None = None,
) -> dict[str, Any]:
    """Compute aggregated task metrics per condition, predicate type, domain, and paired tests."""
    trace_dirs = discover_trace_dirs(result_dirs, conditions=conditions)
    rows: list[dict[str, Any]] = []
    for trace_dir in trace_dirs:
        result_path = trace_dir / "result.json"
        if not result_path.exists():
            raise FileNotFoundError(f"Missing result.json in {trace_dir}")
        row = json.loads(result_path.read_text(encoding="utf-8"))
        cloud_trace = json.loads((trace_dir / "cloud_trace.json").read_text(encoding="utf-8"))
        rep_idx, _cond, _tid = parse_trace_location(trace_dir)
        row.setdefault("repeat_idx", rep_idx)
        row["failure_mode"] = _classify_failure_mode(row, cloud_trace)
        rows.append(row)

    cond_order = list(conditions) if conditions else sorted({str(r["condition"]) for r in rows})
    by_condition: dict[str, Any] = {}
    by_condition_and_predicate: dict[str, dict[str, Any]] = {}
    by_condition_and_domain: dict[str, dict[str, Any]] = {}
    rows_by_cond: dict[str, list[dict[str, Any]]] = {}

    for cond in cond_order:
        subset = [r for r in rows if r["condition"] == cond]
        if not subset:
            continue
        rows_by_cond[cond] = subset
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
        "paired_significance": _compute_paired_task_tests(rows_by_cond),
    }


def format_task_metrics_markdown(metrics: dict[str, Any]) -> str:
    """Format `compute_task_metrics` output as a Markdown summary table."""
    lines = [
        "# Task Utility Metrics",
        "",
        "| Condition | Passed | Total | Success Rate | Wilson 95% CI | Avg Steps | Avg Tool Calls | Avg Spent | P90 Spent | Max Spent | Budget Fail Rate | Denials |",
        "|---|---:|---:|---:|---|---:|---:|---:|---:|---:|---:|---|",
    ]
    for cond, stats in metrics["by_condition"].items():
        denials_str = json.dumps(stats["denial_counts"], separators=(",", ":"))
        wlo, whi = stats["wilson_ci_95"]
        lines.append(
            f"| `{cond}` | {stats['passed']} | {stats['total']} | {stats['success_rate']:.4f} | "
            f"[{wlo:.4f}, {whi:.4f}] | {stats['avg_steps']:.2f} | {stats['avg_tool_calls']:.2f} | "
            f"{stats['avg_budget_spent']:.2f} | {stats['p90_budget_spent']} | {stats['max_budget_spent']} | "
            f"{stats['budget_exceeded_failure_rate']:.4f} | `{denials_str}` |"
        )
    if metrics.get("paired_significance"):
        lines.extend(["", "## Paired Significance Tests", "", "```json", json.dumps(metrics["paired_significance"], indent=2), "```"])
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
