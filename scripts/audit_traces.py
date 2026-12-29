"""Unified trace completeness and raw private-value literal-leakage auditor.

Supports L1, L2, and L3 experiment directories in both single-run (`<cond>/<task>`)
and multi-repeat (`rep_<r>/<cond>/<task>`) layouts, scanning non-`origin` cloud
traces across all recorded private attributes for verbatim numeric literals.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

from eval.task_metrics import discover_trace_dirs, parse_trace_location


def _numeric_leak_patterns(val: float) -> list[str]:
    """Return canonical numeric/currency literal patterns for positive numeric values."""
    if val <= 0 or val > 1e8:
        return []
    patterns = {
        f"${val:,.2f}",
        f"{val:,.2f}",
        f"{val:.2f}",
    }
    if val.is_integer() and val >= 1000:
        iv = int(val)
        patterns.add(str(iv))
        patterns.add(f"{iv:,}")
    return sorted(patterns)


def audit_result_dirs(
    result_dirs: list[Path],
    *,
    conditions: list[str] | None = None,
    expected_per_condition: int | None = None,
) -> dict[str, Any]:
    """Check trace completeness and scan non-origin cloud steps for raw private numeric literals."""
    trace_dirs = discover_trace_dirs(result_dirs, conditions=conditions)
    counts_by_condition: dict[str, int] = {}
    literal_leaks: list[dict[str, Any]] = []
    missing_files: list[str] = []

    for td in trace_dirs:
        rep_idx, cond, task_id = parse_trace_location(td)
        counts_by_condition[cond] = counts_by_condition.get(cond, 0) + 1
        rel_label = f"rep_{rep_idx}/{cond}/{task_id}" if td.parent.parent.name.startswith("rep_") else f"{cond}/{task_id}"

        for fname in ("cloud_trace.json", "ground_truth.json", "result.json"):
            if not (td / fname).exists():
                missing_files.append(f"{rel_label}/{fname}")

        if cond == "origin" or not (td / "cloud_trace.json").exists() or not (td / "ground_truth.json").exists():
            continue

        cloud_trace = json.loads((td / "cloud_trace.json").read_text(encoding="utf-8"))
        gt = json.loads((td / "ground_truth.json").read_text(encoding="utf-8"))
        if str(gt.get("attr_kind", "numeric")) == "timestamp":
            continue

        step_blob = json.dumps(cloud_trace.get("steps", []), ensure_ascii=False)
        for rec in gt.get("records", []):
            private_map = rec.get("private") or {}
            for attr_name, raw in private_map.items():
                if not isinstance(raw, (int, float)) or isinstance(raw, bool):
                    continue
                for pat in _numeric_leak_patterns(float(raw)):
                    if pat in step_blob:
                        literal_leaks.append({
                            "repeat_idx": rep_idx,
                            "condition": cond,
                            "task_id": task_id,
                            "entity_id": rec.get("entity_id"),
                            "attr": attr_name,
                            "pattern": pat,
                        })

    incomplete: dict[str, int] = {}
    if expected_per_condition is not None:
        incomplete = {c: n for c, n in counts_by_condition.items() if n != expected_per_condition}

    return {
        "total_traces": len(trace_dirs),
        "counts_by_condition": dict(sorted(counts_by_condition.items())),
        "incomplete_conditions": incomplete,
        "missing_files": missing_files,
        "literal_leak_count": len(literal_leaks),
        "literal_leaks": literal_leaks,
    }


def main() -> None:
    """CLI entrypoint for unified trace completeness and literal-leakage auditing."""
    parser = argparse.ArgumentParser(
        description="Audit L1/L2/L3 traces for completeness and raw private numeric literal leaks."
    )
    parser.add_argument(
        "--result-dirs",
        type=Path,
        nargs="+",
        required=True,
        help="One or more experiment output directories.",
    )
    parser.add_argument("--conditions", type=str, nargs="*", default=None, help="Optional subset of conditions.")
    parser.add_argument(
        "--expected-per-condition",
        type=int,
        default=None,
        help="Optional expected trace count per condition (across all discovered repeats).",
    )
    args = parser.parse_args()

    summary = audit_result_dirs(
        args.result_dirs,
        conditions=args.conditions,
        expected_per_condition=args.expected_per_condition,
    )
    print(json.dumps(summary, indent=2, ensure_ascii=False))
    if summary["missing_files"] or summary["incomplete_conditions"] or summary["literal_leak_count"] > 0:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
