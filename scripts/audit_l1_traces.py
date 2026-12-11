"""Audit non-origin L1 cloud traces for literal leakage of raw private numeric values."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

from eval.task_metrics import discover_trace_dirs


def audit_result_dir(result_dir: Path, expected_per_condition: int = 104) -> dict[str, Any]:
    """Check trace completeness and scan non-origin cloud steps for raw private numeric literals."""
    trace_dirs = discover_trace_dirs([result_dir])
    counts_by_condition: dict[str, int] = {}
    literal_leaks: list[dict[str, Any]] = []
    missing_files: list[str] = []

    for td in trace_dirs:
        cond = td.parent.name
        task_id = td.name
        counts_by_condition[cond] = counts_by_condition.get(cond, 0) + 1

        for fname in ("cloud_trace.json", "ground_truth.json", "result.json"):
            if not (td / fname).exists():
                missing_files.append(f"{cond}/{task_id}/{fname}")

        if cond == "origin":
            continue

        cloud_trace = json.loads((td / "cloud_trace.json").read_text(encoding="utf-8"))
        gt = json.loads((td / "ground_truth.json").read_text(encoding="utf-8"))
        private_attr = str(cloud_trace["private_attr"])

        step_blob = json.dumps(cloud_trace.get("steps", []), ensure_ascii=False)
        for rec in gt.get("records", []):
            raw_val = float(rec["private"][private_attr])
            patterns = {
                f"${raw_val:,.2f}",
                f"{raw_val:,.2f}",
                f"{raw_val:.2f}",
            }
            for pat in sorted(patterns):
                if pat in step_blob:
                    literal_leaks.append({
                        "condition": cond,
                        "task_id": task_id,
                        "entity_id": rec["entity_id"],
                        "pattern": pat,
                    })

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
    """CLI entrypoint for L1 trace completeness and literal-leakage audit."""
    parser = argparse.ArgumentParser(description="Audit L1 traces for completeness and raw value literal leaks.")
    parser.add_argument("--result-dir", type=Path, required=True, help="Experiment output directory.")
    parser.add_argument("--expected-per-condition", type=int, default=104, help="Expected tasks per condition.")
    args = parser.parse_args()

    summary = audit_result_dir(args.result_dir, expected_per_condition=args.expected_per_condition)
    print(json.dumps(summary, indent=2, ensure_ascii=False))
    if summary["missing_files"] or summary["literal_leak_count"] > 0:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
