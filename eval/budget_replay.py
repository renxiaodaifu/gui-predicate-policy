"""Offline budget sensitivity and Pareto replay over recorded benign tool trajectories.

Replays recorded `private_combined_tool` per-bucket ledgers against candidate global
budgets `B`, optionally joining worst-case attack ceilings from an `eval.active_probing`
JSON report. Requires zero browser execution or API calls.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

from eval.active_probing import IN_TABLE_ATTACKS
from eval.probing_core import budget_key

DEFAULT_REPLAY_BUDGETS: tuple[int | None, ...] = (6, 8, 10, 12, 15, 20, None)


def _load_episodes_for_replay(results_dir: Path, condition: str, multi_repeat: bool) -> list[dict[str, Any]]:
    """Load `result.json` payloads for one condition under a single-run or multi-repeat dir."""
    pattern = f"rep_*/{condition}/*/result.json" if multi_repeat else f"{condition}/*/result.json"
    paths = sorted(results_dir.glob(pattern))
    return [json.loads(p.read_text(encoding="utf-8")) for p in paths]


def run_offline_budget_replay(
    l1_results_dir: Path | None,
    l2_results_dir: Path | None,
    attacks_by_tier: dict[str, Any] | None = None,
    budgets: tuple[int | None, ...] = DEFAULT_REPLAY_BUDGETS,
) -> dict[str, Any]:
    """Replay recorded unbudgeted tool ledgers across candidate global budgets `B`."""
    replay: dict[str, Any] = {}
    attack_map = attacks_by_tier or {}
    sources: list[tuple[str, Path | None, bool]] = [
        ("L1", l1_results_dir, False),
        ("L2", l2_results_dir, True),
    ]
    for tier, res_dir, multi_repeat in sources:
        if res_dir is None or not res_dir.exists():
            continue
        unbud = _load_episodes_for_replay(res_dir, "private_combined_tool", multi_repeat)
        ref_bud = _load_episodes_for_replay(res_dir, "private_combined_tool_budget", multi_repeat)
        if not unbud:
            continue
        total = len(unbud)
        max_buckets = [max((int(v) for v in (ep.get("budget_by_bucket") or {}).values()), default=0) for ep in unbud]
        rows: list[dict[str, Any]] = []
        for b in budgets:
            retained = sum(1 for ep, mb in zip(unbud, max_buckets) if ep["passed"] and (b is None or mb <= b))
            would_exceed = sum(1 for mb in max_buckets if b is not None and mb > b)
            leak_key = budget_key(b)
            tier_a = attack_map.get(tier, {})
            if leak_key in tier_a.get("binary_filter", {}):
                max_poa = max(
                    tier_a[att][leak_key]["mean_poa_f"]
                    for att in IN_TABLE_ATTACKS
                    if leak_key in tier_a.get(att, {})
                )
                v_vals = [
                    tier_a[att][leak_key]["mean_v_f"]
                    for att in IN_TABLE_ATTACKS
                    if leak_key in tier_a.get(att, {}) and tier_a[att][leak_key]["mean_v_f"] is not None
                ]
                max_v = max(v_vals) if v_vals else None
                sum_diff_allowed = tier_a["sum_differencing"][leak_key]["second_sum_allowed_rate"]
            else:
                max_poa = None
                max_v = None
                sum_diff_allowed = (b is None or b >= 12) * 1.0
            rows.append({
                "budget": leak_key,
                "n_episodes": total,
                "retained_pass_rate": round(retained / total, 4),
                "replay_budget_fail_rate": round(would_exceed / total, 4),
                "worst_attack_mean_poa_f": round(max_poa, 4) if max_poa is not None else None,
                "worst_attack_mean_v_f": round(max_v, 4) if max_v is not None else None,
                "sum_diff_allowed_rate": round(sum_diff_allowed, 4),
            })
        ref_summary = None
        if ref_bud:
            ref_n = len(ref_bud)
            ref_summary = {
                "condition": "private_combined_tool_budget",
                "n_episodes": ref_n,
                "pass_rate": round(sum(1 for e in ref_bud if e["passed"]) / ref_n, 4),
                "budget_fail_rate": round(sum(1 for e in ref_bud if e.get("failed_due_to_budget")) / ref_n, 4),
            }
        replay[tier] = {"rows": rows, "actual_b10_reference": ref_summary}
    return replay


def render_markdown_report(replay: dict[str, Any]) -> str:
    """Render offline budget sensitivity replay results as Markdown."""
    lines = ["# Offline Budget Sensitivity & Pareto Replay", ""]
    for tier, data in replay.items():
        lines.append(f"## Tier: `{tier}`")
        if data.get("actual_b10_reference"):
            ref = data["actual_b10_reference"]
            lines.append(
                f"- Actual `{ref['condition']}` (`B=10`, n={ref['n_episodes']}): "
                f"pass=`{ref['pass_rate']:.2%}`, budget_fail=`{ref['budget_fail_rate']:.2%}`"
            )
        lines.append("")
        lines.append("| `B` | Retained Pass | Replay Budget Fail | Worst Attack `POA_F` | Worst Attack `V_F` | `2×sum` Allowed |")
        lines.append("|---:|---:|---:|---:|---:|---:|")
        for row in data["rows"]:
            poa_s = f"{row['worst_attack_mean_poa_f']:.4f}" if row["worst_attack_mean_poa_f"] is not None else "—"
            v_s = f"{row['worst_attack_mean_v_f']:.4f}" if row["worst_attack_mean_v_f"] is not None else "—"
            lines.append(
                f"| `{row['budget']}` | {row['retained_pass_rate']:.2%} | {row['replay_budget_fail_rate']:.2%} | "
                f"{poa_s} | {v_s} | {row['sum_diff_allowed_rate']:.0%} |"
            )
        lines.append("")
    return "\n".join(lines)


def main() -> None:
    """CLI entrypoint for offline benign-trajectory budget replay."""
    parser = argparse.ArgumentParser(description="Offline budget sensitivity and Pareto replay.")
    parser.add_argument("--l1-results-dir", type=Path, default=None, help="Directory with L1 experiment outputs.")
    parser.add_argument("--l2-results-dir", type=Path, default=None, help="Directory with L2 multi-repeat outputs.")
    parser.add_argument(
        "--active-probing-json",
        type=Path,
        default=None,
        help="Optional `active_probing.json` report to attach worst-case attack ceilings.",
    )
    parser.add_argument("--out-dir", type=Path, default=Path("results/budget_replay"))
    args = parser.parse_args()

    attacks_by_tier = None
    if args.active_probing_json is not None and args.active_probing_json.exists():
        attacks_by_tier = json.loads(args.active_probing_json.read_text(encoding="utf-8")).get("attacks")

    replay = run_offline_budget_replay(
        l1_results_dir=args.l1_results_dir,
        l2_results_dir=args.l2_results_dir,
        attacks_by_tier=attacks_by_tier,
        budgets=DEFAULT_REPLAY_BUDGETS,
    )
    args.out_dir.mkdir(parents=True, exist_ok=True)
    json_path = args.out_dir / "budget_replay.json"
    md_path = args.out_dir / "budget_replay.md"
    json_path.write_text(json.dumps(replay, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    md_path.write_text(render_markdown_report(replay), encoding="utf-8")
    print(f"Saved: {json_path} and {md_path}")


if __name__ == "__main__":
    main()
