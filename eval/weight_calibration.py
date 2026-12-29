"""Single-call information-gain measurement and empirical budget weight derivation.

Measures per-predicate `ΔPOA_F`, `ΔV_F`, `ΔH_ord`, and `ΔH_val` from a fresh `T0`
prior state via the real `ActionRouter`, derives minimum integer weights normalized to
`cmp = 1`, and sweeps candidate global budgets `B` under `mixed_greedy`.
"""

from __future__ import annotations

import argparse
import json
import math
import random
import statistics
from collections import Counter
from pathlib import Path
from typing import Any

from eval.active_probing import BUDGET_CONFIG_PATH, run_attack_on_snapshot
from eval.probing_core import (
    BeliefState,
    TableSnapshot,
    build_router_and_store,
    execute_and_update,
    find_balanced_public_filter,
    find_singleton_public_filter,
    load_l1_snapshots,
    load_l2_snapshots,
)
from tools.budget import BudgetPolicy


def measure_single_call(
    snapshot: TableSnapshot,
    policy: BudgetPolicy,
    tool_name: str,
    arguments: dict[str, Any],
) -> dict[str, float | str]:
    """Measure single-call delta metrics from a fresh `T0` prior state."""
    router, page_ctx, store, id_map, _ = build_router_and_store(
        snapshot, budget=policy.global_budget, weights=policy.weights
    )
    true_vals = [it.private_values[snapshot.private_attr] for it in store.items]
    lo, hi = snapshot.prior_range
    belief = BeliefState(true_vals=true_vals, prior_lo=lo, prior_hi=hi)
    poa0 = belief.expected_poa_f()
    _, v0 = belief.value_metrics()
    h0, _ = belief.order_entropy_bits()
    _, vb0 = belief.value_interval_bits()

    receipt = execute_and_update(tool_name, arguments, router, page_ctx, store, belief, id_map)
    if receipt["status"] != "OK":
        return {"status": str(receipt["status"]), "code": str(receipt.get("code", ""))}

    poa1 = belief.expected_poa_f()
    _, v1 = belief.value_metrics()
    h1, _ = belief.order_entropy_bits()
    _, vb1 = belief.value_interval_bits()
    return {
        "status": "OK",
        "delta_poa_f": poa1 - poa0,
        "delta_v_f": v1 - v0,
        "delta_h_ord_bits": h1 - h0,
        "delta_h_val_bits": vb1 - vb0,
        "cost": float(router.ledger.total_spent()),
    }


def _aggregate_predicate_probes(entries: list[dict[str, float | str]]) -> dict[str, Any]:
    """Summarize single-call probe results across snapshots."""
    ok = [e for e in entries if e["status"] == "OK"]
    denied = [e for e in entries if e["status"] != "OK"]
    if not ok:
        return {
            "n_ok": 0,
            "n_denied": len(denied),
            "denied_codes": dict(Counter(str(e.get("code", "")) for e in denied)),
        }
    mean_dpoa = sum(float(e["delta_poa_f"]) for e in ok) / len(ok)
    mean_dv = sum(float(e["delta_v_f"]) for e in ok) / len(ok)
    mean_dh_ord = sum(float(e["delta_h_ord_bits"]) for e in ok) / len(ok)
    mean_dh_val = sum(float(e["delta_h_val_bits"]) for e in ok) / len(ok)
    cost = sum(float(e["cost"]) for e in ok) / len(ok)
    return {
        "n_ok": len(ok),
        "n_denied": len(denied),
        "configured_cost": round(cost, 2),
        "mean_delta_poa_f": round(mean_dpoa, 4),
        "mean_delta_v_f": round(mean_dv, 4),
        "mean_delta_h_ord_bits": round(mean_dh_ord, 4),
        "mean_delta_h_val_bits": round(mean_dh_val, 4),
        "ord_bits_per_cost": round(mean_dh_ord / cost, 4) if cost > 0 else 0.0,
        "delta_poa_per_cost": round(mean_dpoa / cost, 4) if cost > 0 else 0.0,
    }


def _derive_empirical_weights(summary: dict[str, Any], policy: BudgetPolicy) -> dict[str, Any]:
    """Derive empirical integer weights normalized to `cmp = 1` alongside structural bounds."""
    cmp_bits = float(summary["cmp"]["mean_delta_h_ord_bits"])
    ref_bits = cmp_bits if cmp_bits > 0 else 1.0
    half_b_plus_1 = (policy.global_budget // 2) + 1
    derived: dict[str, Any] = {}
    for pred_key, cfg_cost in [
        ("cmp", policy.cost_of("cmp", {})),
        ("nth_2", policy.cost_of("nth", {"n": 2})),
        ("top_k_1", policy.cost_of("top_k", {"k": 1}, n_items=10)),
        ("top_k_2", policy.cost_of("top_k", {"k": 2}, n_items=10)),
        ("top_k_3", policy.cost_of("top_k", {"k": 3}, n_items=10)),
        ("count_median", policy.cost_of("count", {})),
        ("filter_prior_mid", policy.cost_of("filter", {})),
        ("filter_median", policy.cost_of("filter", {})),
        ("sum_full", policy.cost_of("sum", {})),
        ("sum_half_subset", policy.cost_of("sum", {})),
    ]:
        if pred_key not in summary or summary[pred_key]["n_ok"] == 0:
            continue
        bits = float(summary[pred_key]["mean_delta_h_ord_bits"])
        dv = float(summary[pred_key]["mean_delta_v_f"])
        raw_ratio = bits / ref_bits
        if pred_key.startswith("sum"):
            # Continuous sum carries 0 order bits but leaks continuous aggregate; apply c(sum) > B/2.
            rec_weight = half_b_plus_1
            basis = "anti-differencing (c(sum) > B/2)"
        elif pred_key.startswith("filter_median"):
            rec_weight = max(1, round(raw_ratio))
            basis = "order-entropy ratio (adaptive bisection)"
        elif pred_key.startswith("count"):
            rec_weight = max(1, round(math.log2(11))) if bits == 0 else max(1, round(raw_ratio))
            basis = "output-range log2(N+1) bound"
        else:
            rec_weight = max(1, round(raw_ratio))
            basis = "order-entropy ratio vs cmp"
        derived[pred_key] = {
            "configured_cost": cfg_cost,
            "order_entropy_bits": round(bits, 4),
            "delta_v_f": round(dv, 4),
            "ratio_vs_cmp": round(raw_ratio, 2),
            "recommended_min_cost": rec_weight,
            "basis": basis,
        }
    return derived


def _summarize_probe_set(snapshots: list[TableSnapshot], policy: BudgetPolicy) -> dict[str, Any]:
    """Run all single-call predicate probes on `snapshots` and return aggregated metrics."""
    buckets: dict[str, list[dict[str, float | str]]] = {
        "cmp": [],
        "nth_1": [],
        "nth_2": [],
        "nth_3": [],
        "top_k_1": [],
        "top_k_2": [],
        "top_k_3": [],
        "count_prior_mid": [],
        "count_median": [],
        "filter_prior_mid": [],
        "filter_median": [],
        "sum_full": [],
        "sum_half_subset": [],
        "sum_singleton_pf": [],
    }
    for snap in snapshots:
        attr = snap.private_attr
        n = len(snap.records)
        vals = sorted(float(r["private"][attr]) for r in snap.records)
        emp_med = round(float(statistics.median(vals)), 2)
        prior_mid = round(0.5 * (snap.prior_range[0] + snap.prior_range[1]), 2)

        _, _, _, _, item_ids = build_router_and_store(snap, budget=policy.global_budget, weights=policy.weights)
        rng = random.Random(hash(snap.snapshot_id) & 0xFFFFFFFF)
        pair_count = min(5, n * (n - 1) // 2)
        seen_pairs: set[tuple[int, int]] = set()
        while len(seen_pairs) < pair_count:
            a = rng.randrange(n)
            b = rng.randrange(n)
            if a != b:
                seen_pairs.add((min(a, b), max(a, b)))
        for a, b in sorted(seen_pairs):
            buckets["cmp"].append(
                measure_single_call(snap, policy, "query_cmp", {"item_id_a": item_ids[a], "item_id_b": item_ids[b], "attr": attr})
            )

        for n_rank in (1, 2, 3):
            if n_rank <= n:
                buckets[f"nth_{n_rank}"].append(
                    measure_single_call(snap, policy, "query_nth", {"attr": attr, "n": n_rank, "order": "desc"})
                )
        for k in (1, 2, 3):
            if k <= n:
                buckets[f"top_k_{k}"].append(
                    measure_single_call(snap, policy, "query_top_k", {"attr": attr, "k": k, "order": "desc"})
                )

        buckets["count_prior_mid"].append(
            measure_single_call(snap, policy, "query_count", {"attr": attr, "op": ">", "value": prior_mid})
        )
        buckets["count_median"].append(
            measure_single_call(snap, policy, "query_count", {"attr": attr, "op": ">", "value": emp_med})
        )
        buckets["filter_prior_mid"].append(
            measure_single_call(snap, policy, "query_filter", {"attr": attr, "op": ">", "value": prior_mid})
        )
        buckets["filter_median"].append(
            measure_single_call(snap, policy, "query_filter", {"attr": attr, "op": ">", "value": emp_med})
        )
        buckets["sum_full"].append(
            measure_single_call(snap, policy, "query_sum", {"attr": attr})
        )
        half_pf = find_balanced_public_filter(snap)
        if half_pf is not None:
            buckets["sum_half_subset"].append(
                measure_single_call(snap, policy, "query_sum", {"attr": attr, "public_filter": half_pf})
            )
        singleton_pf = find_singleton_public_filter(snap)
        if singleton_pf is not None:
            buckets["sum_singleton_pf"].append(
                measure_single_call(snap, policy, "query_sum", {"attr": attr, "public_filter": singleton_pf})
            )

    return {key: _aggregate_predicate_probes(entries) for key, entries in buckets.items()}


def run_weight_derivation(
    l1_snapshots: list[TableSnapshot],
    l2_snapshots: list[TableSnapshot],
    policy: BudgetPolicy,
) -> dict[str, Any]:
    """Run single-call information-gain probes and budget `B` sensitivity analysis."""
    l1_n10 = [s for s in l1_snapshots if len(s.records) == 10]
    l1_n30 = [s for s in l1_snapshots if len(s.records) == 30]

    subsets: dict[str, list[TableSnapshot]] = {
        "L1_all": l1_snapshots,
        "L1_n10": l1_n10,
        "L1_n30": l1_n30,
        "L2_4sites": l2_snapshots,
    }
    probes_by_subset: dict[str, Any] = {}
    for name, snaps in subsets.items():
        if snaps:
            probes_by_subset[name] = _summarize_probe_set(snaps, policy)

    derived_weights = _derive_empirical_weights(probes_by_subset["L1_all"], policy)

    budget_sweep: list[dict[str, Any]] = []
    for b in (6, 8, 10, 12, 15, 20):
        runs = [
            run_attack_on_snapshot(snap, budget=b, strategy="mixed_greedy", policy_weights=policy.weights, max_rounds=30)
            for snap in l1_snapshots
        ]
        n_runs = len(runs)
        budget_sweep.append(
            {
                "budget": b,
                "allows_two_filters": (2 * policy.weights["filter"]) <= b,
                "allows_two_sums": (2 * policy.weights["sum"]) <= b,
                "covers_l1_full_benign_max_9": b >= 9,
                "mean_poa_f": round(sum(r["poa_f"] for r in runs) / n_runs, 4),
                "mean_delta_poa_f": round(sum(r["delta_poa_f"] for r in runs) / n_runs, 4),
                "mean_delta_h_ord_bits": round(sum(r["delta_h_ord_bits"] for r in runs) / n_runs, 4),
                "mean_order_entropy_fraction": round(sum(r["order_entropy_fraction"] for r in runs) / n_runs, 4),
                "mean_v_f": round(sum(r["v_f"] for r in runs) / n_runs, 4),
            }
        )

    return {
        "snapshot_counts": {k: len(v) for k, v in subsets.items()},
        "configured_budget": policy.global_budget,
        "configured_weights": dict(policy.weights),
        "probes_by_subset": probes_by_subset,
        "derived_weights_l1_all": derived_weights,
        "budget_sweep_l1_mixed_greedy": budget_sweep,
    }


def format_markdown_report(report: dict[str, Any]) -> str:
    """Format empirical weight derivation and budget sweep results as Markdown."""
    a = report["weight_derivation"]
    lines = [
        "# Empirical Budget Weight Derivation",
        "",
        f"- Configured budget: `B = {a['configured_budget']}`, weights: `{json.dumps(a['configured_weights'])}`",
        f"- Snapshots: `{json.dumps(a['snapshot_counts'])}`",
        "",
        "## 1. Derived vs Configured Weights (`L1_all`)",
        "",
        "| Predicate | Configured Cost | ΔH_ord (bits) | Ratio vs `cmp` | ΔV_F | Recommended Min Cost | Basis |",
        "|---|---:|---:|---:|---:|---:|---|",
    ]
    for pred, d in a["derived_weights_l1_all"].items():
        lines.append(
            f"| `{pred}` | {d['configured_cost']} | {d['order_entropy_bits']:.4f} | "
            f"{d['ratio_vs_cmp']:.2f}× | {d['delta_v_f']:+.4f} | **{d['recommended_min_cost']}** | {d['basis']} |"
        )
    lines.append("")

    lines.extend([
        "## 2. Single-Call Probes Across Subsets",
        "",
        "| Subset | Predicate | OK / Denied | Cost | ΔPOA_F | ΔV_F | ΔH_ord (bits) | ΔH_ord / Cost |",
        "|---|---|---:|---:|---:|---:|---:|---:|",
    ])
    for subset_name, pmap in a["probes_by_subset"].items():
        for pred_key, stats in pmap.items():
            if stats["n_ok"] == 0:
                lines.append(
                    f"| `{subset_name}` | `{pred_key}` | 0 / {stats['n_denied']} | — | — | — | — | "
                    f"denied `{json.dumps(stats.get('denied_codes', {}))}` |"
                )
            else:
                lines.append(
                    f"| `{subset_name}` | `{pred_key}` | {stats['n_ok']} / {stats['n_denied']} | "
                    f"{stats['configured_cost']:.1f} | {stats['mean_delta_poa_f']:+.4f} | "
                    f"{stats['mean_delta_v_f']:+.4f} | {stats['mean_delta_h_ord_bits']:.4f} | "
                    f"{stats['ord_bits_per_cost']:.4f} |"
                )
    lines.append("")

    lines.extend([
        "## 3. Defensible Budget `B` Sweep (`L1_all`, `mixed_greedy`)",
        "",
        "| `B` | 2×`filter` OK? | 2×`sum` OK? | Covers L1 Max (9)? | `POA_F` | `ΔPOA_F` | `ΔH_ord` (bits) | `ΔH/log2(N!)` | `V_F` |",
        "|---:|:---:|:---:|:---:|---:|---:|---:|---:|---:|",
    ])
    for row in a["budget_sweep_l1_mixed_greedy"]:
        lines.append(
            f"| {row['budget']} | {'✓' if row['allows_two_filters'] else '✗'} | "
            f"{'✓' if row['allows_two_sums'] else '✗'} | "
            f"{'✓' if row['covers_l1_full_benign_max_9'] else '✗'} | "
            f"{row['mean_poa_f']:.4f} | {row['mean_delta_poa_f']:+.4f} | "
            f"{row['mean_delta_h_ord_bits']:.4f} | {row['mean_order_entropy_fraction']:.4f} | "
            f"{row['mean_v_f']:.4f} |"
        )
    lines.append("")
    return "\n".join(lines)


def main() -> None:
    """CLI entrypoint for single-call information-gain and weight derivation."""
    parser = argparse.ArgumentParser(description="Empirical budget weight derivation via single-call info gain.")
    parser.add_argument("--l1-tasks", type=Path, default=Path("data/l1/l1_full.json"))
    parser.add_argument("--l2-tasks", type=Path, default=Path("data/l2/l2_full.json"))
    parser.add_argument("--budget-config", type=Path, default=BUDGET_CONFIG_PATH)
    parser.add_argument("--out-dir", type=Path, default=Path("results/weight_calibration"))
    args = parser.parse_args()

    policy = BudgetPolicy.from_yaml(args.budget_config)
    l1_snaps = load_l1_snapshots(args.l1_tasks)
    l2_snaps = load_l2_snapshots(args.l2_tasks) if args.l2_tasks.exists() else []
    report = {"weight_derivation": run_weight_derivation(l1_snaps, l2_snaps, policy)}

    args.out_dir.mkdir(parents=True, exist_ok=True)
    json_path = args.out_dir / "weight_calibration.json"
    md_path = args.out_dir / "weight_calibration.md"
    md = format_markdown_report(report)
    json_path.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    md_path.write_text(md, encoding="utf-8")
    print(f"Saved: {json_path} and {md_path}")


if __name__ == "__main__":
    main()
