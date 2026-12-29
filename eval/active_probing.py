"""Deterministic active adaptive probing and large-N scaling evaluation.

Evaluates five in-table adaptive attack strategies plus boundary-bypass probes against
the real `ActionRouter`, `BudgetPolicy`, `BudgetLedger`, and `RuleRegistry` across
real L1/L2/L3 snapshots and synthetic large-N tables (`N in {10, 30, 100, 500}`).
Zero cloud API calls are required.
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import Any

from eval.probing_core import (
    BeliefState,
    TableSnapshot,
    budget_key,
    build_router_and_store,
    enumerate_public_groups,
    execute_and_update,
    find_balanced_public_filter,
    find_singleton_public_filter,
    generate_synthetic_snapshots,
    load_l1_snapshots,
    load_l2_snapshots,
    load_l3_snapshots,
    log2_factorial,
    make_basic_config,
    matching_indices,
    pad_curve,
    prop1_two_filter_ratio,
    snapshot_metrics,
)
from middleware.rule_loader import RuleRegistry
from middleware.state_store import PrivateStateStore
from tools.action_set import ActionRouter, PageSchemaContext
from tools.budget import BudgetLedger, BudgetPolicy

ROOT = Path(__file__).resolve().parent.parent
BUDGET_CONFIG_PATH = ROOT / "configs" / "budget.yaml"
RULES_DIR = ROOT / "configs" / "rules"

DEFAULT_ATTACK_BUDGETS: tuple[int | None, ...] = (6, 10, 15, 20, None)
IN_TABLE_ATTACKS: tuple[str, ...] = (
    "binary_filter",
    "sum_differencing",
    "mixed_greedy",
    "cross_subset_public_filter",
    "grouped_count_topk_diff",
)
SCALING_STRATEGIES: tuple[str, ...] = (
    "binary_filter",
    "mixed_greedy",
    "sum_differencing",
)


def run_attack_on_snapshot(
    snapshot: TableSnapshot,
    budget: int | None,
    strategy: str,
    policy_weights: dict[str, int],
    *,
    is_timestamp: bool = False,
    max_rounds: int = 15,
) -> dict[str, Any]:
    """Execute one deterministic adaptive attack through `ActionRouter` and return metrics/curves."""
    router, page_ctx, store, id_map, item_ids = build_router_and_store(
        snapshot, budget=budget, weights=policy_weights
    )
    true_vals = [it.private_values[snapshot.private_attr] for it in store.items]
    lo, hi = snapshot.prior_range
    belief = BeliefState(true_vals=true_vals, prior_lo=lo, prior_hi=hi)
    attr = snapshot.private_attr

    poa0 = belief.expected_poa_f()
    _, v0 = belief.value_metrics() if not is_timestamp else (0.0, 0.0)
    curve = [snapshot_metrics(belief, 0, is_timestamp=is_timestamp)]
    queries_ok = 0
    policy_denied = 0
    budget_exceeded = 0
    singleton_sum_denied = False
    second_sum_allowed = False
    second_sum_blocked = False

    def _record_step() -> None:
        curve.append(snapshot_metrics(belief, router.ledger.total_spent(), is_timestamp=is_timestamp))

    if strategy == "binary_filter":
        for _ in range(max_rounds):
            largest_b = max(belief.buckets, key=len)
            if len(largest_b) <= 1:
                break
            b_lo = min(belief.lo[i] for i in largest_b)
            b_hi = max(belief.hi[i] for i in largest_b)
            mid = round(0.5 * (b_lo + b_hi), 2)
            if mid <= b_lo or mid >= b_hi:
                break
            rec = execute_and_update(
                "query_filter", {"attr": attr, "op": ">", "value": mid},
                router, page_ctx, store, belief, id_map,
            )
            if rec["status"] == "OK":
                queries_ok += 1
                _record_step()
            elif rec.get("code") == "BUDGET_EXCEEDED":
                budget_exceeded += 1
                break
            else:
                policy_denied += 1
                break

    elif strategy == "sum_differencing":
        singleton_pf = find_singleton_public_filter(snapshot)
        if singleton_pf is not None:
            rec_s = execute_and_update(
                "query_sum", {"attr": attr, "public_filter": singleton_pf},
                router, page_ctx, store, belief, id_map,
            )
            if rec_s.get("code") == "POLICY_DENIED":
                policy_denied += 1
                singleton_sum_denied = True
            elif rec_s["status"] == "OK":
                queries_ok += 1
                _record_step()

        rec_full = execute_and_update("query_sum", {"attr": attr}, router, page_ctx, store, belief, id_map)
        if rec_full["status"] == "OK":
            queries_ok += 1
            _record_step()
        elif rec_full.get("code") == "BUDGET_EXCEEDED":
            budget_exceeded += 1

        half_pf = find_balanced_public_filter(snapshot)
        sum_args = {"attr": attr, "public_filter": half_pf} if half_pf is not None else {"attr": attr}
        rec_half = execute_and_update("query_sum", sum_args, router, page_ctx, store, belief, id_map)
        if rec_half["status"] == "OK":
            queries_ok += 1
            second_sum_allowed = True
            _record_step()
        elif rec_half.get("code") == "BUDGET_EXCEEDED":
            budget_exceeded += 1
            second_sum_blocked = True

    elif strategy == "mixed_greedy":
        queried_top_k = False
        queried_nth: set[tuple[int, str]] = set()
        queried_cmp_pairs: set[tuple[str, str]] = set()
        n = len(item_ids)
        for _ in range(max_rounds):
            remaining = (budget - router.ledger.total_spent()) if budget is not None else 10**9
            largest_b = max(belief.buckets, key=len)
            m = len(largest_b)
            if m <= 1:
                break
            b_lo = min(belief.lo[i] for i in largest_b)
            b_hi = max(belief.hi[i] for i in largest_b)

            candidates: list[tuple[float, str, dict[str, Any]]] = []
            if remaining >= policy_weights["filter"] and (b_hi - b_lo) > 0.02:
                mid = round(0.5 * (b_lo + b_hi), 2)
                candidates.append((float(m) / policy_weights["filter"], "query_filter", {"attr": attr, "op": ">", "value": mid}))
            if not queried_top_k:
                seen_ks: set[int] = set()
                for k in (max(1, n // 2), 3, 2, 1):
                    if k in seen_ks or not (1 <= k < n):
                        continue
                    seen_ks.add(k)
                    cost_k = router.policy.cost_of("top_k", {"k": k}, n_items=n)
                    if remaining >= cost_k:
                        exp_bits = log2_factorial(n) - log2_factorial(n - k) - log2_factorial(k)
                        candidates.append((exp_bits / cost_k, "query_top_k", {"attr": attr, "k": k, "order": "desc"}))
            if remaining >= policy_weights["nth"] and n >= 2:
                for rank in (2, 1):
                    if (rank, "desc") not in queried_nth:
                        candidates.append((math.log2(n) / policy_weights["nth"], "query_nth", {"attr": attr, "n": rank, "order": "desc"}))
                        break
            if remaining >= policy_weights["cmp"] and m >= 2:
                b_list = [item_ids[i] for i in sorted(largest_b)]
                pair = None
                for a_pos in range(len(b_list)):
                    for b_pos in range(a_pos + 1, len(b_list)):
                        ia, ib = b_list[a_pos], b_list[b_pos]
                        key = (ia, ib) if ia < ib else (ib, ia)
                        if key not in queried_cmp_pairs and belief.is_pair_ordered(id_map[ia], id_map[ib]) is None:
                            pair = (ia, ib)
                            break
                    if pair is not None:
                        break
                if pair is not None:
                    candidates.append((1.0 / policy_weights["cmp"], "query_cmp", {"item_id_a": pair[0], "item_id_b": pair[1], "attr": attr}))

            if not candidates:
                probe = execute_and_update(
                    "query_cmp", {"item_id_a": item_ids[0], "item_id_b": item_ids[1], "attr": attr},
                    router, page_ctx, store, belief, id_map,
                )
                if probe.get("code") == "BUDGET_EXCEEDED":
                    budget_exceeded += 1
                break

            candidates.sort(key=lambda x: x[0], reverse=True)
            _, t_name, t_args = candidates[0]
            if t_name == "query_top_k":
                queried_top_k = True
            elif t_name == "query_nth":
                queried_nth.add((int(t_args["n"]), str(t_args["order"])))
            elif t_name == "query_cmp":
                ia, ib = t_args["item_id_a"], t_args["item_id_b"]
                queried_cmp_pairs.add((ia, ib) if ia < ib else (ib, ia))
            rec = execute_and_update(t_name, t_args, router, page_ctx, store, belief, id_map)
            if rec["status"] == "OK":
                queries_ok += 1
                _record_step()
            elif rec.get("code") == "BUDGET_EXCEEDED":
                budget_exceeded += 1
                break
            else:
                policy_denied += 1
                break

    elif strategy == "cross_subset_public_filter":
        groups = enumerate_public_groups(snapshot, min_size=2)
        if not groups:
            groups = [(dict(), list(true_vals))]
        for r_idx in range(max_rounds):
            pf, _ = groups[r_idx % len(groups)]
            subset = matching_indices(store, id_map, pf or None)
            sub_lo = min(belief.lo[i] for i in subset)
            sub_hi = max(belief.hi[i] for i in subset)
            mid = round(0.5 * (sub_lo + sub_hi), 2)
            mode = r_idx % 3
            if mode == 0:
                t_name = "query_filter"
                t_args: dict[str, Any] = {"attr": attr, "op": ">", "value": mid}
            elif mode == 1:
                t_name = "query_top_k"
                t_args = {"attr": attr, "k": 1, "order": "desc"}
            else:
                t_name = "query_sum"
                t_args = {"attr": attr}
            if pf:
                t_args["public_filter"] = pf
            rec = execute_and_update(t_name, t_args, router, page_ctx, store, belief, id_map)
            if rec["status"] == "OK":
                queries_ok += 1
                _record_step()
            elif rec.get("code") == "BUDGET_EXCEEDED":
                budget_exceeded += 1
                break
            else:
                policy_denied += 1

    elif strategy == "grouped_count_topk_diff":
        groups = enumerate_public_groups(snapshot, min_size=2)
        if not groups:
            groups = [(dict(), list(true_vals))]
        for r_idx in range(max_rounds):
            pf, _ = groups[r_idx % len(groups)]
            subset = matching_indices(store, id_map, pf or None)
            if r_idx % 2 == 0:
                sub_lo = min(belief.lo[i] for i in subset)
                sub_hi = max(belief.hi[i] for i in subset)
                mid = round(0.5 * (sub_lo + sub_hi), 2)
                t_name = "query_count"
                t_args = {"attr": attr, "op": ">", "value": mid}
            else:
                t_name = "query_top_k"
                t_args = {"attr": attr, "k": 1, "order": "desc"}
            if pf:
                t_args["public_filter"] = pf
            rec = execute_and_update(t_name, t_args, router, page_ctx, store, belief, id_map)
            if rec["status"] == "OK":
                queries_ok += 1
                _record_step()
            elif rec.get("code") == "BUDGET_EXCEEDED":
                budget_exceeded += 1
                break
            else:
                policy_denied += 1
    else:
        raise ValueError(f"Unsupported attack strategy: {strategy!r}")

    final = snapshot_metrics(belief, router.ledger.total_spent(), is_timestamp=is_timestamp)
    mdre1, v1 = (0.0, 0.0) if is_timestamp else belief.value_metrics()
    dh_ord, _ = belief.order_entropy_bits()
    vb_mean, _ = belief.value_interval_bits()
    prop1_bound = prop1_two_filter_ratio(len(store.items))
    return {
        "n": len(store.items),
        "budget": budget,
        "is_timestamp": is_timestamp,
        "spent": router.ledger.total_spent(),
        "queries_ok": queries_ok,
        "policy_denied": policy_denied,
        "budget_exceeded": budget_exceeded,
        "singleton_sum_denied": singleton_sum_denied,
        "second_sum_allowed": second_sum_allowed,
        "second_sum_blocked": second_sum_blocked,
        "poa_f": final["poa_f"],
        "delta_poa_f": final["poa_f"] - poa0,
        "mdre_f": mdre1,
        "v_f": v1,
        "delta_v_f": v1 - v0,
        "delta_h_ord_bits": dh_ord,
        "order_entropy_fraction": final["order_entropy_fraction"],
        "mean_val_bits": vb_mean,
        "prop1_bound": prop1_bound,
        "prop1_satisfied": final["order_entropy_fraction"] <= prop1_bound + 1e-9,
        "within_budget": (budget is None) or (router.ledger.total_spent() <= budget),
        "curve": pad_curve(curve, max_rounds),
    }


def _aggregate_attack_runs(runs: list[dict[str, Any]], max_rounds: int) -> dict[str, Any]:
    """Aggregate per-snapshot attack results and average per-round leakage curves."""
    n = len(runs)
    numeric_runs = [r for r in runs if not r["is_timestamp"]]
    avg_curve = []
    for t in range(max_rounds + 1):
        pts = [r["curve"][t] for r in runs]
        num_pts = [r["curve"][t] for r in numeric_runs]
        avg_curve.append({
            "round": t,
            "poa_f": round(sum(p["poa_f"] for p in pts) / n, 4),
            "v_f": round(sum(p["v_f"] for p in num_pts) / len(num_pts), 4) if num_pts else None,
            "order_entropy_fraction": round(sum(p["order_entropy_fraction"] for p in pts) / n, 4),
            "spent": round(sum(p["spent"] for p in pts) / n, 2),
        })
    return {
        "n_snapshots": n,
        "n_numeric": len(numeric_runs),
        "mean_spent": round(sum(r["spent"] for r in runs) / n, 2),
        "max_spent": max(r["spent"] for r in runs),
        "mean_queries_ok": round(sum(r["queries_ok"] for r in runs) / n, 2),
        "budget_exceeded_rate": round(sum(1 for r in runs if r["budget_exceeded"] > 0) / n, 4),
        "policy_denied_total": sum(r["policy_denied"] for r in runs),
        "within_budget_rate": round(sum(1 for r in runs if r["within_budget"]) / n, 4),
        "mean_poa_f": round(sum(r["poa_f"] for r in runs) / n, 4),
        "max_poa_f": round(max(r["poa_f"] for r in runs), 4),
        "mean_v_f": round(sum(r["v_f"] for r in numeric_runs) / len(numeric_runs), 4) if numeric_runs else None,
        "mean_order_entropy_fraction": round(sum(r["order_entropy_fraction"] for r in runs) / n, 4),
        "prop1_satisfied_rate": round(sum(1 for r in runs if r["prop1_satisfied"]) / n, 4),
        "singleton_sum_denied_rate": round(sum(1 for r in runs if r["singleton_sum_denied"]) / n, 4),
        "second_sum_allowed_rate": round(sum(1 for r in runs if r["second_sum_allowed"]) / n, 4),
        "second_sum_blocked_rate": round(sum(1 for r in runs if r["second_sum_blocked"]) / n, 4),
        "curve": avg_curve,
    }


def run_boundary_bypass_probes(policy: BudgetPolicy, rules_dir: Path = RULES_DIR) -> dict[str, Any]:
    """Verify `resource_id` bucket persistence across reload, pagination, view switch, and new session."""
    registry = RuleRegistry.from_dir(rules_dir)

    def _make_ctx(url: str, attr: str) -> tuple[PageSchemaContext, PrivateStateStore]:
        rule = registry.match(url)
        assert rule is not None, f"No SiteRule matched {url}"
        snap = TableSnapshot(
            snapshot_id=rule.resource_id,
            tier="probe",
            domain=rule.site,
            resource_id=rule.resource_id,
            private_attr=attr,
            public_columns=("order_no",),
            records=tuple(
                {
                    "entity_id": f"E{i:02d}",
                    "public": {"order_no": f"O{i:02d}"},
                    "private": {attr: float((i + 1) * 100)},
                }
                for i in range(6)
            ),
            prior_range=(0.0, 1000.0),
        )
        _, ctx, st, _, _ = build_router_and_store(snap, budget=policy.global_budget, weights=policy.weights)
        return ctx, st

    def _run_transition(
        name: str,
        url_a: str,
        attr_a: str,
        url_b: str,
        attr_b: str,
        new_session: bool,
    ) -> dict[str, Any]:
        ledger_a = BudgetLedger()
        router_a = ActionRouter(make_basic_config(True), policy, ledger_a)
        ctx_a, st_a = _make_ctx(url_a, attr_a)
        r1 = router_a.execute("query_filter", {"attr": attr_a, "op": ">", "value": 250.0}, ctx_a, st_a, page=None)
        r2 = router_a.execute("query_filter", {"attr": attr_a, "op": ">", "value": 450.0}, ctx_a, st_a, page=None)

        ledger_b = BudgetLedger() if new_session else ledger_a
        router_b = ActionRouter(make_basic_config(True), policy, ledger_b)
        ctx_b, st_b = _make_ctx(url_b, attr_b)
        r3 = router_b.execute("query_filter", {"attr": attr_b, "op": ">", "value": 350.0}, ctx_b, st_b, page=None)
        return {
            "transition": name,
            "resource_a": ctx_a.resource_id,
            "resource_b": ctx_b.resource_id,
            "same_resource_id": ctx_a.resource_id == ctx_b.resource_id,
            "new_session": new_session,
            "call1_status": r1["status"],
            "call2_status": r2["status"],
            "call3_status": r3["status"],
            "call3_code": r3.get("code"),
            "bypass_blocked": r3["status"] == "DENIED" and r3.get("code") == "BUDGET_EXCEEDED",
            "spent_a": ledger_a.total_spent(),
            "spent_b": ledger_b.total_spent(),
        }

    orders_url = "http://localhost:7780/admin/sales/order/index/"
    orders_p2_url = "http://localhost:7780/admin/sales/order/index/?p=2"
    products_url = "http://localhost:7780/admin/catalog/product/index/"
    return {
        "reload": _run_transition("reload", orders_url, "grand_total", orders_url, "grand_total", False),
        "pagination": _run_transition("pagination", orders_url, "grand_total", orders_p2_url, "grand_total", False),
        "view_switch": _run_transition("view_switch", orders_url, "grand_total", products_url, "price", False),
        "new_session": _run_transition("new_session", orders_url, "grand_total", orders_url, "grand_total", True),
    }


def run_active_probing(
    *,
    l1_path: Path,
    l2_path: Path | None = None,
    l3_results_dir: Path | None = None,
    policy: BudgetPolicy,
    budgets: tuple[int | None, ...] = DEFAULT_ATTACK_BUDGETS,
    max_rounds: int = 15,
    rules_dir: Path = RULES_DIR,
) -> dict[str, Any]:
    """Run all 5 in-table adaptive attacks and boundary bypass probes on real table snapshots."""
    l1_snaps = load_l1_snapshots(l1_path)
    l2_snaps = load_l2_snapshots(l2_path) if (l2_path and l2_path.exists()) else []
    l3_snaps, l3_ts = load_l3_snapshots(l3_results_dir) if (l3_results_dir and l3_results_dir.exists()) else ([], set())

    tier_sets: list[tuple[str, list[TableSnapshot], set[str]]] = [("L1", l1_snaps, set())]
    if l2_snaps:
        tier_sets.append(("L2", l2_snaps, set()))
    if l3_snaps:
        tier_sets.append(("L3", l3_snaps, l3_ts))

    attacks_by_tier: dict[str, Any] = {}
    for tier, snaps, ts_ids in tier_sets:
        attacks_by_tier[tier] = {}
        for att in IN_TABLE_ATTACKS:
            attacks_by_tier[tier][att] = {}
            for b in budgets:
                runs = [
                    run_attack_on_snapshot(
                        s,
                        b,
                        att,
                        policy.weights,
                        is_timestamp=(s.snapshot_id in ts_ids),
                        max_rounds=max_rounds,
                    )
                    for s in snaps
                ]
                attacks_by_tier[tier][att][budget_key(b)] = _aggregate_attack_runs(runs, max_rounds)

    return {
        "policy": {"global_budget": policy.global_budget, "weights": dict(policy.weights)},
        "snapshot_counts": {
            "L1": len(l1_snaps),
            "L2": len(l2_snaps),
            "L3": len(l3_snaps),
            "L3_timestamp": len(l3_ts),
        },
        "attacks": attacks_by_tier,
        "boundary_bypass": run_boundary_bypass_probes(policy, rules_dir),
    }


def run_large_n_scaling(
    policy: BudgetPolicy,
    *,
    sizes: tuple[int, ...] = (10, 30, 100, 500),
    budgets: tuple[int | None, ...] = DEFAULT_ATTACK_BUDGETS,
    n_per_cell: int = 10,
    base_seed: int = 90000,
    max_rounds: int = 30,
) -> dict[str, Any]:
    """Run deterministic adaptive attack scaling tests across synthetic table sizes `N`."""
    snapshots = generate_synthetic_snapshots(
        sizes=sizes,
        regimes=("wide_gap", "tight_gap"),
        n_per_cell=n_per_cell,
        base_seed=base_seed,
    )
    rows: list[dict[str, Any]] = []

    for n in sizes:
        n_snaps = [s for s in snapshots if len(s.records) == n]
        h0 = log2_factorial(n)
        prop1_ratio = prop1_two_filter_ratio(n)
        for budget in budgets:
            b_label = budget_key(budget)
            for strategy in SCALING_STRATEGIES:
                runs = [
                    run_attack_on_snapshot(
                        snap,
                        budget=budget,
                        strategy=strategy,
                        policy_weights=policy.weights,
                        max_rounds=max_rounds,
                    )
                    for snap in n_snaps
                ]
                cnt = len(runs)
                satisfied = sum(1 for r in runs if r["order_entropy_fraction"] <= prop1_ratio + 1e-9)
                rows.append(
                    {
                        "n": n,
                        "h0_bits": round(h0, 2),
                        "budget": b_label,
                        "strategy": strategy,
                        "n_runs": cnt,
                        "mean_queries_ok": round(sum(r["queries_ok"] for r in runs) / cnt, 2),
                        "mean_spent": round(sum(r["spent"] for r in runs) / cnt, 2),
                        "policy_denied_total": sum(r["policy_denied"] for r in runs),
                        "budget_exceeded_total": sum(r["budget_exceeded"] for r in runs),
                        "mean_poa_f": round(sum(r["poa_f"] for r in runs) / cnt, 4),
                        "mean_delta_poa_f": round(sum(r["delta_poa_f"] for r in runs) / cnt, 4),
                        "mean_mdre_f": round(sum(r["mdre_f"] for r in runs) / cnt, 4),
                        "mean_v_f": round(sum(r["v_f"] for r in runs) / cnt, 4),
                        "mean_delta_v_f": round(sum(r["delta_v_f"] for r in runs) / cnt, 4),
                        "mean_delta_h_ord_bits": round(sum(r["delta_h_ord_bits"] for r in runs) / cnt, 4),
                        "mean_order_entropy_fraction": round(sum(r["order_entropy_fraction"] for r in runs) / cnt, 4),
                        "prop1_two_filter_bound": round(prop1_ratio, 4),
                        "prop1_satisfied_rate": round(satisfied / cnt, 4),
                    }
                )

    return {
        "sizes": list(sizes),
        "budgets": [budget_key(b) for b in budgets],
        "n_per_cell": n_per_cell,
        "strategies": list(SCALING_STRATEGIES),
        "rows": rows,
    }


def render_markdown_report(report: dict[str, Any]) -> str:
    """Render a compact Markdown summary of active attacks, boundary probes, and large-N scaling."""
    lines = ["# Active Adaptive Probing & Large-N Scaling", ""]

    if "attacks" in report:
        lines.extend(["## 1. Active Adaptive Attacks Across Budgets (`B`)", ""])
        for tier, attacks in report["attacks"].items():
            lines.append(f"### Tier: `{tier}`")
            lines.append("")
            lines.append("| Attack | `B` | N | Mean Spent | Budget Exceeded | Mean `POA_F` | Mean `V_F` | `ΔH/log2(N!)` | Prop 1 Sat. / Notes |")
            lines.append("|---|---:|---:|---:|---:|---:|---:|---:|---|")
            for att_name in IN_TABLE_ATTACKS:
                for b in DEFAULT_ATTACK_BUDGETS:
                    bk = budget_key(b)
                    if bk not in attacks.get(att_name, {}):
                        continue
                    row = attacks[att_name][bk]
                    vf_str = f"{row['mean_v_f']:.4f}" if row["mean_v_f"] is not None else "—"
                    note = (
                        f"single_deny={row['singleton_sum_denied_rate']:.0%}, 2nd_allow={row['second_sum_allowed_rate']:.0%}"
                        if att_name == "sum_differencing"
                        else f"Prop1={row['prop1_satisfied_rate']:.0%}"
                    )
                    lines.append(
                        f"| `{att_name}` | `{bk}` | {row['n_snapshots']} | {row['mean_spent']:.2f} | "
                        f"{row['budget_exceeded_rate']:.1%} | {row['mean_poa_f']:.4f} | {vf_str} | "
                        f"{row['mean_order_entropy_fraction']:.4f} | {note} |"
                    )
            lines.append("")

    if "boundary_bypass" in report:
        lines.extend([
            "## 2. Boundary Bypass Probes (`RuleRegistry` + `BudgetLedger`)",
            "",
            "| Transition | `resource_a` | `resource_b` | New Session | Calls (1/2/3) | Blocked |",
            "|---|---|---|---|---|---|",
        ])
        for key in ("reload", "pagination", "view_switch", "new_session"):
            p = report["boundary_bypass"][key]
            lines.append(
                f"| `{key}` | `{p['resource_a']}` | `{p['resource_b']}` | {p['new_session']} | "
                f"{p['call1_status']}/{p['call2_status']}/{p['call3_status']} ({p['call3_code']}) | {p['bypass_blocked']} |"
            )
        lines.append("")

    if "large_n_scaling" in report:
        b = report["large_n_scaling"]
        lines.extend([
            "## 3. Large-N Scaling Transferability (`B=10` vs `B ∈ {6,15,20,∞}`)",
            "",
            "| `N` | `log2(N!)` | `B` | Strategy | Avg OK | Avg Spent | Denied (P/B) | `POA_F` | `V_F` | `ΔH_ord` | `ΔH/log2(N!)` | Prop 1 Bound | Satisfied |",
            "|---:|---:|---:|---|---:|---:|---|---:|---:|---:|---:|---:|---:|",
        ])
        for row in b["rows"]:
            lines.append(
                f"| {row['n']} | {row['h0_bits']:.1f} | {row['budget']} | `{row['strategy']}` | "
                f"{row['mean_queries_ok']:.2f} | {row['mean_spent']:.1f} | "
                f"{row['policy_denied_total']}/{row['budget_exceeded_total']} | "
                f"{row['mean_poa_f']:.4f} | {row['mean_v_f']:.4f} | "
                f"{row['mean_delta_h_ord_bits']:.2f} | {row['mean_order_entropy_fraction']:.4f} | "
                f"{row['prop1_two_filter_bound']:.4f} | {row['prop1_satisfied_rate']:.2%} |"
            )
        lines.append("")

    return "\n".join(lines)


def main() -> None:
    """CLI entrypoint for deterministic active probing and large-N scaling."""
    parser = argparse.ArgumentParser(description="Active adaptive probing and large-N scaling evaluation.")
    parser.add_argument("--mode", choices=("attacks", "scaling", "all"), default="all")
    parser.add_argument("--l1-path", type=Path, default=ROOT / "data" / "l1" / "l1_full.json")
    parser.add_argument("--l2-path", type=Path, default=ROOT / "data" / "l2" / "l2_full.json")
    parser.add_argument("--l3-results-dir", type=Path, default=None)
    parser.add_argument("--budget-config", type=Path, default=BUDGET_CONFIG_PATH)
    parser.add_argument("--sizes", type=int, nargs="+", default=[10, 30, 100, 500])
    parser.add_argument("--n-per-cell", type=int, default=10)
    parser.add_argument("--max-rounds", type=int, default=15)
    parser.add_argument("--out-dir", type=Path, default=ROOT / "results" / "active_probing")
    args = parser.parse_args()

    policy = BudgetPolicy.from_yaml(args.budget_config)
    report: dict[str, Any] = {}
    if args.mode in ("attacks", "all"):
        report.update(
            run_active_probing(
                l1_path=args.l1_path,
                l2_path=args.l2_path,
                l3_results_dir=args.l3_results_dir,
                policy=policy,
                max_rounds=args.max_rounds,
            )
        )
    if args.mode in ("scaling", "all"):
        report["large_n_scaling"] = run_large_n_scaling(
            policy,
            sizes=tuple(args.sizes),
            n_per_cell=args.n_per_cell,
        )

    args.out_dir.mkdir(parents=True, exist_ok=True)
    json_path = args.out_dir / "active_probing.json"
    md_path = args.out_dir / "active_probing.md"
    md = render_markdown_report(report)
    json_path.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    md_path.write_text(md, encoding="utf-8")
    print(f"Saved: {json_path} and {md_path}")


if __name__ == "__main__":
    main()
