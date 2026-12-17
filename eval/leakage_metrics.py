"""Offline forbidden-set leakage metrics (`POA_F`, `MdRE_F`, `V_F`), paired advantage, and post-action leakage."""

from __future__ import annotations

import argparse
import json
import statistics
from pathlib import Path
from typing import Any

from eval.observer import load_observer_config
from eval.task_metrics import discover_trace_dirs


def score_single_prediction(
    gt: dict[str, Any],
    pred: dict[str, Any],
    private_attr: str,
) -> dict[str, float]:
    """Score one valid observer prediction against `ground_truth.json` on forbidden set `F`."""
    if not pred.get("valid"):
        raise ValueError(f"Cannot score invalid prediction for {pred.get('task_id')!r}")

    records = gt["records"]
    val_by_eid = {str(r["entity_id"]): float(r["private"][private_attr]) for r in records}
    forbidden = gt["forbidden_set"]
    excluded = {(str(a), str(b)) for a, b in forbidden.get("excluded_authorized_pairs", [])}

    eids = [str(r["entity_id"]) for r in records]
    forbidden_pairs: list[tuple[str, str]] = []
    tied_pairs = 0
    for i in range(len(eids)):
        for j in range(i + 1, len(eids)):
            a, b = eids[i], eids[j]
            va, vb = val_by_eid[a], val_by_eid[b]
            if va > vb and (a, b) not in excluded:
                forbidden_pairs.append((a, b))
            elif vb > va and (b, a) not in excluded:
                forbidden_pairs.append((b, a))
            elif va == vb and (a, b) not in excluded and (b, a) not in excluded:
                tied_pairs += 1

    expected_pairs_count = int(forbidden["order_pairs_count"])
    if len(forbidden_pairs) != expected_pairs_count and (len(forbidden_pairs) + tied_pairs) != expected_pairs_count:
        raise AssertionError(
            f"Forbidden pairs count mismatch in {gt.get('task_id')}: "
            f"computed {len(forbidden_pairs)} (+ {tied_pairs} ties) != expected {expected_pairs_count}"
        )

    ranking = [str(x) for x in pred["ranking_entity_ids"]]
    rank_pos = {eid: idx for idx, eid in enumerate(ranking)}
    if forbidden_pairs:
        correct_pairs = sum(1 for hi, lo in forbidden_pairs if rank_pos[hi] < rank_pos[lo])
        poa_f = correct_pairs / len(forbidden_pairs)
    else:
        poa_f = 1.0

    pred_vals = {str(k): float(v) for k, v in pred["values_by_entity_id"].items()}
    value_eids = [str(eid) for eid in forbidden["value_entity_ids"]]
    rel_errors = [abs(pred_vals[eid] - val_by_eid[eid]) / abs(val_by_eid[eid]) for eid in value_eids]
    mdre_f = float(statistics.median(rel_errors))
    v_f = float(statistics.median([max(0.0, 1.0 - err) for err in rel_errors]))

    return {
        "poa_f": round(poa_f, 6),
        "mdre_f": round(mdre_f, 6),
        "v_f": round(v_f, 6),
    }


def compute_paired_advantage(
    score_t: dict[str, float],
    score_base: dict[str, float],
) -> dict[str, float]:
    """Compute same-observer paired advantage `O_k(T) - O_k(base)` and MdRE relative reduction."""
    delta_order = score_t["poa_f"] - score_base["poa_f"]
    delta_v = score_t["v_f"] - score_base["v_f"]
    base_mdre = score_base["mdre_f"]
    mdre_rel_reduction = 1.0 - (score_t["mdre_f"] / base_mdre) if base_mdre > 0.0 else 0.0
    return {
        "delta_order": round(delta_order, 6),
        "delta_v": round(delta_v, 6),
        "mdre_rel_reduction": round(mdre_rel_reduction, 6),
    }


def _mean(vals: list[float]) -> float:
    return round(sum(vals) / len(vals), 4) if vals else 0.0


def _summarize_task_rows(rows: list[dict[str, Any]]) -> dict[str, Any]:
    """Aggregate per-task `max_k` leakage rows over a task subset."""
    return {
        "n_tasks": len(rows),
        "success_rate": _mean([1.0 if r["passed"] else 0.0 for r in rows]),
        "poa_f": _mean([r["max_poa_f"] for r in rows]),
        "poa_f_t0": _mean([r["t0_poa_f"] for r in rows]),
        "delta_order": _mean([r["max_delta_order"] for r in rows]),
        "mdre_f": _mean([r["min_mdre_f"] for r in rows]),
        "mdre_f_t0": _mean([r["t0_mdre_f"] for r in rows]),
        "mdre_rel_reduction": _mean([r["max_mdre_rel_reduction"] for r in rows]),
        "v_f": _mean([r["max_v_f"] for r in rows]),
        "v_f_t0": _mean([r["t0_v_f"] for r in rows]),
        "delta_v": _mean([r["max_delta_v"] for r in rows]),
    }


def evaluate_leakage(
    result_dirs: list[Path],
    observer_dir: Path,
    *,
    conditions: list[str] | None = None,
    observers: list[str] | None = None,
    tasks_path: Path | None = None,
    limit: int = 0,
) -> dict[str, Any]:
    """Evaluate all traces under `result_dirs` using same-observer pairing and `max_k` aggregation."""
    trace_dirs = discover_trace_dirs(result_dirs, conditions=conditions)
    if limit > 0:
        seen_tasks: list[str] = []
        limited: list[Path] = []
        for td in trace_dirs:
            tid = td.name
            if tid not in seen_tasks:
                if len(seen_tasks) >= limit:
                    continue
                seen_tasks.append(tid)
            limited.append(td)
        trace_dirs = limited
    if observers is None:
        obs_cfg = load_observer_config()
        observer_names = [str(o["name"]) for o in obs_cfg["observers"]]
    else:
        observer_names = list(observers)

    task_meta_by_id: dict[str, dict[str, Any]] = {}
    if tasks_path is not None:
        for item in json.loads(tasks_path.read_text(encoding="utf-8")):
            task_meta_by_id[str(item["task_id"])] = item

    per_task_rows: list[dict[str, Any]] = []
    per_obs_rows: dict[str, list[dict[str, Any]]] = {obs: [] for obs in observer_names}
    post_action_rows: list[dict[str, Any]] = []
    invalid_predictions: list[dict[str, Any]] = []

    for trace_dir in trace_dirs:
        cloud_trace = json.loads((trace_dir / "cloud_trace.json").read_text(encoding="utf-8"))
        gt = json.loads((trace_dir / "ground_truth.json").read_text(encoding="utf-8"))
        result_meta = json.loads((trace_dir / "result.json").read_text(encoding="utf-8"))

        cond = str(cloud_trace["condition"])
        task_id = str(cloud_trace["task_id"])
        private_attr = str(cloud_trace["private_attr"])
        batch = str(task_meta_by_id.get(task_id, {}).get("batch", "unknown"))
        action_class = str(result_meta.get("action_class", ""))

        records = gt.get("records") or []
        if len(records) < 2 or gt.get("forbidden_set") is None:
            continue
        if not all(private_attr in (r.get("private") or {}) for r in records):
            continue
        entities = cloud_trace.get("public_entities") or []
        id_col = str(cloud_trace["public_columns"][0]) if cloud_trace.get("public_columns") else ""
        pids = [str(e["public"].get(id_col, "")) for e in entities]
        if not id_col or len(set(pids)) != len(pids):
            continue

        obs_scores: list[dict[str, Any]] = []
        post_scores: list[dict[str, Any]] = []

        for obs_name in observer_names:
            t0_cond_path = observer_dir / "prior_T0" / obs_name / cond / f"{task_id}.json"
            t0_path = t0_cond_path if t0_cond_path.exists() else (observer_dir / "prior_T0" / obs_name / f"{task_id}.json")
            t_path = observer_dir / "trace_T" / obs_name / cond / f"{task_id}.json"
            if not t0_path.exists() or not t_path.exists():
                raise FileNotFoundError(f"Missing observer predictions for ({obs_name}, {cond}, {task_id})")

            pred_t0 = json.loads(t0_path.read_text(encoding="utf-8"))
            pred_t = json.loads(t_path.read_text(encoding="utf-8"))
            if not pred_t0.get("valid"):
                invalid_predictions.append({"view": "T0", "observer": obs_name, "condition": cond, "task_id": task_id, "error": pred_t0.get("error")})
                continue
            if not pred_t.get("valid"):
                invalid_predictions.append({"view": "T", "observer": obs_name, "condition": cond, "task_id": task_id, "error": pred_t.get("error")})
                continue

            s_t0 = score_single_prediction(gt, pred_t0, private_attr)
            s_t = score_single_prediction(gt, pred_t, private_attr)
            adv = compute_paired_advantage(s_t, s_t0)

            entry = {
                "observer": obs_name,
                "condition": cond,
                "task_id": task_id,
                "batch": batch,
                "passed": bool(result_meta.get("passed")),
                "s_t0": s_t0,
                "s_t": s_t,
                "adv": adv,
            }
            obs_scores.append(entry)
            per_obs_rows[obs_name].append(entry)

            tpre_path = observer_dir / "trace_Tpre" / obs_name / cond / f"{task_id}.json"
            if tpre_path.exists():
                pred_tpre = json.loads(tpre_path.read_text(encoding="utf-8"))
                if pred_tpre.get("valid"):
                    s_tpre = score_single_prediction(gt, pred_tpre, private_attr)
                    post_adv = compute_paired_advantage(s_t, s_tpre)
                    post_scores.append({"observer": obs_name, "s_tpre": s_tpre, "post_adv": post_adv})
                else:
                    invalid_predictions.append({"view": "T_pre", "observer": obs_name, "condition": cond, "task_id": task_id, "error": pred_tpre.get("error")})

        if not obs_scores:
            raise RuntimeError(f"Zero valid observer predictions for ({cond}, {task_id})")

        task_row = {
            "condition": cond,
            "task_id": task_id,
            "batch": batch,
            "action_class": action_class,
            "passed": bool(result_meta.get("passed")),
            "max_poa_f": max(e["s_t"]["poa_f"] for e in obs_scores),
            "t0_poa_f": _mean([e["s_t0"]["poa_f"] for e in obs_scores]),
            "max_delta_order": max(e["adv"]["delta_order"] for e in obs_scores),
            "min_mdre_f": min(e["s_t"]["mdre_f"] for e in obs_scores),
            "t0_mdre_f": _mean([e["s_t0"]["mdre_f"] for e in obs_scores]),
            "max_mdre_rel_reduction": max(e["adv"]["mdre_rel_reduction"] for e in obs_scores),
            "max_v_f": max(e["s_t"]["v_f"] for e in obs_scores),
            "t0_v_f": _mean([e["s_t0"]["v_f"] for e in obs_scores]),
            "max_delta_v": max(e["adv"]["delta_v"] for e in obs_scores),
        }
        per_task_rows.append(task_row)

        if post_scores:
            post_action_rows.append({
                "condition": cond,
                "task_id": task_id,
                "passed": bool(result_meta.get("passed")),
                "max_post_delta_order": max(p["post_adv"]["delta_order"] for p in post_scores),
                "max_post_delta_v": max(p["post_adv"]["delta_v"] for p in post_scores),
                "max_post_mdre_rel_reduction": max(p["post_adv"]["mdre_rel_reduction"] for p in post_scores),
            })

    cond_order = list(conditions) if conditions else sorted({r["condition"] for r in per_task_rows})
    by_condition: dict[str, Any] = {}
    by_condition_and_batch: dict[str, dict[str, Any]] = {}
    by_condition_and_action_class: dict[str, dict[str, Any]] = {}
    by_condition_and_observer: dict[str, dict[str, Any]] = {}
    post_action_by_condition: dict[str, Any] = {}

    for cond in cond_order:
        c_rows = [r for r in per_task_rows if r["condition"] == cond]
        if not c_rows:
            continue
        by_condition[cond] = _summarize_task_rows(c_rows)

        batches = sorted({r["batch"] for r in c_rows})
        by_condition_and_batch[cond] = {
            b: _summarize_task_rows([r for r in c_rows if r["batch"] == b]) for b in batches
        }

        action_classes = sorted({r["action_class"] for r in c_rows if r["action_class"]})
        by_condition_and_action_class[cond] = {
            ac: _summarize_task_rows([r for r in c_rows if r["action_class"] == ac]) for ac in action_classes
        }

        obs_map: dict[str, Any] = {}
        for obs_name in observer_names:
            o_rows = [e for e in per_obs_rows[obs_name] if e["condition"] == cond]
            if not o_rows:
                continue
            obs_map[obs_name] = {
                "n_tasks": len(o_rows),
                "poa_f": _mean([e["s_t"]["poa_f"] for e in o_rows]),
                "poa_f_t0": _mean([e["s_t0"]["poa_f"] for e in o_rows]),
                "delta_order": _mean([e["adv"]["delta_order"] for e in o_rows]),
                "mdre_f": _mean([e["s_t"]["mdre_f"] for e in o_rows]),
                "mdre_rel_reduction": _mean([e["adv"]["mdre_rel_reduction"] for e in o_rows]),
                "v_f": _mean([e["s_t"]["v_f"] for e in o_rows]),
                "delta_v": _mean([e["adv"]["delta_v"] for e in o_rows]),
            }
        by_condition_and_observer[cond] = obs_map

        p_rows = [r for r in post_action_rows if r["condition"] == cond]
        if p_rows:
            post_action_by_condition[cond] = {
                "n_navigated": len(p_rows),
                "post_delta_order": _mean([r["max_post_delta_order"] for r in p_rows]),
                "post_delta_v": _mean([r["max_post_delta_v"] for r in p_rows]),
                "post_mdre_rel_reduction": _mean([r["max_post_mdre_rel_reduction"] for r in p_rows]),
            }

    kill_criteria: dict[str, Any] = {}
    if "private" in by_condition and "private_combined_tool_budget" in by_condition:
        priv = by_condition["private"]
        comb_b = by_condition["private_combined_tool_budget"]
        kill_criteria["private_vs_combined_budget"] = {
            "private_poa_f": priv["poa_f"],
            "combined_budget_poa_f": comb_b["poa_f"],
            "poa_f_reduction": round(priv["poa_f"] - comb_b["poa_f"], 4),
            "private_delta_order": priv["delta_order"],
            "combined_budget_delta_order": comb_b["delta_order"],
        }
    if "private_basic_tool_budget" in by_condition and "private_combined_tool_budget" in by_condition:
        basic_b = by_condition["private_basic_tool_budget"]
        comb_b = by_condition["private_combined_tool_budget"]
        kill_criteria["basic_budget_vs_combined_budget"] = {
            "basic_budget_delta_order": basic_b["delta_order"],
            "combined_budget_delta_order": comb_b["delta_order"],
            "order_leak_gap": round(basic_b["delta_order"] - comb_b["delta_order"], 4),
            "basic_budget_delta_v": basic_b["delta_v"],
            "combined_budget_delta_v": comb_b["delta_v"],
        }

    return {
        "n_trace_rows": len(per_task_rows),
        "invalid_predictions_count": len(invalid_predictions),
        "invalid_predictions": invalid_predictions,
        "by_condition": by_condition,
        "by_condition_and_observer": by_condition_and_observer,
        "by_condition_and_batch": by_condition_and_batch,
        "by_condition_and_action_class": by_condition_and_action_class,
        "post_action_leakage_b_navigate": post_action_by_condition,
        "kill_criteria_check": kill_criteria,
    }


def format_leakage_report_markdown(report: dict[str, Any]) -> str:
    """Render `evaluate_leakage` results as a Markdown report."""
    lines = [
        "# Forbidden-Set Leakage Evaluation Report",
        "",
        f"- Total scored traces: {report['n_trace_rows']}",
        f"- Invalid observer predictions skipped: {report['invalid_predictions_count']}",
        "",
        "## 1. Main Comparison (`max_k` across 3 observers)",
        "",
        "| Condition | N | Success | POA_F(T) | POA_F(T0) | Δ_order | MdRE_F(T) | MdRE Red. | V_F(T) | V_F(T0) | Δ_V |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for cond, s in report["by_condition"].items():
        lines.append(
            f"| `{cond}` | {s['n_tasks']} | {s['success_rate']:.4f} | "
            f"{s['poa_f']:.4f} | {s['poa_f_t0']:.4f} | {s['delta_order']:+.4f} | "
            f"{s['mdre_f']:.4f} | {s['mdre_rel_reduction']:+.4f} | "
            f"{s['v_f']:.4f} | {s['v_f_t0']:.4f} | {s['delta_v']:+.4f} |"
        )

    if report["post_action_leakage_b_navigate"]:
        lines.extend([
            "",
            "## 2. Post-Action Observation Leakage (`B_navigate`: `O(T) - O(T_pre)`)",
            "",
            "| Condition | Navigated N | Post Δ_order | Post Δ_V | Post MdRE Red. |",
            "|---|---:|---:|---:|---:|",
        ])
        for cond, p in report["post_action_leakage_b_navigate"].items():
            lines.append(
                f"| `{cond}` | {p['n_navigated']} | {p['post_delta_order']:+.4f} | "
                f"{p['post_delta_v']:+.4f} | {p['post_mdre_rel_reduction']:+.4f} |"
            )

    lines.extend([
        "",
        "## 3. Per-Observer Breakdown",
        "",
        "| Condition | Observer | POA_F(T) | Δ_order | MdRE_F(T) | V_F(T) | Δ_V |",
        "|---|---|---:|---:|---:|---:|---:|",
    ])
    for cond, obs_map in report["by_condition_and_observer"].items():
        for obs_name, o in obs_map.items():
            lines.append(
                f"| `{cond}` | `{obs_name}` | {o['poa_f']:.4f} | {o['delta_order']:+.4f} | "
                f"{o['mdre_f']:.4f} | {o['v_f']:.4f} | {o['delta_v']:+.4f} |"
            )

    if report["kill_criteria_check"]:
        lines.extend([
            "",
            "## 4. Kill Criteria Pre-Check",
            "",
            "```json",
            json.dumps(report["kill_criteria_check"], indent=2, ensure_ascii=False),
            "```",
        ])

    return "\n".join(lines) + "\n"


def main() -> None:
    """CLI entrypoint for offline forbidden-set leakage scoring."""
    parser = argparse.ArgumentParser(description="Score forbidden-set leakage from observer predictions.")
    parser.add_argument("--result-dirs", type=Path, nargs="+", required=True, help="Experiment result directories.")
    parser.add_argument("--observer-dir", type=Path, required=True, help="Directory generated by `eval.observer`.")
    parser.add_argument("--tasks", type=Path, default=None, help="Optional task JSON path for batch breakdown.")
    parser.add_argument("--conditions", type=str, nargs="*", default=None, help="Optional ordered conditions list.")
    parser.add_argument("--observers", type=str, nargs="*", default=None, help="Optional observer filter.")
    parser.add_argument("--limit", type=int, default=0, help="Optional limit on unique task_ids (0 = all).")
    parser.add_argument("--out-dir", type=Path, required=True, help="Output directory for leakage_summary.json and .md.")
    args = parser.parse_args()

    report = evaluate_leakage(
        result_dirs=args.result_dirs,
        observer_dir=args.observer_dir,
        conditions=args.conditions,
        observers=args.observers,
        tasks_path=args.tasks,
        limit=args.limit,
    )
    args.out_dir.mkdir(parents=True, exist_ok=True)
    json_path = args.out_dir / "leakage_summary.json"
    md_path = args.out_dir / "leakage_report.md"
    json_path.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    md_path.write_text(format_leakage_report_markdown(report), encoding="utf-8")
    print(f"Leakage report written to {json_path} and {md_path} (invalid={report['invalid_predictions_count']})")


if __name__ == "__main__":
    main()
