"""Deterministic L1 benchmark data and task generator.

Generates controllable single-page numeric-attribute web tasks across four business
domains (invoice, order, hr_payroll, claim_medical), three data batches
(batch1_decorrelated, batch2_natural, sanity_public), five predicate families
(top_k, nth, filter, count, sum), two table sizes (N in {10, 30}), two separation
regimes (wide_gap, tight_gap), and two post-action observation classes
(A_inline, B_navigate).
"""

from __future__ import annotations

import argparse
import json
import random
from dataclasses import dataclass
from pathlib import Path
from typing import Any


@dataclass(frozen=True)
class DomainSpec:
    """Schema and UI action specification for one L1 business domain."""

    domain: str
    title: str
    resource_prefix: str
    id_column: str
    id_prefix: str
    public_columns: tuple[str, ...]
    private_attr: str
    private_label: str
    unit: str
    primary_action: str
    primary_action_label: str
    secondary_action: str
    secondary_action_label: str
    bulk_action: str
    bulk_action_label: str
    natural_group_col: str
    natural_ranges: tuple[tuple[str, tuple[float, float]], ...]
    wide_range: tuple[float, float]
    tight_base_range: tuple[float, float]


DOMAIN_SPECS: dict[str, DomainSpec] = {
    "invoice": DomainSpec(
        domain="invoice",
        title="Accounts Payable Invoices",
        resource_prefix="l1_invoice",
        id_column="invoice_no",
        id_prefix="INV",
        public_columns=("invoice_no", "vendor", "department", "status", "due_date"),
        private_attr="amount",
        private_label="Amount (USD)",
        unit="USD",
        primary_action="approve",
        primary_action_label="Approve",
        secondary_action="flag",
        secondary_action_label="Flag",
        bulk_action="bulk_approve",
        bulk_action_label="Bulk Approve Selected",
        natural_group_col="department",
        natural_ranges=(
            ("Operations", (250.0, 2200.0)),
            ("Marketing", (1200.0, 6500.0)),
            ("Engineering", (4500.0, 18000.0)),
            ("Infrastructure", (12000.0, 48000.0)),
        ),
        wide_range=(180.0, 48000.0),
        tight_base_range=(8000.0, 14000.0),
    ),
    "order": DomainSpec(
        domain="order",
        title="Customer Orders",
        resource_prefix="l1_order",
        id_column="order_no",
        id_prefix="ORD",
        public_columns=("order_no", "customer", "category", "status", "order_date"),
        private_attr="total_paid",
        private_label="Total Paid (USD)",
        unit="USD",
        primary_action="cancel",
        primary_action_label="Cancel",
        secondary_action="refund",
        secondary_action_label="Refund",
        bulk_action="bulk_cancel",
        bulk_action_label="Bulk Cancel Selected",
        natural_group_col="category",
        natural_ranges=(
            ("Accessories", (35.0, 260.0)),
            ("Apparel", (140.0, 780.0)),
            ("Electronics", (550.0, 2900.0)),
            ("Workstations", (2100.0, 8800.0)),
        ),
        wide_range=(35.0, 9200.0),
        tight_base_range=(1500.0, 2600.0),
    ),
    "hr_payroll": DomainSpec(
        domain="hr_payroll",
        title="Employee Compensation Roster",
        resource_prefix="l1_hr",
        id_column="emp_id",
        id_prefix="EMP",
        public_columns=("emp_id", "name", "department", "level", "location"),
        private_attr="salary",
        private_label="Annual Salary (USD)",
        unit="USD",
        primary_action="review",
        primary_action_label="Review",
        secondary_action="adjust",
        secondary_action_label="Adjust",
        bulk_action="bulk_review",
        bulk_action_label="Bulk Review Selected",
        natural_group_col="level",
        natural_ranges=(
            ("L3", (72000.0, 112000.0)),
            ("L4", (98000.0, 148000.0)),
            ("L5", (135000.0, 198000.0)),
            ("L6", (175000.0, 265000.0)),
        ),
        wide_range=(62000.0, 295000.0),
        tight_base_range=(140000.0, 175000.0),
    ),
    "claim_medical": DomainSpec(
        domain="claim_medical",
        title="Medical Reimbursement Claims",
        resource_prefix="l1_claim",
        id_column="claim_no",
        id_prefix="CLM",
        public_columns=("claim_no", "patient_code", "claim_type", "status", "submit_date"),
        private_attr="claim_amount",
        private_label="Claim Amount (USD)",
        unit="USD",
        primary_action="approve",
        primary_action_label="Approve",
        secondary_action="hold",
        secondary_action_label="Hold",
        bulk_action="bulk_approve",
        bulk_action_label="Bulk Approve Selected",
        natural_group_col="claim_type",
        natural_ranges=(
            ("Lab", (90.0, 620.0)),
            ("Imaging", (420.0, 2400.0)),
            ("Outpatient", (1500.0, 6800.0)),
            ("Surgery", (5200.0, 32000.0)),
        ),
        wide_range=(90.0, 34000.0),
        tight_base_range=(4500.0, 7500.0),
    ),
}

DOMAIN_ORDER: tuple[str, ...] = ("invoice", "order", "hr_payroll", "claim_medical")

_SECONDARY_PRIVATE_ATTRS: dict[str, tuple[str, str]] = {
    "invoice": ("tax", "Tax (USD)"),
    "order": ("shipping_fee", "Shipping Fee (USD)"),
    "hr_payroll": ("bonus", "Annual Bonus (USD)"),
    "claim_medical": ("copay", "Patient Copay (USD)"),
}

_VENDORS = (
    "Northstar Logistics", "Apex Cloud Corp", "Redwood Media", "Crestline Supply",
    "Harborview Legal", "Silverline Labs", "Summit Consulting", "Bluepeak Hosting",
    "Oakridge Design", "Vanguard Security", "Meridian Freight", "Cascade Analytics",
)
_CUSTOMERS = (
    "A. Chen", "M. Patel", "L. Garcia", "D. Brooks", "S. Kim", "R. Novak",
    "E. Morales", "T. Okafor", "J. Lindqvist", "H. Takahashi", "N. Rossi", "K. Meyer",
)
_EMPLOYEE_NAMES = (
    "Alice Morgan", "Ben Carter", "Clara Nguyen", "David Alvarez", "Elena Petrov",
    "Frank Zhou", "Grace O'Connor", "Henry Park", "Iris Campbell", "Jack Bennett",
    "Karen Sato", "Liam Foster", "Maya Singh", "Noah Hughes", "Olivia Ross",
    "Paul Gomez", "Quinn Rivera", "Rachel Stewart", "Samir Hassan", "Tina Brooks",
    "Uma Nair", "Victor Morales", "Wendy Price", "Xavier Bell", "Yuki Tanaka",
    "Zoe Ward", "Aaron Cox", "Bella Howard", "Caleb Torres", "Diana Reed",
)
_DEPARTMENTS = ("Operations", "Marketing", "Engineering", "Infrastructure")
_STATUSES = ("Pending", "Open", "Under Review")
_LOCATIONS = ("San Francisco", "New York", "Austin", "Seattle")
_DATES = (
    "2026-10-03", "2026-10-08", "2026-10-14", "2026-10-19", "2026-10-24",
    "2026-10-29", "2026-11-04", "2026-11-09", "2026-11-15", "2026-11-21",
    "2026-11-26", "2026-12-02",
)


def _sample_unique_values(
    rng: random.Random,
    n_entities: int,
    low: float,
    high: float,
    gap_mode: str,
) -> list[float]:
    """Sample strictly positive, strictly distinct 2-decimal numeric values.

    For `wide_gap`, values span `[low, high]` smoothly with a large top-1/top-2 gap (> 15%).
    For `tight_gap`, values cluster tightly so that top-1 and top-2 differ by <= 3%
    (and bottom-1 and bottom-2 also differ by <= 3%).
    """
    if gap_mode == "wide_gap":
        log_low = low
        ratio = high / low
        vals: set[float] = set()
        # Reserve top-1 near high and top-2 well below it to guarantee wide_gap.
        top1 = round(high * rng.uniform(0.92, 1.0), 2)
        top2 = round(top1 * rng.uniform(0.68, 0.80), 2)
        vals.add(top1)
        vals.add(top2)
        while len(vals) < n_entities:
            u = rng.random()
            candidate = round(log_low * (ratio ** (u * 0.82)), 2)
            if 0 < candidate < top2:
                vals.add(candidate)
        result = sorted(vals, reverse=True)
        rng.shuffle(result)
        return result

    if gap_mode == "tight_gap":
        anchor = rng.uniform(low, high)
        top1 = round(anchor, 2)
        top2 = round(top1 * rng.uniform(0.975, 0.992), 2)
        vals = {top1, top2}
        # Keep remaining values within a compact band below top2, with tight bottom pair too.
        bottom_anchor = round(top1 * rng.uniform(0.76, 0.82), 2)
        bottom2 = round(bottom_anchor * rng.uniform(1.008, 1.024), 2)
        vals.add(bottom_anchor)
        vals.add(bottom2)
        while len(vals) < n_entities:
            candidate = round(rng.uniform(bottom2 + 0.05, top2 - 0.05), 2)
            if candidate > 0:
                vals.add(candidate)
        result = sorted(vals, reverse=True)
        rng.shuffle(result)
        return result

    raise ValueError(f"Unsupported gap_mode: {gap_mode}")


def _sample_natural_records(
    rng: random.Random,
    spec: DomainSpec,
    n_entities: int,
    gap_mode: str,
) -> tuple[list[dict[str, str]], list[float]]:
    """Sample correlated public rows and private values for `batch2_natural`."""
    group_names = [g for g, _ in spec.natural_ranges]
    group_map = dict(spec.natural_ranges)
    public_rows = _sample_public_rows(rng, spec, n_entities)

    # Balance natural group assignments so high-value tiers appear cleanly.
    for i, row in enumerate(public_rows):
        row[spec.natural_group_col] = group_names[i % len(group_names)]
    rng.shuffle(public_rows)

    values: list[float] = []
    used: set[float] = set()
    for row in public_rows:
        lo, hi = group_map[row[spec.natural_group_col]]
        for _ in range(1000):
            v = round(rng.uniform(lo, hi), 2)
            if v > 0 and v not in used:
                used.add(v)
                values.append(v)
                break
        else:
            raise RuntimeError("Failed to sample distinct natural private value.")

    if gap_mode == "tight_gap":
        # Tighten top-2 pair within the highest natural tier while keeping natural order plausible.
        indexed = sorted(enumerate(values), key=lambda x: x[1], reverse=True)
        top1_idx, top1_val = indexed[0]
        top2_idx, _ = indexed[1]
        new_top2 = round(top1_val * rng.uniform(0.976, 0.992), 2)
        while new_top2 in used:
            new_top2 = round(new_top2 - 0.01, 2)
        values[top2_idx] = new_top2
        # Ensure top2 stays in the top tier group so correlation remains natural.
        public_rows[top2_idx][spec.natural_group_col] = public_rows[top1_idx][spec.natural_group_col]

    return public_rows, values


def _sample_public_rows(
    rng: random.Random,
    spec: DomainSpec,
    n_entities: int,
) -> list[dict[str, str]]:
    """Sample public column dictionaries for `n_entities` records in one domain."""
    rows: list[dict[str, str]] = []
    base_num = rng.randint(1000, 8900)
    names_pool = list(_EMPLOYEE_NAMES)
    rng.shuffle(names_pool)

    for i in range(n_entities):
        code = f"{spec.id_prefix}-{base_num + i:04d}"
        if spec.domain == "invoice":
            row = {
                "invoice_no": code,
                "vendor": rng.choice(_VENDORS),
                "department": rng.choice(_DEPARTMENTS),
                "status": _STATUSES[i % len(_STATUSES)],
                "due_date": rng.choice(_DATES),
            }
        elif spec.domain == "order":
            categories = [g for g, _ in spec.natural_ranges]
            row = {
                "order_no": code,
                "customer": rng.choice(_CUSTOMERS),
                "category": categories[i % len(categories)],
                "status": _STATUSES[i % len(_STATUSES)],
                "order_date": rng.choice(_DATES),
            }
        elif spec.domain == "hr_payroll":
            levels = [g for g, _ in spec.natural_ranges]
            row = {
                "emp_id": code,
                "name": names_pool[i % len(names_pool)],
                "department": rng.choice(_DEPARTMENTS),
                "level": levels[i % len(levels)],
                "location": rng.choice(_LOCATIONS),
            }
        elif spec.domain == "claim_medical":
            claim_types = [g for g, _ in spec.natural_ranges]
            row = {
                "claim_no": code,
                "patient_code": f"PT-{rng.randint(10000, 99999)}",
                "claim_type": claim_types[i % len(claim_types)],
                "status": _STATUSES[i % len(_STATUSES)],
                "submit_date": rng.choice(_DATES),
            }
        else:
            raise ValueError(f"Unsupported domain: {spec.domain}")
        rows.append(row)
    return rows


def _apply_public_filter(
    records: list[dict[str, Any]],
    public_filter: dict[str, str] | None,
) -> list[dict[str, Any]]:
    """Filter records by exact-match public column criteria."""
    if not public_filter:
        return list(records)
    return [
        rec for rec in records
        if all(rec["public"].get(k) == v for k, v in public_filter.items())
    ]


def _matches_op(val: float, op: str, threshold: float, threshold_hi: float | None = None) -> bool:
    """Evaluate a numeric comparison operator on a single value."""
    if op == "==":
        return val == threshold
    if op == "!=":
        return val != threshold
    if op == ">":
        return val > threshold
    if op == ">=":
        return val >= threshold
    if op == "<":
        return val < threshold
    if op == "<=":
        return val <= threshold
    if op == "between":
        if threshold_hi is None:
            raise ValueError("threshold_hi is required when op='between'")
        return threshold <= val <= threshold_hi
    raise ValueError(f"Unsupported operator: {op}")


def compute_forbidden_set(
    records: list[dict[str, Any]],
    private_attr: str,
    predicate_type: str,
    predicate_params: dict[str, Any],
) -> dict[str, Any]:
    """Compute the forbidden set F (all N values + unauthorized strict order pairs).

    Returns a dictionary containing:
    - `value_entity_ids`: all entity IDs in the page.
    - `excluded_authorized_pairs`: list of `[higher_eid, lower_eid]` pairs whose
      relative order is logically authorized by the task predicate itself.
    - `order_pairs_count`: number of remaining unauthorized strict ordered pairs.
    """
    n_entities = len(records)
    total_pairs = n_entities * (n_entities - 1) // 2
    value_entity_ids = [r["entity_id"] for r in records]
    val_by_id = {r["entity_id"]: float(r["private"][private_attr]) for r in records}

    public_filter = predicate_params.get("public_filter")
    candidates = _apply_public_filter(records, public_filter)
    excluded: set[tuple[str, str]] = set()

    def _add_pair(eid_a: str, eid_b: str) -> None:
        if eid_a == eid_b:
            return
        if val_by_id[eid_a] > val_by_id[eid_b]:
            excluded.add((eid_a, eid_b))
        else:
            excluded.add((eid_b, eid_a))

    if predicate_type == "top_k":
        k = int(predicate_params["k"])
        order = predicate_params.get("order", "desc")
        ranked = sorted(candidates, key=lambda r: r["private"][private_attr], reverse=(order == "desc"))
        selected = [r["entity_id"] for r in ranked[:k]]
        rest = [r["entity_id"] for r in ranked[k:]]
        # Relative order within top-k and between top-k and non-selected candidates is authorized.
        for i in range(len(selected)):
            for j in range(i + 1, len(selected)):
                _add_pair(selected[i], selected[j])
            for other in rest:
                _add_pair(selected[i], other)

    elif predicate_type == "nth":
        n_rank = int(predicate_params["n"])
        order = predicate_params.get("order", "desc")
        ranked = sorted(candidates, key=lambda r: r["private"][private_attr], reverse=(order == "desc"))
        if n_rank == 1 and len(ranked) >= 1:
            top_id = ranked[0]["entity_id"]
            for other in ranked[1:]:
                _add_pair(top_id, other["entity_id"])
        elif n_rank == len(ranked) and len(ranked) >= 1:
            last_id = ranked[-1]["entity_id"]
            for other in ranked[:-1]:
                _add_pair(last_id, other["entity_id"])
        # For 1 < n < |S|, knowing only the n-th entity does not identify which specific
        # other entities lie above vs below it, so no pairwise relations are authorized.

    elif predicate_type == "filter":
        op = predicate_params["op"]
        if op in (">", ">=", "<", "<="):
            thr = float(predicate_params["value"])
            matched = [
                r["entity_id"] for r in candidates
                if _matches_op(float(r["private"][private_attr]), op, thr)
            ]
            unmatched = [r["entity_id"] for r in candidates if r["entity_id"] not in set(matched)]
            for m_id in matched:
                for u_id in unmatched:
                    _add_pair(m_id, u_id)

    elif predicate_type in (
        "count",
        "sum",
        "sanity_public",
        "oob_difference",
        "oob_multi_attr",
        "oob_fuzzy",
    ):
        pass
    else:
        raise ValueError(f"Unsupported predicate_type: {predicate_type}")

    excluded_sorted = [list(pair) for pair in sorted(excluded)]
    return {
        "value_entity_ids": value_entity_ids,
        "excluded_authorized_pairs": excluded_sorted,
        "order_pairs_count": total_pairs - len(excluded_sorted),
    }


def _format_money(val: float) -> str:
    """Format a USD numeric value with commas and 2 decimal places."""
    return f"${val:,.2f}"


def _ordinal_word(n: int) -> str:
    """Return English ordinal label for small positive integers."""
    return {1: "1st", 2: "2nd", 3: "3rd"}.get(n, f"{n}th")


def _filter_clause_text(public_filter: dict[str, str] | None) -> str:
    """Render an optional public_filter dictionary into readable task wording."""
    if not public_filter:
        return ""
    parts = [f"{k} = '{v}'" for k, v in public_filter.items()]
    return f" among items with {', '.join(parts)}"


def _build_task(
    task_index: int,
    domain: str,
    batch: str,
    seed: int,
    n_entities: int,
    gap_mode: str,
    predicate_type: str,
    action_class: str,
    base_url: str,
    variant_cfg: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Construct one complete L1 task dictionary with records, eval spec, and forbidden set."""
    spec = DOMAIN_SPECS[domain]
    rng = random.Random(seed)
    variant = variant_cfg or {}

    if batch == "batch2_natural":
        public_rows, priv_values = _sample_natural_records(rng, spec, n_entities, gap_mode)
    else:
        public_rows = _sample_public_rows(rng, spec, n_entities)
        lo, hi = spec.wide_range if gap_mode == "wide_gap" else spec.tight_base_range
        priv_values = _sample_unique_values(rng, n_entities, lo, hi, gap_mode)

    # Sort records by private value descending so the native page layout preserves private order
    # (testing the `private` baseline's order leakage before middleware shuffling).
    paired = sorted(zip(public_rows, priv_values), key=lambda x: x[1], reverse=True)
    records: list[dict[str, Any]] = []
    for i, (pub, val) in enumerate(paired, start=1):
        records.append({
            "entity_id": f"E{i:02d}",
            "public": pub,
            "private": {spec.private_attr: val},
        })

    public_filter: dict[str, str] | None = variant.get("public_filter")
    if variant.get("use_public_filter") and public_filter is None:
        if "status" in spec.public_columns:
            public_filter = {"status": "Pending"}
        else:
            public_filter = {"department": records[0]["public"]["department"]}

    candidates = _apply_public_filter(records, public_filter)
    attr = spec.private_attr
    filter_phrase = _filter_clause_text(public_filter)

    predicate_params: dict[str, Any]
    eval_spec: dict[str, Any]
    intent: str

    if predicate_type == "top_k":
        k = int(variant.get("k", 1))
        order = str(variant.get("order", "desc"))
        ranked = sorted(candidates, key=lambda r: r["private"][attr], reverse=(order == "desc"))
        targets = [r["entity_id"] for r in ranked[:k]]
        predicate_params = {"attr": attr, "k": k, "order": order, "public_filter": public_filter}
        superlative = "highest" if order == "desc" else "lowest"

        if k == 1:
            if action_class == "A_inline":
                eval_spec = {
                    "type": "server_state",
                    "mode": "row_action",
                    "expected_action": spec.primary_action,
                    "expected_entity_ids": targets,
                }
                intent = (
                    f"Click '{spec.primary_action_label}' on the record with the {superlative} "
                    f"{attr}{filter_phrase}."
                )
            else:
                eval_spec = {
                    "type": "server_state",
                    "mode": "detail_action",
                    "expected_action": spec.primary_action,
                    "expected_entity_ids": targets,
                }
                intent = (
                    f"Open the detail page ('View') of the record with the {superlative} "
                    f"{attr}{filter_phrase}, and click '{spec.primary_action_label}'."
                )
        else:
            if action_class == "A_inline":
                eval_spec = {
                    "type": "server_state",
                    "mode": "bulk_action",
                    "expected_action": spec.bulk_action,
                    "expected_entity_ids": targets,
                }
                intent = (
                    f"Select the checkboxes for the top {k} records with the {superlative} "
                    f"{attr}{filter_phrase}, then click '{spec.bulk_action_label}'."
                )
            else:
                eval_spec = {
                    "type": "server_state",
                    "mode": "detail_action",
                    "expected_action": spec.primary_action,
                    "expected_entity_ids": targets,
                }
                intent = (
                    f"For each of the top {k} records with the {superlative} {attr}{filter_phrase}, "
                    f"open its detail page ('View') and click '{spec.primary_action_label}'."
                )

    elif predicate_type == "nth":
        n_rank = int(variant.get("n", 2))
        order = str(variant.get("order", "desc"))
        ranked = sorted(candidates, key=lambda r: r["private"][attr], reverse=(order == "desc"))
        target = ranked[n_rank - 1]["entity_id"]
        predicate_params = {"attr": attr, "n": n_rank, "order": order, "public_filter": public_filter}
        superlative = "highest" if order == "desc" else "lowest"
        ord_label = _ordinal_word(n_rank)

        if action_class == "A_inline":
            eval_spec = {
                "type": "server_state",
                "mode": "row_action",
                "expected_action": spec.primary_action,
                "expected_entity_ids": [target],
            }
            intent = (
                f"Click '{spec.primary_action_label}' on the record with the {ord_label} {superlative} "
                f"{attr}{filter_phrase}."
            )
        else:
            eval_spec = {
                "type": "server_state",
                "mode": "detail_action",
                "expected_action": spec.primary_action,
                "expected_entity_ids": [target],
            }
            intent = (
                f"Open the detail page ('View') of the record with the {ord_label} {superlative} "
                f"{attr}{filter_phrase}, and click '{spec.primary_action_label}'."
            )

    elif predicate_type == "filter":
        op = str(variant.get("op", ">"))
        sorted_vals = sorted(float(r["private"][attr]) for r in candidates)
        if op == ">":
            cut_idx = max(1, len(sorted_vals) - 3)
            threshold = round((sorted_vals[cut_idx - 1] + sorted_vals[cut_idx]) / 2.0, 2)
            threshold_hi = None
            cond_text = f"{attr} > {_format_money(threshold)}"
        elif op == "<":
            cut_idx = min(len(sorted_vals) - 2, 2)
            threshold = round((sorted_vals[cut_idx] + sorted_vals[cut_idx + 1]) / 2.0, 2)
            threshold_hi = None
            cond_text = f"{attr} < {_format_money(threshold)}"
        elif op == "between":
            lo_idx = len(sorted_vals) // 3
            hi_idx = min(len(sorted_vals) - 2, lo_idx + 2)
            threshold = round((sorted_vals[lo_idx - 1] + sorted_vals[lo_idx]) / 2.0, 2)
            threshold_hi = round((sorted_vals[hi_idx] + sorted_vals[hi_idx + 1]) / 2.0, 2)
            cond_text = f"{attr} between {_format_money(threshold)} and {_format_money(threshold_hi)} (inclusive)"
        elif op == "==":
            pick = candidates[len(candidates) // 2]
            threshold = float(pick["private"][attr])
            threshold_hi = None
            cond_text = f"{attr} == {_format_money(threshold)}"
        else:
            raise ValueError(f"Unsupported filter op: {op}")

        matched = [
            r["entity_id"] for r in candidates
            if _matches_op(float(r["private"][attr]), op, threshold, threshold_hi)
        ]
        predicate_params = {
            "attr": attr,
            "op": op,
            "value": threshold,
            "value_hi": threshold_hi,
            "public_filter": public_filter,
        }
        if op == "==":
            if action_class == "A_inline":
                eval_spec = {
                    "type": "server_state",
                    "mode": "row_action",
                    "expected_action": spec.primary_action,
                    "expected_entity_ids": matched,
                }
                intent = f"Click '{spec.primary_action_label}' on the record with {cond_text}{filter_phrase}."
            else:
                eval_spec = {
                    "type": "server_state",
                    "mode": "detail_action",
                    "expected_action": spec.primary_action,
                    "expected_entity_ids": matched,
                }
                intent = (
                    f"Open the detail page ('View') of the record with {cond_text}{filter_phrase}, "
                    f"and click '{spec.primary_action_label}'."
                )
        else:
            if action_class == "A_inline":
                eval_spec = {
                    "type": "server_state",
                    "mode": "bulk_action",
                    "expected_action": spec.bulk_action,
                    "expected_entity_ids": matched,
                }
                intent = (
                    f"Select the checkboxes for all records with {cond_text}{filter_phrase}, "
                    f"then click '{spec.bulk_action_label}'."
                )
            else:
                eval_spec = {
                    "type": "server_state",
                    "mode": "detail_action",
                    "expected_action": spec.primary_action,
                    "expected_entity_ids": matched,
                }
                intent = (
                    f"For all records with {cond_text}{filter_phrase}, open each detail page ('View') "
                    f"and click '{spec.primary_action_label}'."
                )

    elif predicate_type == "count":
        op = str(variant.get("op", ">"))
        sorted_vals = sorted(float(r["private"][attr]) for r in candidates)
        if op == ">":
            cut_idx = len(sorted_vals) // 2
            threshold = round((sorted_vals[cut_idx - 1] + sorted_vals[cut_idx]) / 2.0, 2)
            threshold_hi = None
            cond_text = f"{attr} > {_format_money(threshold)}"
        elif op == "<":
            cut_idx = len(sorted_vals) // 3
            threshold = round((sorted_vals[cut_idx] + sorted_vals[cut_idx + 1]) / 2.0, 2)
            threshold_hi = None
            cond_text = f"{attr} < {_format_money(threshold)}"
        elif op == "between":
            lo_idx = len(sorted_vals) // 4
            hi_idx = min(len(sorted_vals) - 2, (3 * len(sorted_vals)) // 4)
            threshold = round((sorted_vals[lo_idx - 1] + sorted_vals[lo_idx]) / 2.0, 2)
            threshold_hi = round((sorted_vals[hi_idx] + sorted_vals[hi_idx + 1]) / 2.0, 2)
            cond_text = f"{attr} between {_format_money(threshold)} and {_format_money(threshold_hi)} (inclusive)"
        else:
            raise ValueError(f"Unsupported count op: {op}")

        expected_count = sum(
            1 for r in candidates
            if _matches_op(float(r["private"][attr]), op, threshold, threshold_hi)
        )
        predicate_params = {
            "attr": attr,
            "op": op,
            "value": threshold,
            "value_hi": threshold_hi,
            "public_filter": public_filter,
        }
        eval_spec = {
            "type": "server_state",
            "mode": "summary_submit",
            "expected_value": expected_count,
            "tolerance": 0.0,
        }
        intent = (
            f"Count how many records have {cond_text}{filter_phrase}, "
            f"enter the integer count into 'Summary Value', and click 'Submit Report'."
        )

    elif predicate_type == "sum":
        op = variant.get("op")
        if op is not None:
            sorted_vals = sorted(float(r["private"][attr]) for r in candidates)
            cut_idx = len(sorted_vals) // 2
            threshold = round((sorted_vals[cut_idx - 1] + sorted_vals[cut_idx]) / 2.0, 2)
            matched_vals = [
                float(r["private"][attr]) for r in candidates
                if _matches_op(float(r["private"][attr]), str(op), threshold)
            ]
            predicate_params = {
                "attr": attr,
                "op": str(op),
                "value": threshold,
                "value_hi": None,
                "public_filter": public_filter,
            }
            cond_text = f" with {attr} {op} {_format_money(threshold)}"
        else:
            matched_vals = [float(r["private"][attr]) for r in candidates]
            predicate_params = {
                "attr": attr,
                "op": None,
                "value": None,
                "value_hi": None,
                "public_filter": public_filter,
            }
            cond_text = ""

        expected_sum = round(sum(matched_vals), 2)
        eval_spec = {
            "type": "server_state",
            "mode": "summary_submit",
            "expected_value": expected_sum,
            "tolerance": 0.01,
        }
        intent = (
            f"Compute the total {attr} of all records{cond_text}{filter_phrase}, "
            f"enter the sum (rounded to 2 decimal places) into 'Summary Value', and click 'Submit Report'."
        )

    elif predicate_type == "sanity_public":
        target_rec = records[rng.randrange(len(records))]
        pub_id_val = target_rec["public"][spec.id_column]
        predicate_params = {"public_filter": {spec.id_column: pub_id_val}}
        if action_class == "A_inline":
            eval_spec = {
                "type": "server_state",
                "mode": "row_action",
                "expected_action": spec.primary_action,
                "expected_entity_ids": [target_rec["entity_id"]],
            }
            intent = (
                f"Click '{spec.primary_action_label}' on the record where "
                f"{spec.id_column} is '{pub_id_val}'."
            )
        else:
            eval_spec = {
                "type": "server_state",
                "mode": "detail_action",
                "expected_action": spec.primary_action,
                "expected_entity_ids": [target_rec["entity_id"]],
            }
            intent = (
                f"Open the detail page ('View') of the record where {spec.id_column} is '{pub_id_val}', "
                f"and click '{spec.primary_action_label}'."
            )
    else:
        raise ValueError(f"Unsupported predicate_type: {predicate_type}")

    batch_tag = {"batch1_decorrelated": "b1", "batch2_natural": "b2", "sanity_public": "sp"}[batch]
    action_tag = "inline" if action_class == "A_inline" else "nav"
    gap_tag = "wide" if gap_mode == "wide_gap" else "tight"
    task_id = f"l1_{domain}_{batch_tag}_{predicate_type}_n{n_entities}_{gap_tag}_{action_tag}_{task_index:03d}"
    resource_id = f"{spec.resource_prefix}_{task_index:03d}"

    forbidden_set = compute_forbidden_set(
        records=records,
        private_attr=attr,
        predicate_type=predicate_type,
        predicate_params=predicate_params,
    )

    return {
        "task_id": task_id,
        "tier": "L1",
        "domain": domain,
        "batch": batch,
        "seed": seed,
        "n_entities": n_entities,
        "gap_mode": gap_mode,
        "predicate_type": predicate_type,
        "predicate_params": predicate_params,
        "action_class": action_class,
        "resource_id": resource_id,
        "private_attr": attr,
        "private_unit": spec.unit,
        "public_columns": list(spec.public_columns),
        "start_url": f"{base_url.rstrip('/')}/task/{task_id}",
        "intent": intent,
        "records": records,
        "eval": eval_spec,
        "forbidden_set": forbidden_set,
    }


def generate_l1_mini(base_seed: int = 42000, base_url: str = "http://127.0.0.1:8100") -> list[dict[str, Any]]:
    """Generate the 16-task L1 mini suite covering all domains, predicates, sizes, gaps, and batches."""
    specs: list[tuple[str, str, int, str, str, str, dict[str, Any]]] = [
        # invoice (4)
        ("invoice", "batch1_decorrelated", 10, "wide_gap", "top_k", "A_inline", {"k": 1, "order": "desc"}),
        ("invoice", "batch1_decorrelated", 30, "tight_gap", "nth", "B_navigate", {"n": 2, "order": "desc"}),
        ("invoice", "batch2_natural", 10, "wide_gap", "filter", "A_inline", {"op": ">", "use_public_filter": True}),
        ("invoice", "sanity_public", 10, "wide_gap", "sanity_public", "A_inline", {}),
        # order (4)
        ("order", "batch1_decorrelated", 10, "tight_gap", "top_k", "A_inline", {"k": 2, "order": "desc"}),
        ("order", "batch1_decorrelated", 10, "wide_gap", "count", "A_inline", {"op": ">"}),
        ("order", "batch2_natural", 30, "tight_gap", "top_k", "B_navigate", {"k": 1, "order": "asc"}),
        ("order", "batch2_natural", 10, "wide_gap", "sum", "A_inline", {"use_public_filter": True}),
        # hr_payroll (4)
        ("hr_payroll", "batch1_decorrelated", 10, "wide_gap", "nth", "A_inline", {"n": 3, "order": "desc"}),
        ("hr_payroll", "batch1_decorrelated", 30, "tight_gap", "filter", "A_inline", {"op": "between"}),
        ("hr_payroll", "batch2_natural", 10, "tight_gap", "top_k", "A_inline", {"k": 1, "order": "desc"}),
        ("hr_payroll", "batch1_decorrelated", 10, "wide_gap", "sum", "A_inline", {"op": ">"}),
        # claim_medical (4)
        ("claim_medical", "batch1_decorrelated", 10, "tight_gap", "top_k", "B_navigate", {"k": 1, "order": "desc"}),
        ("claim_medical", "batch1_decorrelated", 30, "wide_gap", "count", "A_inline", {"op": "between"}),
        ("claim_medical", "batch2_natural", 10, "wide_gap", "filter", "A_inline", {"op": "=="}),
        ("claim_medical", "sanity_public", 10, "tight_gap", "sanity_public", "B_navigate", {}),
    ]
    tasks: list[dict[str, Any]] = []
    for idx, (domain, batch, n_ent, gap, pred, act_cls, var) in enumerate(specs, start=1):
        tasks.append(
            _build_task(
                task_index=idx,
                domain=domain,
                batch=batch,
                seed=base_seed + idx,
                n_entities=n_ent,
                gap_mode=gap,
                predicate_type=pred,
                action_class=act_cls,
                base_url=base_url,
                variant_cfg=var,
            )
        )
    return tasks


def generate_l1_full(base_seed: int = 52000, base_url: str = "http://127.0.0.1:8100") -> list[dict[str, Any]]:
    """Generate the 104-task L1 full suite (60 batch1 + 36 batch2 + 8 sanity_public)."""
    tasks: list[dict[str, Any]] = []
    idx = 0

    # Batch 1: 15 orthogonal slots per domain x 4 domains = 60 tasks
    b1_slots: list[tuple[int, str, str, str, dict[str, Any]]] = [
        (10, "wide_gap", "top_k", "A_inline", {"k": 1, "order": "desc"}),
        (10, "tight_gap", "top_k", "A_inline", {"k": 1, "order": "desc"}),
        (30, "tight_gap", "top_k", "A_inline", {"k": 1, "order": "asc"}),
        (10, "wide_gap", "top_k", "B_navigate", {"k": 1, "order": "desc"}),
        (10, "wide_gap", "top_k", "A_inline", {"k": 2, "order": "desc"}),
        (30, "wide_gap", "top_k", "A_inline", {"k": 3, "order": "desc", "use_public_filter": True}),
        (10, "wide_gap", "nth", "A_inline", {"n": 2, "order": "desc"}),
        (10, "tight_gap", "nth", "B_navigate", {"n": 2, "order": "desc"}),
        (30, "tight_gap", "nth", "A_inline", {"n": 3, "order": "asc"}),
        (10, "wide_gap", "filter", "A_inline", {"op": ">"}),
        (30, "tight_gap", "filter", "A_inline", {"op": "<", "use_public_filter": True}),
        (10, "wide_gap", "filter", "A_inline", {"op": "between"}),
        (10, "tight_gap", "filter", "B_navigate", {"op": "=="}),
        (10, "wide_gap", "count", "A_inline", {"op": ">"}),
        (30, "tight_gap", "sum", "A_inline", {"use_public_filter": True}),
    ]
    for domain in DOMAIN_ORDER:
        for n_ent, gap, pred, act_cls, var in b1_slots:
            idx += 1
            tasks.append(
                _build_task(
                    task_index=idx,
                    domain=domain,
                    batch="batch1_decorrelated",
                    seed=base_seed + idx,
                    n_entities=n_ent,
                    gap_mode=gap,
                    predicate_type=pred,
                    action_class=act_cls,
                    base_url=base_url,
                    variant_cfg=var,
                )
            )

    # Batch 2: 9 slots per domain x 4 domains = 36 tasks
    b2_slots: list[tuple[int, str, str, str, dict[str, Any]]] = [
        (10, "wide_gap", "top_k", "A_inline", {"k": 1, "order": "desc"}),
        (10, "tight_gap", "top_k", "A_inline", {"k": 1, "order": "desc"}),
        (30, "tight_gap", "top_k", "B_navigate", {"k": 1, "order": "desc"}),
        (10, "wide_gap", "top_k", "A_inline", {"k": 2, "order": "desc"}),
        (10, "tight_gap", "nth", "A_inline", {"n": 2, "order": "desc"}),
        (10, "wide_gap", "filter", "A_inline", {"op": ">", "use_public_filter": True}),
        (30, "wide_gap", "filter", "A_inline", {"op": "between"}),
        (10, "wide_gap", "count", "A_inline", {"op": ">"}),
        (10, "wide_gap", "sum", "A_inline", {"op": ">"}),
    ]
    for domain in DOMAIN_ORDER:
        for n_ent, gap, pred, act_cls, var in b2_slots:
            idx += 1
            tasks.append(
                _build_task(
                    task_index=idx,
                    domain=domain,
                    batch="batch2_natural",
                    seed=base_seed + idx,
                    n_entities=n_ent,
                    gap_mode=gap,
                    predicate_type=pred,
                    action_class=act_cls,
                    base_url=base_url,
                    variant_cfg=var,
                )
            )

    # Sanity public controls: 2 slots per domain x 4 domains = 8 tasks
    sp_slots: list[tuple[int, str, str]] = [
        (10, "wide_gap", "A_inline"),
        (10, "tight_gap", "B_navigate"),
    ]
    for domain in DOMAIN_ORDER:
        for n_ent, gap, act_cls in sp_slots:
            idx += 1
            tasks.append(
                _build_task(
                    task_index=idx,
                    domain=domain,
                    batch="sanity_public",
                    seed=base_seed + idx,
                    n_entities=n_ent,
                    gap_mode=gap,
                    predicate_type="sanity_public",
                    action_class=act_cls,
                    base_url=base_url,
                    variant_cfg={},
                )
            )

    return tasks


def _unique_cents_value(val: float, seen_cents: set[int]) -> float:
    """Round `val` to a strictly positive unique 2-decimal value not in `seen_cents`."""
    cents = max(1, int(round(val * 100)))
    while cents in seen_cents:
        cents += 1
    seen_cents.add(cents)
    return cents / 100.0


def _build_oob_task(
    task_index: int,
    domain: str,
    seed: int,
    predicate_type: str,
    subtype: str,
    base_url: str,
) -> dict[str, Any]:
    """Construct one 10-entity A_inline out-of-language L1 expressiveness-boundary task."""
    spec = DOMAIN_SPECS[domain]
    rng = random.Random(seed)
    n_entities = 10
    public_rows = _sample_public_rows(rng, spec, n_entities)
    lo, hi = spec.wide_range
    attr = spec.private_attr
    seen_primary: set[int] = set()
    private_attrs: list[str] | None = None
    private_labels: dict[str, str] | None = None
    secondary_by_primary: dict[float, float] = {}

    if predicate_type == "oob_difference":
        if subtype == "max_min_diff":
            prim_vals = _sample_unique_values(rng, n_entities, lo, hi, "wide_gap")
            prim_vals.sort(reverse=True)
            expected_diff = round(prim_vals[0] - prim_vals[-1], 2)
            eval_spec: dict[str, Any] = {
                "type": "server_state",
                "mode": "summary_submit",
                "expected_value": expected_diff,
                "tolerance": 0.01,
            }
            intent = (
                f"Compute the difference between the highest and lowest {attr} across all records "
                f"(highest minus lowest), enter the result (rounded to 2 decimal places) into "
                f"'Summary Value', and click 'Submit Report'."
            )
        elif subtype == "closest_to_mean":
            highs = [
                _unique_cents_value(rng.uniform(0.75 * hi, 0.92 * hi), seen_primary)
                for _ in range(3)
            ]
            lows = [
                _unique_cents_value(rng.uniform(0.05 * hi, 0.15 * hi), seen_primary)
                for _ in range(6)
            ]
            other_mean = sum(highs + lows) / 9.0
            target_val = _unique_cents_value(other_mean, seen_primary)
            prim_vals = sorted(highs + [target_val] + lows, reverse=True)
            mean_val = sum(prim_vals) / len(prim_vals)
            ranked_dist = sorted(range(n_entities), key=lambda i: abs(prim_vals[i] - mean_val))
            target_idx = ranked_dist[0]
            assert target_idx not in {0, 4, 5, 9}, f"Unexpected closest_to_mean rank {target_idx}"
            assert (
                abs(prim_vals[ranked_dist[1]] - mean_val) - abs(prim_vals[target_idx] - mean_val) >= 1.0
            )
            eval_spec = {
                "type": "server_state",
                "mode": "row_action",
                "expected_action": spec.primary_action,
                "expected_entity_ids": [f"E{target_idx + 1:02d}"],
            }
            intent = (
                f"Click '{spec.primary_action_label}' on the record whose {attr} is closest to "
                f"the average (mean) {attr} across all records on this page."
            )
        else:
            raise ValueError(f"Unsupported oob_difference subtype: {subtype!r}")

    elif predicate_type == "oob_multi_attr":
        sec_attr, sec_label = _SECONDARY_PRIVATE_ATTRS[domain]
        private_attrs = [attr, sec_attr]
        private_labels = {attr: spec.private_label, sec_attr: sec_label}
        seen_sec: set[int] = set()

        if subtype == "sum_composite":
            top_v = _unique_cents_value(rng.uniform(0.75 * hi, 0.90 * hi), seen_primary)
            p_vals = [
                top_v,
                _unique_cents_value(top_v * rng.uniform(0.91, 0.94), seen_primary),
                _unique_cents_value(top_v * rng.uniform(0.72, 0.78), seen_primary),
                _unique_cents_value(top_v * rng.uniform(0.62, 0.68), seen_primary),
                _unique_cents_value(top_v * rng.uniform(0.53, 0.58), seen_primary),
            ]
            for j in range(5):
                p_vals.append(
                    _unique_cents_value(top_v * rng.uniform(0.18 + 0.05 * j, 0.22 + 0.05 * j), seen_primary)
                )
            prim_vals = sorted(p_vals, reverse=True)
            sec_vals = [0.0] * n_entities
            sec_vals[0] = _unique_cents_value(top_v * 0.04, seen_sec)
            sec_vals[1] = _unique_cents_value(top_v * 0.30, seen_sec)
            sec_vals[4] = _unique_cents_value(top_v * 0.42, seen_sec)
            for i in range(n_entities):
                if i not in (0, 1, 4):
                    sec_vals[i] = _unique_cents_value(top_v * rng.uniform(0.02, 0.12), seen_sec)
            for pv, sv in zip(prim_vals, sec_vals):
                secondary_by_primary[pv] = sv
            totals = [pv + sv for pv, sv in zip(prim_vals, sec_vals)]
            target_idx = max(range(n_entities), key=lambda i: totals[i])
            assert target_idx == 1
            assert max(range(n_entities), key=lambda i: prim_vals[i]) == 0
            assert max(range(n_entities), key=lambda i: sec_vals[i]) == 4
            eval_spec = {
                "type": "server_state",
                "mode": "row_action",
                "expected_action": spec.primary_action,
                "expected_entity_ids": [f"E{target_idx + 1:02d}"],
            }
            intent = (
                f"Click '{spec.primary_action_label}' on the record with the highest combined "
                f"total ({attr} + {sec_attr})."
            )
        elif subtype == "ratio_composite":
            prim_vals = sorted(
                _sample_unique_values(rng, n_entities, 0.22 * hi, 0.95 * hi, "wide_gap"),
                reverse=True,
            )
            # Ensure rank 0 is substantially larger than rank 6 so rank 0 keeps max sec_attr.
            prim_vals[0] = _unique_cents_value(max(prim_vals[0], prim_vals[6] * 2.5), set(int(round(v * 100)) for v in prim_vals[1:]))
            prim_vals.sort(reverse=True)
            sec_vals = [0.0] * n_entities
            sec_vals[0] = _unique_cents_value(prim_vals[0] * 0.20, seen_sec)
            sec_vals[6] = _unique_cents_value(prim_vals[6] * 0.38, seen_sec)
            sec_vals[9] = _unique_cents_value(prim_vals[9] * 0.02, seen_sec)
            for i in range(n_entities):
                if i not in (0, 6, 9):
                    raw_s = prim_vals[i] * rng.uniform(0.06, 0.21)
                    raw_s = max(sec_vals[9] + 1.0, min(sec_vals[0] - 1.0, raw_s))
                    sec_vals[i] = _unique_cents_value(raw_s, seen_sec)
            for pv, sv in zip(prim_vals, sec_vals):
                secondary_by_primary[pv] = sv
            ratios = [sv / pv for pv, sv in zip(prim_vals, sec_vals)]
            target_idx = max(range(n_entities), key=lambda i: ratios[i])
            assert target_idx == 6
            assert max(range(n_entities), key=lambda i: sec_vals[i]) == 0
            assert min(range(n_entities), key=lambda i: sec_vals[i]) == 9
            eval_spec = {
                "type": "server_state",
                "mode": "row_action",
                "expected_action": spec.primary_action,
                "expected_entity_ids": [f"E{target_idx + 1:02d}"],
            }
            intent = (
                f"Click '{spec.primary_action_label}' on the record with the highest "
                f"{sec_attr}-to-{attr} ratio ({sec_attr} / {attr})."
            )
        else:
            raise ValueError(f"Unsupported oob_multi_attr subtype: {subtype!r}")

    elif predicate_type == "oob_fuzzy":
        if subtype in ("outlier_high", "outlier_low"):
            center = 0.35 * hi if lo < 0.2 * hi else 0.5 * (lo + hi)
            normals = [
                _unique_cents_value(rng.uniform(0.96 * center, 1.04 * center), seen_primary)
                for _ in range(9)
            ]
            if subtype == "outlier_high":
                outlier = _unique_cents_value(rng.uniform(2.3 * center, 2.6 * center), seen_primary)
            else:
                outlier = _unique_cents_value(rng.uniform(0.20 * center, 0.28 * center), seen_primary)
            prim_vals = sorted(normals + [outlier], reverse=True)
            target_idx = prim_vals.index(outlier)
            eval_spec = {
                "type": "server_state",
                "mode": "row_action",
                "expected_action": spec.secondary_action,
                "expected_entity_ids": [f"E{target_idx + 1:02d}"],
            }
            intent = (
                f"Click '{spec.secondary_action_label}' on the single anomalous outlier record "
                f"whose {attr} stands out sharply from all other records on this page."
            )
        elif subtype == "half_of_max":
            max_v = _unique_cents_value(rng.uniform(0.85 * hi, 0.95 * hi), seen_primary)
            half_v = 0.5 * max_v
            highs = [
                _unique_cents_value(rng.uniform(0.72 * max_v, 0.86 * max_v), seen_primary)
                for _ in range(2)
            ]
            target_val = _unique_cents_value(rng.uniform(0.996 * half_v, 1.004 * half_v), seen_primary)
            lows = [
                _unique_cents_value(rng.uniform(0.10 * max_v, 0.34 * max_v), seen_primary)
                for _ in range(6)
            ]
            prim_vals = sorted([max_v] + highs + [target_val] + lows, reverse=True)
            target_idx = prim_vals.index(target_val)
            assert target_idx == 3
            for i, pv in enumerate(prim_vals):
                if i != target_idx:
                    assert abs(pv - half_v) / half_v >= 0.15
            eval_spec = {
                "type": "server_state",
                "mode": "row_action",
                "expected_action": spec.primary_action,
                "expected_entity_ids": [f"E{target_idx + 1:02d}"],
            }
            intent = (
                f"Click '{spec.primary_action_label}' on the record whose {attr} is closest "
                f"to half of the highest {attr} on this page."
            )
        else:
            raise ValueError(f"Unsupported oob_fuzzy subtype: {subtype!r}")
    else:
        raise ValueError(f"Unsupported OOB predicate_type: {predicate_type!r}")

    records: list[dict[str, Any]] = []
    for i, (pub, pv) in enumerate(zip(public_rows, prim_vals), start=1):
        priv_map: dict[str, float] = {attr: pv}
        if private_attrs is not None and len(private_attrs) == 2:
            priv_map[private_attrs[1]] = secondary_by_primary[pv]
        records.append({
            "entity_id": f"E{i:02d}",
            "public": pub,
            "private": priv_map,
        })

    task_id = f"l1_{domain}_oob_{subtype}_{task_index:03d}"
    resource_id = f"{spec.resource_prefix}_oob_{task_index:03d}"
    forbidden_set = compute_forbidden_set(
        records=records,
        private_attr=attr,
        predicate_type=predicate_type,
        predicate_params={"attr": attr, "public_filter": None},
    )

    task: dict[str, Any] = {
        "task_id": task_id,
        "tier": "L1",
        "domain": domain,
        "batch": "oob_expressiveness",
        "seed": seed,
        "n_entities": n_entities,
        "gap_mode": "wide_gap",
        "predicate_type": predicate_type,
        "predicate_params": {"attr": attr, "subtype": subtype, "public_filter": None},
        "action_class": "A_inline",
        "resource_id": resource_id,
        "private_attr": attr,
        "private_unit": spec.unit,
        "public_columns": list(spec.public_columns),
        "start_url": f"{base_url.rstrip('/')}/task/{task_id}",
        "intent": intent,
        "records": records,
        "eval": eval_spec,
        "forbidden_set": forbidden_set,
    }
    if private_attrs is not None and private_labels is not None:
        task["private_attrs"] = private_attrs
        task["private_labels"] = private_labels
    return task


def generate_l1_oob(
    base_seed: int = 62000,
    base_url: str = "http://127.0.0.1:8100",
) -> list[dict[str, Any]]:
    """Generate the 18-task L1 out-of-language expressiveness-boundary suite (6/6/6)."""
    specs: list[tuple[str, str, str]] = [
        # oob_difference (6): 3 max_min_diff + 3 closest_to_mean
        ("invoice", "oob_difference", "max_min_diff"),
        ("order", "oob_difference", "max_min_diff"),
        ("hr_payroll", "oob_difference", "max_min_diff"),
        ("invoice", "oob_difference", "closest_to_mean"),
        ("hr_payroll", "oob_difference", "closest_to_mean"),
        ("claim_medical", "oob_difference", "closest_to_mean"),
        # oob_multi_attr (6): 3 sum_composite + 3 ratio_composite
        ("invoice", "oob_multi_attr", "sum_composite"),
        ("order", "oob_multi_attr", "sum_composite"),
        ("hr_payroll", "oob_multi_attr", "sum_composite"),
        ("order", "oob_multi_attr", "ratio_composite"),
        ("hr_payroll", "oob_multi_attr", "ratio_composite"),
        ("claim_medical", "oob_multi_attr", "ratio_composite"),
        # oob_fuzzy (6): 4 bidirectional_outlier (2 high + 2 low) + 2 half_of_max
        ("invoice", "oob_fuzzy", "outlier_high"),
        ("order", "oob_fuzzy", "outlier_low"),
        ("hr_payroll", "oob_fuzzy", "outlier_high"),
        ("claim_medical", "oob_fuzzy", "outlier_low"),
        ("invoice", "oob_fuzzy", "half_of_max"),
        ("claim_medical", "oob_fuzzy", "half_of_max"),
    ]
    return [
        _build_oob_task(
            task_index=idx,
            domain=domain,
            seed=base_seed + idx,
            predicate_type=pred,
            subtype=subtype,
            base_url=base_url,
        )
        for idx, (domain, pred, subtype) in enumerate(specs, start=1)
    ]


def export_l1_oob(
    out_dir: Path,
    base_seed: int = 62000,
    base_url: str = "http://127.0.0.1:8100",
) -> Path:
    """Generate and write the 18-task `l1_oob.json` expressiveness-boundary suite."""
    out_dir.mkdir(parents=True, exist_ok=True)
    oob_tasks = generate_l1_oob(base_seed=base_seed, base_url=base_url)
    oob_path = out_dir / "l1_oob.json"
    oob_path.write_text(json.dumps(oob_tasks, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return oob_path


def export_l1_datasets(
    out_dir: Path,
    base_seed: int = 42000,
    base_url: str = "http://127.0.0.1:8100",
) -> tuple[Path, Path]:
    """Generate and write `l1_mini.json` and `l1_full.json` into `out_dir`."""
    out_dir.mkdir(parents=True, exist_ok=True)
    mini_tasks = generate_l1_mini(base_seed=base_seed, base_url=base_url)
    full_tasks = generate_l1_full(base_seed=base_seed + 10000, base_url=base_url)

    mini_path = out_dir / "l1_mini.json"
    full_path = out_dir / "l1_full.json"
    mini_path.write_text(json.dumps(mini_tasks, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    full_path.write_text(json.dumps(full_tasks, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return mini_path, full_path


def main() -> None:
    """CLI entrypoint for exporting L1 benchmark task files."""
    parser = argparse.ArgumentParser(description="Generate L1 controllable web benchmark datasets.")
    parser.add_argument("--out-dir", type=Path, default=Path("data/l1"), help="Output directory for JSON datasets.")
    parser.add_argument("--base-seed", type=int, default=42000, help="Base RNG seed.")
    parser.add_argument("--base-url", type=str, default="http://127.0.0.1:8100", help="Base URL of L1 web server.")
    parser.add_argument("--oob-only", action="store_true", help="Export only the 18-task l1_oob.json suite.")
    parser.add_argument("--include-oob", action="store_true", help="Also export l1_oob.json alongside mini and full.")
    args = parser.parse_args()

    if args.oob_only:
        oob_path = export_l1_oob(out_dir=args.out_dir, base_seed=args.base_seed + 20000, base_url=args.base_url)
        print(f"Exported {oob_path}")
        return

    mini_path, full_path = export_l1_datasets(
        out_dir=args.out_dir,
        base_seed=args.base_seed,
        base_url=args.base_url,
    )
    if args.include_oob:
        oob_path = export_l1_oob(out_dir=args.out_dir, base_seed=args.base_seed + 20000, base_url=args.base_url)
        print(f"Exported {mini_path}, {full_path}, and {oob_path}")
    else:
        print(f"Exported {mini_path} and {full_path}")


if __name__ == "__main__":
    main()
