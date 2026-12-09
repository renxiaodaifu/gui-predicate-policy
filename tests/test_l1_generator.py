"""Unit tests for `envs.l1_generator`."""

from __future__ import annotations

import json
from pathlib import Path

from envs.l1_generator import (
    DOMAIN_SPECS,
    compute_forbidden_set,
    export_l1_datasets,
    generate_l1_full,
    generate_l1_mini,
)


def test_l1_mini_coverage_and_determinism() -> None:
    """Mini suite has 16 deterministic tasks covering all domains, predicates, batches, sizes, and gaps."""
    mini_a = generate_l1_mini(base_seed=42000)
    mini_b = generate_l1_mini(base_seed=42000)
    assert mini_a == mini_b
    assert len(mini_a) == 16

    assert {t["domain"] for t in mini_a} == set(DOMAIN_SPECS.keys())
    assert {t["batch"] for t in mini_a} == {"batch1_decorrelated", "batch2_natural", "sanity_public"}
    assert {t["predicate_type"] for t in mini_a} == {"top_k", "nth", "filter", "count", "sum", "sanity_public"}
    assert {t["n_entities"] for t in mini_a} == {10, 30}
    assert {t["gap_mode"] for t in mini_a} == {"wide_gap", "tight_gap"}
    assert {t["action_class"] for t in mini_a} == {"A_inline", "B_navigate"}
    assert len({t["task_id"] for t in mini_a}) == 16


def test_l1_full_counts_and_value_invariants() -> None:
    """Full suite has 104 tasks (60/36/8) with strictly positive, unique private values and valid gaps."""
    full = generate_l1_full(base_seed=52000)
    assert len(full) == 104
    assert sum(1 for t in full if t["batch"] == "batch1_decorrelated") == 60
    assert sum(1 for t in full if t["batch"] == "batch2_natural") == 36
    assert sum(1 for t in full if t["batch"] == "sanity_public") == 8
    assert len({t["task_id"] for t in full}) == 104

    for task in full:
        attr = task["private_attr"]
        vals = [r["private"][attr] for r in task["records"]]
        assert len(vals) == task["n_entities"]
        assert all(v > 0 for v in vals)
        assert len(set(vals)) == len(vals), f"Duplicate private values in {task['task_id']}"
        # Native table order is strictly descending by private value.
        assert vals == sorted(vals, reverse=True)

        if task["gap_mode"] == "tight_gap":
            rel_gap = (vals[0] - vals[1]) / vals[0]
            assert 0 < rel_gap <= 0.03, f"tight_gap violated in {task['task_id']}: {rel_gap:.4f}"


def test_forbidden_set_exact_counts() -> None:
    """Verify exact unauthorized order-pair counts across predicate types."""
    records = [
        {"entity_id": f"E{i:02d}", "public": {"status": "Pending" if i <= 5 else "Open"}, "private": {"amount": float(100 - i * 5)}}
        for i in range(1, 11)
    ]

    # N=10 -> 45 total pairs. top_k(k=1) authorizes 9 pairs -> 36 forbidden pairs.
    fs_top1 = compute_forbidden_set(records, "amount", "top_k", {"k": 1, "order": "desc", "public_filter": None})
    assert len(fs_top1["value_entity_ids"]) == 10
    assert len(fs_top1["excluded_authorized_pairs"]) == 9
    assert fs_top1["order_pairs_count"] == 36

    # top_k(k=2) authorizes (E01,E02) + 2*8 = 17 pairs -> 28 forbidden pairs.
    fs_top2 = compute_forbidden_set(records, "amount", "top_k", {"k": 2, "order": "desc", "public_filter": None})
    assert len(fs_top2["excluded_authorized_pairs"]) == 17
    assert fs_top2["order_pairs_count"] == 28

    # nth(n=2) authorizes 0 specific pairs -> all 45 pairs remain forbidden.
    fs_nth2 = compute_forbidden_set(records, "amount", "nth", {"n": 2, "order": "desc", "public_filter": None})
    assert fs_nth2["order_pairs_count"] == 45

    # filter(>) matching top 3 vs remaining 7 -> 3*7 = 21 authorized -> 24 forbidden.
    fs_flt = compute_forbidden_set(records, "amount", "filter", {"op": ">", "value": 82.0, "public_filter": None})
    assert len(fs_flt["excluded_authorized_pairs"]) == 21
    assert fs_flt["order_pairs_count"] == 24

    # count / sum / sanity_public authorize 0 pairs -> all 45 forbidden.
    for pred in ("count", "sum", "sanity_public"):
        fs = compute_forbidden_set(records, "amount", pred, {"public_filter": None})
        assert fs["order_pairs_count"] == 45


def test_export_l1_datasets(tmp_path: Path) -> None:
    """Export writes valid JSON files for both l1_mini and l1_full."""
    mini_path, full_path = export_l1_datasets(out_dir=tmp_path, base_seed=42000)
    assert mini_path.exists() and full_path.exists()
    mini_loaded = json.loads(mini_path.read_text(encoding="utf-8"))
    full_loaded = json.loads(full_path.read_text(encoding="utf-8"))
    assert len(mini_loaded) == 16
    assert len(full_loaded) == 104
