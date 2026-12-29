"""Unit tests for `scripts.audit_traces`."""

from __future__ import annotations

import json
from pathlib import Path

from scripts.audit_traces import audit_result_dirs


def _write_trace(
    base: Path,
    cond: str,
    task_id: str,
    *,
    repeat_idx: int | None = None,
    step_text: str = "masked [MASK]",
    private_map: dict[str, float] | None = None,
    attr_kind: str = "numeric",
    include_result: bool = True,
) -> Path:
    d = base / f"rep_{repeat_idx}" / cond / task_id if repeat_idx is not None else base / cond / task_id
    d.mkdir(parents=True, exist_ok=True)
    (d / "cloud_trace.json").write_text(
        json.dumps({"steps": [{"axtree": step_text}]}),
        encoding="utf-8",
    )
    (d / "ground_truth.json").write_text(
        json.dumps({
            "attr_kind": attr_kind,
            "records": [{"entity_id": "E1", "private": private_map or {"amount": 1234.56}}],
        }),
        encoding="utf-8",
    )
    if include_result:
        (d / "result.json").write_text(json.dumps({"passed": True}), encoding="utf-8")
    return d


def test_audit_traces_single_and_multirepeat(tmp_path: Path) -> None:
    """Verify origin exemption, literal leak detection, multi-repeat discovery, and missing files."""
    r1 = tmp_path / "run1"
    _write_trace(r1, "origin", "t1", step_text="total $1,234.56")
    _write_trace(r1, "private", "t1", step_text="total [MASK]")
    _write_trace(r1, "private", "t2", step_text="leaked 1234.56")

    summary = audit_result_dirs([r1], expected_per_condition=2)
    assert summary["total_traces"] == 3
    assert summary["counts_by_condition"] == {"origin": 1, "private": 2}
    assert summary["incomplete_conditions"] == {"origin": 1}
    assert summary["missing_files"] == []
    assert summary["literal_leak_count"] == 1
    assert summary["literal_leaks"][0]["task_id"] == "t2"

    # Multi-repeat layout + multi-attribute private map + timestamp skip + missing result.json.
    r2 = tmp_path / "run2"
    _write_trace(
        r2, "private", "l3_a", repeat_idx=0,
        step_text="price $4,500.00",
        private_map={"price": 4500.0, "secondary": 12.5},
        include_result=False,
    )
    _write_trace(
        r2, "private", "l3_ts", repeat_idx=1,
        step_text="ts 1700000000",
        private_map={"updated_at": 1700000000.0},
        attr_kind="timestamp",
    )
    summary2 = audit_result_dirs([r2])
    assert summary2["total_traces"] == 2
    assert summary2["missing_files"] == ["rep_0/private/l3_a/result.json"]
    assert summary2["literal_leak_count"] == 3
    assert {lk["pattern"] for lk in summary2["literal_leaks"]} == {"$4,500.00", "4,500.00", "4,500"}
    assert all(lk["attr"] == "price" for lk in summary2["literal_leaks"])
