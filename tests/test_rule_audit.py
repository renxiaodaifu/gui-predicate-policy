"""Unit and Playwright tests for `eval.rule_audit` (Stage 10d)."""

from __future__ import annotations

from pathlib import Path

from envs.l1_generator import generate_l1_mini
from eval.rule_audit import audit_rule_files, run_l1_rescan_perturbation

CONFIGS_DIR = Path(__file__).resolve().parent.parent / "configs"


def test_audit_rule_files_counts() -> None:
    """Verify template counts, YAML line counts, and selector breakdown sums."""
    report = audit_rule_files(CONFIGS_DIR / "rules")
    by_site = report["by_site"]
    assert set(by_site.keys()) >= {"shopping_admin", "shopping", "gitlab", "reddit", "l1_local"}

    sa = by_site["shopping_admin"]
    assert sa["total_templates"] == 6
    assert sa["table_templates"] == 3
    assert sa["detail_templates"] == 3

    shop = by_site["shopping"]
    assert shop["total_templates"] == 4
    assert shop["table_templates"] == 2
    assert shop["detail_templates"] == 2

    gl = by_site["gitlab"]
    assert gl["total_templates"] == 5
    assert gl["table_templates"] == 3
    assert gl["detail_templates"] == 2

    rd = by_site["reddit"]
    assert rd["total_templates"] == 2
    assert rd["table_templates"] == 1
    assert rd["detail_templates"] == 1

    real = report["real_sites_total"]
    assert real["total_templates"] == 17
    assert real["table_templates"] == 9
    assert real["detail_templates"] == 8

    for entry in (sa, shop, gl, rd, by_site["l1_local"], real):
        bd = entry["selectors_breakdown"]
        expected_total = (
            bd["structural"]
            + bd["public_fields"]
            + bd["private_fields"]
            + bd["mask_selectors"]
            + bd["disable_sort_controls"]
        )
        assert bd["total_selectors"] == expected_total
        assert entry["total_yaml_lines"] >= entry["non_empty_yaml_lines"] > 0


def test_l1_rescan_perturbation_seen_vs_unseen() -> None:
    """Verify rescanning intercepts 100% of seen values while unseen sub-values still leak."""
    tasks = generate_l1_mini(base_seed=42000)
    result = run_l1_rescan_perturbation(tasks, CONFIGS_DIR)
    overall = result["overall"]

    assert overall["n_pages"] > 0
    assert overall["seen_total"] == overall["n_pages"]
    assert overall["seen_leak_rate_off"] == 1.0
    assert overall["seen_leak_rate_on"] == 0.0
    assert overall["seen_interception_rate"] == 1.0
    assert overall["unseen_total"] > 0
    assert overall["unseen_leak_rate_on"] > 0.0
    assert overall["avg_rescan_replacements"] > 0.0
