"""Unit and Playwright tests for `eval.rule_audit` and `eval.rescan_perturbation`."""

from __future__ import annotations

from pathlib import Path

from envs.l1_generator import generate_l1_mini
from eval.rescan_perturbation import classify_missed_reason, run_l1_rescan_perturbation
from eval.rule_audit import audit_rule_files, format_markdown_report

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
    assert shop["total_templates"] == 5
    assert shop["table_templates"] == 2
    assert shop["detail_templates"] == 3

    gl = by_site["gitlab"]
    assert gl["total_templates"] == 6
    assert gl["table_templates"] == 3
    assert gl["detail_templates"] == 3

    rd = by_site["reddit"]
    assert rd["total_templates"] == 2
    assert rd["table_templates"] == 1
    assert rd["detail_templates"] == 1

    real = report["real_sites_total"]
    assert real["total_templates"] == 19
    assert real["table_templates"] == 9
    assert real["detail_templates"] == 10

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


def test_format_markdown_four_sites_and_missed_reason() -> None:
    """Verify English Markdown report includes all 4 real sites and missed-reason classification."""
    report = {"rules": audit_rule_files(CONFIGS_DIR / "rules")}
    md = format_markdown_report(report)
    for site in ("`shopping_admin`", "`shopping`", "`gitlab`", "`reddit`", "`l1_local`"):
        assert site in md
    assert "Real Sites Total (4 sites)" in md
    assert "**19 (9/10)**" in md
    assert "**168**" in md

    assert classify_missed_reason("55", "text") == "short_int_guard"
    assert classify_missed_reason("3 years ago", "text") == "relative_time_guard"
    assert classify_missed_reason("2023-03-19T20:05:49Z", "attr:datetime") == "non_rescanned_attr"
    assert classify_missed_reason("2023-03-19T20:05:49Z", "attr:data-vote-score-value") == "non_rescanned_attr"
    assert classify_missed_reason("1234", "text") == "format_mismatch"
