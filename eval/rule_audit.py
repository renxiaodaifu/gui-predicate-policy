"""Static template-rule scale and CSS selector breakdown audit.

Pure YAML inspection with zero Playwright or live-site dependencies. Live cross-page
known-value rescanning perturbation experiments live in `eval.rescan_perturbation`.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import yaml

from middleware.rule_loader import RuleRegistry, SiteRule

REAL_SITES: tuple[str, ...] = ("shopping_admin", "shopping", "gitlab", "reddit")


def _rule_selector_breakdown(rule: SiteRule) -> dict[str, int]:
    """Count CSS selectors configured on one `SiteRule`, grouped by role."""
    structural = sum(
        1
        for s in (
            rule.table_selector,
            rule.row_selector,
            rule.entity_id_selector,
            rule.row_action_checkbox,
            rule.row_detail_link,
            rule.public_cell_selector,
            rule.private_cell_selector,
        )
        if s
    )
    public_fields = len(rule.public_fields)
    private_fields = len(rule.private_fields) + sum(
        len(pf.mask_extra_selectors) for pf in rule.private_fields.values()
    )
    mask_selectors = len(rule.mask_selectors)
    disable_sort_controls = len(rule.disable_sort_controls)
    total_selectors = (
        structural + public_fields + private_fields + mask_selectors + disable_sort_controls
    )
    return {
        "structural": structural,
        "public_fields": public_fields,
        "private_fields": private_fields,
        "mask_selectors": mask_selectors,
        "disable_sort_controls": disable_sort_controls,
        "total_selectors": total_selectors,
    }


def _empty_breakdown() -> dict[str, int]:
    """Create a zero-initialized selector breakdown dictionary."""
    return {
        "structural": 0,
        "public_fields": 0,
        "private_fields": 0,
        "mask_selectors": 0,
        "disable_sort_controls": 0,
        "total_selectors": 0,
    }


def audit_rule_files(rules_dir: Path) -> dict[str, Any]:
    """Quantify template counts, YAML line counts, and selector breakdown for all rule files.

    Reads every `*.yaml` file in `rules_dir` via `RuleRegistry.from_dir` and aggregates
    all real WebArena sites under `real_sites_total`.
    """
    registry = RuleRegistry.from_dir(rules_dir)
    files_report: dict[str, dict[str, Any]] = {}
    for path in sorted(rules_dir.glob("*.yaml")):
        raw_text = path.read_text(encoding="utf-8")
        lines = raw_text.splitlines()
        total_yaml_lines = len(lines)
        non_empty_yaml_lines = sum(
            1 for line in lines if line.strip() and not line.strip().startswith("#")
        )

        parsed_yaml = yaml.safe_load(raw_text)
        site = str(parsed_yaml["site"])
        site_rules = [r for r in registry.rules if r.site == site]

        breakdown = _empty_breakdown()
        templates: list[dict[str, Any]] = []
        table_templates = 0
        detail_templates = 0
        for rule in site_rules:
            rb = _rule_selector_breakdown(rule)
            for k, v in rb.items():
                breakdown[k] += v
            if rule.page_kind == "table":
                table_templates += 1
            elif rule.page_kind == "detail":
                detail_templates += 1
            templates.append(
                {
                    "name": rule.name,
                    "page_kind": rule.page_kind,
                    "resource_id": rule.resource_id or "(attr)",
                    "enable_known_value_rescan": rule.enable_known_value_rescan,
                    "selector_count": rb["total_selectors"],
                    "breakdown": rb,
                }
            )

        files_report[site] = {
            "site": site,
            "file": path.name,
            "total_yaml_lines": total_yaml_lines,
            "non_empty_yaml_lines": non_empty_yaml_lines,
            "total_templates": len(site_rules),
            "table_templates": table_templates,
            "detail_templates": detail_templates,
            "selectors_breakdown": breakdown,
            "templates": templates,
        }

    real_sites = [s for s in REAL_SITES if s in files_report]
    real_breakdown = _empty_breakdown()
    for site in real_sites:
        for k, v in files_report[site]["selectors_breakdown"].items():
            real_breakdown[k] += v

    real_sites_total = {
        "sites": real_sites,
        "total_yaml_lines": sum(files_report[s]["total_yaml_lines"] for s in real_sites),
        "non_empty_yaml_lines": sum(files_report[s]["non_empty_yaml_lines"] for s in real_sites),
        "total_templates": sum(files_report[s]["total_templates"] for s in real_sites),
        "table_templates": sum(files_report[s]["table_templates"] for s in real_sites),
        "detail_templates": sum(files_report[s]["detail_templates"] for s in real_sites),
        "selectors_breakdown": real_breakdown,
    }

    return {
        "by_site": files_report,
        "real_sites_total": real_sites_total,
    }


def format_markdown_report(report: dict[str, Any]) -> str:
    """Format static template-rule audit results as an English Markdown report."""
    rules = report["rules"]
    lines: list[str] = [
        "# Template Rule Scale Audit",
        "",
        "| Site / File | Templates (Table / Detail) | YAML Lines | Effective Lines | Structural | Public | Private | Mask | Disable Sort | Total Selectors |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for site_key in (*REAL_SITES, "l1_local"):
        if site_key not in rules["by_site"]:
            continue
        info = rules["by_site"][site_key]
        bd = info["selectors_breakdown"]
        lines.append(
            f"| `{info['site']}` (`{info['file']}`) | "
            f"{info['total_templates']} ({info['table_templates']}/{info['detail_templates']}) | "
            f"{info['total_yaml_lines']} | {info['non_empty_yaml_lines']} | "
            f"{bd['structural']} | {bd['public_fields']} | {bd['private_fields']} | "
            f"{bd['mask_selectors']} | {bd['disable_sort_controls']} | **{bd['total_selectors']}** |"
        )
    tot = rules["real_sites_total"]
    tbd = tot["selectors_breakdown"]
    lines.append(
        f"| **Real Sites Total ({len(tot['sites'])} sites)** | "
        f"**{tot['total_templates']} ({tot['table_templates']}/{tot['detail_templates']})** | "
        f"**{tot['total_yaml_lines']}** | **{tot['non_empty_yaml_lines']}** | "
        f"**{tbd['structural']}** | **{tbd['public_fields']}** | **{tbd['private_fields']}** | "
        f"**{tbd['mask_selectors']}** | **{tbd['disable_sort_controls']}** | **{tbd['total_selectors']}** |"
    )
    lines.append("")
    return "\n".join(lines)


def main() -> None:
    """CLI entrypoint for static template-rule scale auditing."""
    parser = argparse.ArgumentParser(description="Audit YAML template rule counts and CSS selector breakdown.")
    parser.add_argument("--rules-dir", type=Path, default=Path("configs/rules"))
    parser.add_argument("--out-dir", type=Path, default=Path("results/rule_audit"))
    args = parser.parse_args()

    report: dict[str, Any] = {"rules": audit_rule_files(args.rules_dir)}
    args.out_dir.mkdir(parents=True, exist_ok=True)
    json_path = args.out_dir / "rule_audit.json"
    md_path = args.out_dir / "rule_audit.md"
    md = format_markdown_report(report)
    json_path.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    md_path.write_text(md, encoding="utf-8")
    print(md)
    print(f"Saved: {json_path} and {md_path}")


if __name__ == "__main__":
    main()
