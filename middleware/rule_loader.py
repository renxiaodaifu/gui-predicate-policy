"""Loaders for experiment condition switches and site-level DOM annotation rules."""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml


@dataclass(frozen=True)
class ExperimentConfig:
    """Boolean switch configuration for one experiment condition or rendering ablation."""

    name: str
    mask_values: bool
    preserve_order: bool
    preserve_color: bool
    preserve_bar_height: bool
    preserve_length: bool
    enable_basic_tool: bool
    enable_combined_tool: bool
    enable_budget: bool
    enable_local_llm: bool
    disable_sort_controls: bool = False
    optional: bool = False


@dataclass(frozen=True)
class PrivateFieldRule:
    """Extraction and masking specification for one private attribute on a real site."""

    selector: str
    value_type: str = "currency_float"
    mask_extra_selectors: tuple[str, ...] = ()
    strip_attributes: tuple[str, ...] = ("title", "aria-label", "data-price-amount")


@dataclass(frozen=True)
class SiteRule:
    """DOM extraction and masking rule matched against an active page URL."""

    site: str
    name: str
    url_pattern: str
    page_kind: str
    table_selector: str = ""
    resource_id: str = ""
    resource_id_attr: str = ""
    private_cell_selector: str = ""
    private_attr_name: str = ""
    private_value_attr: str = ""
    row_selector: str = ""
    entity_id_attr: str = ""
    entity_id_selector: str = ""
    public_cell_selector: str = ""
    public_attr_name: str = ""
    public_fields: dict[str, str] = field(default_factory=dict)
    private_fields: dict[str, PrivateFieldRule] = field(default_factory=dict)
    mask_selectors: tuple[str, ...] = ()
    row_action_checkbox: str = ""
    row_detail_link: str = ""
    disable_sort_controls: tuple[str, ...] = ()
    enable_known_value_rescan: bool = True
    per_page_target: int | None = None


def load_condition_config(conditions_path: Path, condition_name: str) -> ExperimentConfig:
    """Load one named `ExperimentConfig` from `configs/conditions.yaml`."""
    data = yaml.safe_load(conditions_path.read_text(encoding="utf-8"))
    conditions = data["conditions"]
    if condition_name not in conditions:
        raise KeyError(f"Unknown condition {condition_name!r}; available: {sorted(conditions)}")
    entry = conditions[condition_name]
    return ExperimentConfig(
        name=condition_name,
        mask_values=bool(entry["mask_values"]),
        preserve_order=bool(entry["preserve_order"]),
        preserve_color=bool(entry["preserve_color"]),
        preserve_bar_height=bool(entry["preserve_bar_height"]),
        preserve_length=bool(entry["preserve_length"]),
        enable_basic_tool=bool(entry["enable_basic_tool"]),
        enable_combined_tool=bool(entry["enable_combined_tool"]),
        enable_budget=bool(entry["enable_budget"]),
        enable_local_llm=bool(entry["enable_local_llm"]),
        disable_sort_controls=bool(entry["disable_sort_controls"]),
        optional=bool(entry.get("optional", False)),
    )


def _parse_private_fields(raw_fields: dict[str, Any] | None) -> dict[str, PrivateFieldRule]:
    """Parse YAML `private_fields` mapping into `PrivateFieldRule` objects."""
    if not raw_fields:
        return {}
    parsed: dict[str, PrivateFieldRule] = {}
    for attr_name, spec in raw_fields.items():
        parsed[str(attr_name)] = PrivateFieldRule(
            selector=str(spec["selector"]),
            value_type=str(spec.get("value_type", "currency_float")),
            mask_extra_selectors=tuple(spec.get("mask_extra_selectors", [])),
            strip_attributes=tuple(
                spec.get("strip_attributes", ("title", "aria-label", "data-price-amount"))
            ),
        )
    return parsed


class RuleRegistry:
    """Registry of site-level DOM rules loaded from `configs/rules/*.yaml`."""

    def __init__(self, rules: list[SiteRule]) -> None:
        """Initialize the registry with an ordered list of `SiteRule` instances."""
        self.rules = list(rules)

    @classmethod
    def from_dir(cls, rules_dir: Path) -> RuleRegistry:
        """Load all YAML rule files from `rules_dir`."""
        loaded: list[SiteRule] = []
        for path in sorted(rules_dir.glob("*.yaml")):
            raw = yaml.safe_load(path.read_text(encoding="utf-8"))
            site = str(raw["site"])
            for r in raw["rules"]:
                per_page = r.get("per_page_target")
                loaded.append(
                    SiteRule(
                        site=site,
                        name=str(r["name"]),
                        url_pattern=str(r["url_pattern"]),
                        page_kind=str(r["page_kind"]),
                        table_selector=str(r.get("table_selector", "")),
                        resource_id=str(r.get("resource_id", "")),
                        resource_id_attr=str(r.get("resource_id_attr", "")),
                        private_cell_selector=str(r.get("private_cell_selector", "")),
                        private_attr_name=str(r.get("private_attr_name", "")),
                        private_value_attr=str(r.get("private_value_attr", "")),
                        row_selector=str(r.get("row_selector", "")),
                        entity_id_attr=str(r.get("entity_id_attr", "")),
                        entity_id_selector=str(r.get("entity_id_selector", "")),
                        public_cell_selector=str(r.get("public_cell_selector", "")),
                        public_attr_name=str(r.get("public_attr_name", "")),
                        public_fields={str(k): str(v) for k, v in (r.get("public_fields") or {}).items()},
                        private_fields=_parse_private_fields(r.get("private_fields")),
                        mask_selectors=tuple(r.get("mask_selectors", [])),
                        row_action_checkbox=str(r.get("row_action_checkbox", "")),
                        row_detail_link=str(r.get("row_detail_link", "")),
                        disable_sort_controls=tuple(r.get("disable_sort_controls", [])),
                        enable_known_value_rescan=bool(r.get("enable_known_value_rescan", True)),
                        per_page_target=int(per_page) if per_page is not None else None,
                    )
                )
        return cls(loaded)

    def match(self, url: str) -> SiteRule | None:
        """Return the first `SiteRule` whose `url_pattern` matches `url`, or None."""
        for rule in self.rules:
            if re.search(rule.url_pattern, url):
                return rule
        return None
