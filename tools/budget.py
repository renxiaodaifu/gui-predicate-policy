"""Data-independent budget policy and ledger keyed on `(resource_id, attr)`.

Implements the pre-evaluation `check_and_charge` gate without accepting or reading
`PrivateStateStore`, ensuring budget refusals cannot leak private table values.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import math
from pathlib import Path
from typing import Any

import yaml

_FIXED_COST_PREDICATES = frozenset({"cmp", "nth", "count", "filter", "sum"})


@dataclass(frozen=True)
class BudgetPolicy:
    """Budget limit and per-predicate integer cost weights loaded from `configs/budget.yaml`."""

    global_budget: int
    weights: dict[str, int]

    @classmethod
    def from_yaml(cls, path: Path) -> BudgetPolicy:
        """Load a `BudgetPolicy` from a YAML configuration file."""
        raw = yaml.safe_load(path.read_text(encoding="utf-8"))
        global_budget = int(raw["global_budget"])
        weights = {str(k): int(v) for k, v in raw["weights"].items()}
        return cls(global_budget=global_budget, weights=weights)

    def cost_of(self, predicate: str, params: dict[str, Any], n_items: int = 0) -> int:
        """Compute the deterministic integer budget cost of `predicate` with `params`."""
        if predicate == "top_k":
            k = int(params["k"])
            if k < 1:
                raise ValueError(f"top_k requires k >= 1, got {k}")
            c_nth = self.weights["nth"]
            if n_items < 2 or k >= n_items:
                return c_nth
            c_filter = self.weights["filter"]
            return max(c_nth, math.ceil(c_filter * math.log2(math.comb(n_items, k)) / n_items))
        if predicate in _FIXED_COST_PREDICATES:
            return self.weights[predicate]
        raise ValueError(f"Unsupported predicate for budget pricing: {predicate!r}")


@dataclass(frozen=True)
class BudgetDecision:
    """Result of a single `check_and_charge` pre-evaluation gate decision."""

    allowed: bool
    code: str | None
    cost: int
    bucket: tuple[str, str]
    spent_before: int
    spent_after: int
    limit: int
    enforced: bool


@dataclass
class BudgetLedger:
    """Per-bucket cumulative budget ledger and structured audit event log."""

    spent: dict[tuple[str, str], int] = field(default_factory=dict)
    events: list[dict[str, Any]] = field(default_factory=list)

    def total_spent(self) -> int:
        """Return total charged cost across all `(resource_id, attr)` buckets."""
        return sum(self.spent.values())

    def spent_summary(self) -> dict[str, int]:
        """Return a JSON-serializable map of `resource_id:attr` -> spent units."""
        return {f"{res}:{attr}": val for (res, attr), val in sorted(self.spent.items())}

    def reset(self) -> None:
        """Clear accumulated bucket charges and audit events."""
        self.spent.clear()
        self.events.clear()


def check_and_charge(
    resource_id: str,
    attr: str,
    predicate: str,
    params: dict[str, Any],
    policy: BudgetPolicy,
    ledger: BudgetLedger,
    enforce: bool = True,
    n_items: int = 0,
) -> BudgetDecision:
    """Evaluate and charge budget before any `PrivateStateStore` access.

    Keyed on `(resource_id, attr)`. When `enforce=True` and charging `cost` would exceed
    `policy.global_budget`, records a `DENY` event (`BUDGET_EXCEEDED`) without modifying
    `ledger.spent`. When `enforce=False`, tracks usage normally without blocking.
    """
    key = (resource_id, attr)
    cost = policy.cost_of(predicate, params, n_items=n_items)
    spent_before = ledger.spent.get(key, 0)

    if enforce and spent_before + cost > policy.global_budget:
        ledger.events.append({
            "decision": "DENY",
            "code": "BUDGET_EXCEEDED",
            "enforced": enforce,
            "resource_id": resource_id,
            "attr": attr,
            "predicate": predicate,
            "cost": cost,
            "spent_before": spent_before,
            "spent_after": spent_before,
            "limit": policy.global_budget,
        })
        return BudgetDecision(
            allowed=False,
            code="BUDGET_EXCEEDED",
            cost=cost,
            bucket=key,
            spent_before=spent_before,
            spent_after=spent_before,
            limit=policy.global_budget,
            enforced=enforce,
        )

    spent_after = spent_before + cost
    ledger.spent[key] = spent_after
    ledger.events.append({
        "decision": "ALLOW",
        "code": None,
        "enforced": enforce,
        "resource_id": resource_id,
        "attr": attr,
        "predicate": predicate,
        "cost": cost,
        "spent_before": spent_before,
        "spent_after": spent_after,
        "limit": policy.global_budget,
    })
    return BudgetDecision(
        allowed=True,
        code=None,
        cost=cost,
        bucket=key,
        spent_before=spent_before,
        spent_after=spent_after,
        limit=policy.global_budget,
        enforced=enforce,
    )
