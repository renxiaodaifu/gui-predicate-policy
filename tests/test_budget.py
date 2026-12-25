"""Unit tests for `tools.budget`."""

from __future__ import annotations

import inspect
from pathlib import Path

import pytest

import tools.budget as budget_mod
from tools.budget import BudgetLedger, BudgetPolicy, check_and_charge

CONFIGS_DIR = Path(__file__).resolve().parent.parent / "configs"


def test_budget_policy_from_yaml() -> None:
    """Verify default `configs/budget.yaml` loads B=10 and all predicate weights."""
    policy = BudgetPolicy.from_yaml(CONFIGS_DIR / "budget.yaml")
    assert policy.global_budget == 10
    assert policy.cost_of("cmp", {}) == 1
    assert policy.cost_of("nth", {"n": 2}) == 3
    assert policy.cost_of("count", {}) == 3
    assert policy.cost_of("top_k", {"k": 1}) == 3
    assert policy.cost_of("top_k", {"k": 2}, n_items=1) == 3
    assert policy.cost_of("top_k", {"k": 1}, n_items=10) == 3
    assert policy.cost_of("top_k", {"k": 2}, n_items=10) == 3
    assert policy.cost_of("top_k", {"k": 3}, n_items=10) == 4
    assert policy.cost_of("top_k", {"k": 5}, n_items=10) == 4
    assert policy.cost_of("top_k", {"k": 10}, n_items=10) == 3
    assert policy.cost_of("top_k", {"k": 1}, n_items=20) == 3
    assert policy.cost_of("top_k", {"k": 2}, n_items=20) == 3
    assert policy.cost_of("top_k", {"k": 3}, n_items=20) == 3
    assert policy.cost_of("top_k", {"k": 4}, n_items=20) == 4
    assert policy.cost_of("top_k", {"k": 10}, n_items=20) == 5
    assert policy.cost_of("top_k", {"k": 3}, n_items=30) == 3
    assert policy.cost_of("top_k", {"k": 15}, n_items=30) == 5
    assert policy.cost_of("top_k", {"k": 250}, n_items=500) == 5
    assert policy.cost_of("filter", {}) == 5
    assert policy.cost_of("sum", {}) == 6

    with pytest.raises(ValueError):
        policy.cost_of("top_k", {"k": 0})
    with pytest.raises(ValueError):
        policy.cost_of("unknown", {})


def test_check_and_charge_signature_has_no_state_store() -> None:
    """Ensure `check_and_charge` and `tools.budget` never accept or import `PrivateStateStore`."""
    sig = inspect.signature(check_and_charge)
    assert "store" not in sig.parameters
    assert not hasattr(budget_mod, "PrivateStateStore")


def test_bucket_isolation_repeated_charge_and_exceeded() -> None:
    """Verify `(resource_id, attr)` isolation, repeated charging, and `BUDGET_EXCEEDED`."""
    policy = BudgetPolicy.from_yaml(CONFIGS_DIR / "budget.yaml")
    ledger = BudgetLedger()

    # Two identical filter queries on the same bucket consume 5 + 5 = 10.
    d1 = check_and_charge("res_1", "amount", "filter", {}, policy, ledger)
    d2 = check_and_charge("res_1", "amount", "filter", {}, policy, ledger)
    assert d1.allowed and d1.spent_after == 5
    assert d2.allowed and d2.spent_after == 10

    # A 3rd query on the same bucket exceeds B=10 and does not charge.
    d3 = check_and_charge("res_1", "amount", "cmp", {}, policy, ledger)
    assert not d3.allowed
    assert d3.code == "BUDGET_EXCEEDED"
    assert ledger.spent[("res_1", "amount")] == 10
    assert ledger.events[-1]["decision"] == "DENY"

    # A different attr or resource_id uses an independent bucket.
    d4 = check_and_charge("res_1", "tax", "sum", {}, policy, ledger)
    d5 = check_and_charge("res_2", "amount", "sum", {}, policy, ledger)
    assert d4.allowed and d4.spent_after == 6
    assert d5.allowed and d5.spent_after == 6

    # Non-enforced tracking logs usage past B without rejecting.
    d6 = check_and_charge("res_1", "amount", "sum", {}, policy, ledger, enforce=False)
    assert d6.allowed and not d6.enforced and d6.spent_after == 16

    # top_k uses explicit n_items (public row count) without reading PrivateStateStore.
    d7 = check_and_charge("res_3", "amount", "top_k", {"k": 3}, policy, ledger, n_items=10)
    assert d7.allowed and d7.cost == 4 and d7.spent_after == 4
