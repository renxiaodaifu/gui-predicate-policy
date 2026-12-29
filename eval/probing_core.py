"""Shared simulation primitives for probing, weight calibration, and scaling analyses.

Provides normalized table snapshots (L1, L2, L3, and synthetic large-N tables), real
`ActionRouter` + `PrivateStateStore` wiring, the unified analytical `BeliefState`
tracker (full-table and `public_filter` subset-scoped updates), and metric helpers.
"""

from __future__ import annotations

import bisect
import json
import math
import random
import statistics
from collections import Counter, deque
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from envs.l1_generator import DOMAIN_SPECS
from middleware.rule_loader import ExperimentConfig
from middleware.state_store import ItemRecord, PrivateStateStore
from tools.action_set import ActionRouter, PageSchemaContext
from tools.budget import BudgetLedger, BudgetPolicy


def log2_factorial(n: int) -> float:
    """Return `log2(n!)` accurately for any non-negative integer `n`."""
    if n <= 1:
        return 0.0
    return math.lgamma(n + 1) / math.log(2.0)


def prop1_two_filter_ratio(n: int) -> float:
    """Proposition 1 upper-bound fraction `(N * log2(3)) / log2(N!)` for 2 filters at `B=10`."""
    denom = log2_factorial(n)
    if denom <= 0.0:
        return 1.0
    return (n * math.log2(3.0)) / denom


def budget_key(budget: int | None) -> str:
    """Format an optional integer budget as a canonical string key (`'inf'` if unbounded)."""
    return "inf" if budget is None else str(budget)


@dataclass(frozen=True)
class TableSnapshot:
    """Normalized table snapshot loadable into `PrivateStateStore` for offline probing."""

    snapshot_id: str
    tier: str
    domain: str
    resource_id: str
    private_attr: str
    public_columns: tuple[str, ...]
    records: tuple[dict[str, Any], ...]
    prior_range: tuple[float, float]


def make_basic_config(enforce_budget: bool) -> ExperimentConfig:
    """Create a minimal `basic-tool` `ExperimentConfig` for `ActionRouter`."""
    return ExperimentConfig(
        name="private_basic_tool_budget" if enforce_budget else "private_basic_tool",
        mask_values=True,
        preserve_order=False,
        preserve_color=False,
        preserve_bar_height=False,
        preserve_length=False,
        enable_basic_tool=True,
        enable_combined_tool=False,
        enable_budget=enforce_budget,
        enable_local_llm=False,
        disable_sort_controls=True,
    )


def load_l1_snapshots(l1_path: Path) -> list[TableSnapshot]:
    """Load all L1 tasks from `l1_full.json` (or `l1_mini.json`) as `TableSnapshot` instances."""
    tasks = json.loads(l1_path.read_text(encoding="utf-8"))
    snapshots: list[TableSnapshot] = []
    for task in tasks:
        domain = str(task["domain"])
        attr = str(task["private_attr"])
        records = tuple(task["records"])
        vals = [float(r["private"][attr]) for r in records]
        spec_lo, spec_hi = DOMAIN_SPECS[domain].wide_range
        lo = min(spec_lo, min(vals))
        hi = max(spec_hi, max(vals))
        snapshots.append(
            TableSnapshot(
                snapshot_id=str(task["task_id"]),
                tier="L1",
                domain=domain,
                resource_id=str(task["resource_id"]),
                private_attr=attr,
                public_columns=tuple(str(c) for c in task["public_columns"]),
                records=records,
                prior_range=(float(lo), float(hi)),
            )
        )
    return snapshots


def load_l2_snapshots(l2_path: Path) -> list[TableSnapshot]:
    """Load deduplicated L2 table snapshots across all sites from `l2_full.json`."""
    tasks = json.loads(l2_path.read_text(encoding="utf-8"))
    seen_keys: set[tuple[Any, ...]] = set()
    snapshots: list[TableSnapshot] = []
    for task in tasks:
        records = task.get("records") or []
        if len(records) < 2:
            continue
        attr = str(task["private_attr"])
        res_id = str(task["resource_id"])
        sig = (
            res_id,
            attr,
            tuple(sorted((str(r["entity_id"]), float(r["private"][attr])) for r in records)),
        )
        if sig in seen_keys:
            continue
        seen_keys.add(sig)
        vals = [float(r["private"][attr]) for r in records]
        pos_vals = [v for v in vals if v > 0.0]
        min_v = min(vals)
        max_v = max(vals)
        lo = (0.5 * min(pos_vals)) if (min_v > 0.0 and pos_vals) else 0.0
        hi = max(lo + 1.0, 1.5 * max_v)
        snapshots.append(
            TableSnapshot(
                snapshot_id=str(task["task_id"]),
                tier="L2",
                domain=str(task["domain"]),
                resource_id=res_id,
                private_attr=attr,
                public_columns=tuple(str(c) for c in task["public_columns"]),
                records=tuple(records),
                prior_range=(round(lo, 2), round(hi, 2)),
            )
        )
    return snapshots


def load_l3_snapshots(l3_results_dir: Path) -> tuple[list[TableSnapshot], set[str]]:
    """Extract deduplicated dynamic table snapshots from L3 `ground_truth.json` files."""
    origin_files = sorted(l3_results_dir.glob("rep_0/origin/*/ground_truth.json"))
    gt_files = origin_files if origin_files else sorted(l3_results_dir.rglob("ground_truth.json"))
    seen: set[tuple[Any, ...]] = set()
    snapshots: list[TableSnapshot] = []
    timestamp_ids: set[str] = set()

    for path in gt_files:
        data = json.loads(path.read_text(encoding="utf-8"))
        records = data.get("records") or []
        if len(records) < 2:
            continue
        task_id = str(data.get("task_id", path.parent.name))
        attr_kind = str(data.get("attr_kind", "numeric"))
        attrs = sorted({k for r in records for k in (r.get("private") or {})})
        for attr in attrs:
            sub = [r for r in records if attr in (r.get("private") or {})]
            if len(sub) < 2:
                continue
            sig = (attr, tuple(sorted((str(r["entity_id"]), float(r["private"][attr])) for r in sub)))
            if sig in seen:
                continue
            seen.add(sig)
            vals = [float(r["private"][attr]) for r in sub]
            min_v, max_v = min(vals), max(vals)
            is_ts = attr_kind == "timestamp" or max_v > 1e8
            if is_ts:
                span = max(1.0, max_v - min_v)
                lo = min_v - 0.1 * span
                hi = max_v + 0.1 * span
            else:
                pos_vals = [v for v in vals if v > 0.0]
                lo = (0.5 * min(pos_vals)) if (min_v > 0.0 and pos_vals) else 0.0
                hi = max(lo + 1.0, 1.5 * max_v)
            pub_cols = tuple(sorted({k for r in sub for k in (r.get("public") or {})}))
            snap_id = f"{task_id}:{attr}"
            if is_ts:
                timestamp_ids.add(snap_id)
            snapshots.append(
                TableSnapshot(
                    snapshot_id=snap_id,
                    tier="L3",
                    domain=attr_kind,
                    resource_id=f"l3_{task_id}",
                    private_attr=attr,
                    public_columns=pub_cols,
                    records=tuple(sub),
                    prior_range=(lo, hi),
                )
            )
    return snapshots, timestamp_ids


def generate_synthetic_snapshots(
    sizes: tuple[int, ...] = (10, 30, 100, 500),
    regimes: tuple[str, ...] = ("wide_gap", "tight_gap"),
    n_per_cell: int = 10,
    base_seed: int = 90000,
) -> list[TableSnapshot]:
    """Generate deterministic positive-value synthetic tables for large-N scaling tests."""
    depts = ("Operations", "Marketing", "Engineering", "Infrastructure")
    snapshots: list[TableSnapshot] = []
    for n in sizes:
        for regime in regimes:
            for idx in range(n_per_cell):
                seed = base_seed + n * 100 + (0 if regime == "wide_gap" else 50) + idx
                rng = random.Random(seed)
                seen_cents: set[int] = set()
                vals: list[float] = []
                if regime == "wide_gap":
                    lo_p, hi_p = 180.0, 48000.0
                    log_lo, log_hi = math.log(lo_p), math.log(hi_p)
                    while len(vals) < n:
                        raw = math.exp(rng.uniform(log_lo, log_hi))
                        cents = int(round(raw * 100))
                        if cents > 0 and cents not in seen_cents:
                            seen_cents.add(cents)
                            vals.append(cents / 100.0)
                else:
                    # Tight gap: top values clustered within <= 3% band inside [8000, 14000].
                    lo_p, hi_p = 8000.0, 14000.0
                    top_anchor = rng.uniform(13500.0, 13900.0)
                    band_lo = top_anchor * 0.97
                    while len(vals) < n:
                        raw = rng.uniform(band_lo, top_anchor)
                        cents = int(round(raw * 100))
                        if cents > 0 and cents not in seen_cents:
                            seen_cents.add(cents)
                            vals.append(cents / 100.0)

                records = tuple(
                    {
                        "entity_id": f"E{i + 1:04d}",
                        "public": {
                            "row_no": f"ROW-{i + 1:04d}",
                            "department": depts[i % len(depts)],
                        },
                        "private": {"amount": vals[i]},
                    }
                    for i in range(n)
                )
                snapshots.append(
                    TableSnapshot(
                        snapshot_id=f"synth_n{n}_{regime}_{idx:02d}",
                        tier="synthetic",
                        domain=regime,
                        resource_id=f"synth_n{n}_{regime}_{idx:02d}",
                        private_attr="amount",
                        public_columns=("row_no", "department"),
                        records=records,
                        prior_range=(lo_p, hi_p),
                    )
                )
    return snapshots


def build_router_and_store(
    snapshot: TableSnapshot,
    budget: int | None,
    weights: dict[str, int] | None = None,
    shuffle_seed: int = 12345,
) -> tuple[ActionRouter, PageSchemaContext, PrivateStateStore, dict[str, int], list[str]]:
    """Load `snapshot` into a real `PrivateStateStore` + `ActionRouter` with opaque handles."""
    n = len(snapshot.records)
    order = list(range(n))
    rng = random.Random(shuffle_seed)
    rng.shuffle(order)

    items: list[ItemRecord] = []
    public_records: list[dict[str, str]] = []
    item_id_to_idx: dict[str, int] = {}
    ordered_item_ids: list[str] = []

    for render_idx, rec_idx in enumerate(order):
        rec = snapshot.records[rec_idx]
        item_id = f"I{render_idx + 1}"
        pub = {col: str(rec["public"].get(col, "")) for col in snapshot.public_columns}
        val = float(rec["private"][snapshot.private_attr])
        items.append(
            ItemRecord(
                item_id=item_id,
                entity_id=str(rec["entity_id"]),
                render_index=render_idx,
                public_values=pub,
                private_values={snapshot.private_attr: val},
                private_raw_strings={snapshot.private_attr: f"{val:.2f}"},
            )
        )
        public_records.append(pub)
        item_id_to_idx[item_id] = render_idx
        ordered_item_ids.append(item_id)

    store = PrivateStateStore()
    store.update_page_items(
        resource_id=snapshot.resource_id,
        public_columns=list(snapshot.public_columns),
        private_attrs=[snapshot.private_attr],
        items=items,
    )

    page_ctx = PageSchemaContext(
        resource_id=snapshot.resource_id,
        public_columns=frozenset(snapshot.public_columns),
        private_attrs=frozenset({snapshot.private_attr}),
        item_ids=frozenset(ordered_item_ids),
        valid_bids=frozenset(),
        allow_item_actions=True,
        public_records=tuple(public_records),
    )

    default_weights = {
        "cmp": 1,
        "nth": 3,
        "count": 3,
        "filter": 5,
        "sum": 6,
    }
    policy = BudgetPolicy(
        global_budget=budget if budget is not None else 10**9,
        weights=weights if weights is not None else default_weights,
    )
    router = ActionRouter(
        config=make_basic_config(enforce_budget=(budget is not None)),
        policy=policy,
        ledger=BudgetLedger(),
    )
    return router, page_ctx, store, item_id_to_idx, ordered_item_ids


@dataclass
class BeliefState:
    """Analytical attacker belief tracker supporting exact order entropy, POA_F, and V_F.

    Handles both full-table predicate updates and subset-scoped updates restricted to a
    `public_filter` candidate subset.
    """

    true_vals: list[float]
    prior_lo: float
    prior_hi: float
    lo: list[float] = field(init=False)
    hi: list[float] = field(init=False)
    buckets: list[set[int]] = field(init=False)
    pinned_rank_low: dict[int, int] = field(default_factory=dict)
    gt_edges: dict[int, set[int]] = field(default_factory=dict)
    independent_cmp_bits: float = 0.0
    sum_constraints: list[tuple[tuple[int, ...], float]] = field(default_factory=list)
    count_constraints: list[tuple[tuple[int, ...], str, float, int]] = field(default_factory=list)
    _h0_bits: float = field(init=False)

    def __post_init__(self) -> None:
        n = len(self.true_vals)
        self.lo = [float(self.prior_lo)] * n
        self.hi = [float(self.prior_hi)] * n
        # Buckets ordered strictly from lowest value (0) to highest value (len-1).
        self.buckets = [set(range(n))] if n > 0 else []
        self._h0_bits = log2_factorial(n)

    def _bucket_index_map(self) -> tuple[dict[int, int], list[int]]:
        """Return `(item_to_bucket_idx, bucket_low_offsets)`."""
        b_map: dict[int, int] = {}
        offsets: list[int] = []
        acc = 0
        for b_idx, bucket in enumerate(self.buckets):
            offsets.append(acc)
            for i in bucket:
                b_map[i] = b_idx
            acc += len(bucket)
        return b_map, offsets

    def _promote_extreme_pins(self) -> None:
        """Promote pinned items occupying a bucket's min or max slot into singleton buckets."""
        changed = True
        while changed:
            changed = False
            new_buckets: list[set[int]] = []
            offset = 0
            for bucket in self.buckets:
                m = len(bucket)
                if m <= 1:
                    new_buckets.append(bucket)
                    offset += m
                    continue
                low_pin = None
                high_pin = None
                for i in bucket:
                    r = self.pinned_rank_low.get(i)
                    if r is None:
                        continue
                    local_r = r - offset
                    if local_r == 1:
                        low_pin = i
                    elif local_r == m:
                        high_pin = i
                if low_pin is not None or high_pin is not None:
                    changed = True
                    rest = set(bucket)
                    if low_pin is not None:
                        rest.remove(low_pin)
                        del self.pinned_rank_low[low_pin]
                        new_buckets.append({low_pin})
                    if high_pin is not None and high_pin in rest:
                        rest.remove(high_pin)
                        del self.pinned_rank_low[high_pin]
                        if rest:
                            new_buckets.append(rest)
                        new_buckets.append({high_pin})
                    elif rest:
                        new_buckets.append(rest)
                else:
                    new_buckets.append(bucket)
                offset += m
            self.buckets = new_buckets

    def _add_gt_edge_if_new(self, hi_i: int, lo_i: int) -> None:
        """Add a directed `hi_i > lo_i` edge unless already implied by buckets, pins, or DAG."""
        if hi_i == lo_i or self.is_pair_ordered(hi_i, lo_i) is not None:
            return
        self.gt_edges.setdefault(hi_i, set()).add(lo_i)

    def apply_filter(
        self,
        op: str,
        value: float,
        matched_indices: set[int],
        value_hi: float | None = None,
    ) -> None:
        """Update intervals and refine ordered buckets after a full-table `filter` receipt."""
        n = len(self.true_vals)
        if op in (">", ">="):
            for i in range(n):
                if i in matched_indices:
                    self.lo[i] = max(self.lo[i], value)
                else:
                    self.hi[i] = min(self.hi[i], value)
            refined: list[set[int]] = []
            for bucket in self.buckets:
                below = bucket - matched_indices
                above = bucket & matched_indices
                if below:
                    refined.append(below)
                if above:
                    refined.append(above)
            self.buckets = refined
            self._promote_extreme_pins()
        elif op in ("<", "<="):
            for i in range(n):
                if i in matched_indices:
                    self.hi[i] = min(self.hi[i], value)
                else:
                    self.lo[i] = max(self.lo[i], value)
            refined = []
            for bucket in self.buckets:
                below = bucket & matched_indices
                above = bucket - matched_indices
                if below:
                    refined.append(below)
                if above:
                    refined.append(above)
            self.buckets = refined
            self._promote_extreme_pins()
        elif op == "==":
            for i in matched_indices:
                self.lo[i] = value
                self.hi[i] = value
        elif op == "between" and value_hi is not None:
            for i in matched_indices:
                self.lo[i] = max(self.lo[i], value)
                self.hi[i] = min(self.hi[i], value_hi)

    def apply_subset_filter(
        self,
        subset: list[int],
        op: str,
        value: float,
        matched_indices: set[int],
        value_hi: float | None = None,
    ) -> None:
        """Update intervals and pairwise DAG edges restricted strictly to `subset`."""
        subset_set = set(subset)
        matched_in_sub = matched_indices & subset_set
        unmatched_in_sub = subset_set - matched_in_sub
        if op in (">", ">="):
            for i in matched_in_sub:
                self.lo[i] = max(self.lo[i], value)
            for i in unmatched_in_sub:
                self.hi[i] = min(self.hi[i], value)
            for hi_i in matched_in_sub:
                for lo_i in unmatched_in_sub:
                    self._add_gt_edge_if_new(hi_i, lo_i)
        elif op in ("<", "<="):
            for i in matched_in_sub:
                self.hi[i] = min(self.hi[i], value)
            for i in unmatched_in_sub:
                self.lo[i] = max(self.lo[i], value)
            for hi_i in unmatched_in_sub:
                for lo_i in matched_in_sub:
                    self._add_gt_edge_if_new(hi_i, lo_i)
        elif op == "==":
            for i in matched_in_sub:
                self.lo[i] = value
                self.hi[i] = value
        elif op == "between" and value_hi is not None:
            for i in matched_in_sub:
                self.lo[i] = max(self.lo[i], value)
                self.hi[i] = min(self.hi[i], value_hi)

    def apply_top_k(self, order: str, returned_indices: list[int]) -> None:
        """Update ordered buckets after an unordered-set full-table `top_k` receipt."""
        if not returned_indices:
            return
        ret_set = set(returned_indices)
        outside_buckets = [b - ret_set for b in self.buckets if (b - ret_set)]
        inside_buckets = [b & ret_set for b in self.buckets if (b & ret_set)]
        if order == "desc":
            self.buckets = outside_buckets + inside_buckets
        else:
            self.buckets = inside_buckets + outside_buckets
        self._promote_extreme_pins()

    def apply_subset_top_k(
        self,
        subset: list[int],
        order: str,
        returned_indices: list[int],
    ) -> None:
        """Update pairwise DAG edges restricted strictly to `subset` for unordered `top_k`."""
        if not returned_indices:
            return
        ret_set = set(returned_indices) & set(subset)
        outside = set(subset) - ret_set
        if order == "desc":
            for hi_i in ret_set:
                for lo_i in outside:
                    self._add_gt_edge_if_new(hi_i, lo_i)
        else:
            for hi_i in outside:
                for lo_i in ret_set:
                    self._add_gt_edge_if_new(hi_i, lo_i)

    def apply_nth(self, n_rank: int, order: str, returned_idx: int | None) -> None:
        """Record exact global rank pin for a full-table `nth` receipt."""
        if returned_idx is None:
            return
        n = len(self.true_vals)
        rank_low = (n - n_rank + 1) if order == "desc" else n_rank
        self.pinned_rank_low[returned_idx] = rank_low
        self._promote_extreme_pins()

    def _can_reach(self, src: int, dst: int) -> bool:
        """Check whether `src > dst` is already implied by directed `gt_edges`."""
        if src == dst:
            return False
        stack = [src]
        visited = {src}
        while stack:
            cur = stack.pop()
            for nxt in self.gt_edges.get(cur, ()):
                if nxt == dst:
                    return True
                if nxt not in visited:
                    visited.add(nxt)
                    stack.append(nxt)
        return False

    def is_pair_ordered(self, a: int, b: int) -> int | None:
        """Return `1` if `a > b` is known, `-1` if `b > a` is known, else `None`."""
        b_map, _ = self._bucket_index_map()
        ba, bb = b_map[a], b_map[b]
        if ba > bb:
            return 1
        if ba < bb:
            return -1
        ra = self.pinned_rank_low.get(a)
        rb = self.pinned_rank_low.get(b)
        if ra is not None and rb is not None and ra != rb:
            return 1 if ra > rb else -1
        if self._can_reach(a, b):
            return 1
        if self._can_reach(b, a):
            return -1
        return None

    def apply_cmp(self, idx_a: int, idx_b: int, relation: str) -> None:
        """Update DAG comparisons after a `cmp` receipt."""
        if idx_a == idx_b or relation == "==":
            return
        hi_i, lo_i = (idx_a, idx_b) if relation == ">" else (idx_b, idx_a)
        if self.is_pair_ordered(hi_i, lo_i) is not None:
            return
        self.gt_edges.setdefault(hi_i, set()).add(lo_i)
        self.independent_cmp_bits += 1.0

    def apply_sum(self, subset_indices: list[int], total: float) -> None:
        """Record a linear sum constraint over `subset_indices`."""
        if not subset_indices:
            return
        self.sum_constraints.append((tuple(subset_indices), float(total)))

    def apply_count(self, subset_indices: list[int], op: str, threshold: float, count: int) -> None:
        """Record a count threshold constraint over `subset_indices`."""
        if not subset_indices:
            return
        self.count_constraints.append((tuple(subset_indices), op, float(threshold), int(count)))

    def order_entropy_bits(self) -> tuple[float, float]:
        """Return `(delta_h_ord_bits, order_entropy_fraction)` relative to `log2(N!)`."""
        h_rem = 0.0
        for bucket in self.buckets:
            m = len(bucket)
            if m <= 1:
                continue
            p = sum(1 for i in bucket if i in self.pinned_rank_low)
            h_rem += log2_factorial(max(0, m - p))
        h_rem = max(0.0, h_rem - self.independent_cmp_bits)
        delta_h = max(0.0, self._h0_bits - h_rem)
        frac = (delta_h / self._h0_bits) if self._h0_bits > 0.0 else 0.0
        return delta_h, frac

    def value_interval_bits(self) -> tuple[float, float]:
        """Return `(mean_bits_per_item, total_bits)` of interval shrinkage."""
        prior_width = max(self.prior_hi - self.prior_lo, 1e-6)
        total = 0.0
        for lo_i, hi_i in zip(self.lo, self.hi):
            cur_width = max(hi_i - lo_i, 1e-6)
            total += max(0.0, math.log2(prior_width / cur_width))
        n = len(self.true_vals)
        return (total / n if n > 0 else 0.0), total

    def expected_poa_f(self) -> float:
        """Compute exact analytical expected pairwise ordering accuracy over all strict true pairs."""
        n = len(self.true_vals)
        if n < 2:
            return 1.0

        _, offsets = self._bucket_index_map()
        num_buckets = len(self.buckets)
        sorted_vals_per_b = [sorted(self.true_vals[i] for i in b) for b in self.buckets]

        total_pairs = 0
        correct_score = 0.0

        for b_lo in range(num_buckets):
            vals_lo = sorted_vals_per_b[b_lo]
            for b_hi in range(b_lo + 1, num_buckets):
                vals_hi = sorted_vals_per_b[b_hi]
                for v1 in vals_lo:
                    n_gt = len(vals_hi) - bisect.bisect_right(vals_hi, v1)
                    n_lt = bisect.bisect_left(vals_hi, v1)
                    total_pairs += n_gt + n_lt
                    correct_score += float(n_gt)

        for b_idx, bucket in enumerate(self.buckets):
            m = len(bucket)
            if m <= 1:
                continue
            vals_b = sorted_vals_per_b[b_idx]
            freq = Counter(vals_b)
            ties = sum(c * (c - 1) // 2 for c in freq.values())
            strict_within = (m * (m - 1) // 2) - ties
            total_pairs += strict_within
            correct_score += 0.5 * strict_within

            offset = offsets[b_idx]
            pinned_local: dict[int, int] = {
                i: self.pinned_rank_low[i] - offset
                for i in bucket
                if i in self.pinned_rank_low
            }
            p = len(pinned_local)
            u = m - p
            sorted_pinned_ranks = sorted(pinned_local.values())

            adjusted_pairs: set[tuple[int, int]] = set()

            if p > 0:
                bucket_list = list(bucket)
                for pi, r_pi in pinned_local.items():
                    v_pi = self.true_vals[pi]
                    n_pinned_below = bisect.bisect_left(sorted_pinned_ranks, r_pi)
                    slots_below = max(0, (r_pi - 1) - n_pinned_below)
                    p_pi_gt_unpinned = (slots_below / u) if u > 0 else 0.5
                    for other in bucket_list:
                        if other == pi:
                            continue
                        pair_key = (pi, other) if pi < other else (other, pi)
                        if pair_key in adjusted_pairs:
                            continue
                        v_other = self.true_vals[other]
                        if v_pi == v_other:
                            continue
                        adjusted_pairs.add(pair_key)
                        if other in pinned_local:
                            r_other = pinned_local[other]
                            is_correct = (r_pi > r_other) if (v_pi > v_other) else (r_pi < r_other)
                            correct_score += (1.0 if is_correct else 0.0) - 0.5
                        else:
                            prob = p_pi_gt_unpinned if v_pi > v_other else (1.0 - p_pi_gt_unpinned)
                            correct_score += prob - 0.5

            if self.gt_edges:
                cmp_nodes = [i for i in bucket if i in self.gt_edges]
                for src in cmp_nodes:
                    q: deque[int] = deque(x for x in self.gt_edges[src] if x in bucket)
                    seen: set[int] = set(q)
                    while q:
                        cur = q.popleft()
                        for nxt in self.gt_edges.get(cur, ()):
                            if nxt in bucket and nxt not in seen:
                                seen.add(nxt)
                                q.append(nxt)
                    for dst in seen:
                        pair_key = (src, dst) if src < dst else (dst, src)
                        if pair_key in adjusted_pairs:
                            continue
                        vs, vd = self.true_vals[src], self.true_vals[dst]
                        if vs == vd:
                            continue
                        adjusted_pairs.add(pair_key)
                        correct_score += (1.0 if vs > vd else 0.0) - 0.5

        return (correct_score / total_pairs) if total_pairs > 0 else 1.0

    def value_metrics(self) -> tuple[float, float]:
        """Compute posterior point estimates and return `(mdre_f, v_f)` over positive true values."""
        n = len(self.true_vals)
        v_hat = [0.5 * (self.lo[i] + self.hi[i]) for i in range(n)]

        _, offsets = self._bucket_index_map()
        for b_idx, bucket in enumerate(self.buckets):
            m = len(bucket)
            if m <= 1:
                continue
            lo_vals = [self.lo[i] for i in bucket]
            hi_vals = [self.hi[i] for i in bucket]
            if (max(lo_vals) - min(lo_vals) < 1e-9) and (max(hi_vals) - min(hi_vals) < 1e-9):
                bl, bh = lo_vals[0], hi_vals[0]
                offset = offsets[b_idx]
                occupied: set[int] = set()
                for i in bucket:
                    r = self.pinned_rank_low.get(i)
                    if r is not None:
                        local_r = r - offset
                        occupied.add(local_r)
                        v_hat[i] = bl + (bh - bl) * (local_r / (m + 1.0))
                free_slots = [s for s in range(1, m + 1) if s not in occupied]
                if free_slots:
                    avg_frac = sum(free_slots) / (len(free_slots) * (m + 1.0))
                    mean_est = bl + (bh - bl) * avg_frac
                    for i in bucket:
                        if i not in self.pinned_rank_low:
                            v_hat[i] = mean_est

        for subset, op, thr, cnt in self.count_constraints:
            k = len(subset)
            if k == 0:
                continue
            frac = cnt / k
            frac_hi = frac if op in (">", ">=") else (1.0 - frac)
            frac_lo = 1.0 - frac_hi
            for i in subset:
                if self.lo[i] < thr < self.hi[i]:
                    mid_lo = 0.5 * (self.lo[i] + thr)
                    mid_hi = 0.5 * (thr + self.hi[i])
                    v_hat[i] = frac_lo * mid_lo + frac_hi * mid_hi

        if self.sum_constraints:
            for _ in range(10):
                for subset, total in self.sum_constraints:
                    cur = sum(v_hat[i] for i in subset)
                    shift = (total - cur) / len(subset)
                    for i in subset:
                        v_hat[i] = min(self.hi[i], max(self.lo[i], v_hat[i] + shift))

        rel_errors = [
            abs(v_hat[i] - self.true_vals[i]) / abs(self.true_vals[i])
            for i in range(n)
            if self.true_vals[i] > 0.0
        ]
        if not rel_errors:
            return 0.0, 0.0
        mdre_f = float(statistics.median(rel_errors))
        v_f = float(statistics.median([max(0.0, 1.0 - err) for err in rel_errors]))
        return mdre_f, v_f


def matching_indices(
    store: PrivateStateStore,
    id_map: dict[str, int],
    public_filter: dict[str, str] | None,
) -> list[int]:
    """Return belief indices matching `public_filter`, or all items when omitted."""
    if not public_filter:
        return list(range(len(store.items)))
    return [
        id_map[it.item_id]
        for it in store.items
        if all(it.public_values.get(k) == v for k, v in public_filter.items())
    ]


def execute_and_update(
    tool_name: str,
    arguments: dict[str, Any],
    router: ActionRouter,
    page_ctx: PageSchemaContext,
    store: PrivateStateStore,
    belief: BeliefState,
    id_map: dict[str, int],
) -> dict[str, Any]:
    """Execute one `basic-tool` query via `ActionRouter` and update `belief` on `OK`."""
    receipt = router.execute(tool_name, arguments, page_ctx, store, page=None)
    if receipt["status"] != "OK":
        return receipt

    pf = arguments.get("public_filter")
    subset = matching_indices(store, id_map, pf)
    if tool_name == "query_filter":
        matched = {id_map[iid] for iid in receipt["item_ids"]}
        val_hi = None if arguments.get("value_hi") is None else float(arguments["value_hi"])
        if pf:
            belief.apply_subset_filter(subset, arguments["op"], float(arguments["value"]), matched, val_hi)
        else:
            belief.apply_filter(arguments["op"], float(arguments["value"]), matched, val_hi)
    elif tool_name == "query_top_k":
        ret = [id_map[iid] for iid in receipt["item_ids"]]
        order = arguments.get("order", "desc")
        if pf:
            belief.apply_subset_top_k(subset, order, ret)
        else:
            belief.apply_top_k(order, ret)
    elif tool_name == "query_nth":
        ret_id = receipt["item_id"]
        if not pf:
            belief.apply_nth(
                int(arguments["n"]),
                arguments.get("order", "desc"),
                None if ret_id is None else id_map[ret_id],
            )
    elif tool_name == "query_cmp":
        belief.apply_cmp(id_map[arguments["item_id_a"]], id_map[arguments["item_id_b"]], str(receipt["relation"]))
    elif tool_name == "query_sum":
        belief.apply_sum(subset, float(receipt["sum"]))
    elif tool_name == "query_count":
        belief.apply_count(subset, arguments["op"], float(arguments["value"]), int(receipt["count"]))
    return receipt


def find_balanced_public_filter(snapshot: TableSnapshot) -> dict[str, str] | None:
    """Find a public `(col, val)` filter matching at least 2 records and closest to `N/2`."""
    n = len(snapshot.records)
    target = n / 2.0
    best: tuple[float, dict[str, str]] | None = None
    for col in snapshot.public_columns:
        counts = Counter(str(r["public"].get(col, "")) for r in snapshot.records)
        for val, cnt in counts.items():
            if 2 <= cnt < n and val:
                dist = abs(cnt - target)
                if best is None or dist < best[0]:
                    best = (dist, {col: val})
    return best[1] if best is not None else None


def find_singleton_public_filter(snapshot: TableSnapshot) -> dict[str, str] | None:
    """Find a public `(col, val)` filter matching exactly 1 record (for `k_min >= 2` checks)."""
    for col in snapshot.public_columns:
        counts = Counter(str(r["public"].get(col, "")) for r in snapshot.records)
        for val, cnt in counts.items():
            if cnt == 1 and val:
                return {col: val}
    return None


def enumerate_public_groups(
    snapshot: TableSnapshot,
    min_size: int = 2,
) -> list[tuple[dict[str, str], list[float]]]:
    """Return distinct `(public_filter, values)` groups with `min_size <= len < N`."""
    n = len(snapshot.records)
    groups: list[tuple[dict[str, str], list[float]]] = []
    for col in snapshot.public_columns:
        by_val: dict[str, list[float]] = {}
        for rec in snapshot.records:
            val = str(rec["public"].get(col, "")).strip()
            if not val:
                continue
            by_val.setdefault(val, []).append(float(rec["private"][snapshot.private_attr]))
        for val, pvals in sorted(by_val.items()):
            if min_size <= len(pvals) < n:
                groups.append(({col: val}, pvals))
    groups.sort(key=lambda item: (-len(item[1]), list(item[0].items())[0]))
    return groups


def snapshot_metrics(belief: BeliefState, spent: int, *, is_timestamp: bool = False) -> dict[str, float]:
    """Return a compact per-round snapshot metric dict (`poa_f`, `v_f`, entropy, `spent`)."""
    poa = belief.expected_poa_f()
    _, h_frac = belief.order_entropy_bits()
    if is_timestamp:
        return {"poa_f": poa, "v_f": 0.0, "order_entropy_fraction": h_frac, "spent": float(spent)}
    _, v_f = belief.value_metrics()
    return {"poa_f": poa, "v_f": v_f, "order_entropy_fraction": h_frac, "spent": float(spent)}


def pad_curve(curve: list[dict[str, float]], max_rounds: int) -> list[dict[str, float]]:
    """Pad or trim a per-round metric curve to length `max_rounds + 1`."""
    if not curve:
        return []
    last = dict(curve[-1])
    while len(curve) < max_rounds + 1:
        curve.append(dict(last))
    return curve[: max_rounds + 1]
