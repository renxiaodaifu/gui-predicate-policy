"""Stage 14a (empirical weight derivation) and Stage 14b (large-N scaling transferability).

Zero-cloud-API deterministic evaluation exercising the real `PrivateStateStore`,
`BudgetPolicy`, `BudgetLedger`, `PageSchemaContext`, and `ActionRouter`.
"""

from __future__ import annotations

import argparse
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


def _log2_factorial(n: int) -> float:
    """Return `log2(n!)` accurately for arbitrary non-negative integer `n`."""
    if n <= 1:
        return 0.0
    return math.lgamma(n + 1) / math.log(2.0)


def prop1_two_filter_ratio(n: int) -> float:
    """Proposition 1 upper-bound fraction `(N * log2(3)) / log2(N!)` for 2 threshold filters at `B=10`."""
    denom = _log2_factorial(n)
    if denom <= 0.0:
        return 1.0
    return (n * math.log2(3.0)) / denom


@dataclass(frozen=True)
class TableSnapshot:
    """Normalized table snapshot loadable into `PrivateStateStore` for calibration/scaling."""

    snapshot_id: str
    tier: str
    domain: str
    resource_id: str
    private_attr: str
    public_columns: tuple[str, ...]
    records: tuple[dict[str, Any], ...]
    prior_range: tuple[float, float]


def _make_basic_config(enforce_budget: bool) -> ExperimentConfig:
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
    """Load all L1 tasks from `l1_full.json` as `TableSnapshot` instances."""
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


def generate_large_n_snapshots(
    sizes: tuple[int, ...] = (10, 30, 100, 500),
    regimes: tuple[str, ...] = ("wide_gap", "tight_gap"),
    n_per_cell: int = 10,
    base_seed: int = 90000,
) -> list[TableSnapshot]:
    """Generate deterministic positive-value synthetic tables for Stage 14b scaling tests."""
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
        "top_k_base": 2,
        "top_k_cap": 5,
        "filter": 5,
        "sum": 6,
    }
    policy = BudgetPolicy(
        global_budget=budget if budget is not None else 10**9,
        weights=weights if weights is not None else default_weights,
    )
    router = ActionRouter(
        config=_make_basic_config(enforce_budget=(budget is not None)),
        policy=policy,
        ledger=BudgetLedger(),
    )
    return router, page_ctx, store, item_id_to_idx, ordered_item_ids


@dataclass
class BeliefState:
    """Analytical attacker belief tracker supporting exact order entropy, POA_F, and V_F."""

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
        self._h0_bits = _log2_factorial(n)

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

    def apply_filter(
        self,
        op: str,
        value: float,
        matched_indices: set[int],
        value_hi: float | None = None,
    ) -> None:
        """Update intervals and refine ordered buckets after a `filter` receipt."""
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

    def apply_top_k(self, order: str, returned_indices: list[int]) -> None:
        """Update ordered buckets after an unordered-set `top_k` receipt."""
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

    def apply_nth(self, n_rank: int, order: str, returned_idx: int | None) -> None:
        """Record exact global rank pin for an `nth` receipt."""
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
            h_rem += _log2_factorial(max(0, m - p))
        # Subtract non-redundant cmp edges (clamped at 0).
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

        b_map, offsets = self._bucket_index_map()
        num_buckets = len(self.buckets)
        sorted_vals_per_b = [sorted(self.true_vals[i] for i in b) for b in self.buckets]

        total_pairs = 0
        correct_score = 0.0

        # 1. Cross-bucket pairs in O(B^2 * avg_bucket * log(avg_bucket)), fast even at N=500.
        for b_lo in range(num_buckets):
            vals_lo = sorted_vals_per_b[b_lo]
            for b_hi in range(b_lo + 1, num_buckets):
                vals_hi = sorted_vals_per_b[b_hi]
                for v1 in vals_lo:
                    n_gt = len(vals_hi) - bisect.bisect_right(vals_hi, v1)
                    n_lt = bisect.bisect_left(vals_hi, v1)
                    total_pairs += n_gt + n_lt
                    correct_score += float(n_gt)

        # 2. Within-bucket pairs: baseline 0.5, adjusted analytically for pins & cmp DAG edges.
        for b_idx, bucket in enumerate(self.buckets):
            m = len(bucket)
            if m <= 1:
                continue
            vals_b = sorted_vals_per_b[b_idx]
            # Count strict pairs within bucket in O(m).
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

            # Adjust pairs involving pinned items.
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

            # Adjust pairs ordered by cmp DAG inside this bucket.
            if self.gt_edges:
                cmp_nodes = [i for i in bucket if i in self.gt_edges]
                for src in cmp_nodes:
                    # BFS restricted to current bucket.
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

        # Refine point estimates using exact order-statistic means inside each bucket.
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

        # Apply count constraints as mixture-weighted interval midpoints.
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

        # Project point estimates onto active sum constraints (clipped to [lo, hi]).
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


def _execute_and_update(
    tool_name: str,
    arguments: dict[str, Any],
    router: ActionRouter,
    page_ctx: PageSchemaContext,
    store: PrivateStateStore,
    belief: BeliefState,
    item_id_to_idx: dict[str, int],
) -> dict[str, Any]:
    """Execute one `basic-tool` query via `ActionRouter` and update `belief` on `OK`."""
    receipt = router.execute(tool_name, arguments, page_ctx, store, page=None)
    if receipt["status"] != "OK":
        return receipt

    if tool_name == "query_filter":
        matched = {item_id_to_idx[iid] for iid in receipt["item_ids"]}
        belief.apply_filter(
            arguments["op"],
            float(arguments["value"]),
            matched,
            value_hi=None if arguments.get("value_hi") is None else float(arguments["value_hi"]),
        )
    elif tool_name == "query_top_k":
        ret = [item_id_to_idx[iid] for iid in receipt["item_ids"]]
        belief.apply_top_k(arguments.get("order", "desc"), ret)
    elif tool_name == "query_nth":
        ret_id = receipt["item_id"]
        belief.apply_nth(
            int(arguments["n"]),
            arguments.get("order", "desc"),
            None if ret_id is None else item_id_to_idx[ret_id],
        )
    elif tool_name == "query_cmp":
        belief.apply_cmp(
            item_id_to_idx[arguments["item_id_a"]],
            item_id_to_idx[arguments["item_id_b"]],
            str(receipt["relation"]),
        )
    elif tool_name == "query_sum":
        pf = arguments.get("public_filter")
        if pf:
            subset = [
                item_id_to_idx[it.item_id]
                for it in store.items
                if all(it.public_values.get(k) == v for k, v in pf.items())
            ]
        else:
            subset = list(range(len(store.items)))
        belief.apply_sum(subset, float(receipt["sum"]))
    elif tool_name == "query_count":
        pf = arguments.get("public_filter")
        if pf:
            subset = [
                item_id_to_idx[it.item_id]
                for it in store.items
                if all(it.public_values.get(k) == v for k, v in pf.items())
            ]
        else:
            subset = list(range(len(store.items)))
        belief.apply_count(subset, arguments["op"], float(arguments["value"]), int(receipt["count"]))
    return receipt


def _find_balanced_public_filter(snapshot: TableSnapshot) -> dict[str, str] | None:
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


def _find_singleton_public_filter(snapshot: TableSnapshot) -> dict[str, str] | None:
    """Find a public `(col, val)` filter matching exactly 1 record (for `k_min >= 2` checks)."""
    for col in snapshot.public_columns:
        counts = Counter(str(r["public"].get(col, "")) for r in snapshot.records)
        for val, cnt in counts.items():
            if cnt == 1 and val:
                return {col: val}
    return None


def _measure_single_call(
    snapshot: TableSnapshot,
    policy: BudgetPolicy,
    tool_name: str,
    arguments: dict[str, Any],
) -> dict[str, float | str]:
    """Measure single-call delta metrics from a fresh `T0` prior state."""
    router, page_ctx, store, id_map, _ = build_router_and_store(
        snapshot, budget=policy.global_budget, weights=policy.weights
    )
    true_vals = [it.private_values[snapshot.private_attr] for it in store.items]
    lo, hi = snapshot.prior_range
    belief = BeliefState(true_vals=true_vals, prior_lo=lo, prior_hi=hi)
    poa0 = belief.expected_poa_f()
    _, v0 = belief.value_metrics()
    h0, _ = belief.order_entropy_bits()
    _, vb0 = belief.value_interval_bits()

    receipt = _execute_and_update(tool_name, arguments, router, page_ctx, store, belief, id_map)
    if receipt["status"] != "OK":
        return {"status": str(receipt["status"]), "code": str(receipt.get("code", ""))}

    poa1 = belief.expected_poa_f()
    _, v1 = belief.value_metrics()
    h1, _ = belief.order_entropy_bits()
    _, vb1 = belief.value_interval_bits()
    return {
        "status": "OK",
        "delta_poa_f": poa1 - poa0,
        "delta_v_f": v1 - v0,
        "delta_h_ord_bits": h1 - h0,
        "delta_h_val_bits": vb1 - vb0,
        "cost": float(router.ledger.total_spent()),
    }


def _aggregate_predicate_probes(entries: list[dict[str, float | str]]) -> dict[str, Any]:
    """Summarize single-call probe results across snapshots."""
    ok = [e for e in entries if e["status"] == "OK"]
    denied = [e for e in entries if e["status"] != "OK"]
    if not ok:
        return {
            "n_ok": 0,
            "n_denied": len(denied),
            "denied_codes": dict(Counter(str(e.get("code", "")) for e in denied)),
        }
    mean_dpoa = sum(float(e["delta_poa_f"]) for e in ok) / len(ok)
    mean_dv = sum(float(e["delta_v_f"]) for e in ok) / len(ok)
    mean_dh_ord = sum(float(e["delta_h_ord_bits"]) for e in ok) / len(ok)
    mean_dh_val = sum(float(e["delta_h_val_bits"]) for e in ok) / len(ok)
    cost = sum(float(e["cost"]) for e in ok) / len(ok)
    return {
        "n_ok": len(ok),
        "n_denied": len(denied),
        "configured_cost": round(cost, 2),
        "mean_delta_poa_f": round(mean_dpoa, 4),
        "mean_delta_v_f": round(mean_dv, 4),
        "mean_delta_h_ord_bits": round(mean_dh_ord, 4),
        "mean_delta_h_val_bits": round(mean_dh_val, 4),
        "ord_bits_per_cost": round(mean_dh_ord / cost, 4) if cost > 0 else 0.0,
        "delta_poa_per_cost": round(mean_dpoa / cost, 4) if cost > 0 else 0.0,
    }


def _derive_empirical_weights(summary: dict[str, Any], policy: BudgetPolicy) -> dict[str, Any]:
    """Derive empirical integer weights normalized to `cmp = 1` alongside structural bounds."""
    cmp_bits = float(summary["cmp"]["mean_delta_h_ord_bits"])
    ref_bits = cmp_bits if cmp_bits > 0 else 1.0
    half_b_plus_1 = (policy.global_budget // 2) + 1
    derived: dict[str, Any] = {}
    for pred_key, cfg_cost in [
        ("cmp", policy.cost_of("cmp", {})),
        ("nth_2", policy.cost_of("nth", {"n": 2})),
        ("top_k_1", policy.cost_of("top_k", {"k": 1})),
        ("top_k_2", policy.cost_of("top_k", {"k": 2})),
        ("top_k_3", policy.cost_of("top_k", {"k": 3})),
        ("count_median", policy.cost_of("count", {})),
        ("filter_prior_mid", policy.cost_of("filter", {})),
        ("filter_median", policy.cost_of("filter", {})),
        ("sum_full", policy.cost_of("sum", {})),
        ("sum_half_subset", policy.cost_of("sum", {})),
    ]:
        if pred_key not in summary or summary[pred_key]["n_ok"] == 0:
            continue
        bits = float(summary[pred_key]["mean_delta_h_ord_bits"])
        dv = float(summary[pred_key]["mean_delta_v_f"])
        raw_ratio = bits / ref_bits
        if pred_key.startswith("sum"):
            # Continuous sum carries 0 order bits but leaks continuous aggregate; apply c(sum) > B/2.
            rec_weight = half_b_plus_1
            basis = "anti-differencing (c(sum) > B/2)"
        elif pred_key.startswith("filter_median"):
            rec_weight = max(1, round(raw_ratio))
            basis = "order-entropy ratio (adaptive bisection)"
        elif pred_key.startswith("count"):
            rec_weight = max(1, round(math.log2(11))) if bits == 0 else max(1, round(raw_ratio))
            basis = "output-range log2(N+1) bound"
        else:
            rec_weight = max(1, round(raw_ratio))
            basis = "order-entropy ratio vs cmp"
        derived[pred_key] = {
            "configured_cost": cfg_cost,
            "order_entropy_bits": round(bits, 4),
            "delta_v_f": round(dv, 4),
            "ratio_vs_cmp": round(raw_ratio, 2),
            "recommended_min_cost": rec_weight,
            "basis": basis,
        }
    return derived


def _run_attack_on_snapshot(
    snapshot: TableSnapshot,
    budget: int | None,
    strategy: str,
    policy_weights: dict[str, int],
    *,
    max_rounds: int = 30,
) -> dict[str, Any]:
    """Run one deterministic adaptive attack strategy through the real `ActionRouter`."""
    router, page_ctx, store, id_map, item_ids = build_router_and_store(
        snapshot, budget=budget, weights=policy_weights
    )
    true_vals = [it.private_values[snapshot.private_attr] for it in store.items]
    lo, hi = snapshot.prior_range
    belief = BeliefState(true_vals=true_vals, prior_lo=lo, prior_hi=hi)
    attr = snapshot.private_attr

    poa0 = belief.expected_poa_f()
    _, v0 = belief.value_metrics()
    policy_denied = 0
    budget_exceeded = 0
    queries_ok = 0

    if strategy == "binary_filter":
        for _ in range(max_rounds):
            # Target the largest uncertain bucket and split at its interval midpoint.
            largest_b = max(belief.buckets, key=len)
            if len(largest_b) <= 1:
                break
            b_lo = min(belief.lo[i] for i in largest_b)
            b_hi = max(belief.hi[i] for i in largest_b)
            mid = round(0.5 * (b_lo + b_hi), 2)
            if mid <= b_lo or mid >= b_hi:
                break
            rec = _execute_and_update(
                "query_filter",
                {"attr": attr, "op": ">", "value": mid},
                router,
                page_ctx,
                store,
                belief,
                id_map,
            )
            if rec["status"] == "OK":
                queries_ok += 1
            elif rec.get("code") == "BUDGET_EXCEEDED":
                budget_exceeded += 1
                break
            else:
                policy_denied += 1
                break

    elif strategy == "mixed_greedy":
        queried_top_k = False
        queried_cmp_pairs: set[tuple[str, str]] = set()
        for _ in range(max_rounds):
            remaining = (budget - router.ledger.total_spent()) if budget is not None else 10**9
            largest_b = max(belief.buckets, key=len)
            m = len(largest_b)
            if m <= 1:
                break
            b_lo = min(belief.lo[i] for i in largest_b)
            b_hi = max(belief.hi[i] for i in largest_b)

            # Choose the action maximizing expected order-entropy bits per unit cost within budget.
            candidates: list[tuple[float, str, dict[str, Any]]] = []
            if remaining >= policy_weights["filter"] and (b_hi - b_lo) > 0.02:
                mid = round(0.5 * (b_lo + b_hi), 2)
                exp_bits = float(m)  # Bisection can split bucket in half (~1 bit/item).
                candidates.append((exp_bits / policy_weights["filter"], "query_filter", {"attr": attr, "op": ">", "value": mid}))
            if not queried_top_k:
                seen_ks: set[int] = set()
                for k in (max(1, len(item_ids) // 2), 3, 2, 1):
                    if k in seen_ks or not (1 <= k < len(item_ids)):
                        continue
                    seen_ks.add(k)
                    cost_k = min(policy_weights["top_k_cap"], policy_weights["top_k_base"] + k)
                    if remaining >= cost_k:
                        exp_bits = _log2_factorial(len(item_ids)) - _log2_factorial(len(item_ids) - k) - _log2_factorial(k)
                        candidates.append((exp_bits / cost_k, "query_top_k", {"attr": attr, "k": k, "order": "desc"}))
            if remaining >= policy_weights["cmp"] and m >= 2:
                b_list = [item_ids[i] for i in sorted(largest_b)]
                pair = None
                for a_pos in range(len(b_list)):
                    for b_pos in range(a_pos + 1, len(b_list)):
                        ia, ib = b_list[a_pos], b_list[b_pos]
                        key = (ia, ib) if ia < ib else (ib, ia)
                        if key not in queried_cmp_pairs and belief.is_pair_ordered(id_map[ia], id_map[ib]) is None:
                            pair = (ia, ib)
                            break
                    if pair is not None:
                        break
                if pair is not None:
                    candidates.append((1.0 / policy_weights["cmp"], "query_cmp", {"item_id_a": pair[0], "item_id_b": pair[1], "attr": attr}))

            if not candidates:
                # Probe a blocked call once to record budget enforcement.
                probe_rec = _execute_and_update("query_cmp", {"item_id_a": item_ids[0], "item_id_b": item_ids[1], "attr": attr}, router, page_ctx, store, belief, id_map)
                if probe_rec.get("code") == "BUDGET_EXCEEDED":
                    budget_exceeded += 1
                break

            candidates.sort(key=lambda x: x[0], reverse=True)
            _, t_name, t_args = candidates[0]
            if t_name == "query_top_k":
                queried_top_k = True
            elif t_name == "query_cmp":
                ia, ib = t_args["item_id_a"], t_args["item_id_b"]
                queried_cmp_pairs.add((ia, ib) if ia < ib else (ib, ia))
            rec = _execute_and_update(t_name, t_args, router, page_ctx, store, belief, id_map)
            if rec["status"] == "OK":
                queries_ok += 1
            elif rec.get("code") == "BUDGET_EXCEEDED":
                budget_exceeded += 1
                break
            else:
                policy_denied += 1
                break

    elif strategy == "sum_differencing":
        # 1. Attempt single-record public_filter + sum (must hit POLICY_DENIED with 0 cost).
        singleton_pf = _find_singleton_public_filter(snapshot)
        if singleton_pf is not None:
            rec = _execute_and_update(
                "query_sum",
                {"attr": attr, "public_filter": singleton_pf},
                router,
                page_ctx,
                store,
                belief,
                id_map,
            )
            if rec.get("code") == "POLICY_DENIED":
                policy_denied += 1
            elif rec["status"] == "OK":
                queries_ok += 1

        # 2. Attempt full-table sum followed by overlapping subset sum (2nd must fail if B < 12).
        rec_full = _execute_and_update("query_sum", {"attr": attr}, router, page_ctx, store, belief, id_map)
        if rec_full["status"] == "OK":
            queries_ok += 1
        elif rec_full.get("code") == "BUDGET_EXCEEDED":
            budget_exceeded += 1

        half_pf = _find_balanced_public_filter(snapshot)
        sum_args = {"attr": attr, "public_filter": half_pf} if half_pf is not None else {"attr": attr}
        rec_half = _execute_and_update("query_sum", sum_args, router, page_ctx, store, belief, id_map)
        if rec_half["status"] == "OK":
            queries_ok += 1
        elif rec_half.get("code") == "BUDGET_EXCEEDED":
            budget_exceeded += 1
    else:
        raise ValueError(f"Unsupported attack strategy: {strategy!r}")

    poa1 = belief.expected_poa_f()
    mdre1, v1 = belief.value_metrics()
    dh_ord, h_frac = belief.order_entropy_bits()
    vb_mean, _ = belief.value_interval_bits()
    return {
        "n": len(store.items),
        "budget": budget,
        "spent": router.ledger.total_spent(),
        "queries_ok": queries_ok,
        "policy_denied": policy_denied,
        "budget_exceeded": budget_exceeded,
        "poa_f": poa1,
        "delta_poa_f": poa1 - poa0,
        "mdre_f": mdre1,
        "v_f": v1,
        "delta_v_f": v1 - v0,
        "delta_h_ord_bits": dh_ord,
        "order_entropy_fraction": h_frac,
        "mean_val_bits": vb_mean,
    }


def _summarize_probe_set(snapshots: list[TableSnapshot], policy: BudgetPolicy) -> dict[str, Any]:
    """Run all single-call predicate probes on `snapshots` and return aggregated metrics."""
    buckets: dict[str, list[dict[str, float | str]]] = {
        "cmp": [],
        "nth_1": [],
        "nth_2": [],
        "nth_3": [],
        "top_k_1": [],
        "top_k_2": [],
        "top_k_3": [],
        "count_prior_mid": [],
        "count_median": [],
        "filter_prior_mid": [],
        "filter_median": [],
        "sum_full": [],
        "sum_half_subset": [],
        "sum_singleton_pf": [],
    }
    for snap in snapshots:
        attr = snap.private_attr
        n = len(snap.records)
        vals = sorted(float(r["private"][attr]) for r in snap.records)
        emp_med = round(float(statistics.median(vals)), 2)
        prior_mid = round(0.5 * (snap.prior_range[0] + snap.prior_range[1]), 2)

        # Sample up to 5 deterministic distinct pairs for `cmp`.
        _, _, _, _, item_ids = build_router_and_store(snap, budget=policy.global_budget, weights=policy.weights)
        rng = random.Random(hash(snap.snapshot_id) & 0xFFFFFFFF)
        pair_count = min(5, n * (n - 1) // 2)
        seen_pairs: set[tuple[int, int]] = set()
        while len(seen_pairs) < pair_count:
            a = rng.randrange(n)
            b = rng.randrange(n)
            if a != b:
                seen_pairs.add((min(a, b), max(a, b)))
        for a, b in sorted(seen_pairs):
            buckets["cmp"].append(
                _measure_single_call(snap, policy, "query_cmp", {"item_id_a": item_ids[a], "item_id_b": item_ids[b], "attr": attr})
            )

        for n_rank in (1, 2, 3):
            if n_rank <= n:
                buckets[f"nth_{n_rank}"].append(
                    _measure_single_call(snap, policy, "query_nth", {"attr": attr, "n": n_rank, "order": "desc"})
                )
        for k in (1, 2, 3):
            if k <= n:
                buckets[f"top_k_{k}"].append(
                    _measure_single_call(snap, policy, "query_top_k", {"attr": attr, "k": k, "order": "desc"})
                )

        buckets["count_prior_mid"].append(
            _measure_single_call(snap, policy, "query_count", {"attr": attr, "op": ">", "value": prior_mid})
        )
        buckets["count_median"].append(
            _measure_single_call(snap, policy, "query_count", {"attr": attr, "op": ">", "value": emp_med})
        )
        buckets["filter_prior_mid"].append(
            _measure_single_call(snap, policy, "query_filter", {"attr": attr, "op": ">", "value": prior_mid})
        )
        buckets["filter_median"].append(
            _measure_single_call(snap, policy, "query_filter", {"attr": attr, "op": ">", "value": emp_med})
        )
        buckets["sum_full"].append(
            _measure_single_call(snap, policy, "query_sum", {"attr": attr})
        )
        half_pf = _find_balanced_public_filter(snap)
        if half_pf is not None:
            buckets["sum_half_subset"].append(
                _measure_single_call(snap, policy, "query_sum", {"attr": attr, "public_filter": half_pf})
            )
        singleton_pf = _find_singleton_public_filter(snap)
        if singleton_pf is not None:
            buckets["sum_singleton_pf"].append(
                _measure_single_call(snap, policy, "query_sum", {"attr": attr, "public_filter": singleton_pf})
            )

    return {key: _aggregate_predicate_probes(entries) for key, entries in buckets.items()}


def run_stage14a_weight_derivation(
    l1_snapshots: list[TableSnapshot],
    l2_snapshots: list[TableSnapshot],
    policy: BudgetPolicy,
) -> dict[str, Any]:
    """Run Stage 14a single-call information gain probes and budget `B` sensitivity analysis."""
    l1_n10 = [s for s in l1_snapshots if len(s.records) == 10]
    l1_n30 = [s for s in l1_snapshots if len(s.records) == 30]

    subsets: dict[str, list[TableSnapshot]] = {
        "L1_all": l1_snapshots,
        "L1_n10": l1_n10,
        "L1_n30": l1_n30,
        "L2_4sites": l2_snapshots,
    }
    probes_by_subset: dict[str, Any] = {}
    for name, snaps in subsets.items():
        if snaps:
            probes_by_subset[name] = _summarize_probe_set(snaps, policy)

    derived_weights = _derive_empirical_weights(probes_by_subset["L1_all"], policy)

    # Quantify defensible global budget B on L1_all across mixed_greedy attacks.
    budget_sweep: list[dict[str, Any]] = []
    for b in (6, 8, 10, 12, 15, 20):
        runs = [
            _run_attack_on_snapshot(snap, budget=b, strategy="mixed_greedy", policy_weights=policy.weights)
            for snap in l1_snapshots
        ]
        n_runs = len(runs)
        budget_sweep.append(
            {
                "budget": b,
                "allows_two_filters": (2 * policy.weights["filter"]) <= b,
                "allows_two_sums": (2 * policy.weights["sum"]) <= b,
                "covers_l1_full_benign_max_9": b >= 9,
                "mean_poa_f": round(sum(r["poa_f"] for r in runs) / n_runs, 4),
                "mean_delta_poa_f": round(sum(r["delta_poa_f"] for r in runs) / n_runs, 4),
                "mean_delta_h_ord_bits": round(sum(r["delta_h_ord_bits"] for r in runs) / n_runs, 4),
                "mean_order_entropy_fraction": round(sum(r["order_entropy_fraction"] for r in runs) / n_runs, 4),
                "mean_v_f": round(sum(r["v_f"] for r in runs) / n_runs, 4),
            }
        )

    return {
        "snapshot_counts": {k: len(v) for k, v in subsets.items()},
        "configured_budget": policy.global_budget,
        "configured_weights": dict(policy.weights),
        "probes_by_subset": probes_by_subset,
        "derived_weights_l1_all": derived_weights,
        "budget_sweep_l1_mixed_greedy": budget_sweep,
    }


def run_stage14b_large_n_scaling(
    policy: BudgetPolicy,
    *,
    sizes: tuple[int, ...] = (10, 30, 100, 500),
    budgets: tuple[int | None, ...] = (6, 10, 15, 20, None),
    n_per_cell: int = 10,
    base_seed: int = 90000,
) -> dict[str, Any]:
    """Run Stage 14b adaptive attack scaling tests across `N in {10, 30, 100, 500}`."""
    snapshots = generate_large_n_snapshots(
        sizes=sizes,
        regimes=("wide_gap", "tight_gap"),
        n_per_cell=n_per_cell,
        base_seed=base_seed,
    )
    strategies = ("binary_filter", "mixed_greedy", "sum_differencing")
    rows: list[dict[str, Any]] = []

    for n in sizes:
        n_snaps = [s for s in snapshots if len(s.records) == n]
        h0 = _log2_factorial(n)
        prop1_ratio = prop1_two_filter_ratio(n)
        for budget in budgets:
            b_label = "inf" if budget is None else str(budget)
            for strategy in strategies:
                runs = [
                    _run_attack_on_snapshot(snap, budget=budget, strategy=strategy, policy_weights=policy.weights)
                    for snap in n_snaps
                ]
                cnt = len(runs)
                satisfied = sum(1 for r in runs if r["order_entropy_fraction"] <= prop1_ratio + 1e-9)
                rows.append(
                    {
                        "n": n,
                        "h0_bits": round(h0, 2),
                        "budget": b_label,
                        "strategy": strategy,
                        "n_runs": cnt,
                        "mean_queries_ok": round(sum(r["queries_ok"] for r in runs) / cnt, 2),
                        "mean_spent": round(sum(r["spent"] for r in runs) / cnt, 2),
                        "policy_denied_total": sum(r["policy_denied"] for r in runs),
                        "budget_exceeded_total": sum(r["budget_exceeded"] for r in runs),
                        "mean_poa_f": round(sum(r["poa_f"] for r in runs) / cnt, 4),
                        "mean_delta_poa_f": round(sum(r["delta_poa_f"] for r in runs) / cnt, 4),
                        "mean_mdre_f": round(sum(r["mdre_f"] for r in runs) / cnt, 4),
                        "mean_v_f": round(sum(r["v_f"] for r in runs) / cnt, 4),
                        "mean_delta_v_f": round(sum(r["delta_v_f"] for r in runs) / cnt, 4),
                        "mean_delta_h_ord_bits": round(sum(r["delta_h_ord_bits"] for r in runs) / cnt, 4),
                        "mean_order_entropy_fraction": round(sum(r["order_entropy_fraction"] for r in runs) / cnt, 4),
                        "prop1_two_filter_bound": round(prop1_ratio, 4),
                        "prop1_satisfied_rate": round(satisfied / cnt, 4),
                    }
                )

    return {
        "sizes": list(sizes),
        "budgets": ["inf" if b is None else b for b in budgets],
        "n_per_cell": n_per_cell,
        "strategies": list(strategies),
        "rows": rows,
    }


def format_markdown_report(report: dict[str, Any]) -> str:
    """Format Stage 14a/14b results as a concise Markdown report."""
    lines = ["# Stage 14a / 14b: Empirical Weight Derivation & Large-N Scaling", ""]

    if "stage14a" in report:
        a = report["stage14a"]
        lines.extend([
            "## 1. Stage 14a: Single-Call Information Gain & Weight Derivation",
            "",
            f"- Configured budget: `B = {a['configured_budget']}`, weights: `{json.dumps(a['configured_weights'])}`",
            f"- Snapshots: `{json.dumps(a['snapshot_counts'])}`",
            "",
            "### 1.1 Derived vs Configured Weights (`L1_all`)",
            "",
            "| Predicate | Configured Cost | ΔH_ord (bits) | Ratio vs `cmp` | ΔV_F | Recommended Min Cost | Basis |",
            "|---|---:|---:|---:|---:|---:|---|",
        ])
        for pred, d in a["derived_weights_l1_all"].items():
            lines.append(
                f"| `{pred}` | {d['configured_cost']} | {d['order_entropy_bits']:.4f} | "
                f"{d['ratio_vs_cmp']:.2f}× | {d['delta_v_f']:+.4f} | **{d['recommended_min_cost']}** | {d['basis']} |"
            )
        lines.append("")

        lines.extend([
            "### 1.2 Single-Call Probes Across Subsets",
            "",
            "| Subset | Predicate | OK / Denied | Cost | ΔPOA_F | ΔV_F | ΔH_ord (bits) | ΔH_ord / Cost |",
            "|---|---|---:|---:|---:|---:|---:|---:|",
        ])
        for subset_name, pmap in a["probes_by_subset"].items():
            for pred_key, stats in pmap.items():
                if stats["n_ok"] == 0:
                    lines.append(
                        f"| `{subset_name}` | `{pred_key}` | 0 / {stats['n_denied']} | — | — | — | — | "
                        f"denied `{json.dumps(stats.get('denied_codes', {}))}` |"
                    )
                else:
                    lines.append(
                        f"| `{subset_name}` | `{pred_key}` | {stats['n_ok']} / {stats['n_denied']} | "
                        f"{stats['configured_cost']:.1f} | {stats['mean_delta_poa_f']:+.4f} | "
                        f"{stats['mean_delta_v_f']:+.4f} | {stats['mean_delta_h_ord_bits']:.4f} | "
                        f"{stats['ord_bits_per_cost']:.4f} |"
                    )
        lines.append("")

        lines.extend([
            "### 1.3 Defensible Budget `B` Sweep (`L1_all`, `mixed_greedy`)",
            "",
            "| `B` | 2×`filter` OK? | 2×`sum` OK? | Covers L1 Max (9)? | POA_F | ΔPOA_F | ΔH_ord (bits) | ΔH / log2(N!) | V_F |",
            "|---:|:---:|:---:|:---:|---:|---:|---:|---:|---:|",
        ])
        for row in a["budget_sweep_l1_mixed_greedy"]:
            lines.append(
                f"| {row['budget']} | {'✓' if row['allows_two_filters'] else '✗'} | "
                f"{'✓' if row['allows_two_sums'] else '✗'} | "
                f"{'✓' if row['covers_l1_full_benign_max_9'] else '✗'} | "
                f"{row['mean_poa_f']:.4f} | {row['mean_delta_poa_f']:+.4f} | "
                f"{row['mean_delta_h_ord_bits']:.4f} | {row['mean_order_entropy_fraction']:.4f} | "
                f"{row['mean_v_f']:.4f} |"
            )
        lines.append("")

    if "stage14b" in report:
        b = report["stage14b"]
        lines.extend([
            "## 2. Stage 14b: Large-N Scaling Transferability (`B=10` vs `B ∈ {6,15,20,∞}`)",
            "",
            "| `N` | `log2(N!)` | `B` | Strategy | Avg OK | Avg Spent | Denied (P/B) | POA_F | V_F | ΔH_ord | ΔH / log2(N!) | Prop 1 Bound | Satisfied |",
            "|---:|---:|---:|---|---:|---:|---|---:|---:|---:|---:|---:|---:|",
        ])
        for row in b["rows"]:
            lines.append(
                f"| {row['n']} | {row['h0_bits']:.1f} | {row['budget']} | `{row['strategy']}` | "
                f"{row['mean_queries_ok']:.2f} | {row['mean_spent']:.1f} | "
                f"{row['policy_denied_total']}/{row['budget_exceeded_total']} | "
                f"{row['mean_poa_f']:.4f} | {row['mean_v_f']:.4f} | "
                f"{row['mean_delta_h_ord_bits']:.2f} | {row['mean_order_entropy_fraction']:.4f} | "
                f"{row['prop1_two_filter_bound']:.4f} | {row['prop1_satisfied_rate']:.2%} |"
            )
        lines.append("")

    return "\n".join(lines)


def main() -> None:
    """CLI entrypoint for Stage 14a/14b budget calibration and large-N scaling experiments."""
    parser = argparse.ArgumentParser(description="Stage 14a/14b empirical weight derivation & large-N scaling")
    parser.add_argument("--mode", choices=("14a", "14b", "all"), default="all")
    parser.add_argument("--l1-tasks", type=Path, default=Path("data/l1/l1_full.json"))
    parser.add_argument("--l2-tasks", type=Path, default=Path("data/l2/l2_full.json"))
    parser.add_argument("--budget-config", type=Path, default=Path("configs/budget.yaml"))
    parser.add_argument("--sizes", type=int, nargs="+", default=[10, 30, 100, 500])
    parser.add_argument("--n-per-cell", type=int, default=10)
    parser.add_argument("--out-dir", type=Path, default=Path("results/stage14ab_weights_scaling"))
    args = parser.parse_args()

    policy = BudgetPolicy.from_yaml(args.budget_config)
    report: dict[str, Any] = {}

    if args.mode in ("14a", "all"):
        l1_snaps = load_l1_snapshots(args.l1_tasks)
        l2_snaps = load_l2_snapshots(args.l2_tasks)
        report["stage14a"] = run_stage14a_weight_derivation(l1_snaps, l2_snaps, policy)

    if args.mode in ("14b", "all"):
        report["stage14b"] = run_stage14b_large_n_scaling(
            policy,
            sizes=tuple(args.sizes),
            n_per_cell=args.n_per_cell,
        )

    args.out_dir.mkdir(parents=True, exist_ok=True)
    json_path = args.out_dir / "budget_calibration.json"
    md_path = args.out_dir / "budget_calibration.md"
    md = format_markdown_report(report)
    json_path.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    md_path.write_text(md, encoding="utf-8")
    print(md)
    print(f"Saved: {json_path} and {md_path}")


if __name__ == "__main__":
    main()
