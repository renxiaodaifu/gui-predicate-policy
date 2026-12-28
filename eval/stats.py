"""Statistical power utilities: Wilson/bootstrap CIs, paired tests, observer variance, and matched-table alignment."""

from __future__ import annotations

import math
import random
import statistics
from typing import Any

DEFAULT_ALPHA = 0.05
DEFAULT_Z_95 = 1.959963984540054
DEFAULT_BOOTSTRAP_RESAMPLES = 10_000
DEFAULT_PERMUTATION_RESAMPLES = 10_000
DEFAULT_RNG_SEED = 20261220

KEY_CONDITION_PAIRS: tuple[tuple[str, str], ...] = (
    ("private", "private_combined_tool_budget"),
    ("private_basic_tool_budget", "private_combined_tool_budget"),
    ("private", "private_with_sort"),
    ("private_combined_tool", "private_combined_tool_budget"),
    ("private", "private_sanitized"),
    ("private_sanitized", "private_combined_tool_budget"),
)


def wilson_ci(successes: int, total: int, z: float = DEFAULT_Z_95) -> tuple[float, float]:
    """Compute the two-sided Wilson score confidence interval for a binomial proportion."""
    if total <= 0:
        return (0.0, 0.0)
    p = successes / total
    z2 = z * z
    denom = 1.0 + z2 / total
    center = (p + z2 / (2.0 * total)) / denom
    half = (z / denom) * math.sqrt((p * (1.0 - p) + z2 / (4.0 * total)) / total)
    lo = max(0.0, center - half)
    hi = min(1.0, center + half)
    return (round(lo, 4), round(hi, 4))


def _percentile(sorted_vals: list[float], q: float) -> float:
    """Linear-interpolation percentile for a non-empty ascending list."""
    if not sorted_vals:
        return 0.0
    if len(sorted_vals) == 1:
        return sorted_vals[0]
    pos = q * (len(sorted_vals) - 1)
    lo = math.floor(pos)
    hi = math.ceil(pos)
    if lo == hi:
        return sorted_vals[lo]
    frac = pos - lo
    return sorted_vals[lo] * (1.0 - frac) + sorted_vals[hi] * frac


def bootstrap_mean_ci(
    values: list[float],
    *,
    n_resamples: int = DEFAULT_BOOTSTRAP_RESAMPLES,
    seed: int = DEFAULT_RNG_SEED,
    alpha: float = DEFAULT_ALPHA,
) -> dict[str, Any]:
    """Compute mean, SD, and percentile bootstrap CI over `values`."""
    n = len(values)
    if n == 0:
        return {"n": 0, "mean": 0.0, "sd": 0.0, "ci_low": 0.0, "ci_high": 0.0}
    mean_val = sum(values) / n
    sd_val = statistics.stdev(values) if n >= 2 else 0.0
    if n == 1:
        r = round(mean_val, 4)
        return {"n": 1, "mean": r, "sd": 0.0, "ci_low": r, "ci_high": r}

    rng = random.Random(seed)
    boot_means: list[float] = []
    for _ in range(n_resamples):
        total = 0.0
        for _j in range(n):
            total += values[rng.randrange(n)]
        boot_means.append(total / n)
    boot_means.sort()
    return {
        "n": n,
        "mean": round(mean_val, 4),
        "sd": round(sd_val, 4),
        "ci_low": round(_percentile(boot_means, alpha / 2.0), 4),
        "ci_high": round(_percentile(boot_means, 1.0 - alpha / 2.0), 4),
    }


def clustered_bootstrap_ci(
    task_clusters: dict[str, list[float]],
    *,
    n_resamples: int = DEFAULT_BOOTSTRAP_RESAMPLES,
    seed: int = DEFAULT_RNG_SEED,
    alpha: float = DEFAULT_ALPHA,
) -> dict[str, Any]:
    """Compute task-clustered bootstrap CI over repeated rollouts grouped by `task_id`."""
    if not task_clusters:
        return {"n_tasks": 0, "n_obs": 0, "mean": 0.0, "ci_low": 0.0, "ci_high": 0.0}
    keys = sorted(task_clusters.keys())
    cluster_means = [sum(task_clusters[k]) / len(task_clusters[k]) for k in keys]
    n_obs = sum(len(task_clusters[k]) for k in keys)
    res = bootstrap_mean_ci(cluster_means, n_resamples=n_resamples, seed=seed, alpha=alpha)
    return {
        "n_tasks": len(keys),
        "n_obs": n_obs,
        "mean": res["mean"],
        "ci_low": res["ci_low"],
        "ci_high": res["ci_high"],
    }


def exact_mcnemar_test(a_binary: list[int], b_binary: list[int]) -> dict[str, Any]:
    """Compute exact two-sided McNemar test on paired binary outcomes (0/1)."""
    if len(a_binary) != len(b_binary):
        raise ValueError("Paired arrays must have equal length")
    b_count = sum(1 for a, b in zip(a_binary, b_binary) if a == 1 and b == 0)
    c_count = sum(1 for a, b in zip(a_binary, b_binary) if a == 0 and b == 1)
    n_disc = b_count + c_count
    if n_disc == 0:
        return {"n_pairs": len(a_binary), "a_only": 0, "b_only": 0, "p_value": 1.0}
    k = min(b_count, c_count)
    tail = sum(math.comb(n_disc, i) for i in range(k + 1)) * (0.5 ** n_disc)
    p_val = min(1.0, 2.0 * tail)
    return {
        "n_pairs": len(a_binary),
        "a_only": b_count,
        "b_only": c_count,
        "p_value": round(p_val, 6),
    }


def paired_permutation_test(
    a_vals: list[float],
    b_vals: list[float],
    *,
    n_resamples: int = DEFAULT_PERMUTATION_RESAMPLES,
    seed: int = DEFAULT_RNG_SEED,
) -> dict[str, Any]:
    """Compute two-sided paired sign-flip permutation test on `a_vals - b_vals`."""
    if len(a_vals) != len(b_vals):
        raise ValueError("Paired arrays must have equal length")
    n = len(a_vals)
    if n == 0:
        return {"n_pairs": 0, "mean_diff": 0.0, "p_value": 1.0}
    diffs = [a - b for a, b in zip(a_vals, b_vals)]
    obs_diff = sum(diffs) / n
    abs_obs = abs(obs_diff)
    if abs_obs == 0.0:
        return {"n_pairs": n, "mean_diff": 0.0, "p_value": 1.0}

    rng = random.Random(seed)
    extreme = 0
    for _ in range(n_resamples):
        total = 0.0
        for d in diffs:
            total += d if rng.getrandbits(1) else -d
        if abs(total / n) >= abs_obs - 1e-12:
            extreme += 1
    p_val = (extreme + 1) / (n_resamples + 1)
    return {
        "n_pairs": n,
        "mean_diff": round(obs_diff, 4),
        "p_value": round(p_val, 6),
    }


def wilcoxon_signed_rank_test(a_vals: list[float], b_vals: list[float]) -> dict[str, Any]:
    """Compute two-sided Wilcoxon signed-rank test (exact for n<=15, normal-approx with tie corr otherwise)."""
    if len(a_vals) != len(b_vals):
        raise ValueError("Paired arrays must have equal length")
    diffs = [a - b for a, b in zip(a_vals, b_vals) if abs(a - b) > 1e-12]
    n = len(diffs)
    if n == 0:
        return {"n_nonzero": 0, "statistic": 0.0, "p_value": 1.0}

    # Assign average ranks to |diff|.
    indexed = sorted(enumerate(abs(d) for d in diffs), key=lambda x: x[1])
    ranks = [0.0] * n
    tie_groups: list[int] = []
    i = 0
    while i < n:
        j = i
        while j < n and abs(indexed[j][1] - indexed[i][1]) <= 1e-12:
            j += 1
        avg_rank = (i + 1 + j) / 2.0
        for k in range(i, j):
            ranks[indexed[k][0]] = avg_rank
        if j - i > 1:
            tie_groups.append(j - i)
        i = j

    w_pos = sum(ranks[idx] for idx, d in enumerate(diffs) if d > 0)
    w_neg = sum(ranks[idx] for idx, d in enumerate(diffs) if d < 0)
    w_stat = min(w_pos, w_neg)

    if n <= 15 and not tie_groups:
        # Exact distribution over all 2^n sign assignments.
        int_ranks = [int(round(r)) for r in ranks]
        total_assign = 1 << n
        target = int(round(w_stat))
        count_le = 0
        for mask in range(total_assign):
            s = 0
            for bit in range(n):
                if (mask >> bit) & 1:
                    s += int_ranks[bit]
            if s <= target:
                count_le += 1
        p_val = min(1.0, 2.0 * (count_le / total_assign))
        return {"n_nonzero": n, "statistic": round(w_stat, 4), "p_value": round(p_val, 6)}

    mean_w = n * (n + 1) / 4.0
    tie_corr = sum(t * t * t - t for t in tie_groups) / 48.0
    var_w = (n * (n + 1) * (2 * n + 1) / 24.0) - tie_corr
    if var_w <= 0.0:
        return {"n_nonzero": n, "statistic": round(w_stat, 4), "p_value": 1.0}
    z = (abs(w_stat - mean_w) - 0.5) / math.sqrt(var_w)
    z = max(0.0, z)
    p_val = math.erfc(z / math.sqrt(2.0))
    return {"n_nonzero": n, "statistic": round(w_stat, 4), "p_value": round(p_val, 6)}


def compute_observer_spread(values_by_observer: dict[str, list[float]]) -> dict[str, Any]:
    """Summarize per-observer mean/SD across traces and cross-observer SD/range."""
    per_obs: dict[str, dict[str, float]] = {}
    obs_means: list[float] = []
    for obs_name, vals in sorted(values_by_observer.items()):
        if not vals:
            continue
        m = sum(vals) / len(vals)
        sd = statistics.stdev(vals) if len(vals) >= 2 else 0.0
        var = statistics.variance(vals) if len(vals) >= 2 else 0.0
        per_obs[obs_name] = {
            "n": len(vals),
            "mean": round(m, 4),
            "sd": round(sd, 4),
            "variance": round(var, 6),
        }
        obs_means.append(m)

    if len(obs_means) >= 2:
        cross_sd = round(statistics.stdev(obs_means), 4)
        cross_var = round(statistics.variance(obs_means), 6)
        cross_range = round(max(obs_means) - min(obs_means), 4)
    else:
        cross_sd = 0.0
        cross_var = 0.0
        cross_range = 0.0

    return {
        "per_observer": per_obs,
        "cross_observer_sd": cross_sd,
        "cross_observer_variance": cross_var,
        "cross_observer_range": cross_range,
    }


def match_l3_table_subset(
    rows_by_cond: dict[str, list[dict[str, Any]]],
    cond_a: str,
    cond_b: str,
) -> list[tuple[dict[str, Any], dict[str, Any]]]:
    """Match rows between `cond_a` and `cond_b` sharing the same `(task_id, repeat_idx, table_hash)`."""
    if cond_a not in rows_by_cond or cond_b not in rows_by_cond:
        return []
    map_a = {
        (str(r["task_id"]), int(r.get("repeat_idx", 0)), str(r.get("table_hash", ""))): r
        for r in rows_by_cond[cond_a]
        if r.get("table_hash")
    }
    map_b = {
        (str(r["task_id"]), int(r.get("repeat_idx", 0)), str(r.get("table_hash", ""))): r
        for r in rows_by_cond[cond_b]
        if r.get("table_hash")
    }
    shared_keys = sorted(set(map_a.keys()) & set(map_b.keys()))
    return [(map_a[k], map_b[k]) for k in shared_keys]
