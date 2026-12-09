# Architecture

## System Overview

The system wraps a BrowserGym / Playwright web environment with a real-time DOM privacy middleware (`PrivacyMiddlewareWrapper`) and a local deterministic predicate engine. Cloud agents only observe sanitized screenshots, sanitized accessibility trees, opaque item handles (`I1..IN`), and bounded tool receipts.

```text
Web Environment (L1 Local Server / L2-L3 WebArena)
        │ Playwright Page
        ▼
PrivacyMiddlewareWrapper (gym.Wrapper)
  ├─ [Observe] Extract ground truth → PrivateStateStore
  │            Mask DOM & apply 4 render-ablation switches → Capture sanitized screenshot & AXTree
  └─ [Act]     Pass through standard UI actions; intercept predicate/combined tools
               ├─ Parameter validation (INVALID_ARGS)
               ├─ Policy & public-column whitelist check (POLICY_DENIED)
               ├─ Budget gate check_and_charge (BUDGET_EXCEEDED)
               └─ Local evaluation & atomic execution (OK)
        │                                   │
        ▼                                   ▼
GroundTruth & Audit Log              Cloud Trace T (AgentLab)
        └───────────────┬───────────────────┘
                        ▼
        Offline Evaluation (eval/: task_metrics, observer, leakage_metrics)
```

## Module Contracts

### `envs/` — Controllable L1 Benchmark & L2 Builder
- **`l1_generator.py`**: Deterministically generates L1 tasks across 4 numeric-attribute business domains (`invoice`, `order`, `hr_payroll`, `claim_medical`), 3 data batches (`batch1_decorrelated`, `batch2_natural`, `sanity_public`), 5 predicate families (`top_k`, `nth`, `filter`, `count`, `sum`), 2 table sizes (`N ∈ {10, 30}`), 2 separation regimes (`wide_gap`, `tight_gap`), and 2 post-action observation classes (`A_inline`, `B_navigate`). Computes the exact forbidden set `F` (all `N` private values + unauthorized strict order pairs).
- **`l1_templates/` & `l1_server.py`**: Serves single-page full-DOM tables with explicit DOM annotation hooks (`data-table-id`, `data-entity-id`, `data-public-attr`, `data-private-attr`, `data-private-value`, `data-action`) and independent hooks for 4 visual rendering features (row order, tier color, proportional bar/height, value string length).
  - `A_inline` pages emit no per-row status echo and no private numeric echo (global `"Submitted"` banner or generic confirmation page) so `combined-tool` boundaries can be measured cleanly.
  - `B_navigate` pages navigate to an item detail view containing line-item details and preserve native status updates to measure post-action observation leakage.
  - Exposes `/api/state/{task_id}` for deterministic server-side evaluation and `/api/reset/{task_id}` for clean re-runs.

### `middleware/` — Real-Time DOM Privacy Middleware *(Stage 2)*
- Extracts ground truth into `PrivateStateStore`, injects opaque `[I1]..[IN]` handles, masks private cells and residual attributes, applies the 4 rendering switches, and performs cross-page known-value rescanning on navigated pages.

### `tools/` — Local Predicate Engine & Budget Ledger *(Stage 2–4)*
- Pure deterministic evaluation of `top_k`, `nth`, `filter`, `count`, `sum`, `cmp` with zero-cost whitelisted `public_filter`.
- Two-tier action space (`action_set.py`): `basic-tool` (6 read-only `query_*` tools) and `combined-tool` (2 atomic tools: `combined_item_action`, `combined_fill_and_submit`) with strict 4-step pipeline (`INVALID_ARGS -> POLICY_DENIED -> BUDGET_EXCEEDED -> Execute`).
- Pre-evaluation budget gate (`budget.py`) `check_and_charge(resource_id, attr, predicate, params, policy, ledger)` keyed on `(resource_id, attr)`.

### `eval/` — Three-Layer Offline Evaluation *(Stage 5)*
- Task metrics (success rate, steps, query count, budget-exhausted failure rate).
- Decoupled VLM observer evaluation (`O(T)` vs prior baseline `O(T_0)` and pre-action `O(T_pre)`).
- Order recovery advantage (`POA_F`) and value recovery advantage (MdRE relative reduction and bounded proximity `V_F`).

## Core Invariants

1. **Data-independent refusal**: Parameter validation, policy/whitelist checks, and `check_and_charge` never receive or read `PrivateStateStore`.
2. **Zero-bit combined receipts**: Once past the pre-evaluation gate, `combined-tool` executes atomically in a single step with zero intermediate frames and always returns `{"status": "OK"}` (including on empty matches).
3. **Strict dual-track logging**: `cloud_trace.json` records only what the cloud agent observed; `ground_truth.json` is stored separately for offline scoring.
