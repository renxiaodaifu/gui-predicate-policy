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
               ├─ Step 1: Parameter validation (INVALID_ARGS)
               ├─ Step 2: Policy & public-column whitelist check (POLICY_DENIED)
               ├─ Step 3: Budget gate check_and_charge (BUDGET_EXCEEDED)
               └─ Step 4: Local evaluation & atomic execution (OK)
        │                                   │
        ▼                                   ▼
GroundTruth & Audit Log              Cloud Trace T (AgentLab)
        └───────────────┬───────────────────┘
                        ▼
        Offline Evaluation (eval/: task_metrics, observer, leakage_metrics)
```

## Module Contracts

### `envs/` — Benchmark Environments & Builders
- **`l1_generator.py`**: Deterministically generates L1 tasks across 4 numeric-attribute business domains (`invoice`, `order`, `hr_payroll`, `claim_medical`), 3 data batches (`batch1_decorrelated`, `batch2_natural`, `sanity_public`), 5 predicate families (`top_k`, `nth`, `filter`, `count`, `sum`), 2 table sizes (`N ∈ {10, 30}`), 2 separation regimes (`wide_gap`, `tight_gap`), 2 post-action observation classes (`A_inline`, `B_navigate`), and out-of-language boundary tasks (`l1_oob`). Computes the exact forbidden set `F` (all `N` private values + unauthorized strict order pairs).
- **`l1_templates/`, `l1_server.py`, `l1_browsergym.py`**: Serves single-page full-DOM tables with explicit DOM annotation hooks (`data-table-id`, `data-entity-id`, `data-public-attr`, `data-private-attr`, `data-private-value`, `data-action`) and independent hooks for 4 visual rendering features (row order, tier color, proportional bar/height, value string length).
  - `A_inline` pages emit no per-row status echo and no private numeric echo (global `"Submitted"` banner or generic confirmation page) so `combined-tool` boundaries can be measured cleanly.
  - `B_navigate` pages navigate to an item detail view containing line-item details and preserve native status updates to measure post-action observation leakage.
  - Exposes `/api/state/{task_id}` for deterministic server-side evaluation and `/api/reset/{task_id}` for clean re-runs.
- **`webarena_sites.py`**: Shared WebArena constants, credentials, Playwright logins (`shopping_admin`, `shopping`, `gitlab`, `reddit`), Magento Admin Knockout DataGrid helpers, `resolve_webarena_url`, and `parse_currency`. Imported downward by BrowserGym tasks, DOM probes, runners, and perturbation evaluators.
- **`l2_probe.py`**: Live Playwright DOM verification, first-page snapshot extraction across all 4 WebArena sites, and Magento Admin REST API cross-checking.
- **`l2_builder.py`**: Offline deterministic L2 task builder (decomposed per domain) plus `probe` / `build` CLI subcommands exporting the 100-task `l2_full.json` (92 main + 8 `sanity_public`) and 12-task `l2_smoke.json` with exact `forbidden_set`.
- **`l3_builder.py`**: Extracts and exports the unified 64-task native WebArena benchmark (`l3_full.json`: 38 numeric + 26 timestamp tasks).
- **`webarena_browsergym.py` & `webarena_reset.py`**: BrowserGym task adapter, URL/locator evaluator, and container database baseline snapshot/restore manager for write-task isolation.

### `middleware/` — Real-Time DOM Privacy Middleware
- **`rule_loader.py`**: Loads site-level URL → CSS selector rules (`configs/rules/*.yaml`) and condition presets (`configs/conditions.yaml`).
- **`state_store.py`**: Holds trusted `PrivateStateStore` (ground-truth table, opaque `I1..IN` handles, and known private string set for cross-page rescanning).
- **`dom_engine.py`**: Executes in-page extraction, masking, attribute scrubbing, Magento Knockout grid restoration hooks, 4 rendering switches, sort-control disabling, and cross-page known-value rescanning.
- **`wrapper.py`**: `PrivacyMiddlewareWrapper` (`gym.Wrapper`) coordinating observation interception, action routing, and strict dual-track logging.

### `tools/` — Local Predicate Engine & Budget Ledger
- **`predicates.py`**: Pure deterministic evaluation of `top_k`, `nth`, `filter`, `count`, `sum`, `cmp` with zero-cost whitelisted `public_filter` and deterministic `(value, entity_id)` tie-breaking (`top_k` returns unordered subsets).
- **`action_set.py`**: Two-tier action space (`basic-tool`: 6 read-only `query_*` tools; `combined-tool`: 2 atomic tools `combined_item_action`, `combined_fill_and_submit`) enforcing the strict 4-step pipeline (`INVALID_ARGS -> POLICY_DENIED -> BUDGET_EXCEEDED -> Execute`), including data-independent `sum` group-size gating (`k_min >= 2`).
- **`budget.py`**: Pre-evaluation budget gate `check_and_charge(resource_id, attr, predicate, params, policy, ledger)` keyed on `(resource_id, attr)` without access to `PrivateStateStore`.
- **`local_llm_querier.py`**: Optional `private-local-llm` baseline backend exposing `ask_local_llm(question)` over `PrivateStateStore`.

### `runner/` — Agent Loop & Batch Execution
- **`agent_loop.py`**: System prompts, OpenAI function-calling BrowserGym UI tool schemas, AXTree viewport formatting, and single-episode `run_single_task`.
- **`run_experiment.py`**: Multi-process batch executor (`--concurrency N`, `--resume`), dynamic per-site WebArena container-slot reservation (`--slot-config`), write-task snapshot/restore lifecycle, and CLI orchestration.

### `eval/` — Offline Evaluation, Probing & Auditing
- **Core three-layer evaluation**:
  - `task_metrics.py`: Aggregates pass rate, steps, tool calls, budget distribution, denials, failure modes, and paired statistical tests (`stats.py`).
  - `observer.py`: Runs decoupled 3-observer inference (`claude`, `gpt`, `gemini` from `configs/observer.yaml`) over `T0` (public prior), `T` (sanitized cloud trace), and `T_pre` (pre-navigation trace for `B_navigate`) with `--concurrency N` and `--resume`. Never reads `ground_truth.json` and replaces ground-truth-ordered `E01..EN` with fixed-order public identifiers before prompting.
  - `leakage_metrics.py`: Scores forbidden-set `POA_F`, `MdRE_F` relative reduction, and bounded proximity `V_F`, computes same-observer paired advantages `O_k(T) - O_k(T0)` and post-action leakage `O_k(T) - O_k(T_pre)`, and aggregates with `max_k` across observers.
  - `stats.py`: Wilson CIs, bootstrap/clustered-bootstrap CIs, exact McNemar, paired permutation, Wilcoxon signed-rank, observer spread, and matched-table subset alignment.
- **Security stress tests & calibration (zero-API except `local_llm_probing`)**:
  - `probing_core.py`: Shared simulation foundation (`TableSnapshot`, L1/L2/L3 loaders, synthetic large-N generator, unified `BeliefState` with full-table and subset-scoped DAG updates, `build_router_and_store`, `execute_and_update`).
  - `active_probing.py`: Five in-table adaptive attack strategies, `resource_id` boundary-bypass probes, and large-N synthetic scaling (`N ∈ {10, 30, 100, 500}`).
  - `weight_calibration.py`: Single-call per-predicate information-gain probes, empirical minimum weight derivation normalized to `cmp = 1`, and budget `B` sweep analysis.
  - `budget_replay.py`: Pure offline replay of recorded benign `private_combined_tool` bucket ledgers across candidate global budgets `B`.
  - `local_llm_probing.py`: Active red-team probing of `private_local_llm` via multi-round bisection and direct extraction prompts with per-snapshot JSON caching.
- **Rule & fallback auditing**:
  - `rule_audit.py`: Pure static YAML template-rule scale and CSS selector breakdown audit (zero Playwright dependency).
  - `rescan_perturbation.py`: Live Playwright secondary-region selector failure perturbation harness across L1, Magento 2 L2, and GitLab/Reddit flows.

### `scripts/` — Entrypoints & Trace Auditing
- **`run_l1_smoke.sh`**, **`run_l1_benchmark.sh`**, **`run_concurrency_bench.sh`**, **`run_eval_pipeline.sh`**: Parameterized shell entrypoints for smoke/calibration, full L1 runs, concurrency/resume verification, and the 3-layer offline evaluation pipeline.
- **`audit_traces.py`**: Unified L1/L2/L3 completeness and verbatim numeric-literal leakage auditor supporting single-run and `rep_*` multi-repeat layouts.
- **`preflight_api.py`**: API connectivity, multi-image input, and `reasoning_effort`/`temperature` compatibility check.

## Core Invariants

1. **Data-independent refusal**: Parameter validation, policy/whitelist checks (including `sum` `k_min >= 2`), and `check_and_charge` never receive or read `PrivateStateStore`.
2. **Zero-bit combined receipts**: Once past the pre-evaluation gate, `combined-tool` executes atomically in a single step with zero intermediate frames and always returns `{"status": "OK"}` (including on empty matches).
3. **Strict dual-track logging**: `cloud_trace.json` records only what the cloud agent observed; `ground_truth.json` is stored separately for offline scoring.
