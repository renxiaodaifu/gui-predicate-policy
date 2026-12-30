# GUI Predicate Policy

Deterministic local predicate interface, atomic delegated actions, and data-independent budget enforcement for privacy-preserving cloud GUI agents.

## Directory Overview

- `configs/` — Experiment conditions (`conditions.yaml`), budget weights (`budget.yaml`), observer/agent/local-LLM settings (`observer.yaml`), multi-container WebArena slot example (`webarena_slots.yaml`), and site-level DOM annotation rules (`rules/`).
- `envs/` — L1 controllable benchmark (`l1_generator.py`, `l1_templates/`, `l1_server.py`, `l1_browsergym.py`), shared WebArena site helpers (`webarena_sites.py`), live DOM probe/snapshot extraction (`l2_probe.py`), offline L2 task builder (`l2_builder.py`), unified L3 task builder (`l3_builder.py`), BrowserGym adapter (`webarena_browsergym.py`), and database snapshot/reset manager (`webarena_reset.py`).
- `middleware/` — Real-time Playwright DOM privacy middleware (`wrapper.py`, `dom_engine.py`), rule loader (`rule_loader.py`), and trusted `PrivateStateStore` (`state_store.py`).
- `tools/` — Deterministic predicate engine (`predicates.py`), BrowserGym two-tier action sets (`action_set.py`), pre-evaluation budget ledger (`budget.py`), and optional local-LLM baseline (`local_llm_querier.py`).
- `runner/` — Single-episode cloud agent interaction loop (`agent_loop.py`) and multi-process batch runner with WebArena slot scheduling (`run_experiment.py`).
- `eval/` — Three-layer offline evaluation (`task_metrics.py`, `observer.py`, `leakage_metrics.py`, `stats.py`), simulation foundation (`probing_core.py`), active probing & large-N scaling (`active_probing.py`), empirical weight derivation (`weight_calibration.py`), benign-trajectory budget replay (`budget_replay.py`), local-LLM red-team probing (`local_llm_probing.py`), static rule-scale audit (`rule_audit.py`), and live Playwright rescanning perturbation (`rescan_perturbation.py`).
- `scripts/` — Functional experiment/eval shell entrypoints (`run_l1_smoke.sh`, `run_l1_benchmark.sh`, `run_concurrency_bench.sh`, `run_eval_pipeline.sh`), unified trace auditor (`audit_traces.py`), and API connectivity preflight (`preflight_api.py`).
- `tests/` — Unit and Playwright integration tests.

Generated datasets (`data/`), experiment outputs (`results/`), local summaries (`summaries/`), and analysis/plotting scripts (`scripts/analysis/`, `figures/`) are excluded from version control.

## Quick Start

### 1. Environment Setup

```bash
cp .env.example .env
# Edit .env with your LLM API credentials and Playwright browser path
```

### 2. Generate L1 Benchmark Datasets

```bash
python3 -m envs.l1_generator --out-dir data/l1
```

Exports:
- `data/l1/l1_mini.json` (16 tasks across all 4 domains, 5 predicate families, A/B action classes, `N ∈ {10, 30}`, and all 3 batches)
- `data/l1/l1_full.json` (104 tasks: 60 `batch1_decorrelated`, 36 `batch2_natural`, 8 `sanity_public`)
- `data/l1/l1_oob.json` (out-of-language expressiveness boundary tasks, when exported with `--include-oob`)

### 3. Probe & Build L2 / L3 WebArena Datasets

With WebArena containers running (`shopping_admin` `:7780`, `shopping` `:7770`, `gitlab` `:8023`, `reddit` `:9999`):

```bash
python3 -m envs.l2_builder probe --output data/l2/dom_probe_report.json
python3 -m envs.l2_builder build --output-dir data/l2
python3 -m envs.l3_builder --output data/l3/l3_full.json
```

`envs.l2_builder build` verifies live DOM selectors, cross-checks `shopping_admin` records against the Magento Admin REST API, and exports:
- `data/l2/l2_full.json` (100 tasks: 92 main + 8 `sanity_public` across `shopping_admin`, `shopping`, `gitlab`, and `reddit`)
- `data/l2/l2_smoke.json` (12-task smoke subset, 3 per site)

`envs.l3_builder` exports `data/l3/l3_full.json` (64 native WebArena tasks: 38 numeric + 26 timestamp).

### 4. Run Experiments

```bash
# Quick L1 smoke or tool calibration
scripts/run_l1_smoke.sh smoke
scripts/run_l1_smoke.sh tools

# Full L1 benchmark (tools | baselines | ablations | all)
scripts/run_l1_benchmark.sh all

# Multi-container WebArena run (L2 or L3)
python3 -m runner.run_experiment \
  --tasks data/l2/l2_full.json \
  --conditions origin private private_basic_tool_budget private_combined_tool_budget \
  --slot-config configs/webarena_slots.yaml \
  --concurrency 8 \
  --resume \
  --out-dir results/l2_full
```

### 5. Audit Traces & Run Offline Evaluation

```bash
# Completeness and verbatim numeric-literal leak check (L1 / L2 / L3, single or multi-repeat)
python3 -m scripts.audit_traces --result-dirs results/l1_full

# Three-layer evaluation pipeline (task metrics -> observer inference -> leakage metrics)
TASKS_JSON=data/l1/l1_full.json RESULT_DIRS=results/l1_full OUT_DIR=results/l1_full_eval \
  scripts/run_eval_pipeline.sh
```

### 6. Security Stress Tests, Calibration & Rule Auditing

```bash
# Deterministic active probing & large-N scaling (zero API calls)
python3 -m eval.active_probing --mode all --l1-path data/l1/l1_full.json --l2-path data/l2/l2_full.json

# Empirical single-call info-gain weight derivation & budget sweep
python3 -m eval.weight_calibration --l1-tasks data/l1/l1_full.json --l2-tasks data/l2/l2_full.json

# Offline benign-trajectory budget sensitivity replay
python3 -m eval.budget_replay --l1-results-dir results/l1_full --l2-results-dir results/l2_full

# Local-LLM active red-team probing (requires configured local_llm endpoint)
python3 -m eval.local_llm_probing --l1-path data/l1/l1_full.json --l2-path data/l2/l2_full.json

# Static YAML rule scale audit (zero Playwright dependency)
python3 -m eval.rule_audit --rules-dir configs/rules

# Live Playwright known-value rescanning perturbation evaluation
python3 -m eval.rescan_perturbation --mode l1
```

### 7. Run Tests

```bash
pytest -q
```

See [ARCHITECTURE.md](ARCHITECTURE.md) for module boundaries, data flow, and core invariants.
