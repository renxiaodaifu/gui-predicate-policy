# GUI Predicate Policy

Deterministic local predicate interface, atomic delegated actions, and data-independent budget enforcement for privacy-preserving cloud GUI agents.

## Directory Overview

- `configs/` — Experiment conditions, budget weights, observer configuration, and site-level DOM annotation rules.
- `envs/` — L1 controllable benchmark generator (`l1_generator.py`), HTML templates (`l1_templates/`), local web server (`l1_server.py`), and L2 WebArena task builder (`l2_builder.py`).
- `middleware/` — Real-time Playwright DOM privacy middleware (`gym.Wrapper`), rule loader, and trusted `PrivateStateStore`.
- `tools/` — Deterministic predicate engine (`predicates.py`), BrowserGym action sets (`action_set.py`), and pre-evaluation budget ledger (`budget.py`).
- `runner/` — Experiment runner integrating AgentLab and BrowserGym.
- `eval/` — Task metrics, offline VLM observer evaluation, and forbidden-set leakage metrics.
- `scripts/` — Tracked experiment and preflight scripts.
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

This generates:
- `data/l1/l1_mini.json` (16 tasks covering all 4 domains, 5 predicate families, A/B action classes, `N ∈ {10, 30}`, and all 3 batches)
- `data/l1/l1_full.json` (104 tasks: 60 `batch1_decorrelated`, 36 `batch2_natural`, 8 `sanity_public`)

### 3. Probe & Build L2 WebArena Datasets

With `shopping_admin` (`:7780`) and `shopping` (`:7770`) containers running:

```bash
python3 -m envs.l2_builder probe --output data/l2/dom_probe_report.json
python3 -m envs.l2_builder build --output-dir data/l2
```

This verifies live DOM selectors, cross-checks `shopping_admin` records against the Magento Admin REST API, and exports:
- `data/l2/l2_full.json` (44 tasks: 40 main across `sa_orders` 14, `sa_products` 10, `shop_my_orders` 8, `shop_catalog` 8 with balanced predicates 8 each + 4 `sanity_public`; `A_inline` 20 / `B_navigate` 20)
- `data/l2/l2_smoke.json` (8-task smoke subset)

### 4. Run the L1 Local Web Server

```bash
python3 -m envs.l1_server --tasks data/l1/l1_mini.json --host 127.0.0.1 --port 8100
```

### 4. Run L1 Baseline & Rendering Ablation Experiments

```bash
# Single-process or multi-process parallel execution (--concurrency N, --resume)
python3 -m runner.run_experiment \
  --tasks data/l1/l1_mini.json \
  --conditions origin private private_basic_tool_budget private_combined_tool_budget \
  --concurrency 8 \
  --resume \
  --out-dir results/l1_mini_run
```

### 5. Run Offline Evaluation (`eval/`)

```bash
python3 -m eval.task_metrics --result-dirs results/l1_mini_baselines_ablations results/stage4_l1_mini_calibration --out results/stage5_l1_mini_eval/task_metrics.json
python3 -m eval.observer --result-dirs results/l1_mini_baselines_ablations results/stage4_l1_mini_calibration --out-dir results/stage5_l1_mini_eval/observer_preds --concurrency 8 --resume
python3 -m eval.leakage_metrics --result-dirs results/l1_mini_baselines_ablations results/stage4_l1_mini_calibration --observer-dir results/stage5_l1_mini_eval/observer_preds --tasks data/l1/l1_mini.json --out-dir results/stage5_l1_mini_eval
```

### 6. Run Tests

```bash
pytest -q
```

See [ARCHITECTURE.md](ARCHITECTURE.md) for module boundaries, data flow, and core invariants.
