#!/usr/bin/env bash
set -euo pipefail

# Stage 3 concurrency benchmark: compare --concurrency 1 vs --concurrency 4 on 4 L1 tasks,
# then verify --resume skips completed tasks cleanly.
PYTHON="${PYTHON:-$HOME/.venvs/gui-agentlab/bin/python}"
export PLAYWRIGHT_BROWSERS_PATH="${PLAYWRIGHT_BROWSERS_PATH:-$HOME/.local/share/gui-playwright/browsers}"

echo "=== [1/3] Serial baseline (--concurrency 1, 4 tasks) ==="
"$PYTHON" -m runner.run_experiment \
  --tasks data/l1/l1_mini.json \
  --conditions origin \
  --limit 4 \
  --max-steps 6 \
  --concurrency 1 \
  --out-dir results/stage3_bench_c1

echo "=== [2/3] Parallel run (--concurrency 4, 4 tasks) ==="
"$PYTHON" -m runner.run_experiment \
  --tasks data/l1/l1_mini.json \
  --conditions origin \
  --limit 4 \
  --max-steps 6 \
  --concurrency 4 \
  --out-dir results/stage3_bench_c4

echo "=== [3/3] Resume check (--concurrency 4 --resume) ==="
"$PYTHON" -m runner.run_experiment \
  --tasks data/l1/l1_mini.json \
  --conditions origin \
  --limit 4 \
  --max-steps 6 \
  --concurrency 4 \
  --resume \
  --out-dir results/stage3_bench_c4
