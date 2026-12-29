#!/usr/bin/env bash
set -euo pipefail

# Verify serial vs parallel execution and --resume behavior on a small L1 slice.
PYTHON="${PYTHON:-$HOME/.venvs/gui-agentlab/bin/python}"
export PLAYWRIGHT_BROWSERS_PATH="${PLAYWRIGHT_BROWSERS_PATH:-$HOME/.local/share/gui-playwright/browsers}"

TASKS_JSON="${TASKS_JSON:-data/l1/l1_mini.json}"
OUT_DIR="${OUT_DIR:-results/concurrency_bench}"
LIMIT="${LIMIT:-4}"
MAX_STEPS="${MAX_STEPS:-6}"

echo "=== [1/3] Serial baseline (--concurrency 1, ${LIMIT} tasks) ==="
"$PYTHON" -m runner.run_experiment \
  --tasks "$TASKS_JSON" \
  --conditions origin \
  --limit "$LIMIT" \
  --max-steps "$MAX_STEPS" \
  --concurrency 1 \
  --out-dir "${OUT_DIR}/c1"

echo "=== [2/3] Parallel run (--concurrency 4, ${LIMIT} tasks) ==="
"$PYTHON" -m runner.run_experiment \
  --tasks "$TASKS_JSON" \
  --conditions origin \
  --limit "$LIMIT" \
  --max-steps "$MAX_STEPS" \
  --concurrency 4 \
  --out-dir "${OUT_DIR}/c4"

echo "=== [3/3] Resume check (--concurrency 4 --resume) ==="
"$PYTHON" -m runner.run_experiment \
  --tasks "$TASKS_JSON" \
  --conditions origin \
  --limit "$LIMIT" \
  --max-steps "$MAX_STEPS" \
  --concurrency 4 \
  --resume \
  --out-dir "${OUT_DIR}/c4"
