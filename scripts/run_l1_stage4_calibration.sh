#!/usr/bin/env bash
set -euo pipefail

# Stage 4 budget calibration on l1_mini (16 tasks x 4 tool conditions = 64 jobs).
PYTHON="${PYTHON:-$HOME/.venvs/gui-agentlab/bin/python}"
export PLAYWRIGHT_BROWSERS_PATH="${PLAYWRIGHT_BROWSERS_PATH:-$HOME/.local/share/gui-playwright/browsers}"

"$PYTHON" -m runner.run_experiment \
  --tasks data/l1/l1_mini.json \
  --conditions private_basic_tool private_basic_tool_budget private_combined_tool private_combined_tool_budget \
  --max-steps 12 \
  --concurrency 8 \
  --resume \
  --out-dir results/stage4_l1_mini_calibration
