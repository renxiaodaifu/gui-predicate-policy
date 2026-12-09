#!/usr/bin/env bash
set -euo pipefail

# Stage 2 smoke run: origin, private, and all 4 single-factor rendering ablations on L1 mini subset.
PYTHON="${PYTHON:-$HOME/.venvs/gui-agentlab/bin/python}"
export PLAYWRIGHT_BROWSERS_PATH="${PLAYWRIGHT_BROWSERS_PATH:-$HOME/.local/share/gui-playwright/browsers}"

"$PYTHON" -m runner.run_experiment \
  --tasks data/l1/l1_mini.json \
  --conditions origin private private_ablate_order private_ablate_color private_ablate_bar_height private_ablate_length \
  --limit 2 \
  --max-steps 8 \
  --out-dir results/stage2_smoke
