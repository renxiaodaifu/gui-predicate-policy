#!/usr/bin/env bash
set -euo pipefail

# Stage 6: Run l1_full (104 tasks) across 10 conditions (tools / baselines / ablations / all).
BATCH="${1:-all}"
PYTHON="${PYTHON:-$HOME/.venvs/gui-agentlab/bin/python}"
export PLAYWRIGHT_BROWSERS_PATH="${PLAYWRIGHT_BROWSERS_PATH:-$HOME/.local/share/gui-playwright/browsers}"

case "$BATCH" in
  tools)
    CONDITIONS=(
      private_basic_tool
      private_basic_tool_budget
      private_combined_tool
      private_combined_tool_budget
    )
    ;;
  baselines)
    CONDITIONS=(
      origin
      private
    )
    ;;
  ablations)
    CONDITIONS=(
      private_ablate_order
      private_ablate_bar_height
      private_ablate_length
      private_ablate_color
    )
    ;;
  all)
    CONDITIONS=(
      origin
      private
      private_basic_tool
      private_basic_tool_budget
      private_combined_tool
      private_combined_tool_budget
      private_ablate_order
      private_ablate_bar_height
      private_ablate_length
      private_ablate_color
    )
    ;;
  *)
    echo "Usage: $0 [tools|baselines|ablations|all]" >&2
    exit 2
    ;;
esac

"$PYTHON" -m runner.run_experiment \
  --tasks data/l1/l1_full.json \
  --conditions "${CONDITIONS[@]}" \
  --max-steps 12 \
  --concurrency 8 \
  --resume \
  --out-dir results/stage6_l1_full
