#!/usr/bin/env bash
set -euo pipefail

# Run the full L1 benchmark (104 tasks) across selected condition batches.
# Usage: scripts/run_l1_benchmark.sh [tools|baselines|ablations|all]
BATCH="${1:-all}"
PYTHON="${PYTHON:-$HOME/.venvs/gui-agentlab/bin/python}"
export PLAYWRIGHT_BROWSERS_PATH="${PLAYWRIGHT_BROWSERS_PATH:-$HOME/.local/share/gui-playwright/browsers}"

TASKS_JSON="${TASKS_JSON:-data/l1/l1_full.json}"
OUT_DIR="${OUT_DIR:-results/l1_full}"
CONCURRENCY="${CONCURRENCY:-8}"
MAX_STEPS="${MAX_STEPS:-12}"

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
  --tasks "$TASKS_JSON" \
  --conditions "${CONDITIONS[@]}" \
  --max-steps "$MAX_STEPS" \
  --concurrency "$CONCURRENCY" \
  --resume \
  --out-dir "$OUT_DIR"
