#!/usr/bin/env bash
set -euo pipefail

# Run a quick L1 smoke or tool-calibration pass on data/l1/l1_mini.json.
# Usage: scripts/run_l1_smoke.sh [smoke|tools]
MODE="${1:-smoke}"
PYTHON="${PYTHON:-$HOME/.venvs/gui-agentlab/bin/python}"
export PLAYWRIGHT_BROWSERS_PATH="${PLAYWRIGHT_BROWSERS_PATH:-$HOME/.local/share/gui-playwright/browsers}"

TASKS_JSON="${TASKS_JSON:-data/l1/l1_mini.json}"
OUT_DIR="${OUT_DIR:-results/l1_smoke}"
CONCURRENCY="${CONCURRENCY:-4}"
MAX_STEPS="${MAX_STEPS:-12}"

case "$MODE" in
  smoke)
    LIMIT="${LIMIT:-2}"
    MAX_STEPS="${MAX_STEPS:-8}"
    CONDITIONS=(
      origin
      private
      private_ablate_order
      private_ablate_color
      private_ablate_bar_height
      private_ablate_length
    )
    ;;
  tools)
    LIMIT="${LIMIT:-0}"
    CONDITIONS=(
      private_basic_tool
      private_basic_tool_budget
      private_combined_tool
      private_combined_tool_budget
    )
    ;;
  *)
    echo "Usage: $0 [smoke|tools]" >&2
    exit 2
    ;;
esac

"$PYTHON" -m runner.run_experiment \
  --tasks "$TASKS_JSON" \
  --conditions "${CONDITIONS[@]}" \
  --limit "$LIMIT" \
  --max-steps "$MAX_STEPS" \
  --concurrency "$CONCURRENCY" \
  --resume \
  --out-dir "$OUT_DIR"
