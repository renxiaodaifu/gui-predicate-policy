#!/usr/bin/env bash
set -euo pipefail

# Stage 5: Complete 3-observer offline leakage evaluation on l1_mini (10 conditions, 160 traces).
PYTHON="${PYTHON:-$HOME/.venvs/gui-agentlab/bin/python}"

RESULT_DIRS=(
  "results/l1_mini_baselines_ablations"
  "results/stage4_l1_mini_calibration"
)
OUT_DIR="results/stage5_l1_mini_eval"

echo "=== [1/3] Task Utility Metrics ==="
"$PYTHON" -m eval.task_metrics \
  --result-dirs "${RESULT_DIRS[@]}" \
  --conditions \
    origin private \
    private_ablate_order private_ablate_bar_height private_ablate_length private_ablate_color \
    private_basic_tool private_basic_tool_budget private_combined_tool private_combined_tool_budget \
  --out "${OUT_DIR}/task_metrics.json"

echo "=== [2/3] Three-Observer Inference (T0 / T / T_pre) ==="
"$PYTHON" -m eval.observer \
  --result-dirs "${RESULT_DIRS[@]}" \
  --out-dir "${OUT_DIR}/observer_preds" \
  --concurrency 8 \
  --resume

echo "=== [3/3] Forbidden-Set Leakage Metrics ==="
"$PYTHON" -m eval.leakage_metrics \
  --result-dirs "${RESULT_DIRS[@]}" \
  --observer-dir "${OUT_DIR}/observer_preds" \
  --tasks data/l1/l1_mini.json \
  --conditions \
    origin private \
    private_ablate_order private_ablate_bar_height private_ablate_length private_ablate_color \
    private_basic_tool private_basic_tool_budget private_combined_tool private_combined_tool_budget \
  --out-dir "${OUT_DIR}"
