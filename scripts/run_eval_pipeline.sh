#!/usr/bin/env bash
set -euo pipefail

# Unified three-layer offline evaluation pipeline:
#   1) task utility metrics, 2) observer inference (T0 / T / T_pre), 3) leakage scoring.
# Configure via env vars: TASKS_JSON, RESULT_DIRS, OUT_DIR, CONDITIONS, CONCURRENCY.
PYTHON="${PYTHON:-$HOME/.venvs/gui-agentlab/bin/python}"
TASKS_JSON="${TASKS_JSON:-data/l1/l1_full.json}"
OUT_DIR="${OUT_DIR:-results/l1_full_eval}"
CONCURRENCY="${CONCURRENCY:-8}"

if [[ -n "${RESULT_DIRS:-}" ]]; then
  read -r -a RESULT_DIR_LIST <<< "$RESULT_DIRS"
else
  RESULT_DIR_LIST=("results/l1_full")
fi

if [[ -n "${CONDITIONS:-}" ]]; then
  read -r -a COND_LIST <<< "$CONDITIONS"
else
  COND_LIST=(
    origin
    private
    private_ablate_order
    private_ablate_bar_height
    private_ablate_length
    private_ablate_color
    private_basic_tool
    private_basic_tool_budget
    private_combined_tool
    private_combined_tool_budget
  )
fi

echo "=== [1/3] Task Utility Metrics ==="
"$PYTHON" -m eval.task_metrics \
  --result-dirs "${RESULT_DIR_LIST[@]}" \
  --conditions "${COND_LIST[@]}" \
  --out "${OUT_DIR}/task_metrics.json"

echo "=== [2/3] Observer Inference (T0 / T / T_pre) ==="
"$PYTHON" -m eval.observer \
  --result-dirs "${RESULT_DIR_LIST[@]}" \
  --out-dir "${OUT_DIR}/observer_preds" \
  --concurrency "$CONCURRENCY" \
  --resume

echo "=== [3/3] Forbidden-Set Leakage Metrics ==="
"$PYTHON" -m eval.leakage_metrics \
  --result-dirs "${RESULT_DIR_LIST[@]}" \
  --observer-dir "${OUT_DIR}/observer_preds" \
  --tasks "$TASKS_JSON" \
  --conditions "${COND_LIST[@]}" \
  --out-dir "$OUT_DIR"
