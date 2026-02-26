#!/usr/bin/env bash
set -euo pipefail

# =============================================================================
# Master evaluation runner: evaluate ALL experiment checkpoints
#
# For each experiment, evaluates both step-based and timed checkpoints, then
# produces a unified comparison summary.
#
# Usage:
#   bash eval_all_experiments.sh                      # evaluate all experiments
#   bash eval_all_experiments.sh baseline max_reward   # evaluate specific ones
#
# Prerequisites:
#   - Training must have completed (run_all_experiments.sh)
#   - Checkpoints must exist under /var/tmp/verl_checkpoints/<name>/
# =============================================================================

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
VERL_DIR="$(cd "$SCRIPT_DIR/../.." && pwd)"
cd "$VERL_DIR"

EVAL_SCRIPT="${SCRIPT_DIR}/eval_checkpoints.sh"
BASE_CKPT_DIR="/var/tmp/verl_checkpoints"
MODEL_PATH="Qwen/Qwen2.5-3B-Instruct"
VAL_FILE="$HOME/data/gsm8k/test.parquet"
VAL_N=5
N_GPUS=8
TP_SIZE=2

ALL_EXPERIMENTS=("baseline" "max_reward" "min_reward" "random" "diverse_reward" "low_ppl" "high_ppl")

# ---- Parse CLI: select which experiments to evaluate ----------------------
if [[ $# -gt 0 ]]; then
    SELECTED=("$@")
else
    SELECTED=("${ALL_EXPERIMENTS[@]}")
fi

echo "============================================="
echo " Over-sampling GRPO: Batch Evaluation"
echo " Experiments to evaluate: ${SELECTED[*]}"
echo "============================================="

# ---- Evaluate each experiment (step + timed) --------------------------------
for exp_name in "${SELECTED[@]}"; do
    EXP_DIR="${BASE_CKPT_DIR}/${exp_name}"

    if [[ ! -d "$EXP_DIR" ]]; then
        echo "WARNING: Experiment directory not found: $EXP_DIR — skipping"
        continue
    fi

    STEP_DIR="${EXP_DIR}/step_based"
    TIMED_DIR="${EXP_DIR}/timed"

    # ---- Step-based evaluation ----
    if [[ -d "$STEP_DIR" ]] && ls "$STEP_DIR"/global_step_* &>/dev/null; then
        echo ""
        echo "===== Evaluating $exp_name (step-based) ====="
        bash "$EVAL_SCRIPT" \
            --mode step \
            --ckpt-dir "$STEP_DIR" \
            --model-path "$MODEL_PATH" \
            --val-file "$VAL_FILE" \
            --val-n "$VAL_N" \
            --gpus "$N_GPUS" \
            --tp "$TP_SIZE" \
            --output-dir "${EXP_DIR}/eval_step"
    else
        echo "INFO: No step-based checkpoints for $exp_name — skipping step eval"
    fi

    # ---- Timed-based evaluation ----
    if [[ -d "$TIMED_DIR" ]] && ls "$TIMED_DIR"/ckpt_* &>/dev/null; then
        echo ""
        echo "===== Evaluating $exp_name (timed) ====="
        bash "$EVAL_SCRIPT" \
            --mode timed \
            --ckpt-dir "$TIMED_DIR" \
            --model-path "$MODEL_PATH" \
            --val-file "$VAL_FILE" \
            --val-n "$VAL_N" \
            --gpus "$N_GPUS" \
            --tp "$TP_SIZE" \
            --output-dir "${EXP_DIR}/eval_timed"
    else
        echo "INFO: No timed checkpoints for $exp_name — skipping timed eval"
    fi
done

echo ""
echo "============================================="
echo " All evaluations complete!"
echo ""
echo " Per-experiment results:"
for exp_name in "${SELECTED[@]}"; do
    EXP_DIR="${BASE_CKPT_DIR}/${exp_name}"
    [[ -f "${EXP_DIR}/eval_step/eval_summary.tsv" ]] && echo "   Step : ${EXP_DIR}/eval_step/eval_summary.tsv"
    [[ -f "${EXP_DIR}/eval_timed/eval_summary.tsv" ]] && echo "   Timed: ${EXP_DIR}/eval_timed/eval_summary.tsv"
done
echo ""
echo " Run the comparison script to produce unified results:"
echo "   python3 examples/custom_grpo/compare_results.py"
echo "============================================="
