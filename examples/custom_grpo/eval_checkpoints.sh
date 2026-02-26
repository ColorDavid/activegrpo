#!/usr/bin/env bash
set -euo pipefail

# =============================================================================
# Evaluate GRPO checkpoints saved during over-sampling training.
#
# Supports TWO checkpoint layouts:
#
#   1) Step-based  — folder names like  global_step_20, global_step_40, …
#      Example:
#        bash eval_checkpoints.sh --mode step \
#            --ckpt-dir /var/tmp/verl_checkpoints/step_based
#
#   2) Timed-based — folder names like  ckpt_20260224_150000_global_step_42, …
#      Example:
#        bash eval_checkpoints.sh --mode timed \
#            --ckpt-dir /var/tmp/verl_checkpoints/timed
#
# You can also evaluate a SINGLE checkpoint directly:
#        bash eval_checkpoints.sh --mode single \
#            --ckpt-dir /var/tmp/verl_checkpoints/step_based/global_step_20
#
# Common options:
#   --model-path        Base model path (default: Qwen/Qwen2.5-3B-Instruct)
#   --val-file          Validation parquet file
#   --val-n             Number of samples per prompt during validation (default: 5)
#   --output-dir        Directory to dump per-checkpoint JSONL results
#   --gpus              Number of GPUs (default: 8)
#   --tp                Tensor parallel size (default: 2)
#   --extra-args        Any extra CLI args passed through to verl
# =============================================================================

# ---- Defaults ---------------------------------------------------------------
MODE="step"
CKPT_DIR=""
MODEL_PATH="Qwen/Qwen2.5-3B-Instruct"
VAL_FILE="$HOME/data/gsm8k/test.parquet"
VAL_N=5
OUTPUT_DIR=""
N_GPUS=8
TP_SIZE=2
EXTRA_ARGS=""

# ---- Parse arguments --------------------------------------------------------
while [[ $# -gt 0 ]]; do
    case "$1" in
        --mode)        MODE="$2";        shift 2 ;;
        --ckpt-dir)    CKPT_DIR="$2";    shift 2 ;;
        --model-path)  MODEL_PATH="$2";  shift 2 ;;
        --val-file)    VAL_FILE="$2";    shift 2 ;;
        --val-n)       VAL_N="$2";       shift 2 ;;
        --output-dir)  OUTPUT_DIR="$2";  shift 2 ;;
        --gpus)        N_GPUS="$2";      shift 2 ;;
        --tp)          TP_SIZE="$2";     shift 2 ;;
        --extra-args)  EXTRA_ARGS="$2";  shift 2 ;;
        *)
            echo "Unknown option: $1"
            echo "Usage: $0 --mode {step|timed|single} --ckpt-dir <path> [options]"
            exit 1
            ;;
    esac
done

if [[ -z "$CKPT_DIR" ]]; then
    echo "Error: --ckpt-dir is required."
    echo "Usage: $0 --mode {step|timed|single} --ckpt-dir <path> [options]"
    exit 1
fi

# ---- Discover checkpoint folders --------------------------------------------
discover_checkpoints() {
    local dir="$1"
    local mode="$2"

    case "$mode" in
        step)
            # Match  global_step_*  folders, sort numerically by step number
            find "$dir" -maxdepth 1 -type d -name 'global_step_*' \
                | sed 's|.*/global_step_||' \
                | sort -n \
                | while read -r num; do echo "${dir}/global_step_${num}"; done
            ;;
        timed)
            # Match  ckpt_*_global_step_*  folders, sort by timestamp (lexicographic)
            find "$dir" -maxdepth 1 -type d -name 'ckpt_*_global_step_*' \
                | sort
            ;;
        single)
            # Single checkpoint — just echo the path itself
            echo "$dir"
            ;;
        *)
            echo "Error: --mode must be one of: step, timed, single"
            exit 1
            ;;
    esac
}

CKPT_LIST=$(discover_checkpoints "$CKPT_DIR" "$MODE")

if [[ -z "$CKPT_LIST" ]]; then
    echo "No checkpoints found in $CKPT_DIR (mode=$MODE)"
    exit 1
fi

CKPT_COUNT=$(echo "$CKPT_LIST" | wc -l)
echo "============================================="
echo " Evaluating $CKPT_COUNT checkpoint(s)  [mode=$MODE]"
echo " Checkpoint dir : $CKPT_DIR"
echo " Model          : $MODEL_PATH"
echo " Val file       : $VAL_FILE"
echo " Val n          : $VAL_N"
echo " GPUs           : $N_GPUS  (TP=$TP_SIZE)"
echo "============================================="

# ---- Set up output dir ------------------------------------------------------
if [[ -z "$OUTPUT_DIR" ]]; then
    OUTPUT_DIR="${CKPT_DIR}/eval_results"
fi
mkdir -p "$OUTPUT_DIR"

# ---- Summary file -----------------------------------------------------------
SUMMARY_FILE="${OUTPUT_DIR}/eval_summary.tsv"
# Write header if new file
if [[ ! -f "$SUMMARY_FILE" ]]; then
    printf "checkpoint\tstep\ttimestamp\tmetrics_json\n" > "$SUMMARY_FILE"
fi

# ---- Helper: extract step number from a checkpoint folder path --------------
extract_step() {
    local path="$1"
    # Works for both  global_step_42  and  ckpt_20260224_150000_global_step_42
    echo "$path" | grep -oP 'global_step_\K[0-9]+' | tail -1
}

# ---- Helper: extract timestamp from timed checkpoint folder name ------------
extract_timestamp() {
    local path="$1"
    local base
    base=$(basename "$path")
    echo "$base" | grep -oP 'ckpt_\K[0-9]{8}_[0-9]{6}' || echo "N/A"
}

# ---- Evaluate each checkpoint -----------------------------------------------
IDX=0
for CKPT_PATH in $CKPT_LIST; do
    IDX=$((IDX + 1))
    STEP=$(extract_step "$CKPT_PATH")
    TIMESTAMP=$(extract_timestamp "$CKPT_PATH")
    CKPT_NAME=$(basename "$CKPT_PATH")

    echo ""
    echo "---------------------------------------------"
    echo " [$IDX/$CKPT_COUNT] Evaluating: $CKPT_NAME"
    echo "   Step=$STEP  Timestamp=$TIMESTAMP"
    echo "---------------------------------------------"

    # Per-checkpoint output dir for JSONL dumps
    CKPT_OUTPUT_DIR="${OUTPUT_DIR}/${CKPT_NAME}"
    mkdir -p "$CKPT_OUTPUT_DIR"

    # Log file for this evaluation
    LOG_FILE="${CKPT_OUTPUT_DIR}/eval.log"

    # Run verl in val_only mode, loading from this checkpoint
    set -x
    python3 -m verl.trainer.main_ppo \
        algorithm.adv_estimator=grpo \
        trainer.val_before_train=True \
        trainer.val_only=True \
        trainer.resume_mode=resume_path \
        trainer.resume_from_path="$CKPT_PATH" \
        trainer.default_local_dir="$CKPT_DIR" \
        +trainer.validation_data_dir="$CKPT_OUTPUT_DIR" \
        data.train_files="$VAL_FILE" \
        data.val_files="$VAL_FILE" \
        data.train_batch_size=64 \
        data.max_prompt_length=512 \
        data.max_response_length=1024 \
        data.filter_overlong_prompts=True \
        data.truncation='error' \
        actor_rollout_ref.model.path="$MODEL_PATH" \
        actor_rollout_ref.model.lora_rank=64 \
        actor_rollout_ref.model.lora_alpha=32 \
        actor_rollout_ref.model.use_remove_padding=True \
        actor_rollout_ref.rollout.log_prob_micro_batch_size_per_gpu=40 \
        actor_rollout_ref.rollout.tensor_model_parallel_size="$TP_SIZE" \
        actor_rollout_ref.rollout.name=vllm \
        actor_rollout_ref.rollout.gpu_memory_utilization=0.5 \
        actor_rollout_ref.rollout.max_num_seqs=256 \
        actor_rollout_ref.rollout.n="$VAL_N" \
        actor_rollout_ref.rollout.val_kwargs.n="$VAL_N" \
        actor_rollout_ref.rollout.load_format=safetensors \
        actor_rollout_ref.rollout.layered_summon=True \
        actor_rollout_ref.ref.log_prob_micro_batch_size_per_gpu=40 \
        actor_rollout_ref.ref.fsdp_config.param_offload=True \
        algorithm.use_kl_in_reward=False \
        trainer.logger='["console"]' \
        trainer.project_name='eval_checkpoints' \
        trainer.experiment_name="eval_${CKPT_NAME}" \
        trainer.n_gpus_per_node="$N_GPUS" \
        trainer.nnodes=1 \
        trainer.save_freq=-1 \
        trainer.test_freq=1 \
        $EXTRA_ARGS \
        2>&1 | tee "$LOG_FILE"
    set +x

    # Extract key metrics from the log and append to summary
    # Look for val-core metrics in the log output
    METRICS_LINE=$(grep -oP 'val-core/[^\s]+' "$LOG_FILE" | head -20 | tr '\n' '; ' || echo "N/A")
    printf "%s\t%s\t%s\t%s\n" "$CKPT_NAME" "$STEP" "$TIMESTAMP" "$METRICS_LINE" >> "$SUMMARY_FILE"

    echo " [$IDX/$CKPT_COUNT] Done: $CKPT_NAME → $CKPT_OUTPUT_DIR"
done

echo ""
echo "============================================="
echo " Evaluation complete!"
echo " Results: $OUTPUT_DIR"
echo " Summary: $SUMMARY_FILE"
echo "============================================="
echo ""
echo "Summary:"
column -t -s $'\t' "$SUMMARY_FILE" 2>/dev/null || cat "$SUMMARY_FILE"
