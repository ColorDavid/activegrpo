#!/usr/bin/env bash
set -euo pipefail

# =============================================================================
# Master experiment runner: Over-sampling GRPO with different selection strategies
# vs. standard GRPO baseline on GSM8K.
#
# Experiments:
#   1) baseline        — standard GRPO (multiplier=1, no over-sampling)
#   2) max_reward      — multiplier=2, select top-reward responses
#   3) min_reward      — multiplier=2, select lowest-reward responses (ablation)
#   4) random          — multiplier=2, random selection (ablation)
#   5) diverse_reward  — multiplier=2, maximise reward diversity within group
#   6) low_ppl         — multiplier=2, select lowest-perplexity responses
#   7) high_ppl        — multiplier=2, select highest-perplexity responses
#
# All experiments share the same hyperparameters (model, lr, batch_size, epochs,
# etc.) and differ ONLY in the rollout_selection config to ensure fair comparison.
#
# Checkpoint paths (under /var/tmp):
#   Step-based: /var/tmp/verl_checkpoints/<exp_name>/step_based/
#   Timed:      /var/tmp/verl_checkpoints/<exp_name>/timed/
#
# Usage:
#   bash run_all_experiments.sh              # run ALL experiments sequentially
#   bash run_all_experiments.sh baseline     # run single experiment by name
#   bash run_all_experiments.sh max_reward min_reward  # run specific experiments
#
# You can resume a failed run by simply re-running — verl will auto-detect
# existing checkpoints and resume if present.
# =============================================================================

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
VERL_DIR="$(cd "$SCRIPT_DIR/../.." && pwd)"
cd "$VERL_DIR"

# ---- Common hyperparameters -----------------------------------------------
MODEL_PATH="Qwen/Qwen2.5-3B-Instruct"
TRAIN_FILE="$HOME/data/gsm8k/train.parquet"
VAL_FILE="$HOME/data/gsm8k/test.parquet"
TRAIN_BATCH_SIZE=64
MAX_PROMPT_LEN=512
MAX_RESP_LEN=1024
LR=3e-6
LORA_RANK=64
LORA_ALPHA=32
ROLLOUT_N=5            # base n per prompt (before multiplier)
TOTAL_EPOCHS=15
SAVE_FREQ=20           # save checkpoint every N steps
TEST_FREQ=5            # validate every N steps
N_GPUS=8
TP_SIZE=2
TIMED_INTERVAL=3600    # timed checkpoint every 1 hour

BASE_CKPT_DIR="/var/tmp/verl_checkpoints"
PROJECT_NAME="verl_grpo_gsm8k_oversample_exp"

# ---- Experiment definitions ------------------------------------------------
# Format: "name|multiplier|strategy"
ALL_EXPERIMENTS=(
    "baseline|1|max_reward"
    "max_reward|2|max_reward"
    "min_reward|2|min_reward"
    "random|2|random"
    "diverse_reward|2|diverse_reward"
    "low_ppl|2|low_ppl"
    "high_ppl|2|high_ppl"
)

# ---- Parse CLI: select which experiments to run ---------------------------
if [[ $# -gt 0 ]]; then
    SELECTED_NAMES=("$@")
else
    SELECTED_NAMES=()
    for exp in "${ALL_EXPERIMENTS[@]}"; do
        IFS='|' read -r name _ _ <<< "$exp"
        SELECTED_NAMES+=("$name")
    done
fi

# ---- Validate selected experiments ----------------------------------------
validate_experiment() {
    local target="$1"
    for exp in "${ALL_EXPERIMENTS[@]}"; do
        IFS='|' read -r name _ _ <<< "$exp"
        if [[ "$name" == "$target" ]]; then
            return 0
        fi
    done
    echo "ERROR: Unknown experiment name '$target'"
    echo "Available: $(for e in "${ALL_EXPERIMENTS[@]}"; do IFS='|' read -r n _ _ <<< "$e"; echo -n "$n "; done)"
    exit 1
}

for sel in "${SELECTED_NAMES[@]}"; do
    validate_experiment "$sel"
done

echo "============================================="
echo " Over-sampling GRPO Experiment Suite"
echo " Experiments to run: ${SELECTED_NAMES[*]}"
echo " Model: $MODEL_PATH"
echo " GPUs: $N_GPUS × $(nvidia-smi --query-gpu=name --format=csv,noheader | head -1)"
echo " Epochs: $TOTAL_EPOCHS  |  Rollout n: $ROLLOUT_N"
echo "============================================="

# ---- Run function -----------------------------------------------------------
run_experiment() {
    local name="$1"
    local multiplier="$2"
    local strategy="$3"

    local step_dir="${BASE_CKPT_DIR}/${name}/step_based"
    local timed_dir="${BASE_CKPT_DIR}/${name}/timed"
    mkdir -p "$step_dir" "$timed_dir"

    local experiment_name="gsm8k_grpo_${name}"
    if [[ "$multiplier" -gt 1 ]]; then
        experiment_name="gsm8k_grpo_x${multiplier}_${strategy}"
    fi

    local log_file="${BASE_CKPT_DIR}/${name}/train.log"
    mkdir -p "$(dirname "$log_file")"

    echo ""
    echo "============================================="
    echo " Starting: $name (multiplier=$multiplier, strategy=$strategy)"
    echo " Step-based checkpoints: $step_dir"
    echo " Timed checkpoints:      $timed_dir"
    echo " Log file:               $log_file"
    echo "============================================="

    set -x
    python3 -m verl.trainer.main_ppo \
        algorithm.adv_estimator=grpo \
        +algorithm.rollout_selection.multiplier="$multiplier" \
        +algorithm.rollout_selection.strategy="$strategy" \
        trainer.val_before_train=False \
        data.train_files="$TRAIN_FILE" \
        data.val_files="$VAL_FILE" \
        data.train_batch_size="$TRAIN_BATCH_SIZE" \
        data.max_prompt_length="$MAX_PROMPT_LEN" \
        data.max_response_length="$MAX_RESP_LEN" \
        data.filter_overlong_prompts=True \
        data.truncation='error' \
        data.shuffle=False \
        actor_rollout_ref.model.path="$MODEL_PATH" \
        actor_rollout_ref.model.lora_rank="$LORA_RANK" \
        actor_rollout_ref.model.lora_alpha="$LORA_ALPHA" \
        actor_rollout_ref.actor.optim.lr="$LR" \
        actor_rollout_ref.model.use_remove_padding=True \
        actor_rollout_ref.actor.ppo_mini_batch_size=64 \
        actor_rollout_ref.actor.ppo_micro_batch_size_per_gpu=10 \
        actor_rollout_ref.actor.use_kl_loss=True \
        actor_rollout_ref.actor.kl_loss_coef=0.001 \
        actor_rollout_ref.actor.kl_loss_type=low_var_kl \
        actor_rollout_ref.actor.entropy_coeff=0 \
        actor_rollout_ref.model.enable_gradient_checkpointing=True \
        actor_rollout_ref.actor.fsdp_config.param_offload=False \
        actor_rollout_ref.actor.fsdp_config.optimizer_offload=False \
        actor_rollout_ref.rollout.log_prob_micro_batch_size_per_gpu=40 \
        actor_rollout_ref.rollout.tensor_model_parallel_size="$TP_SIZE" \
        actor_rollout_ref.rollout.name=vllm \
        actor_rollout_ref.rollout.gpu_memory_utilization=0.5 \
        actor_rollout_ref.rollout.max_num_seqs=256 \
        actor_rollout_ref.rollout.n="$ROLLOUT_N" \
        actor_rollout_ref.rollout.load_format=safetensors \
        actor_rollout_ref.rollout.layered_summon=True \
        actor_rollout_ref.ref.log_prob_micro_batch_size_per_gpu=40 \
        actor_rollout_ref.ref.fsdp_config.param_offload=True \
        algorithm.use_kl_in_reward=False \
        trainer.critic_warmup=0 \
        trainer.default_local_dir="$step_dir" \
        +trainer.timed_checkpoint_dir="$timed_dir" \
        +trainer.timed_checkpoint_interval="$TIMED_INTERVAL" \
        trainer.logger='["console","wandb"]' \
        trainer.project_name="$PROJECT_NAME" \
        trainer.experiment_name="$experiment_name" \
        trainer.n_gpus_per_node="$N_GPUS" \
        trainer.nnodes=1 \
        trainer.save_freq="$SAVE_FREQ" \
        trainer.test_freq="$TEST_FREQ" \
        trainer.total_epochs="$TOTAL_EPOCHS" \
        2>&1 | tee "$log_file"
    set +x

    echo ""
    echo " ✓ Finished: $name"
    echo ""
}

# ---- Main loop: run selected experiments sequentially ----------------------
TOTAL=${#SELECTED_NAMES[@]}
CURRENT=0
START_TIME=$(date +%s)

for sel_name in "${SELECTED_NAMES[@]}"; do
    CURRENT=$((CURRENT + 1))
    for exp in "${ALL_EXPERIMENTS[@]}"; do
        IFS='|' read -r name multiplier strategy <<< "$exp"
        if [[ "$name" == "$sel_name" ]]; then
            echo ""
            echo ">>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>"
            echo " Experiment $CURRENT / $TOTAL: $name"
            echo ">>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>"
            EXP_START=$(date +%s)
            run_experiment "$name" "$multiplier" "$strategy"
            EXP_END=$(date +%s)
            EXP_ELAPSED=$((EXP_END - EXP_START))
            echo " ⏱ Experiment $name took $((EXP_ELAPSED / 3600))h $((EXP_ELAPSED % 3600 / 60))m $((EXP_ELAPSED % 60))s"
            break
        fi
    done
done

END_TIME=$(date +%s)
TOTAL_ELAPSED=$((END_TIME - START_TIME))
echo ""
echo "============================================="
echo " ALL EXPERIMENTS COMPLETE"
echo " Total wall time: $((TOTAL_ELAPSED / 3600))h $((TOTAL_ELAPSED % 3600 / 60))m $((TOTAL_ELAPSED % 60))s"
echo " Checkpoints in: $BASE_CKPT_DIR"
echo "============================================="
