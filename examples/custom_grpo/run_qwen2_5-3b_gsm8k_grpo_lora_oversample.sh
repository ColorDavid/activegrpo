set -x

# GRPO with Rollout Over-Sampling and Selection
# This script runs GRPO with rollout_multiplier=2, meaning each prompt generates
# n * 2 = 10 responses during rollout, then the top-5 (by reward) are selected
# for actor training. This explores a wider response space while keeping
# training cost (old_log_prob, ref_log_prob, advantage, actor update) constant.
#
# Key new parameters:
#   algorithm.rollout_selection.multiplier=2   -- over-sample factor (2x rollout)
#   algorithm.rollout_selection.strategy=max_reward  -- selection strategy
#
# Available strategies: max_reward, min_reward, random, diverse_reward
# Custom strategies can be registered via:
#   verl.trainer.ppo.rollout_selection.register_selection_strategy

python3 -m verl.trainer.main_ppo \
    algorithm.adv_estimator=grpo \
    +algorithm.rollout_selection.multiplier=2 \
    +algorithm.rollout_selection.strategy=max_reward \
    trainer.val_before_train=False \
    data.train_files=$HOME/data/gsm8k/train.parquet \
    data.val_files=$HOME/data/gsm8k/test.parquet \
    data.train_batch_size=64 \
    data.max_prompt_length=512 \
    data.max_response_length=1024 \
    data.filter_overlong_prompts=True \
    data.truncation='error' \
    data.shuffle=False \
    actor_rollout_ref.model.path=Qwen/Qwen2.5-3B-Instruct \
    actor_rollout_ref.model.lora_rank=64 \
    actor_rollout_ref.model.lora_alpha=32 \
    actor_rollout_ref.actor.optim.lr=3e-6 \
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
    actor_rollout_ref.rollout.tensor_model_parallel_size=2 \
    actor_rollout_ref.rollout.name=vllm \
    actor_rollout_ref.rollout.gpu_memory_utilization=0.5 \
    actor_rollout_ref.rollout.max_num_seqs=256 \
    actor_rollout_ref.rollout.n=5 \
    actor_rollout_ref.rollout.load_format=safetensors \
    actor_rollout_ref.rollout.layered_summon=True \
    actor_rollout_ref.ref.log_prob_micro_batch_size_per_gpu=40 \
    actor_rollout_ref.ref.fsdp_config.param_offload=True \
    algorithm.use_kl_in_reward=False \
    trainer.critic_warmup=0 \
    trainer.default_local_dir=/var/tmp/verl_checkpoints/step_based \
    +trainer.timed_checkpoint_dir=/var/tmp/verl_checkpoints/timed \
    +trainer.timed_checkpoint_interval=3600 \
    trainer.logger='["console","wandb"]' \
    trainer.project_name='verl_grpo_example_gsm8k_0223_oversample' \
    trainer.experiment_name='qwen2.5_3b_grpo_lora_oversample_x2_maxreward' \
    trainer.n_gpus_per_node=8 \
    trainer.nnodes=1 \
    trainer.save_freq=40 \
    trainer.test_freq=5 \
    trainer.total_epochs=15 $@
