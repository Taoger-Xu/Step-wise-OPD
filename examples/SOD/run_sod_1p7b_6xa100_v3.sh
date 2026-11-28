#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "$ROOT"
REQUESTED_STUDENT_MODEL_PATH="${STUDENT_MODEL_PATH:-}"
REQUESTED_EXPERIMENT_NAME="${EXPERIMENT_NAME:-}"
REQUESTED_DEFAULT_LOCAL_DIR="${DEFAULT_LOCAL_DIR:-}"

source examples/SOD/local_env.sh

export STUDENT_MODEL_PATH="${REQUESTED_STUDENT_MODEL_PATH:-$ROOT/models/SOD-Qwen3-1.7B-SFT}"
export EXPERIMENT_NAME="${REQUESTED_EXPERIMENT_NAME:-qwen3_1p7b_sod_6xa100_v3}"
export DEFAULT_LOCAL_DIR="${REQUESTED_DEFAULT_LOCAL_DIR:-$ROOT/outputs/qwen3_1p7b/sod_checkpoints_6xa100_v3}"
unset REQUESTED_STUDENT_MODEL_PATH REQUESTED_EXPERIMENT_NAME REQUESTED_DEFAULT_LOCAL_DIR

# Healthy 6 GPUs only (exclude GPU 0)
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-1,2,3,4,5,6}"
export NCCL_P2P_DISABLE="${SOD_NCCL_P2P_DISABLE:-1}"
export SOD_SHORT_STEP_FLOOR_ENABLE=1
export SOD_SHORT_STEP_MIN_TOKENS=16
export SOD_OVERRIDE_RESUME_LR=1

if [[ ! -f "$STUDENT_MODEL_PATH/config.json" ]]; then
  echo "SFT model missing: $STUDENT_MODEL_PATH" >&2
  exit 1
fi

cur_step=$(cat "$DEFAULT_LOCAL_DIR/latest_checkpointed_iteration.txt" 2>/dev/null || echo 0)
if [[ ! -s "$DEFAULT_LOCAL_DIR/latest_checkpointed_iteration.txt" ]]; then
  VAL_BEFORE_TRAIN=True
elif (( cur_step > 0 && cur_step % 10 == 0 )) && ! grep -aq "step:${cur_step} .*val-core/" "$ROOT/.local_setup/sod_1p7b_6xa100_v3.log" "$ROOT/wandb/latest-run/files/output.log" 2>/dev/null; then
  VAL_BEFORE_TRAIN=True
else
  VAL_BEFORE_TRAIN=False
fi

bash examples/SOD/run_sod.sh \
  ray_kwargs.ray_init.num_cpus=96 \
  trainer.n_gpus_per_node=6 \
  trainer.experiment_name="$EXPERIMENT_NAME" \
  trainer.default_local_dir="$DEFAULT_LOCAL_DIR" \
  custom_reward_function.name=compute_score_strict_outcome \
  ++algorithm.token_kl_reg.stepwise_delta=0.0 \
  ++algorithm.token_kl_reg.stepwise_opd_coef=0.5 \
  actor_rollout_ref.actor.optim.lr=3e-7 \
  data.train_batch_size=60 \
  actor_rollout_ref.actor.ppo_mini_batch_size=15 \
  actor_rollout_ref.actor.ulysses_sequence_parallel_size=2 \
  actor_rollout_ref.rollout.tensor_model_parallel_size=2 \
  actor_rollout_ref.actor.ppo_max_token_len_per_gpu=23040 \
  actor_rollout_ref.rollout.log_prob_max_token_len_per_gpu=46080 \
  actor_rollout_ref.ref.log_prob_max_token_len_per_gpu=46080 \
  actor_rollout_ref.actor.entropy_from_logits_with_chunking=True \
  actor_rollout_ref.actor.entropy_checkpointing=True \
  actor_rollout_ref.rollout.gpu_memory_utilization=0.80 \
  actor_rollout_ref.rollout.max_num_seqs=64 \
  actor_rollout_ref.rollout.max_num_batched_tokens=16384 \
  actor_rollout_ref.rollout.enforce_eager=True \
  actor_rollout_ref.rollout.free_cache_engine=True \
  actor_rollout_ref.rollout.max_model_len=23040 \
  actor_rollout_ref.rollout.val_kwargs.do_sample=True \
  trainer.val_before_train=$VAL_BEFORE_TRAIN \
  trainer.test_freq=10 \
  trainer.save_freq=1 \
  trainer.max_actor_ckpt_to_keep=10 "$@"
