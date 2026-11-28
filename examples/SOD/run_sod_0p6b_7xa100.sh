#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "$ROOT"
REQUESTED_STUDENT_MODEL_PATH="${STUDENT_MODEL_PATH:-}"
source examples/SOD/local_env_0p6b.sh
export STUDENT_MODEL_PATH="$ROOT/models/qwen3_0p6b_sft_full_hf"
if [[ -n "$REQUESTED_STUDENT_MODEL_PATH" ]]; then
  export STUDENT_MODEL_PATH="$REQUESTED_STUDENT_MODEL_PATH"
fi
unset REQUESTED_STUDENT_MODEL_PATH

export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0,1,2,3,4,5,6}"
export NCCL_P2P_DISABLE="${SOD_NCCL_P2P_DISABLE:-1}"
export EXPERIMENT_NAME=qwen3_0p6b_sod_7xa100
export DEFAULT_LOCAL_DIR="$ROOT/outputs/qwen3_0p6b/sod_checkpoints_7xa100"

if [[ ! -f "$STUDENT_MODEL_PATH/config.json" ]]; then
  echo "SFT model missing: $STUDENT_MODEL_PATH" >&2
  exit 1
fi

bash examples/SOD/run_sod.sh \
  ray_kwargs.ray_init.num_cpus=96 \
  trainer.n_gpus_per_node=7 \
  data.train_batch_size=56 \
  actor_rollout_ref.actor.ppo_mini_batch_size=14 \
  actor_rollout_ref.actor.ulysses_sequence_parallel_size=1 \
  actor_rollout_ref.rollout.tensor_model_parallel_size=1 \
  actor_rollout_ref.actor.ppo_max_token_len_per_gpu=23040 \
  actor_rollout_ref.rollout.log_prob_max_token_len_per_gpu=23040 \
  actor_rollout_ref.ref.log_prob_max_token_len_per_gpu=23040 \
  actor_rollout_ref.actor.entropy_from_logits_with_chunking=True \
  actor_rollout_ref.actor.entropy_checkpointing=True \
  actor_rollout_ref.rollout.gpu_memory_utilization=0.9 \
  actor_rollout_ref.rollout.max_num_seqs=56 \
  actor_rollout_ref.rollout.max_num_batched_tokens=14336 \
  actor_rollout_ref.rollout.enforce_eager=True \
  actor_rollout_ref.rollout.free_cache_engine=True \
  actor_rollout_ref.rollout.max_model_len=23040 \
  actor_rollout_ref.rollout.val_kwargs.do_sample=True \
  trainer.save_freq=1 \
  trainer.max_actor_ckpt_to_keep=2 "$@"
