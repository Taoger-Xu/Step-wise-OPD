#!/usr/bin/env bash
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "$ROOT"
source examples/SOD/local_env_0p6b.sh
export EXPERIMENT_NAME=qwen3_0p6b_sod_4090
if [[ ! -f "$STUDENT_MODEL_PATH/config.json" ]]; then
  echo "SFT model missing: $STUDENT_MODEL_PATH" >&2
  echo "Complete 0.6B SFT and merge its checkpoint before starting SOD." >&2
  exit 1
fi
bash examples/SOD/run_sod.sh \
  actor_rollout_ref.actor.fsdp_config.param_offload=True \
  actor_rollout_ref.actor.fsdp_config.optimizer_offload=True \
  actor_rollout_ref.actor.ppo_max_token_len_per_gpu=6144 \
  actor_rollout_ref.rollout.log_prob_max_token_len_per_gpu=6144 \
  actor_rollout_ref.ref.log_prob_max_token_len_per_gpu=6144 \
  actor_rollout_ref.actor.entropy_from_logits_with_chunking=True \
  actor_rollout_ref.actor.entropy_checkpointing=True \
  actor_rollout_ref.rollout.gpu_memory_utilization=0.5 \
  actor_rollout_ref.rollout.max_num_seqs=8 \
  actor_rollout_ref.rollout.max_num_batched_tokens=2048 \
  actor_rollout_ref.rollout.enforce_eager=True \
  actor_rollout_ref.rollout.free_cache_engine=True \
  actor_rollout_ref.rollout.max_model_len=23040 \
  actor_rollout_ref.rollout.val_kwargs.do_sample=True "$@"
