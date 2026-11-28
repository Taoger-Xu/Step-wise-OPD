#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "$ROOT"
source examples/SOD/local_env_0p6b.sh

export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0,1,2,3,4,5,6}"
export NPROC_PER_NODE=7
export NCCL_P2P_DISABLE="${SOD_NCCL_P2P_DISABLE:-1}"
export EXPERIMENT_NAME=qwen3_0p6b_sft_7xa100
export SAVE_PATH="$ROOT/outputs/qwen3_0p6b/sft_checkpoints_7xa100"
export SAVE_FREQ=10
export MAX_CKPT_TO_KEEP=3

bash examples/SOD/run_sft.sh \
  optim.lr=5e-5 \
  data.train_batch_size=126 \
  data.micro_batch_size_per_gpu=1 \
  data.max_length=32768 \
  model.enable_gradient_checkpointing=True \
  ulysses_sequence_parallel_size=1 \
  trainer.total_epochs=5 "$@"
