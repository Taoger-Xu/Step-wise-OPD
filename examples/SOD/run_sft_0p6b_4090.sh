#!/usr/bin/env bash
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "$ROOT"
source examples/SOD/local_env_0p6b.sh
export EXPERIMENT_NAME=qwen3_0p6b_sft_4090
bash examples/SOD/run_sft.sh \
  optim.lr=5e-5 \
  data.train_batch_size=128 \
  data.micro_batch_size_per_gpu=2 \
  data.max_length=32768 \
  model.enable_gradient_checkpointing=True \
  ulysses_sequence_parallel_size=4 \
  trainer.total_epochs=5 "$@"
