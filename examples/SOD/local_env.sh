# Source after: conda activate SOD
if [ -n "${BASH_VERSION:-}" ]; then
  SOD_ENV_FILE="${BASH_SOURCE[0]}"
elif [ -n "${ZSH_VERSION:-}" ]; then
  SOD_ENV_FILE="${(%):-%x}"
else
  echo "Please source this file from bash or zsh." >&2
  return 1
fi
SOD_ROOT="$(cd "$(dirname "$SOD_ENV_FILE")/../.." && pwd)"
unset SOD_ENV_FILE
export DATA_ROOT="$SOD_ROOT/dataset"
export MODEL_PATH="$SOD_ROOT/models/Qwen3-1.7B"
export TRAIN_DATA="$DATA_ROOT/Open-AgentRL-SFT-3K/full_sft_3k_shuffled_v4.parquet"
export OPEN_AGENT_RL="$DATA_ROOT/Open-AgentRL-30K/Open-AgentRL-30K.parquet"
export AIME_2024="$DATA_ROOT/Open-AgentRL-Eval/aime2024/aime_2024_problems.parquet"
export AIME_2025="$DATA_ROOT/Open-AgentRL-Eval/aime2025/aime_2025_problems.parquet"
export LIVECODEBENCH="$DATA_ROOT/Open-AgentRL-Eval/livecodebench-v6/lcb_v6_2502_2505.parquet"
export GPQA_DIAMOND="$DATA_ROOT/Open-AgentRL-Eval/gpqa-diamond/gpqa_diamond.parquet"
export STUDENT_MODEL_PATH="$SOD_ROOT/models/SOD-Qwen3-1.7B-SFT"
export TEACHER_MODEL_PATH="$SOD_ROOT/models/SOD-GRPO_teacher-4B"
export TOOL_CONFIG_PATH="$SOD_ROOT/recipe/demystify/sandbox_fusion_tool_config.yaml"
export SOD_SANDBOX_FUSION_URL=http://127.0.0.1:8080/run_code
export SAVE_PATH="$SOD_ROOT/outputs/sft_checkpoints"
export DEFAULT_LOCAL_DIR="$SOD_ROOT/outputs/sod_checkpoints"
export WANDB_MODE=offline
export NCCL_P2P_DISABLE=1
export NCCL_CUMEM_HOST_ENABLE=0
export VLLM_USE_V1=1

# This checkout tracks bytecode files; avoid rewriting them during local runs.
export PYTHONDONTWRITEBYTECODE=1
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-1}"
