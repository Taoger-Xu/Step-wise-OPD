# Source from the repository root after: conda activate SOD
source examples/SOD/local_env.sh
export MODEL_PATH="$SOD_ROOT/models/Qwen3-0.6B"
export STUDENT_MODEL_PATH="$SOD_ROOT/models/qwen3_0p6b_sft_hf"
export SAVE_PATH="$SOD_ROOT/outputs/qwen3_0p6b/sft_checkpoints"
export DEFAULT_LOCAL_DIR="$SOD_ROOT/outputs/qwen3_0p6b/sod_checkpoints"
export EXPERIMENT_NAME=qwen3_0p6b
