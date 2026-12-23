# 从冷启动到六卡训练

### 1. 环境、数据和工具

```bash
git clone https://github.com/Taoger-Xu/Step-wise-OPD.git
cd Step-wise-OPD
conda create -n SOD python=3.11
conda activate SOD
bash scripts/install_vllm_sglang_mcore.sh
pip install -e '.[vllm]'
```

下载 [3K SFT 数据](https://huggingface.co/datasets/Gen-Verse/Open-AgentRL-SFT-3K)、[30K RL 数据](https://huggingface.co/datasets/Gen-Verse/Open-AgentRL-30K)、[评测数据](https://huggingface.co/datasets/Gen-Verse/Open-AgentRL-Eval)，以及 [Qwen3-1.7B](https://huggingface.co/Qwen/Qwen3-1.7B) 学生基础模型和 [4B 教师](https://huggingface.co/youngzhong/SOD-GRPO_teacher-4B)。原仓库也支持 [Qwen3-0.6B](https://huggingface.co/Qwen/Qwen3-0.6B) 学生。

工具执行需要 [SandboxFusion](https://github.com/bytedance/SandboxFusion)。部署后将地址写入 `recipe/demystify/sandbox_fusion_tool_config.yaml`；代码评测地址也可用 `SOD_SANDBOX_FUSION_URL` 设置。本机配置使用 `http://127.0.0.1:8080/run_code`。

### 2. 冷启动 SFT

```bash
export MODEL_PATH=/path/to/Qwen3-1.7B
export TRAIN_DATA=/path/to/full_sft_3k_shuffled_v4.parquet
export SAVE_PATH=/path/to/sft_checkpoints
bash examples/SOD/run_sft.sh optim.lr=5e-5
```

本次 1.7B 复现使用 8 张 GPU、全局 batch 128、每卡 micro batch 16、序列并行 4、最大长度 32,768、右截断、学习率 `5e-5`、5 个 epoch。当前脚本每 10 步保存一次且只保留最近 1 个检查点；多卡通信在本机设置了 `NCCL_P2P_DISABLE=1`。

### 3. 合并 SFT 检查点

SFT 产生 FSDP 分片检查点；SOD 加载 Hugging Face 格式的学生模型：

```bash
python -m verl.model_merger merge --backend fsdp \
  --local_dir /path/to/sft_checkpoints/global_step_115 \
  --target_dir /path/to/qwen3_1p7b_sft_hf
```

### 4. SOD 训练

```bash
export OPEN_AGENT_RL=/path/to/Open-AgentRL-30K.parquet
export AIME_2024=/path/to/aime_2024_problems.parquet
export AIME_2025=/path/to/aime_2025_problems.parquet
export STUDENT_MODEL_PATH=/path/to/qwen3_1p7b_sft_hf
export TEACHER_MODEL_PATH=/path/to/SOD-GRPO_teacher-4B
export TOOL_CONFIG_PATH=recipe/demystify/sandbox_fusion_tool_config.yaml
export DEFAULT_LOCAL_DIR=/path/to/sod_checkpoints
bash examples/SOD/run_sod.sh
```

`run_sod.sh` 默认使用 8 张 GPU、训练 batch 64、每题采样 16 条轨迹、学生学习率 `1e-6`、最多 16 轮工具交互、训练 1 个 epoch，并每 10 步评测和保存。原 README 的参考硬件为 8× H20 96GB；本次 SOD 使用下面的六卡配置。教师是项目提供的 GRPO 检查点，学生训练脚本不会重新训练教师。

### 六卡实验入口

上面的通用脚本用于了解公共参数。要运行本项目最后一阶段的配置，请直接执行下面的命令，跳过通用脚本。先按 [local_env.sh](https://github.com/Taoger-Xu/Step-wise-OPD/blob/main/examples/SOD/local_env.sh) 摆放 dataset 和 models，脚本会重设数据、教师和工具路径。检查 Ray 的 96 CPU 配置是否适合本机。

```bash
export CUDA_VISIBLE_DEVICES=0,1,2,3,4,5
export STUDENT_MODEL_PATH=/path/to/qwen3_1p7b_sft_hf
export DEFAULT_LOCAL_DIR="$PWD/outputs/sod_v3"
bash examples/SOD/run_sod_1p7b_6xa100_v3.sh
```

从空目录运行会从 SFT 开始，全程使用 v3。历史实验在 Step 50 和 70 切换配置，详见[复盘](./post.md)。要续训，请指向包含迭代标记和对应完整 FSDP 状态的目录。三个脚本默认输出目录不同，切换版本前先备份并核对路径。公开的推理权重不能替代优化器和调度器状态。

### 5. 独立评测

```bash
bash examples/SOD/eval/run_eval_aime.sh
bash examples/SOD/eval/run_eval_livecodebench.sh
```

评测数据还包含 GPQA-Diamond。比较 SFT 与 SOD 检查点时，应说明采样设置与论文 average@32 口径是否一致。

## 模型与原论文引用

论文作者提供的模型：[SOD-0.6B](https://huggingface.co/youngzhong/SOD-0.6B)、[SOD-1.7B](https://huggingface.co/youngzhong/SOD-1.7B)、[SOD-GRPO_teacher-4B](https://huggingface.co/youngzhong/SOD-GRPO_teacher-4B)。本次复现的冷启动模型：[Qwen3-1.7B SFT](https://huggingface.co/Taoger-Xu/SOD-Qwen3-1.7B-SFT)；当前最优的 SOD Step 170 检查点临时放在同一仓库的 [`SOD-step170/`](https://huggingface.co/Taoger-Xu/SOD-Qwen3-1.7B-SFT/tree/main/SOD-step170) 子目录。

原 README 中的论文引用保留如下：

```bibtex
@article{zhong2026sod,
  title={SOD: Step-wise On-policy Distillation for Small Language Model Agents},
  author={Zhong, Qiyong and Zheng, Mao and Song, Mingyang and Lin, Xin and Sun, Jie and Jiang, Houcheng and Wang, Xiang and Fang, Junfeng},
  journal={arXiv preprint arXiv:2605.07725},
  year={2026}
}
```

本项目基于 [VeRL](https://github.com/volcengine/verl)、[Open-AgentRL](https://github.com/Gen-Verse/Open-AgentRL) 和 [ReTool](https://github.com/ReTool-RL/ReTool) 的工作。
