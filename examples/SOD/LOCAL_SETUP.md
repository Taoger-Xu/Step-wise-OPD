# 本机复现准备

在仓库根目录运行：

```bash
conda activate SOD
source examples/SOD/local_env.sh
python scripts/verify_repro_setup.py
```

数据在 `dataset/`，模型在 `models/`。版本记录在 `.local_setup/assets-manifest.json`。
`Qwen3-1.7B` 用于从头 SFT，`SOD-Qwen3-1.7B-SFT` 是仓库作者发布的冷启动检查点，
可直接作为 SOD 学生。教师为 `SOD-GRPO_teacher-4B`。

工具服务在另一个终端启动：

```bash
bash scripts/start_local_sandbox.sh
```

使用上游 SandboxFusion 的本地运行模式，监听 `127.0.0.1:8080`；
Python 执行环境为独立的 `sandbox-runtime`。该模式没有容器隔离，仅供本机复现实验。
服务源码位于 `.local_setup/SandboxFusion/`。

本机为 8× RTX 4090 D 24GB，原始脚本针对 8× 80–96GB GPU。
配置好环境和模型不代表原始大批量长序列训练可直接运行。
SFT 可以从以下保守设置开始（仍需根据真实序列长度验证显存）：

```bash
bash examples/SOD/run_sft.sh optim.lr=5e-5 \
  data.micro_batch_size_per_gpu=1 model.enable_gradient_checkpointing=true
```

SOD 先使用小批量、缩短生成长度完成 smoke run，再逐步提高；
这会改变实验设置，不能将其结果直接称为论文口径复现。
运行 SOD 前，按需要将 `STUDENT_MODEL_PATH` 改为自己合并后的 SFT 模型。

重新下载（支持断点续传）：

```bash
python scripts/download_repro_assets.py
```

环境主依赖见 `requirements-local.txt`，完整安装快照保存于 `.local_setup/requirements-freeze.txt`。
未直接运行仓库旧安装脚本：其固定的 tensordict 0.6.2 与 setup.py 要求冲突，
且依赖未随仓库提供的本地 wheel。当前使用 vLLM 0.9.1 / PyTorch 2.7.0。

重新配置环境：

```bash
bash scripts/install_local_repro_env.sh
```

校验记录：`.local_setup/data-validation.log`、`.local_setup/verification.log`。
工具服务以终端前台进程运行，退出后可用启动脚本重新启动。

兼容性固定：PyArrow 20.0.0 配合 NumPy 1.26.4；Anthropic 0.49.0 提供项目评测代码使用的旧常量。

本次准备已通过：全部 Parquet 完整读取；模型分片和 tokenizer 加载；
三个模型使用 BF16 + FlashAttention 2 的 GPU 前向计算；FlashAttention 内核；
8 张 GPU 的 CUDA 运算与 NCCL all-reduce；vLLM V1 实际生成；
奖励与训练模块导入；SandboxFusion Python 执行；`pip check`。
这些是环境检查，尚未启动正式 SFT/SOD 训练。
