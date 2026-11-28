# Step-wise OPD 复现备份（0.6B SFT 起步）

此备份保留本地修改后的项目源码、数据、模型和环境依赖。它不包含 SOD 第 8 步的训练检查点；新机器从 `models/Qwen3-0.6B` 开始 SFT。

## 目录

- `project-source.tar.gz`：项目源码（包括本地未提交的适配脚本），不含训练输出。
- `models/`：基础模型、教师模型及已有的合并 SFT 模型。`SOD-GRPO_teacher-4B` 已重新分为 3 个小于 4 GB 的 safetensors 文件，以适配 FAT32 U 盘。
- `dataset/`：SFT 3K、RL 30K 和评测数据。
- `environment/wheels/`：本机安装时使用的主要离线 wheel。
- `environment/SandboxFusion-source.tar.gz`：本地代码执行服务源码。
- `environment/*-pip-freeze.txt`：两个 Python 环境的依赖版本快照。
- `installers/todesk-v4.9.8.1-amd64.deb`：从 ToDesk 官方下载的 Ubuntu/Debian x64 安装包（仅备份，未在本机安装）。

## 在新机器恢复文件

```bash
mkdir -p ~/work/Step-wise-OPD
tar -xzf /path/to/backup/project-source.tar.gz -C ~/work/Step-wise-OPD
cd ~/work/Step-wise-OPD
cp -r /path/to/backup/models /path/to/backup/dataset .
mkdir -p .local_setup/wheels
cp -r /path/to/backup/environment/wheels/. .local_setup/wheels/
tar -xzf /path/to/backup/environment/SandboxFusion-source.tar.gz -C .local_setup
```

`/path/to/backup` 改为 U 盘中实际的 `backup` 路径。

## 环境与 SFT

建议使用 Python 3.11，并参考 `examples/SOD/requirements-local.txt` 和两个 freeze 文件安装训练与沙箱环境。安装脚本为 `scripts/install_local_repro_env.sh`；如果新机器可访问网络，它会补齐依赖。沙箱可由 `scripts/start_local_sandbox.sh` 启动，但只做 SFT 时无需启动。

7 张 A100 的 SFT 起步命令：

```bash
conda activate SOD
bash examples/SOD/run_sft_0p6b_7xa100.sh
```

该脚本使用 0.6B 基础模型、SFT 3K 数据、7 张 GPU、全局 batch 126、每卡 micro batch 2、SP 1、最长 32768 token、5 epoch。它是针对 7 卡整除约束准备的**起步配置**，尚未在目标 A100 机器上验证显存和速度；正式长跑前先完成一个短训练步并检查检查点。A100 机器的 CUDA 驱动及多卡互联必须与安装环境兼容。

SFT 完成后，用 `python -m verl.model_merger merge --backend fsdp` 合并最终检查点，再配置 SOD。现有 8 卡 SOD 自动训练脚本不能未经修改直接用于 7 卡。
