# Qwen3-0.6B 训练复现

论文的小模型是 **Qwen3-0.6B**，不是 0.7B。
来源：[论文附录 B.4](https://arxiv.org/html/2605.07725v3#A2.SS4)、
[作者训练说明](https://github.com/YoungZ365/SOD#-training)。

本次只下载基础模型 `models/Qwen3-0.6B/`，不下载 SOD-0.6B 成品模型。
训练路线：基础模型 → 自己训练冷启动 SFT → 合并自己的 SFT 检查点 → SOD。
继续使用已有的 3K SFT、30K RL、评测数据，以及 `models/SOD-GRPO_teacher-4B/`。

在仓库根目录运行：

```bash
conda activate SOD
source examples/SOD/local_env_0p6b.sh
bash examples/SOD/run_sft_0p6b_4090.sh
```

SFT 保留论文的学习率 5e-5、全局 batch 128、5 epoch、最大长度 32768 和右截断。
针对本机 8×24GB GPU，初始 micro batch=4、SP=4，并启用梯度检查点。
micro batch=4 已通过包含最长样本的少量数据联调；仍需观察正式训练中的峰值显存。
脚本沿用同一份 3K 数据计算验证 loss，该 loss 不是独立测试成绩。

SFT 完成后，合并最新检查点：

```bash
source examples/SOD/local_env_0p6b.sh
SFT_STEP="$(cat "$SAVE_PATH/latest_checkpointed_iteration.txt")"
python -m verl.model_merger merge --backend fsdp \
  --local_dir "$SAVE_PATH/global_step_$SFT_STEP" \
  --target_dir "$STUDENT_MODEL_PATH"
```

再启动 SOD：

```bash
bash scripts/start_local_sandbox.sh  # 另一个终端；如果服务已启动则无需重复启动
bash examples/SOD/run_sod_0p6b_4090.sh
```

SOD 从自己的 `models/qwen3_0p6b_sft_hf/` 加载学生，不会使用现有的 1.7B SFT 模型。
保留原训练 batch=64、mini batch=16、每题采样 16、学习率 1e-6、
prompt/response 上限 2560/20480、16 轮交互和 1 epoch。
4090 适配采用参数/优化器 offload、SP=4、TP=4、每卡 token 预算 6144、
vLLM 显存比例 0.5、最多 8 条并发、prefill token 预算 2048、eager 模式。
这些内存参数尚未通过完整训练的压力测试。
验证显式设置 `do_sample=True`，配合原有 temperature=1、top_p=0.6、n=32。

输出目录：

- SFT：`outputs/qwen3_0p6b/sft_checkpoints/`
- SFT 合并模型：`models/qwen3_0p6b_sft_hf/`
- SOD：`outputs/qwen3_0p6b/sod_checkpoints/`

环境继续使用 `conda activate SOD`。下载版本记录在 `.local_setup/assets-manifest.json`。
正式训练进程信息和日志路径记录在 `outputs/qwen3_0p6b/logs/sft_run.json`。

基础模型已通过 SHA-256 校验，以及 BF16 + FlashAttention 2 GPU 前向检查。

## 全流程联调

```bash
python scripts/run_0p6b_smoke.py --run-dir outputs/qwen3_0p6b/smoke_new
```

运行两步 SFT、真实检查点合并、一步 SOD 及验证保存。仅用于流程验证。
本机 NCCL 配置需要同时设置 `NCCL_P2P_DISABLE=1` 和 `NCCL_CUMEM_HOST_ENABLE=0`，
后者用于避免 Ray 独立可见 GPU 场景下的 NCCL 共享内存 peer-access 错误。
本次联调报告见 `outputs/qwen3_0p6b/smoke_20261106_212813/REPORT.md`。

正式训练第 17 步出现长样本反向传播 OOM；2026-11-06 从第 10 步恢复，每卡 micro batch 调为 2，全局 batch 128、SP=4、长度 32768 不变，梯度累积变为 32 次。恢复训练启用 expandable_segments，并每 5 步保存。
