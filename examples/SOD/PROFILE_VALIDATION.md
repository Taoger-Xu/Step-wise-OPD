# 8×4090 D 的 SOD 两档参数（2026-11-06）

正式 SOD 训练当前已停止，`sod-autotrain.service` 为 disabled/inactive。此页只记录隔离测试和候选参数。

| 参数 | 激进候选 | 保守档 |
|---|---:|---:|
| 学生/教师每卡 token 预算 | 12288 | 6144 |
| 序列并行 SP / 推理张量并行 TP | 4 / 4 | 4 / 4 |
| vLLM 显存比例 | 0.80 | 0.50 |
| 最大并发序列 | 10 | 4 |
| prefill token 上限 | 2048 | 1024 |
| Activation offload / 梯度检查点 | 开 / 开 | 开 / 开 |
| 逐卡 `nvidia-smi` 峰值（合成测试） | 19.44 GiB | 12.35 GiB |

两档的全局 batch=64、PPO mini batch=16、每题 16 条轨迹、prompt=2560、response=20480、最多 16 轮、学习率 1e-6、训练 1 epoch 保持一致。配置在 `examples/SOD/alternating_4090.json`。本机每卡可见 23.53 GiB，目标运行峰值约 22 GiB 以下；脚本的物理显存保护上限暂设 22.5 GiB。

测试使用 8 条 23040-token 合成轨迹，实际执行学生和教师前向、SOD 反向与优化器更新，但跳过真实 vLLM 生成。激进档（0.80 / 并发 10 / prefill 2048）的测试返回码 0、训练步完成，结果在 `outputs/qwen3_0p6b/profile_validation/aggressive/result.json`；保守档结果在相邻的 `conservative/result.json`。因此训练侧显存有依据，真实 1024 条多轮 rollout 的吞吐和峰值仍需单独验证。

隔离测试的 Ray worker 在主训练步完成后的退出阶段出现过段错误日志；不能据此把激进档称为长期稳定。此前 TP=1、无 activation offload 的更高档位在满长度测试中 OOM 或显存余量不足，故未采用。

后续正式训练若采用“激进失败后保守完成该步，再回到激进”的策略，必须每步保存检查点，并从最近完整检查点恢复。当前没有启动此流程。
