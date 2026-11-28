# 8×4090 D：SFT → 合并 → SOD 自动训练

当前使用 `sod-pipeline.service`。它从完整 SFT 第 25 步检查点恢复，先完成 SFT 5 epoch（目标第 115 步），再将最终检查点合并到 `models/qwen3_0p6b_sft_full_hf/`，然后才在 `outputs/qwen3_0p6b/sod_from_sft_full/` 开始正式 SOD。旧的 `sod-autotrain.service` 已禁用。

| 阶段 | 激进档 | 保守档 | 检查点 |
|---|---|---|---|
| SFT | 每卡 micro batch 4，SP 4 | 每卡 micro batch 2，SP 4 | 每步保存，保留 3 份 |
| SOD | token 预算 12288，SP/TP 4/4，vLLM 比例 0.85，并发 12，prefill 2048 | token 预算 12288，SP/TP 4/4，vLLM 比例 0.80，并发 10，prefill 2048 | 每步保存，保留 3 份 |

两档都启用 activation offload 与梯度检查点。SOD 保持 batch 64、PPO mini batch 16、每题 16 条轨迹、prompt 2560、response 20480、最多 16 轮、学习率 1e-6。每张 GPU 的物理显存超过 22.5 GiB 时停止该次尝试并回退。激进 SOD 档的满长度合成计算峰值为 20.62 GiB；保守档为 19.44 GiB。真实长时间 rollout 的稳定性仍须在正式训练中验证。

控制逻辑：通常运行激进档；当本次尝试 OOM、显存超限或进程失败时，扫描最近的完整检查点，并用保守档完成紧接着的一步。该步检查点落盘后，再切回激进档。保守档若失败则持续重试，延长等待时间；磁盘空间不足 50 GiB 时等待清理。进程和用户会话退出后由 systemd 和用户 linger 恢复。

```bash
systemctl --user status sod-pipeline.service
cat outputs/qwen3_0p6b/alternating/sft/status.json
cat outputs/qwen3_0p6b/alternating/sod/status.json
journalctl --user -u sod-pipeline.service -f
```

配置：`examples/SOD/alternating_4090.json`。执行脚本：`scripts/alternating_train.py pipeline --execute`。需要暂停时运行 `systemctl --user stop sod-pipeline.service`；下次启动会从完整检查点继续。未经 `--execute` 的脚本只打印配置。
