# 8×4090 D 离线训练守护

SFT 已保存并停在第 25 步，之后的 SOD 使用此检查点；它不是 5 epoch 完整 SFT 的最终模型。
学生模型在 `models/qwen3_0p6b_sft25_hf/`，SOD 输出在 `outputs/qwen3_0p6b/sod_from_sft25/`。

**此页记录旧守护程序；当前使用 `sod-pipeline.service`，先完成 SFT，再合并并启动 SOD。** 详情见 `examples/SOD/PIPELINE_4090.md`。`sod-autotrain.service` 已禁用。

```bash
systemctl --user status sod-autotrain.service
systemctl --user status sod-sandbox.service
journalctl --user -u sod-autotrain.service -f
cat outputs/qwen3_0p6b/autotrain/status.json
```

旧守护服务的操作命令（仅供排查，不代表当前应启动）：

```bash
systemctl --user stop sod-autotrain.service
systemctl --user start sod-autotrain.service
```

停止服务会终止它管理的训练进程；下次启动从最近完整检查点恢复。
这与自动故障恢复不同，明确执行 stop 后不会擅自重启。

## 执行顺序

1. 确认 SFT 第 25 步检查点完整并停止 SFT。
2. 实际合并第 25 步检查点。
3. 从已知 SOD 检查点恢复，真实执行到下一步并保存，验证恢复链路。
4. 在独立目录使用 8 条完整 23,040-token 合成轨迹，测试真实学生前向、教师前向、SOD 反向的显存占用。合成轨迹不计入正式训练。
5. 从通过测试的较高显存档位开始正式 SOD。

参数文件：`outputs/qwen3_0p6b/autotrain/config.json`，模板为 `examples/SOD/autotrain_4090.json`。
配置在守护程序启动时读取；修改后使用 `systemctl --user restart sod-autotrain.service` 生效。
这会中断当前未保存的计算，建议在保存检查点后操作。

## 自动恢复

- OOM：下调 token 预算、并发和显存比例，必要时启用 activation offload、提高 SP 或使用 TP=2，再从最近完整检查点恢复。
- 档位一旦失败会被记录，不会每次重启又回到同一高档位。
- 非 OOM 进程退出：保留档位，自动重试并逐步延长等待时间。
- 不完整检查点：不会用于恢复；明确发现损坏时回退到更早的完整检查点。
- SandboxFusion：独立服务自动重启，训练启动前检查本地服务状态。
- 长步骤：允许持续生成；只有长期无日志且 GPU 空闲，或单次尝试超过 24 小时，才触发 watchdog 重启。
- 守护进程退出：systemd 自动重新拉起；所有阶段状态持久化。
- 检查点每 **2** 个 RL step 保存，保留最近 **3** 份。中断时最多需要重算最近未成功保存的更新，不能恢复未落盘的显存状态。

保持的算法设置：全局 batch 64、PPO mini batch 16、每题 16 条轨迹、prompt 2560、response 20480、最多 16 轮、学生学习率 1e-6、训练 1 epoch。
SOD 使用动态 token 预算控制实际计算批量，因此不是直接照搬 SFT 的 micro batch=4/2。

## 日志与边界

- `outputs/qwen3_0p6b/autotrain/status.json`：当前阶段、档位、PID、日志、已保存步数。
- `outputs/qwen3_0p6b/autotrain/events.jsonl`：故障、降档、恢复和检查点事件。
- 同目录的 `train_*.log`：各次正式 SOD 尝试。
- `memory_probe_*.log`：显存测试，不能当作真实 rollout 成绩。

这是预设档位中寻找较大稳定配置，不是数学意义上的全局最优参数搜索。
自动重启能处理已有检查点下的进程退出和常见 OOM，但不能保证自动修复磁盘损坏、驱动失效或任意未知代码错误。
模型、数据和服务都在本地，HF 与日志平台已设置离线。

SFT 可用 expandable_segments；当前 PyTorch 2.7/vLLM 0.9.1 的 SOD sleep-mode 内存池需要禁用它，守护程序已单独设置 `expandable_segments:False`。
