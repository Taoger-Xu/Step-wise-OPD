# 本机 7×A100 复现记录

项目位于 `/home/jk/work/Step-wise-OPD`。备份恢复自 `/run/media/jk/8AB5-B1CA/backup`。

## 环境

- Miniforge: `/home/jk/work/miniforge3`
- 训练环境: `/home/jk/work/miniforge3/envs/SOD`（Python 3.11、PyTorch 2.7.0、vLLM 0.9.1、FlashAttention 2.7.4）
- 沙箱环境: `/home/jk/work/miniforge3/envs/sandbox-runtime`（Python 3.11）
- SandboxFusion: `bash scripts/start_local_sandbox.sh`，服务地址 `http://127.0.0.1:8080/run_code`

## SFT

备份已包含完成 115 步、合并后的 0.6B SFT 模型：`models/qwen3_0p6b_sft_full_hf/`。其 `MERGE_COMPLETE.json` 指向 `global_step_115`。因此本机不再重复 SFT。先前启动的七卡重训已在用户指出后停止；其不完整输出在 `outputs/qwen3_0p6b/sft_checkpoints_7xa100/`，不作为 SOD 输入。

## SOD

七卡配置脚本：`examples/SOD/run_sod_0p6b_7xa100.sh`。它使用现成的完整 0.6B SFT 模型、7 张 GPU、batch 56、PPO mini batch 14、TP 1、SP 1，并沿用项目的教师模型、30K 数据及工具沙箱。小规模真实 RL 步（rollout、教师计算、学生更新、检查点）已完成。

在相同的 28 题 × 4 条、最长 4096 token 测试负载下，三档结果如下。吞吐单位为代码日志中的每卡 tokens/s；GPU 峰值由 `nvidia-smi` 每秒采样得到。

| 档位 | vLLM 显存占比 | 并发 | 预填充批量 | 峰值显存 | 吞吐 |
| --- | ---: | ---: | ---: | ---: | ---: |
| A | 0.80 | 24 | 4096 | 66.8 GiB | 474.5 |
| B | 0.90 | 32 | 8192 | 75.0 GiB | 483.8 |
| C | 0.90 | 64 | 16384 | 74.4 GiB | 488.5 |

正式运行采用 C 档作为起点，仍须以完整 56 题 × 16 条、最长 20480 token 的运行验证实际显存和效率。它由用户级 systemd 临时服务管理：`sod-sandbox-7xa100.service` 与 `sod-7xa100.service`。查看：

```bash
systemctl --user status sod-7xa100.service sod-sandbox-7xa100.service
tail -f .local_setup/full_sod_7xa100.log
```

检查点在 `outputs/qwen3_0p6b/sod_checkpoints_7xa100/`，每 2 步保存一次。每卡显存记录在 `.local_setup/full_sod_7xa100_gpu.csv`。

2026-11-10 首次完整 rollout 结束后，在 actor log probability 阶段因 `max_token_len=16384` 小于实际最长序列 `23040` 触发断言，未完成首步，也未生成检查点。已将 actor、rollout、ref 的 log probability token 上限统一为 `23040`，于 23:59 重启正式 RL。`rollout.max_num_batched_tokens=16384` 是 vLLM 的单批 prefill 上限，与上述完整序列上限用途不同。

2026-11-11 复查：第二次运行完成 step 1（648 秒），随后在 step 2 rollout 长时间等待，未到每 2 步的首次保存点。GPU 采样显示 01:00 左右利用率约 10%，01:50 接近 0%，但 vLLM 仍占显存。沙盒请求逐渐减少；其旧版异步 stdin 写入曾报 `StreamWriter.flush` 错误，01:42 的本地修复改用 `communicate()`，01:57 重启沙盒后已生效。02:00 重启训练，此轮仍在初始化。为限制代码执行导致的 rollout 长尾，将沙盒工具默认单次执行超时从 60 秒调至 20 秒；训练的最大对话轮数和最大响应长度保持原值。验证需观察当前轮能否完成 step 2 并生成 checkpoint。

当前 Ray 默认识别 384 CPU 核，启动时预创建大量空闲 worker。七卡训练实际需要的 Ray actor 远少于此数，故将后续启动的 `ray_kwargs.ray_init.num_cpus` 设为 96，以减少进程和线程初始化开销。此修改不会影响已运行的 02:00 服务，须在下次启动时验证。

由于上一轮在 step 2 前卡住导致已完成的 step 1 也无 checkpoint，后续启动将改为每步保存一次，并仅保留最近 2 份 actor checkpoint。02:00 这一轮的配置已在进程内加载，仍按原先每 2 步保存；若它能走到 step 2，先验证该 checkpoint，再决定是否重启应用新保存频率。

2026-11-13 从已保存的 `global_step_23` 恢复 RL。此前训练中工具沙箱执行池仅有 16 个并发 worker，全局限流为 32；一个训练批次有 56 × 16 = 896 条轨迹，每条可能多次执行代码，较慢的代码请求会排队并延长整批 rollout。将 `recipe/demystify/sandbox_fusion_tool_config.yaml` 的 `num_workers` 与 `rate_limit` 都设为 128。首次重启后日志确认 actor 的模型、优化器和随机状态从 `global_step_23` 加载，进度条从 23/538 接续。rollout 前段沙箱吞吐明显上升，但尾段仍连续多分钟全卡 0% 利用率；因此再将单次代码执行超时从 20 秒收紧至 10 秒。随后发现 `recipe/demystify/reward.py` 会直接采用模型传入的 `timeout` 参数，从而绕过默认值；现已把客户端请求超时钳制在配置上限。因为进程日志仍显示约 30 秒的执行，还在本机 SandboxFusion 的 `/run_code` 入口增加服务端硬上限。直接向沙箱发送 `run_timeout=30` 的无限循环请求，实测在 10.4 秒返回 `TimeLimitExceeded`，服务端日志记录采用 `run_timeout: 10.0s`。23:49 再次从 `global_step_23` 启动，待以完整训练步和 GPU 采样验证。

2026-11-14 00:10：恢复后的第 24 步完成并保存了约 7.3 GiB 的 checkpoint（7 卡模型/优化器状态共 21 个 `.pt` 文件）。该步总耗时 1098.56 秒，其中 rollout 生成 762.82 秒。训练服务和沙箱服务均未重启，已自动开始第 25 步。尾段仍有 GPU 空闲，说明工具调用长尾尚未完全消除；后续需继续观测连续步数和优化可能性。
