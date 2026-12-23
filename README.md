# Step-wise OPD · 小模型工具推理蒸馏

[![VitePress](https://img.shields.io/badge/Docs-VitePress-087367)](https://taoger-xu.github.io/Step-wise-OPD/)
[![Model](https://img.shields.io/badge/Hugging_Face-Qwen3_1.7B-fac84b)](https://huggingface.co/Taoger-Xu/SOD-Qwen3-1.7B-SFT)
![GPU](https://img.shields.io/badge/SOD-6×A100_80GB-315671)
![Framework](https://img.shields.io/badge/verl-FSDP_·_vLLM-087367)

在 [SOD 论文](https://arxiv.org/abs/2605.07725)与[作者实现](https://github.com/YoungZ365/SOD)基础上，复现 Qwen3-1.7B 从冷启动 SFT 到多轮工具推理的在线蒸馏。使用 [4B 教师](https://huggingface.co/youngzhong/SOD-GRPO_teacher-4B)，在 Step 170 将 AIME 2024/2025 的 mean@32 两项均值从 **21.36% 提升至 41.41%**。

<p align="center"><img src="site/public/results.svg" width="580" alt="四个验证节点的 AIME 两项平均正确率"></p>

[复现手记](site/post.md) · [运行指南](site/guide.md) · [论文方法与基线](site/method.md) · [verl 架构笔记](docs/verl-adapt.md)

## 本次复现做了什么

- **训练链路**　8 卡完成 3K 数据冷启动，合并 FSDP 分片后切换到 6 卡 SOD。每步采样 60 × 16 条轨迹，学生调用 SandboxFusion 执行代码，GRPO 和逐步骤蒸馏共同更新学生。
- **奖励与权重**　移除错误回答的工具轮次加分，协调未作答惩罚与长度惩罚，给不足 16 个有效 token 的短步骤设置蒸馏权重下限。
- **工具与恢复**　修复部分异常 JSON，解析失败时允许模型重试。将检查点保存提前到验证前，恢复时同步优化器和学习率调度器。


## 实验结果

| 阶段 | AIME 2024 | AIME 2025 | 两项平均 |
| --- | ---: | ---: | ---: |
| SFT · Step 0 | 23.65% | 19.06% | 21.36% |
| Step 120 | 43.33% | 36.88% | 40.10% |
| Step 140 | 45.10% | 35.00% | 40.05% |
| **Step 170** | **46.15%** | **36.67%** | **41.41%** |

每 10 步进行训练内验证，每年 30 题，每题采样 32 次，按平均正确率统计。记录截至 Step 171/502，表中选列四个节点。Step 170 是已记录的最佳两项均值，较 SFT 提高 **20.05 个百分点**。尚未做独立评测或 GPQA、LiveCodeBench 验证。

[冷启动模型](https://huggingface.co/Taoger-Xu/SOD-Qwen3-1.7B-SFT) · [Step 170 权重](https://huggingface.co/Taoger-Xu/SOD-Qwen3-1.7B-SFT/tree/main/SOD-step170) · [SFT 曲线](https://swanlab.cn/@xujintao/SOD/runs/baxdrcv2/chart) · [Step 70 起的 SOD 曲线](https://swanlab.cn/@xujintao/SOD/runs/sod1p7bv3step70b/chart)

## 快速运行

按[指南](site/guide.md)准备环境、数据、SFT 权重与沙箱，核对 [local_env.sh](examples/SOD/local_env.sh) 中的路径后，从仓库根目录启动六卡 v3 配置。

```bash
CUDA_VISIBLE_DEVICES=0,1,2,3,4,5 bash examples/SOD/run_sod_1p7b_6xa100_v3.sh
```

历史实验经历了两次续训。直接从 SFT 启动 v3 会全程使用最后一版超参数。

## 项目网站

使用 Node.js 22，执行 `npm ci` 和 `npm run docs:dev` 本地预览，执行 `npm run docs:build` 构建。GitHub 仓库的 Settings → Pages 中选择 GitHub Actions，推送到 main 或手动运行 Pages 工作流即可部署。

[论文引用与上游项目](site/guide.md#模型与原论文引用) · [许可证](LICENSE)
