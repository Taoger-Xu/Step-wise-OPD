---
layout: home
hero:
  name: Step-wise OPD
  text: 让小模型学会用工具解题
  tagline: Qwen3-1.7B × 4B 教师 · 6 张 A100 上的逐步骤在线蒸馏实验
  image:
    src: /results.svg
    alt: AIME 两年平均正确率从 21.36% 提升到 41.41%
  actions:
    - {theme: brand, text: 阅读复现手记, link: /post}
    - {theme: alt, text: 运行实验, link: /guide}
features:
  - title: 01　冷启动
    details: 用 3K 条示例训练 5 个 epoch，合并 FSDP 分片，得到在线采样的初始策略。
    link: /guide
  - title: 02　在线蒸馏
    details: 每步采样 60 道题，每题生成 16 条轨迹。按步骤调整教师信号，屏蔽工具返回的 token。
    link: /method
  - title: 03　训练恢复
    details: 从 Step 50 和 70 两个节点回看奖励设计、工具解析和恢复学习率的细节。
    link: /post
---

## 实验结果

| 阶段 | AIME 2024 | AIME 2025 | 两项平均 |
| --- | ---: | ---: | ---: |
| SFT · Step 0 | 23.65% | 19.06% | 21.36% |
| Step 120 | 43.33% | 36.88% | 40.10% |
| Step 140 | 45.10% | 35.00% | 40.05% |
| **Step 170** | **46.15%** | **36.67%** | **41.41%** |

每 10 步进行训练内验证，每年 30 题，每题采样 32 次，按平均正确率统计。记录截至 Step 171/502，表中选列四个节点。Step 170 是已记录的最佳两项均值，较 SFT 提高 **20.05 个百分点**。尚未做独立评测或 GPQA、LiveCodeBench 验证。

[冷启动模型](https://huggingface.co/Taoger-Xu/SOD-Qwen3-1.7B-SFT) · [Step 170 权重](https://huggingface.co/Taoger-Xu/SOD-Qwen3-1.7B-SFT/tree/main/SOD-step170) · [SFT 曲线](https://swanlab.cn/@xujintao/SOD/runs/baxdrcv2/chart) · [Step 70 起的 SOD 曲线](https://swanlab.cn/@xujintao/SOD/runs/sod1p7bv3step70b/chart)
