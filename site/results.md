# AIME 验证记录

![四个检查点](./public/results.svg)
## 实验结果

| 阶段 | AIME 2024 | AIME 2025 | 两项平均 |
| --- | ---: | ---: | ---: |
| SFT · Step 0 | 23.65% | 19.06% | 21.36% |
| Step 120 | 43.33% | 36.88% | 40.10% |
| Step 140 | 45.10% | 35.00% | 40.05% |
| **Step 170** | **46.15%** | **36.67%** | **41.41%** |

每 10 步进行训练内验证，每年 30 题，每题采样 32 次，按平均正确率统计。记录截至 Step 171/502，表中选列四个节点。Step 170 是已记录的最佳两项均值，较 SFT 提高 **20.05 个百分点**。尚未做独立评测或 GPQA、LiveCodeBench 验证。

[冷启动模型](https://huggingface.co/Taoger-Xu/SOD-Qwen3-1.7B-SFT) · [Step 170 权重](https://huggingface.co/Taoger-Xu/SOD-Qwen3-1.7B-SFT/tree/main/SOD-step170) · [SFT 曲线](https://swanlab.cn/@xujintao/SOD/runs/baxdrcv2/chart) · [Step 70 起的 SOD 曲线](https://swanlab.cn/@xujintao/SOD/runs/sod1p7bv3step70b/chart)
