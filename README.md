# Step-wise OPD · 让小模型学会用工具解题

[**访问项目网站 ↗**](https://taoger-xu.github.io/Step-wise-OPD/) · [技术博客](https://taoger-xu.github.io/Step-wise-OPD/post.html) · [实验结果](https://taoger-xu.github.io/Step-wise-OPD/results.html)

**[项目简介](#项目简介) · [技术博客](#技术博客) · [训练流程](#训练流程) · [实验结果](#实验结果) · [快速开始](#快速开始)**

[![Model](https://img.shields.io/badge/Hugging_Face-Qwen3_1.7B-fac84b)](https://huggingface.co/Taoger-Xu/SOD-Qwen3-1.7B-SFT)
[![SOD](https://img.shields.io/badge/Paper-SOD-b31b1b)](https://arxiv.org/abs/2605.07725)
[![GPU](https://img.shields.io/badge/SOD-6×A100_80GB-315671)](examples/SOD/run_sod_1p7b_6xa100_v3.sh)
[![Framework](https://img.shields.io/badge/verl-FSDP_·_vLLM-087367)](docs/verl-adapt.md)

## 项目简介

一道数学题，模型写了段 Python，代码执行成功，结果却算错了。接下来的推理都建立在这个错误结果上。**这时，教师模型应该给每一步同样强的指导吗？**

Step-wise OPD 探索的是如何在多轮工具调用中调整蒸馏强度。Qwen3-1.7B 自己决定何时写代码、如何使用执行结果、何时提交答案。[4B 教师](https://huggingface.co/youngzhong/SOD-GRPO_teacher-4B)沿着学生实际走过的轨迹逐步打分，训练器依据师生分歧调整每一步的蒸馏权重，再结合 GRPO 的答题奖励更新学生。

在 AIME 2024 和 2025 的训练内验证中，两项 mean@32 均值从冷启动的 **21.36%** 提升到 Step 170 的 **41.41%**。[查看分年成绩与评测口径 →](#实验结果)

## 技术博客

| 文章 | 核心问题 | 代码导读 |
| --- | --- | --- |
| [01　从 OPD 到逐步骤蒸馏](site/method.md#研究方法) | 学生走偏后，如何调整教师信号？ | [权重计算](verl/trainer/ppo/ray_trainer.py#L391-L432) |
| [02　答错了，多调几次工具还能加分？](#为什么答错也能加分) | 工具轮次和长度惩罚怎样改变轨迹排序？ | [奖励函数](recipe/demystify/reward.py#L171-L227) |
| [03　只有 8 个 token 的收尾步骤](site/post.md#短步骤为什么需要单独看) | 为什么给短步骤设置权重下限？ | [训练配置](examples/SOD/run_sod_1p7b_6xa100_v3.sh) |
| [04　工具调用解析失败之后](#工具调用解析失败之后) | Python 代码合法，为什么执行器收不到？ | [解析器测试](tests/experimental/agent_loop/test_tool_parser.py) |
| [05　断点恢复后的第一步](#断点恢复后的第一步) | 改了学习率，优化器为什么可能还在用旧值？ | [FSDP 状态恢复](verl/utils/checkpoint/fsdp_checkpoint_manager.py) |
| [06　沿着 verl 读训练代码](docs/verl-adapt.md#训练流程) | 从启动脚本到 Ray 训练器，数据如何流转？ | [训练入口](verl/trainer/main_ppo.py) |

[阅读全文 · 两次训练中断与三版配置 →](site/post.md)

### 为什么答错也能加分

假设两条轨迹的基础分都是 −1。原奖励函数按交互轮次给负分轨迹加分，2 轮结束得 −1，6 轮结束得 −0.8。GRPO 会在同一道题的多条轨迹之间比较奖励，多绕几轮就可能让一条错误轨迹排得更靠前。

第二版配置去掉了轮次加分，同时把未作答轨迹的总奖励固定在 −2。这里要同时看[评分函数](recipe/demystify/reward.py#L202-L227)和 [DAPO 长度惩罚](verl/workers/reward_manager/dapo.py#L116-L129)。例如，生成到 19,968 个 token 仍未作答时，评分函数给 −1.5，长度惩罚再扣 0.5，最终恰好是 −2。

### 工具调用解析失败之后

把 `print("hello")` 放进 JSON 字符串时，内层引号需要转义。学生偶尔会漏掉反斜杠，导致一段本来能运行的 Python 在进入沙箱前就被拒绝。

[解析器](verl/experimental/agent_loop/tool_parser.py)先尝试修复常见的换行、引号和反斜杠错误。如果标签成对出现却仍然解析不出调用，[Agent 循环](verl/experimental/agent_loop/tool_agent_loop.py)可以把格式错误反馈给学生，让它重试或直接作答。回归测试还会核对解析出的代码，避免修复 JSON 时改变程序内容。

### 断点恢复后的第一步

从 Step 70 继续训练时，目标学习率从 5e-7 降到 3e-7。加载检查点会一并恢复优化器参数组，旧学习率可能覆盖启动参数。恢复逻辑因此先记下配置值，加载状态后再同步优化器和调度器的学习率。

保存时机也很重要。一次 AIME 验证需要生成 **1,920 条轨迹**。第三版配置每步保存一次，每 10 步验证一次。训练器先保存再验证，即使验证中断，也能保住刚完成的参数更新。

## 训练流程

![SOD 论文中的逐步骤在线蒸馏框架](assets/framework.png)

1. **冷启动**　用 3K 条示例在 8 张 GPU 上训练 5 个 epoch，完成 115 步 SFT，再将 FSDP 分片合并为 Hugging Face 权重。
2. **在线采样**　在 6 张 A100 上，每步取 60 道题，每题采样 16 条轨迹。学生通过 SandboxFusion 执行代码，并根据返回结果继续推理。
3. **逐步打分**　屏蔽工具返回的 token，在每个学生生成片段内计算师生对数概率之差的绝对值均值。分歧扩大时降低该步权重，分歧缩小时允许权重回升。
4. **联合更新**　GRPO 比较同一道题的不同回答，蒸馏项提供逐 token 指导。训练只更新学生参数，教师保持冻结。

## 实验结果

<p align="center"><img src="site/public/results.svg" width="580" alt="AIME 两项均值从 21.36% 提升至 41.41%"></p>

| 阶段 | AIME 2024 | AIME 2025 | 两项平均 |
| --- | ---: | ---: | ---: |
| SFT · Step 0 | 23.65% | 19.06% | 21.36% |
| Step 120 | 43.33% | 36.88% | 40.10% |
| Step 140 | 45.10% | 35.00% | 40.05% |
| **Step 170** | **46.15%** | **36.67%** | **41.41%** |

每 10 步进行训练内验证，每年 30 题，每题采样 32 次，按平均正确率统计。记录截至 Step 171/502，表中选列四个节点。Step 170 是已记录的最佳两项均值，较 SFT 提高 **20.05 个百分点**。尚未做独立评测或 GPQA、LiveCodeBench 验证。

[冷启动模型](https://huggingface.co/Taoger-Xu/SOD-Qwen3-1.7B-SFT) · [Step 170 权重](https://huggingface.co/Taoger-Xu/SOD-Qwen3-1.7B-SFT/tree/main/SOD-step170) · [SFT 曲线](https://swanlab.cn/@xujintao/SOD/runs/baxdrcv2/chart) · [Step 70 起的 SOD 曲线](https://swanlab.cn/@xujintao/SOD/runs/sod1p7bv3step70b/chart)

## 快速开始

按[指南](site/guide.md)准备环境、数据、SFT 权重与沙箱，核对 [local_env.sh](examples/SOD/local_env.sh) 中的路径后，从仓库根目录启动六卡 v3 配置。

```bash
CUDA_VISIBLE_DEVICES=0,1,2,3,4,5 bash examples/SOD/run_sod_1p7b_6xa100_v3.sh
```

历史实验经历了两次续训。直接从 SFT 启动 v3 会全程使用最后一版超参数。

---

方法与代码基于 [SOD 论文](https://arxiv.org/abs/2605.07725)、[作者实现](https://github.com/YoungZ365/SOD) 和 [verl](https://github.com/volcengine/verl)。[引用信息](site/guide.md#模型与原论文引用) · [许可证](LICENSE) · [返回项目简介 ↑](#项目简介)
