# 两次训练中断后，我怎样继续跑完前 170 步

第一次回看这次实验，我最想弄清楚的是一个评分问题。两条轨迹都答错了，其中一条多调了几次工具，为什么它反而能拿到更高的奖励？这会影响 GRPO 在同一道题的 16 条轨迹里鼓励哪一种行为。

我用 3K 条数据做了 5 个 epoch 的冷启动，共 115 步，最终训练损失约 0.143。SFT 的训练和验证用了同一份数据，所以我选择在线训练开始前的 AIME 验证作为起点。之后的改动可以沿着两个检查点回看。

| 历史区间 | 入口 | 主要变化 |
| --- | --- | --- |
| 起步至 Step 50 | [v1](https://github.com/Taoger-Xu/Step-wise-OPD/blob/main/examples/SOD/run_sod_1p7b_6xa100.sh) | 六卡采样和训练，沿用原奖励 |
| 从 Step 50 恢复 | [v2](https://github.com/Taoger-Xu/Step-wise-OPD/blob/main/examples/SOD/run_sod_1p7b_6xa100_v2.sh) | 严格结果奖励、短步骤保护、学习率 5e-7 |
| 从 Step 70 恢复 | [v3](https://github.com/Taoger-Xu/Step-wise-OPD/blob/main/examples/SOD/run_sod_1p7b_6xa100_v3.sh) | 工具解析容错、限制蒸馏强度、学习率 3e-7 |

仓库保留了[合并改动](https://github.com/Taoger-Xu/Step-wise-OPD/commit/95c8b5e)和阶段记录，缺少两次崩溃的完整堆栈。下文按恢复节点整理可核对的问题，无法把每次中断归因到某一行代码。当前三个脚本还共享同一份修改后的 Python 实现，单独切回 v1 也无法还原历史对照组。

## Step 50 · 把工具使用和答题质量分开

[原评分函数](https://github.com/Taoger-Xu/Step-wise-OPD/blob/main/recipe/demystify/reward.py)对负分轨迹按轮次加分，上限为 −0.6。以基础分 −1 为例，轮次从 2 增至 6，得分就从 −1 变为 −0.8。仅凭多出的四轮交互，无法判断模型有没有更接近答案。

我在 v2 切换到 `compute_score_strict_outcome`，去掉这项加分，并单独处理负分且没有提取出答案的轨迹。目标是让提前放弃和耗尽预算都得到 −2。

这里有个容易漏掉的细节。[DAPO 奖励管理器](https://github.com/Taoger-Xu/Step-wise-OPD/blob/main/verl/workers/reward_manager/dapo.py)还会在最后 1,024 个 token 内扣分。如果评分函数直接返回 −2，用满预算就会被扣到 −3。于是我在评分函数中提前补回同样的量。按本次 20,480 token 上限计算：

| 未作答时的长度 | 评分函数 | 长度惩罚 | 总奖励 |
| ---: | ---: | ---: | ---: |
| 19,456 | −2 | 0 | −2 |
| 19,968 | −1.5 | −0.5 | −2 |
| 20,480 | −1 | −1 | −2 |

这个抵消关系依赖两处配置一致。改动缓冲长度或惩罚系数时，要把上表的三个边界重新算一遍。

## 短步骤为什么需要单独看

[训练器](https://github.com/Taoger-Xu/Step-wise-OPD/blob/main/verl/trainer/ppo/ray_trainer.py)通过 response mask 切分学生生成的步骤，排除工具观察，再计算每步师生 log 概率绝对差的均值。首步权重为 1，后续按相邻差异的比值累乘。

假设首步差异为 0.2，下一步只有 8 个 token，差异为 0.8。忽略极小的平滑项，第二步权重只有 0.25。一个简短的收尾动作就可能只收到四分之一的指导。

我给不足 16 个有效 token 的步骤设置了 1 的下限。到 v3，又将 `stepwise_delta` 调为 0，使所有步骤的权重上限变成 1。两者叠加，短步骤权重固定为 1，长步骤仍可降权。最后用 `stepwise_opd_coef=0.5` 调节蒸馏项整体强度。这里的 0.5 和每步权重是两个不同参数。

## Step 70 · 工具解析失败时，模型还有机会作答吗

学生生成的是带标签的文本。比如 Python 参数中的 `print("hello")` 如果直接嵌入 JSON 字符串，内部双引号就可能提前结束字符串。即使 Python 本身合法，执行器也收不到调用。

我把处理拆成两层。

1. [Hermes 解析器](https://github.com/Taoger-Xu/Step-wise-OPD/blob/main/verl/experimental/agent_loop/tool_parser.py)先处理重复的起始标签，并尝试修复代码参数中的换行、反斜杠和引号。[三个回归用例](https://github.com/Taoger-Xu/Step-wise-OPD/blob/main/tests/experimental/agent_loop/test_tool_parser.py)会检查恢复后的代码内容，避免只验证 JSON 能否加载。
2. [Agent 循环](https://github.com/Taoger-Xu/Step-wise-OPD/blob/main/verl/experimental/agent_loop/tool_agent_loop.py)遇到有成对标签却未解析出调用的情况时，尝试向模型返回格式错误提示，让它重新生成或直接作答。接近轮次上限时再提示收尾。缺少闭合标签等情况仍可能结束轨迹。

## 恢复训练时，如何确认新学习率生效

从检查点加载优化器时，旧参数组会带回之前的学习率。只把启动脚本改为 3e-7，无法确保下一步就按这个值更新。

我在 [FSDP 恢复逻辑](https://github.com/Taoger-Xu/Step-wise-OPD/blob/main/verl/utils/checkpoint/fsdp_checkpoint_manager.py)中先保存配置值，加载状态后回写参数组的 `lr` 和 `initial_lr`，同步调度器的 `base_lrs` 和 `_last_lr`。续训时可查找日志中的 `Overrode resumed optimizer/lr_scheduler LR`，再核对下一次更新记录。

每轮验证要采样 2 × 30 × 32 = 1,920 条轨迹。为了避免验证期间中断丢掉刚完成的更新，我把保存移到验证前。v3 每步保存、保留最近 10 份，每 10 步验证。重启时，脚本会检查迭代标记和本地验证日志，判断是否需要补验。

## 回看结果

![四个检查点的两项均值](./public/results.svg)

从 Step 120 到 140，AIME 2024 上升 1.77 个百分点，2025 却下降 1.88 个百分点。到 Step 170，两项分别为 46.15% 和 36.67%，后者仍略低于 Step 120 的 36.88%。这也是我保留分年成绩的原因。

截至 Step 171，训练完成约 34%。最佳两项均值 41.41% 与论文完整训练的 46.28% 还有 4.87 个百分点差距。奖励、权重和学习率同时改变，现有记录只能说明整条训练流程取得的阶段结果。要估计单项贡献，需要从相同检查点分支，固定采样和验证条件，每次只切换一个因素。

[查看运行指南](./guide.md) · [查看训练曲线](https://swanlab.cn/@xujintao/SOD/runs/sod1p7bv3step70b/chart)
