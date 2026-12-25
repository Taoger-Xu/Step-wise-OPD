---
layout: home
hero:
  name: Step-wise OPD
  text: 小模型工具推理<br>与逐步骤蒸馏
  tagline: 从 Qwen3-1.7B 冷启动到六卡在线训练，跟踪一次工具调用如何影响后续推理与参数更新。
  image:
    src: /steps.svg
    alt: 推理、工具调用、提交答案
  actions:
    - {theme: brand, text: 了解蒸馏原理, link: /method}
    - {theme: alt, text: 阅读训练手记, link: /post}
    - {theme: alt, text: 面试笔记, link: /interview}
    - {theme: alt, text: GitHub 仓库, link: "https://github.com/Taoger-Xu/Step-wise-OPD"}
features:
  - icon: {src: /card0.svg, width: 28, height: 28}
    title: 逐步骤在线蒸馏
    details: 学生调用工具后走偏了，教师还应该给多强的指导？从一条轨迹读懂步骤划分和动态权重。
    link: /method
    linkText: 查看算法
  - icon: {src: /card1.svg, width: 28, height: 28}
    title: 两次中断，三版训练配置
    details: 答错了为什么还能加分？从奖励函数、工具解析到断点恢复，沿着代码排查训练问题。
    link: /post
    linkText: 阅读技术博客
  - icon: {src: /card2.svg, width: 28, height: 28}
    title: 6 × A100 训练实战
    details: 用 verl、FSDP 和 vLLM 串起冷启动与在线采样，每步生成 960 条多轮工具交互轨迹。
    link: /guide
    linkText: 打开运行指南
  - icon: {src: /card3.svg, width: 28, height: 28}
    title: AIME 验证与模型权重
    details: 从 SFT 的 21.36% 到 Step 170 的 41.41%，分年查看 mean@32 成绩、训练曲线与模型权重。
    link: /results
    linkText: 查看验证记录
---
