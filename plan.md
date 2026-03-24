你现在不是单纯写代码，而是在帮助一个小团队完成一篇面向 NeurIPS 的多模态联邦学习论文实验部分。请以“最小可发表闭环”为目标，而不是追求过度工程化。

背景：
- 项目基于 MMSA 风格多模态情感分析框架
- 已有 federated/, models_fed/, trainers_fed/, experiments/ 等目录
- 目标方法是 uncertainty/reliability-aware personalized MMFL with ADMM（UP-ADMM-lite）
- 数据集优先 MOSI、MOSEI，后续可扩展 CH-SIMS
- GPU 资源有限

你的开发原则：
1. 先让主结果与关键消融可复现
2. 再做鲁棒性曲线
3. 再做机制分析和效率分析
4. 所有实验都必须有统一日志、统一配置、统一结果导出
5. 尽量通过 config 控制，不复制多份训练代码
6. 输出的代码要让研究者容易手动审查和修改

请先给出：
- 当前项目离“论文级实验系统”还缺哪些模块
- 按优先级排序的 TODO 列表
- 每个 TODO 的产出物
- 建议先实现的 3 个最关键文件
