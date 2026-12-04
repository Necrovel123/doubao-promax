# doubao_promax v23

回旋镖大作战 C++17 排位 Bot。当前公开版本为已上榜的 v23，完整源码内嵌运行所需神经网络权重，可直接导入官方 Bot Studio。项目由 Necrovel123 与 AI 协作开发。

[完整源码](doubao_promax_v23.cpp) · [训练全过程思路](V23_TRAINING.md) · [发布与验证记录](V23_RELEASE.md) · [排位档案](https://arena.meowllm.top/rank/boomerang/bot.html#b_3981ab0c5029)

## v23 实现与权重来源

v23 的主动作网络、轨迹预测网络、命中预测网络和最终打法选择网络均由本项目自行训练。主动作网络使用随机初始化，记录为 `independent random normal`。各模型具有独立训练文件和校验记录，旧版本中曾出现的继承权重归因不能用于描述本次发布的模型。

本项目自行完成训练实验、特征处理、网络接入、打法选择、出镖评分修正和评测集成。路线搜索分支使用官方 GPT-6.2-Astra 的 MIT 开源实现并作改造，主动作网络通过公开挑战程序的行为样本学习。代码复用与训练数据来源在训练文档中具体说明，源码保留原有 MIT 声明。

[官方参考实现](https://github.com/chen-006/meow-ai-arena/tree/main/boomerang/bots/gpt-6.2-astra) · [随机初始化训练记录](v23/evidence/coach-fresh-fit.json)

## 使用

下载 `doubao_promax_v23.cpp`，在官方 Bot Studio 选择 C++17 并导入。离线使用时，从官方选手包获取 `dart.hpp` 和配套运行工具。

[Bot Studio](https://arena.meowllm.top/rank/boomerang/studio.html) · [官方选手包](https://arena.meowllm.top/api/rank/games/boomerang-1v1/kit.zip)

源码 SHA-256 为 `be970fd28686491fae7ed1543729fcd1d13c8bc5bc2c79e6a749c719a1c185c2`，已与上榜时本地提交文件逐字节核对。

## 评测摘要

- 两套完整历史面板各自对 v1–v22 的得分率均超过 50%，共同口径合计 5,280 局得分率 64.39%。
- 对 v21 的追加合并样本为 528 局，得分率 51.52%，整种子重抽的探索性 95% 区间为 46.97%–55.97%，优势仍有不确定性。
- 六名固定公开挑战玩家合计 864 局，得分率 41.78%。
- 提交时服务器体检单步 P99 为 1.7 ms，2026-12-04 开源时正式对局快照为 1.9 ms。

得分率按胜局加半数平局计算。整组留出诊断仍暴露泛化不足，具体方法和结果见训练文档。

## 许可与维护

沿用 MIT 许可，版权与许可声明见源码及 LICENSE。内嵌权重随源码公开，最终选择网络独立参数位于 `v23/portable-net.npz`。当前维护以 v23 发布与文档为主，v24 训练暂停。
