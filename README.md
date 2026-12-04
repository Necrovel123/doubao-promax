# doubao_promax

当前公开出战版为 **v23**，包含完整源码、内嵌神经网络权重和打法选择网络参数。使用说明与验证结果见 [V23_RELEASE.md](V23_RELEASE.md)，完整程序见 [doubao_promax_v23.cpp](doubao_promax_v23.cpp)。

回旋镖大作战排位 Bot 的可公开版本档案。作者账号：[Necrovel123](https://github.com/Necrovel123)。代码由作者与 AI 协作开发，后续维护使用 Codex。

## 发布范围

- `doubao_promax_v01.cpp` 至 `doubao_promax_v17.cpp`：从本人排位账号导出的 17 个已提交历史版本，保持源码原样及 MIT 许可声明。
- `neural_workspace.inc`、`neural_forward.inc`、`policy_frontier.inc`、`safety_rollout.inc`：v21 中独立重写的推理工作区、前向执行、动作候选与短程安全模拟模块。它们是实现片段，不能单独编译成完整 Bot。
- `versions.json`：全部 21 个已提交版本的版本号、服务器 ID、源文件 SHA-256 和发布范围。

v18–v21 的完整程序包含外部 S3.1 实现及训练权重，排位站识别来源为 Claude Dots Bot v2。当前没有找到这部分的明确再发布许可，因此没有把完整源文件或权重放入本仓库。公开我们独立编写的模块不表示对继承权重主张所有权。这里的 v18 指排位版本 v_f4d54e0b73f7，不等同于之前未提交但使用过 v18 文件名的实验。

## 来源和许可

本仓库公开的源码按 MIT 许可发布，原有版权声明保留在相应文件和 LICENSE 中。

- v1–v8 的源文件保留 Hachiwii 及 meow-ai-arena contributors 的 MIT 声明。
- v9–v17 衍生自 Mattewsx 的 [NeonVortex](https://github.com/chen-006/meow-ai-arena/tree/adc4bdc76f681a60e36fb977beb2a4f70dba3a2e/community/boomerang/mattewsx__neon-vortex)，原作者及 MIT 声明完整保留。
- 官方裁判、规则与模板：[chen-006/meow-ai-arena](https://github.com/chen-006/meow-ai-arena)。本仓库不重复打包工具链、浏览器登录信息或第三方闭源模型。

## 使用历史版本

从[官方排位选手包](https://arena.meowllm.top/api/rank/games/boomerang-1v1/kit.zip)取得 dart.hpp、play.py 和配置，将一个完整历史 .cpp 作为 `--source` 传给 play.py。各版本面向 1v1 排位，不保证兼容社区评测的四人局。

```text
python play.py --source doubao_promax_v17.cpp --preflight --json
python play.py --source doubao_promax_v17.cpp --vs strong
```

源码为历史档案，版本号递增不代表每个对手上都更强。这里不把历史排名、开发集结果或少量试打描述为稳定前三。

## v21 验证摘要（2026-11-30）

固定工作区与候选队列的重写保留原策略的运算、排序和随机数语义。安全模块采用普通动作 4 步、冲刺 8 步的预测范围，去掉不参与决策的事件与命中统计。

- 运行时重构通过 72 对原生回放等价检查；流式候选排序通过 2,000 组对照。
- 安全模拟重写：120 对确定性回放一致，另 24 局在相同观察下逐步比较，6,483 次动作一致。
- 三个独立留出种子、六图、换边：公开 WASM 对手得分 v20 83.5/180、v21 84/180；历史原生面板均为 155.5/216。整体接近持平，不能据此声称全面胜率提升。
- 当时前十除自身的九位对手，各取一组固定地图/种子并换边：v20 5 胜 13 负，v21 9 胜 9 负。每个对手只有两局，不能据此断言稳定高胜率；对 Amakira-u2 两版均为 0/2。
- v21 线上体检 p99 0.9 ms、最大单步 0.9 ms、峰值 RSS 6.1 MB；完整正式对局的尾延迟会更高。

后续研究重点是从公开、获准使用的对局学习对手行为，并在独立地图、种子和对手上验证神经网络改动。训练数据、许可来源与泛化结果应分别记录。

## 独立对手预测网络实验

已公开小型 32→12→9 网络的特征代码、推理实现、独立训练权重、10,108 行公开回放特征数据、训练与导出脚本，以及分组与验证记录。详见 [OPPONENT_MODEL.md](OPPONENT_MODEL.md)。公开包重新训练得到完全相同的参数。

该实验从 U2 和冻结前十的公开回放学习，没有读取 U2 源码。连续移动预测误差下降，但少数动作识别、实际归一化移动以及对战胜率需分别评估；不能把离线预测指标当成胜率或前三证明。完整 S3.1 程序与继承权重仍不在本仓库的发布范围内。

## v22 实验结论

v22 未通过预先登记的线上推广门槛，排位继续使用 v21。独立小网络降低了计算耗时，但没有取得对 U2 的胜率突破。已追加固定源码扩展对照、动作分类诊断及四个未采用方案，详见 [V22_VALIDATION.md](V22_VALIDATION.md)。`versions.json` 仍只列出实际提交的 21 个版本。

`experimental_guards.inc` 和 `opponent-action-calibrated.npz` 是未采用的研究变体；公开用于复现失败结果，不代表推荐部署。完整 v22 及探针程序仍含无明确再发布许可的继承 actor，未公开这部分。
