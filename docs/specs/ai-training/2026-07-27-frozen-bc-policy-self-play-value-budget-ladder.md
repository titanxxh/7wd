# 冻结 BC Policy 的自博弈 Value 预算梯

状态：v2 No-Go，已完成（2026-07-27）

## 问题

v1 的 4 个 optimizer epochs 在独立 eval 上胜过 seat-constant baseline，
但在 train 上四项全败，不能排除接近零预测利用 train/eval 座位胜率漂移的解释。
本诊断只增加同一批自博弈轨迹上的 optimizer epochs，检验冻结 Policy 的 Value
head 是否能学习状态信号。

## 冻结输入

- parent BC checkpoint ID:
  `4435173fd0fa1eb5c3c2d325e711cbf831a89830d25b6e11de0ca103ff6728ba`
- parent manifest file SHA256:
  `04381caad2269a2d9963dc167526dd887ccf19ab5ab7f0d53ea618a65fcf51b1`
- parent weights logical SHA256:
  `1e7b32107dbdd56b8606af1b65b714fbfafa3e0425f7fb85252016c7dde694f1`
- rollout policy ID: `4914860131201195701`
- master seed: `20260714`
- train rollout namespace: update `900000`，256 局
- eval rollout namespace: update `900002`，256 局

train 沿用 v1 的同一冻结轨迹，使 optimizer epochs 成为唯一训练变量。v1 eval
update `900001` 已消费且禁止复用；本诊断的选择只读取此前未消费的 update
`900002`。两个座位使用同一冻结 Policy，记录全部玩家决策，不使用 history
opponent；train 与 eval 的 task/game ID 必须不相交。

## 训练与选择合同

复用 `PpoLearner.update(..., value_only=True)` 的既有 Adam `3e-4`、batch
1024、每次 4 个 optimizer epochs 和 gradient clip `0.5`。Value head 从全零
初始化开始，hidden layer 与 Policy head 全程冻结，只训练 257 个 Value 参数。

在同一个 learner、Adam 状态和 train trajectories 上累计执行 update，并仅在
累计 `4 → 8 → 16 → 32` optimizer epochs 后检查门禁。每个梯级必须同时在
train 与 eval 的以下四项严格胜过由 train 估计的 seat-constant baseline：

- decision-micro MSE；
- game-macro MSE；
- seat 0 decision-micro MSE；
- seat 1 decision-micro MSE。

首个八项全通过的梯级立即停止并记为 Go；若 32 epochs 仍未全通过则 No-Go。
不得回退到较早梯级，不得改变学习率、batch、模型、轨迹、baseline 或门禁。

## 复现与边界

完整“加载 parent、采集 train/eval、执行预算梯、选择”独立运行两次。两次
rollout manifests、各梯级指标、停止梯级和最终权重必须精确相同；Policy 权重
必须逐 tensor 不变，illegal probability mass 必须为零。

只写 ignored、`0600` 的匿名聚合报告
`artifacts/ppo/bc-self-play-value-budget-ladder-v1.json`，不产生 checkpoint。
本阶段不读取 replay held-out、OneStep、Validation 或 Test，也不运行 PPO。
只有 Go 后才能另行冻结 fresh self-play eval namespace 与正式 checkpoint 合同。

## Diagnostic Evidence

两次完整流程精确一致；train/eval 分别产生 31,563 与 31,542 个决策。Policy
权重逐 tensor 不变，只训练 257 个 Value 参数，四个梯级的 illegal probability
mass 均为零。

| Epochs | Train micro | Train game | Train seat 0 | Train seat 1 | Eval micro | Eval game | Eval seat 0 | Eval seat 1 |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 4 | `0.997898 / 0.983747` | `0.997968 / 0.982381` | `0.998340 / 0.984436` | `0.997447 / 0.983045` | `0.999835 / 0.986732` | `0.999897 / 0.986357` | `0.998949 / 0.987749` | `1.000720 / 0.985716` |
| 8 | `0.996413 / 0.983747` | `0.996521 / 0.982381` | `1.000313 / 0.984436` | `0.992441 / 0.983045` | `1.000044 / 0.986732` | `1.000167 / 0.986357` | `1.001542 / 0.987749` | `0.998548 / 0.985716` |
| 16 | `0.997600 / 0.983747` | `0.997814 / 0.982381` | `0.981719 / 0.984436` | `1.013776 / 0.983045` | `1.004890 / 0.986732` | `1.005091 / 0.986357` | `0.987236 / 0.987749` | `1.022520 / 0.985716` |
| 32 | `0.989946 / 0.983747` | `0.990228 / 0.982381` | `0.984064 / 0.984436` | `0.995938 / 0.983045` | `1.002593 / 0.986732` | `1.002935 / 0.986357` | `0.993373 / 0.987749` | `1.011801 / 0.985716` |

每格为 `Value MSE / seat-constant MSE`。没有梯级八项全通过；32 epochs
仍在 train 的整体指标与 seat 1、以及 eval 的全部四项失败，因此为 No-Go。

报告 logical SHA256 为
`82bc5be6845869f554c74be1988f16c66fb3652d4377ede07411dfc701dd3a58`，
文件 SHA256 为
`f98c971964a15f8a1fbd02d529ac6fb50da353484720369f4ea072ed664267be`，
权限为 `0600`。未创建 checkpoint，未读取 replay held-out、OneStep、
Validation 或 Test。
