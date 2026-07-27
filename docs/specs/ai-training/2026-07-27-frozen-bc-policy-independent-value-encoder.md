# 冻结 BC Policy 的独立 Value encoder

状态：v3 No-Go，已完成（2026-07-27）

## 问题

冻结 BC shared representation、只训练 257 参数 Value head 的路线在 4、8、16、
32 optimizer epochs 均未同时胜过 train 与 eval 的 seat-constant baseline。
继续增加同一路径预算没有依据。本诊断检验 Value 是否需要与 Policy 解耦的可适配
表征。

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
- eval rollout namespace: update `900003`，256 局

train 沿用既有冻结轨迹，隔离 Value 架构变量。eval update `900001` 与 `900002`
均已消费且禁止复用；update `900003` 在本合同冻结前未读取。两个座位使用同一
冻结 Policy，记录全部玩家决策，不使用 history opponent。

## 单变量架构

Policy 继续使用 parent 的 `signed_log1p → 256 → 256 → 4512` 路径且全部权重
位级冻结。独立 Value encoder 从 parent hidden trunk 的精确副本初始化，使用
同拓扑 `signed_log1p → 256 → 256 → 1 → tanh`；末端 Value head 沿用 parent
的全零初始化。只允许独立 Value 路径的 4,708,609 个参数训练。

该副本只验证“Value 表征与 Policy 解耦后可适配”这一变量，不改变正式
`SharedActorCritic`、PPO checkpoint 或 TorchScript contract。

## 训练与 Go / No-Go

复用 `PpoLearner.update(..., value_only=True)` 的 Adam `3e-4`、batch 1024、
4 个 optimizer epochs、value coefficient `0.5` 和 gradient clip `0.5`。
预算固定为一次 update，不设梯级，不按结果追加 epochs。

由 train trajectories 分别估计 seat 0 与 seat 1 constant baseline。更新后的
Value 必须在 train 与 eval 上分别同时满足：

- decision-micro MSE 严格低于 baseline；
- game-macro MSE 严格低于 baseline；
- seat 0 decision-micro MSE 严格低于 baseline；
- seat 1 decision-micro MSE 严格低于 baseline。

八项全通过才为 Go，否则为 No-Go。

## 复现与边界

完整“加载 parent、采集 train/eval、构造独立 Value encoder、训练、评估”
独立运行两次。两次 rollout manifests、指标和最终权重必须精确相同；Policy
权重必须逐 tensor 不变，illegal probability mass 必须为零。

只写 ignored、`0600` 的匿名聚合报告
`artifacts/ppo/bc-self-play-independent-value-encoder-v1.json`，不产生
checkpoint。本阶段不读取 replay held-out、OneStep、Validation 或 Test，也不
运行 PPO。只有 Go 后才另行冻结正式模型/checkpoint contract 与 fresh self-play
验收 namespace。

## Diagnostic Evidence

两次完整流程精确一致；train/eval 分别产生 31,563 与 31,502 个决策。Policy
权重逐 tensor 不变，只训练独立 Value 路径的 4,708,609 个参数，illegal
probability mass 为零。

| Split | Decision micro | Game macro | Seat 0 | Seat 1 |
| --- | ---: | ---: | ---: | ---: |
| Train | `0.648855 / 0.983747` | `0.654424 / 0.982381` | `0.683727 / 0.984436` | `0.613335 / 0.983045` |
| Eval | `1.256572 / 0.994708` | `1.260092 / 0.994298` | `1.339211 / 0.996872` | `1.172087 / 0.992496` |

每格为 `Value MSE / seat-constant MSE`。train 四项全部通过，fresh eval 四项
全部失败，证明独立 encoder 能拟合 train，但在固定 256 局规模下严重过拟合；
因此为 No-Go，禁止为此结果追加 epoch、减小网络或在 update `900003` 上调参。

报告 logical SHA256 为
`b547fb37a7fd232b7dd074f3f29d1469f1e00161e81907903104662058081398`，
文件 SHA256 为
`63a4adcd803ae7bd379bae8fdbd9d176689e5f41b2d040da7447b0c4757e99c2`，
权限为 `0600`。未创建 checkpoint，未读取 replay held-out、OneStep、
Validation 或 Test。
