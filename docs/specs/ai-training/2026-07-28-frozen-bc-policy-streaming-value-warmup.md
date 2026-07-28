# 冻结 BC Policy 独立 Value 的在线流式 warm-up 门禁

状态：实测 No-Go（2026-07-28）

## 问题

至此的排除链：#19–#24 与 shrinkage 校准票证明离线训练的独立 Value（任何
架构、数据源、规模、校准）对 fresh self-play 分布零泛化，失败是纯记忆
过拟合；#17 的 `metrics.jsonl` 证明 shared 257 参数 Value head 在 policy
同时移动的在线 PPO 中，`value_return_mse` 从 1.00 恶化到 1.2–1.3 后横盘
34 个 update。已试组合构成 2×2 空格：**独立 Value encoder + 在线流式数据
+ 冻结 Policy** 是唯一未测试的格子。本票精确检验它。

## 可证伪预测

若记忆型过拟合是离线失败的根因，则数据流式化（每批只见一次）后，独立
Value 应在某个预注册预算梯级上通过双 namespace fresh 门禁；若 64 updates
（约 200 万 fresh decisions）后仍未通过，则"同策略自博弈终局回报在本表征
下可预测"整体被证伪，value 路线停止，只能从预注册出口另开票。

## 冻结输入

- parent BC checkpoint ID:
  `4435173fd0fa1eb5c3c2d325e711cbf831a89830d25b6e11de0ca103ff6728ba`
- parent manifest file SHA256:
  `04381caad2269a2d9963dc167526dd887ccf19ab5ab7f0d53ea618a65fcf51b1`
- parent weights logical SHA256:
  `1e7b32107dbdd56b8606af1b65b714fbfafa3e0425f7fb85252016c7dde694f1`
- rollout policy ID: `4914860131201195701`
- master seed: `20260714`
- train 流命名空间: update `910000 + k`，`k = 0..63`，每 update 256 局，
  按 k 严格递增顺序采集与训练
- 梯级 eval 命名空间（成对，均未读）：R8 `919910/919911`、
  R16 `919920/919921`、R32 `919930/919931`、R64 `919940/919941`，每个 256 局

`900000`–`900008` 已被既有诊断消费，全部禁止复用。双方使用同一冻结
Policy，记录全部玩家决策，不使用 history opponent。

## 固定架构与单变量

独立 Value encoder 与 v4 完全一致：`signed_log1p → 256 → 256 → 1 → tanh`，
从 parent hidden trunk 精确复制初始化，末端 Value head 全零，只训练
4,708,609 个 Value 参数；Policy 路径及权重位级不变。Adam `3e-4`、batch
1024、value coefficient `0.5`、gradient clip `0.5` 不变。

**唯一变量是数据供给方式**：不再对固定数据集重复 4 optimizer epochs，
而是每个 update 采集 256 局全新自博弈，且该批数据只做 1 个 optimizer
epoch 后永久丢弃。"每批只见一次"是流式的定义性构成，1 epoch/批不是
第二变量；Adam 状态跨 update 连续。

## 预算梯与 Go / No-Go

累计 update 数固定为 `8 → 16 → 32 → 64`。到达每个梯级后暂停训练，在该
梯级的两个 eval namespace 上分别评估。每个 namespace 的 baseline 为其
split-local seat 常数（同 v6 口径）。单 namespace 四项：

- decision-micro MSE 严格低于 baseline；
- game-macro MSE 严格低于 baseline；
- seat 0 与 seat 1 decision-micro MSE 分别严格低于 baseline。

梯级 Go 要求**两个 namespace 各自四项全部通过**（共八项）；吸取
shrinkage 票教训，单一 namespace 的通过或相关性不作数。首个 Go 梯级
立即冻结权重并停止训练，不继续后续梯级。64 updates 后仍无 Go 梯级则
整体 No-Go，不追加 updates、不调学习率、不换评估 namespace。

## 诊断性记录（不作门禁）

每个 update 训练前，记录当前 Value 对本批全新 rollout 的 decision-micro
MSE 与该批 split-local seat 常数 MSE（pre-update fresh 曲线，零额外
rollout 成本）；报告完整 64 点序列（或至 Go 梯级为止）。该曲线用于
对照 #17 的 `value_return_mse` 轨迹，无论走势如何都不改变 Go/No-Go。

## No-Go 出口（预注册，三选一另开票）

1. 换 TD(λ) bootstrap 目标替代纯终局回报；
2. 放弃 value warm-up，MC-advantage PPO 加 KL-to-BC 保护直接进 Development；
3. 战略转移：扩大示范语料（候选池约 4,300 局）抬高 BC Policy 起点。

任一出口不得复用本票已读的 eval namespaces。

## 复现与边界

完整"加载 parent、64-update 流式训练、梯级评估"独立运行两次；两次的
全部 rollout manifests、pre-update fresh 曲线、梯级指标和最终权重必须
精确相同。Policy 权重必须逐 tensor 不变，illegal probability mass 必须
为零，train 与 eval task IDs 必须不相交。

只写 ignored、`0600` 的匿名聚合报告
`artifacts/ppo/bc-streaming-value-warmup-v1.json`，不产生 checkpoint。
本阶段不读取 replay held-out、OneStep、Validation 或 Test，也不运行
PPO policy 训练。只有 Go 后才另行冻结"流式 warm-up Value 初始化"的
checkpoint contract 与 PPO warm-start 准入。

## 正式命令

```text
systemd-run --user --scope --quiet --property=MemoryMax=40G \
  taskset -c 0-23 env \
  PYTHONPATH=/tmp/seven-wonders-duel-clang/open_spiel-build/python \
  .venv/bin/python -m tools.ai.train_ppo \
  --build-dir /tmp/seven-wonders-duel-clang \
  --output artifacts/ppo/bc-streaming-value-warmup-v1.json \
  --self-play-value-probe-from-bc artifacts/ppo/bc-policy-only-recovery-v1 \
  --self-play-streaming-value-warmup \
  --torch-threads 24
```

实现前置：`train_ppo.py` 新增互斥 flag
`--self-play-streaming-value-warmup`；复用既有独立 encoder、value-only
learner 与四项门禁口径，新增流式循环、pre-update fresh 记录与梯级双
namespace 评估；照惯例先 RED/GREEN 锁定新 flag 合同再运行正式命令。

## 新鲜证据

两次完整运行精确一致；64 updates 跑满（约 200 万 fresh decisions、2,010
optimizer steps），Policy 权重逐 tensor 不变，illegal probability mass 为
`0.0`，train/eval task IDs 不相交。

| rung | namespace | 校准 MSE (micro) | baseline | gate |
|---:|---|---:|---:|---|
| 8 | 919910 | 1.0413 | 0.9903 | fail |
| 8 | 919911 | 1.0467 | 0.9918 | fail |
| 16 | 919920 | 1.0661 | 0.9965 | fail |
| 16 | 919921 | 1.0198 | 0.9832 | fail |
| 32 | 919930 | 1.0047 | 0.9954 | fail |
| 32 | 919931 | 0.9908 | 0.9725 | fail |
| 64 | 919940 | 1.0042 | 0.9993 | fail |
| 64 | 919941 | 1.0365 | 0.9990 | fail |

四个梯级、八次评估全部未过，结论 No-Go；不创建 checkpoint，不追加
updates。

pre-update fresh 曲线（64 点）全程在 `1.00–1.05` 徘徊，从未系统性跌破
各批 seat 常数 baseline；与 #17 shared head 的 `value_return_mse`
横盘轨迹一致。

两个解读要点：

1. **流式确实消灭了记忆型过拟合**：离线诊断的 fresh MSE 为 1.17–1.49
   （超基线 17–49%），本票收敛到 1.00–1.07（超基线 0.5–7%）。单变量
   假设的机制部分成立。
2. **但在线学习既不过拟合也不进步**：独立 encoder 470 万参数、200 万
   fresh decisions、Adam 连续状态，值函数始终停在"预测零"的水平。
   结合 #17–#24 与 shrinkage 票，排除链完成：**同策略自博弈终局回报
   在当前表征与纯 MC 目标下不可预测**。value warm-up 路线整体停止，
   后续只能从预注册出口另开票。

- report canonical SHA256:
  `bc796d74705c3fb69f08b7eb2aeb984bdbeeac14a9bd789baae3862721a43e64`
- report file SHA256:
  `d77105284694e07181e748280cc1f216e82a9e24f4ac60d96e08a470b5973d50`
- final weights logical SHA256:
  `ddaa386c74e377286acdb1cbda4a0fcad103d5ea98231696c240743ce9f133df`
