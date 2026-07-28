# 冻结 BC Policy 独立 Value 的 shrinkage 校准门禁

状态：实测 No-Go（2026-07-28）

## 问题

2026-07-27 的 phase 分层诊断证明：v4 独立 Value encoder 在 fresh self-play
eval 上的失败形态是"方向对、幅度崩"——预测与终局的 Pearson r 随局内进度
单调上升（q1 `0.044` → q4 `0.167`，按 age `0.033` → `0.175`），但预测幅度
因对固定 1024 局 train 的过拟合而过度自信，四分位 MSE 全部高于 seat-constant
baseline 且越晚期越差。

代数上，q4 的 r=`0.167` 预言最优线性收缩后该层 MSE ≈ `0.996 × (1 − r²)`
≈ `0.968`，严格低于层内 baseline `0.996`。本门禁检验这个最便宜的假设：
不改训练的任何部分，只在训练后加一个 train 分布上闭式拟合的 per-seat
线性校准，fresh eval 的整体四项能否越过 baseline。

## 可证伪预测

若 v4 的失败仅是幅度校准，则校准后 fresh eval 四项 MSE 应严格低于
seat-constant baseline；若整体仍未通过（例如 q1/q2 的弱信号拖垮整体），
则"纯校准足够"被证伪，进入在线流式 value warm-up 票，不再尝试其他校准
形式或参数。

## 冻结输入

- parent BC checkpoint ID:
  `4435173fd0fa1eb5c3c2d325e711cbf831a89830d25b6e11de0ca103ff6728ba`
- parent manifest file SHA256:
  `04381caad2269a2d9963dc167526dd887ccf19ab5ab7f0d53ea618a65fcf51b1`
- parent weights logical SHA256:
  `1e7b32107dbdd56b8606af1b65b714fbfafa3e0425f7fb85252016c7dde694f1`
- rollout policy ID: `4914860131201195701`
- master seed: `20260714`
- train rollout namespace: update `900000`，game indices `0–1023`，1024 局，
  与 v4 精确同源（rollout manifest 必须等于
  `a0a4b15020e317487c1e9c671cf65c7796bb0b48e054bd5bbb97b89a9531ca5f`）
- eval rollout namespace: update `900008`，game indices `0–255`，256 局

eval updates `900001`–`900006` 已被 v1–v6 诊断消费，`900007` 已被 2026-07-27
phase 分层诊断消费，全部禁止复用；update `900008` 在本合同冻结前未读取。
双方使用同一冻结 Policy，记录全部玩家决策，不使用 history opponent。

## 固定架构与训练

训练环节与 v4 完全一致，不是本票变量：独立 Value encoder
`signed_log1p → 256 → 256 → 1 → tanh`，从 parent hidden trunk 精确复制
初始化，末端 Value head 全零，只训练 4,708,609 个 Value 参数；复用
`PpoLearner.update(..., value_only=True)` 的 Adam `3e-4`、batch 1024、
固定 4 optimizer epochs、value coefficient `0.5`、gradient clip `0.5`。

## 唯一新增变量：per-seat 线性校准

训练完成后，在全部 1024 局 train decisions 上按 acting seat 分别闭式拟合
一元最小二乘：

```text
alpha_s = cov(v, z | seat=s) / var(v | seat=s)
beta_s  = mean(z | seat=s) − alpha_s · mean(v | seat=s)
```

其中 `v` 为未校准 Value 输出、`z` 为终局回报。校准后预测为
`alpha_s · v + beta_s`，共 4 个标量参数，全部由 train 闭式确定，不迭代、
不用 eval、不做正则或截断。若任一 seat 的 `var(v)` 为零则该 seat 校准
退化为 `beta_s = mean(z)`，并如实记录。

train 上按 OLS 性质四项必然不高于 baseline；决定性的是 fresh eval。

## Go / No-Go

由 1024 局 train trajectories 分别估计 seat 0 与 seat 1 constant baseline。
校准后的预测必须在 train 与 fresh eval（update `900008`）上分别同时满足：

- decision-micro MSE 严格低于 baseline；
- game-macro MSE 严格低于 baseline；
- seat 0 decision-micro MSE 严格低于 baseline；
- seat 1 decision-micro MSE 严格低于 baseline。

八项全通过才为 Go，否则为 No-Go。No-Go 后不尝试仿射之外的校准族、
不调训练超参、不复用 `900008`。

## 诊断性分层记录（不作门禁）

报告必须附 fresh eval 按局内进度四分位与 age 的分层 MSE、层内
seat-constant MSE 与 Pearson r，用于对照 2026-07-27 诊断的 q4 预言；
分层结果无论好坏都不改变 Go/No-Go 判定。

## 复现与边界

完整"加载 parent、采集 1024-train/256-eval、训练、闭式校准、评估"独立
运行两次。两次 rollout manifests、alpha/beta、全部指标和最终权重必须精确
相同；Policy 权重必须逐 tensor 不变，illegal probability mass 必须为零；
train rollout manifest 必须逐位命中 v4 冻结值。

只写 ignored、`0600` 的匿名聚合报告
`artifacts/ppo/bc-value-shrinkage-calibration-v1.json`，不产生 checkpoint。
本阶段不读取 replay held-out、OneStep、Validation 或 Test，也不运行 PPO。
只有 Go 后才另行冻结"校准 Value 初始化"的 checkpoint contract（含
alpha/beta 并入 value 头或 TorchScript 导出方式）与 PPO warm-start 准入。

## 正式命令

```text
systemd-run --user --scope --quiet --property=MemoryMax=40G \
  taskset -c 0-23 env \
  PYTHONPATH=/tmp/seven-wonders-duel-clang/open_spiel-build/python \
  .venv/bin/python -m tools.ai.train_ppo \
  --build-dir /tmp/seven-wonders-duel-clang \
  --output artifacts/ppo/bc-value-shrinkage-calibration-v1.json \
  --self-play-value-probe-from-bc artifacts/ppo/bc-policy-only-recovery-v1 \
  --self-play-value-shrinkage-calibration \
  --torch-threads 24
```

实现前置：`train_ppo.py` 新增互斥 flag
`--self-play-value-shrinkage-calibration`，复用既有 probe 的 train/eval
采集与八项门禁口径，仅追加闭式校准与分层记录；照惯例先 RED/GREEN 锁定
新 flag 合同再运行正式命令。

## 新鲜证据

两次完整运行精确一致；train 为 1024 局、126,993 decisions（rollout manifest
逐位命中 v4 冻结值），fresh eval `900008` 为 256 局、31,686 decisions。
Policy 权重逐 tensor 不变，illegal probability mass 为 `0.0`，4 epochs 共
500 optimizer steps。最终权重 logical SHA256 与 2026-07-27 phase 分层诊断的
self-play 模型逐位一致，因此本票与该诊断评估的是同一个模型。

闭式校准结果为 `alpha_0 = 1.1784`、`alpha_1 = 1.1535`、`beta_0 = -0.0801`、
`beta_1 = -0.1495`——alpha 大于 1，train 分布内模型是欠幅度而非过度自信，
"shrinkage"方向假设在 train 侧即被推翻。

| split / metric | 校准后 Value MSE | seat-constant MSE | gate |
|---|---:|---:|---|
| train decision-micro | 0.720657 | 0.987981 | pass |
| train game-macro | 0.726052 | 0.987706 | pass |
| train seat 0 | 0.720014 | 0.989035 | pass |
| train seat 1 | 0.721312 | 0.986910 | pass |
| eval decision-micro | 1.244753 | 0.995435 | fail |
| eval game-macro | 1.240622 | 0.994156 | fail |
| eval seat 0 | 1.251703 | 0.996212 | fail |
| eval seat 1 | 1.237718 | 0.994648 | fail |

结论为 No-Go；不创建 checkpoint，不尝试其他校准族。

分层对照（fresh eval `900008`，诊断性记录）：

| 层 | n | 校准后 MSE | 层内 baseline | Pearson r |
|---|---:|---:|---:|---:|
| q1 | 7954 | 1.0497 | 0.9949 | 0.0276 |
| q2 | 7827 | 1.2093 | 0.9950 | 0.0133 |
| q3 | 7887 | 1.3200 | 0.9949 | 0.0268 |
| q4 | 8018 | 1.3988 | 0.9945 | 0.0100 |
| age 3 | 8085 | 1.4075 | 0.9959 | 0.0056 |

同一模型在 2026-07-27 诊断的 eval `900007` 上曾呈现 q4 r `0.167`、age 3 r
`0.175`；在本票的 fresh `900008` 上全层 r 坍缩至 `0.03` 以下。由于决策在
局内共享终局标签，有效样本只有 256 局（局级 r 标准误约 `0.06`），加上分层
选择效应，`900007` 的晚期方向信号应判定为单批评估的偶然相关，而非可靠泛化。
"信号已过存在性检验、败在校准"的先前推断被本票证伪：离线训练的独立 Value
对 fresh self-play 分布没有可靠方向信号，失败是纯记忆过拟合。

后续在线流式 value warm-up 票必须吸取本教训：任何 Go 判定不得依赖单一
fresh eval namespace 的相关性，应跨多个未读 namespace 或以多 update 滑动
指标评估。

- report canonical SHA256:
  `32ba823aed905a6b255fcb42fc5889cbab0c55fbe37a5271339fc729d8d6c60d`
- report file SHA256:
  `36a403139704b43ab777fc69928f52f49bad64dd027a2c4523252d619b0696d7`
- final weights logical SHA256:
  `2f47b240ef6a39cad3c27089610d5941dc0295d8e6616eadcbb4ba19de317b16`
- train rollout manifest SHA256:
  `a0a4b15020e317487c1e9c671cf65c7796bb0b48e054bd5bbb97b89a9531ca5f`
- eval rollout manifest SHA256:
  `0b35b1f5cb7f55482aeb2d09b31530a649de91d612dfba2503cfba29550ccc85`
