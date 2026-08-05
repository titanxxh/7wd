# Rapid v30：跨折轨迹势能的 TD 策略更新

## 状态与目标

状态：**CLOSED / DEVELOPMENT NO-GO**。两次完整五折 pipeline 逐字段精确复现，
但 OOF 与 control/audit potential 都未通过冻结 MSE/std 门，因此按 prerequisite 在
value 阶段停止；没有产生 TD credit、训练 policy 或读取任何新 strength、Selection、
Validation、Test root。正式证据见
[Rapid v30 development NO-GO 报告](../../reports/ai-training/2026-08-05-rapid-v30-crossfit-trajectory-td-policy-no-go.md)。

Rapid v29 把同一真人终局 residual 原样贴到整局每个动作，结果只改善 expert NLL，
没有跨 group 泛化 outcome gain。v22–v27 又表明，冻结 hidden、固定 ridge 或旧
self-play terminal return 的浅层 value 不能直接作为搜索叶值。v30 不复跑这些机制：
它先用 group-held-out 深度模型学习 actor-relative state potential，再用真实轨迹中
相邻 observation 的 potential difference 生成每一步 TD credit，最后只把这个局部
credit 用于 policy update。Value 只在 development 中产生 OOF credit，不进入部署
bundle或搜索。

Development GO 只授权同一配方 formal 重跑；只有 formal、Screen、Confirmation、
Replication 全过才构成 #33 Rapid seed GO。

## 冻结输入与隔离

- parent：Rapid v6 bundle
  `artifacts/ai-training/rapid-v6-multigeneration-recovery/seed-20260803-v1/training/bundle`；
- parent bundle/model/model-state SHA256：
  `a5432019bfae41c11b3376f84aba35624bbd08f5e4161432443278608ee95b31` /
  `9c2740f4fba26b1f2e74eb4184b6eac3cf5cb0ccbe8627e6c36365a3ed493071` /
  `ec1b0a5ebb9e8e6466a166bdea9d8f662ab7304e68fc22b1225724587620b9f6`；
- frozen zero policy value-state SHA256：
  `29a6d5c2a6c2c64b72e3f217db77f5b95962406903a42214445d0be3f53b2945`；
- demonstration/outcome semantic SHA256：
  `d60bb46b0674ad125bb521558ed80093677e89bfc441e116fa32009306bdaed1` /
  `f44e7e5bff48ed22e05c63fdd5655838aff946ad61ae350693e7dc70c8f736cd`；
- BGA split semantic SHA256：
  `dcea2713d9be42063f7b19990a6fd9a9f0cd286ebb9f93c01c6d6e7c285c25dd`；
- actor-relative structured feature contract SHA256：
  `3a018715931437fd6ea6c398f84c98b61bc8ab8c2bd433d73270a3238968c27e`；
- pinned image：`seven-wonders-duel-dgx:25.11-v1`，image ID
  `sha256:5eaae3d547b5b7fcb2e3bffb47eb51b320ca3f4ea639cec9fead199c3444fa13`。

真人 partition 固定为 update `329 groups / 984 games / 118,347 rows`、control
`64 / 226 / 27,686`、audit `64 / 165 / 19,264`。三者均已消费，只能用于
development 与回归保护，不构成独立确认。禁止读取 recovery supervised heldout、
旧逐局 strength payload、Selection `[60000,60511]`、Validation
`[60512,61535]` 或 Test v1 `[40000,48191]`。

不重新抓 replay、不删局/补样/按胜负过滤，也不生成 self-play、OneStep/search
target。不得停止或修改现有 vLLM/ComfyUI。

## Game-level 零和 residual 与等权测度

对每个 partition、每个 replay group `g`，先按游戏等权计算 actor 0 结果均值：

```text
mu_g = mean_game(return_actor0)
residual(game, actor0) = return_actor0 - mu_g
residual(game, actor1) = -residual(game, actor0)
```

因此每局两个 actor 的 residual 精确互为相反数，且每 group 的 game-level mean 为
0。所有游戏保留；同 group 全部同胜者时 residual 为 0，不删除。

训练与评价的唯一 macro 测度为：先等概率选 group，再等概率选该 group 的 game，
再等概率选该 game 的 decision。每行 canonical weight：

```text
1 / (partition_groups * games_in_group * decisions_in_game)
```

这避免长局或单个多局 group 按行数主导。固定数据诊断为：update/control/audit 的
mixed-winner groups `122/25/19`，row non-zero residual fraction
`0.743280354 / 0.795383949 / 0.680803571`，residual RMS
`0.835260100 / 0.841509046 / 0.797398630`。这些只冻结输入特征，不是模型结果。

## 五折深度 state potential

输入沿用 v23 已验证的 1,335 维 actor-relative public structured features：age、
node、starter relation、coins、military、senate、placement/material aggregate；不读
terminal winner/reason、game/group ID、absolute seat，也不把 expert action/legal mask
作为 value feature。与 v23 不同，本轮 target 是上述零和 residual，模型是可训练的
非线性 MLP，不是固定 ridge 或 frozen parent hidden。

Update group 的 fold 固定为：

```text
uint64_be(SHA256("rapid-v30-fold:" + group_id)[0:8]) mod 5
```

fold 0..4 的冻结 counts 为 groups `65/59/64/63/78`、games
`175/277/179/201/152`、rows `21,417/33,389/21,616/23,932/17,993`。每个 fold
模型只从另四折 group 训练，对 held-out fold 产生 OOF prediction；另训练一个相同
full-update 模型，只用于 consumed control/audit value diagnostic。不得用
control/audit 选择 fold、epoch、model state 或重拟合 normalization。

唯一 `trajectory-potential-mlp-v1`：

```text
1335 -> Linear(256) -> SiLU
     -> 2 * [LayerNorm -> Linear(256) -> SiLU -> Linear(256) + residual]
     -> LayerNorm -> Linear(1)
```

final Linear weight/bias 零初始化。每个模型固定：CUDA FP32/TF32 deterministic；
seed `20260805 + fold`，full model seed `20260810`；AdamW lr `3e-4`、betas
`(0.9,0.95)`、weight decay `1e-4`、gradient clip `1.0`；batch `1,024`；按上述
group→game→decision sampler 运行 exactly `128` updates；loss 为 raw prediction 对
residual 的 unweighted batch MSE。部署前 potential clip 到 `[-2,2]`，训练 loss不
clip。禁止扫描 width/depth/lr/update/loss/feature/fold 或加入 event-history encoder。

Value prerequisite 使用 canonical macro weights，必须同时满足：

1. update OOF MSE 至少比 zero potential 低 `0.010`，weighted Pearson correlation
   `>0.05`；
2. full model 在 control、audit 的 MSE 各至少比 zero 低 `0.005`，correlation 均
   严格 `>0`；
3. control+audit 合并后 actor 0/1 correlation 均严格 `>0`；
4. update/control/audit prediction std 均位于 `[0.05,1.0]`；
5. OOF 每行恰好由未见该 group 的 fold 产生；全部 finite，fold/input/value state
   hash 合同通过。

任一 prerequisite 失败立即 development `NO-GO`，不得训练 policy 或读取 root。

## 相邻状态 TD credit

对 update 每局按原 decision 顺序使用 OOF potential `V_i`。若下一行 actor 相同，
`next_current=V_(i+1)`；若 actor 交换，`next_current=-V_(i+1)`。最后一行的
`next_current` 固定为该行 actor 的 game-level terminal residual：

```text
td_i = next_current - V_i
```

以 actor 0 视角给每行乘 `+1/-1` 后，一局 `sum(td)` 必须在 `1e-6` 内等于
`residual_actor0 - actor0_perspective(V_first)`；这是逐局 telescoping 完整性门。
用 update canonical weights 求唯一 RMS，把 `td / RMS` clip 到 `[-2,2]` 作为 policy
advantage。不得使用 lambda-return、raw terminal broadcast、winner filter、age/action
family scale 或 control/audit outcome 调整 credit。

## Policy development scan

每个 repetition 精确从 v6 parent 开始，sampler seed `20260805`，按同一
group→game→decision 层级取 batch `512`。Policy encoder、四个 residual blocks、
normalization 与 policy head可训练；原 value head永久冻结。固定：AdamW lr
`1e-5`、betas `(0.9,0.95)`、weight decay `1e-4`、gradient clip `0.5`；objective：

```text
0.25 * expert_CE
+ 0.75 * mean(-clipped_normalized_td * log pi(expert_action))
+ 2.0 * KL(pi_parent || pi_candidate)
```

唯一 endpoints 为 updates `1/2/4/8/16/32`。每个 endpoint 在完整 consumed control
与 audit 上，使用各自 game-level zero-sum residual 和 canonical weights计算
`residual * delta(log pi(expert))`、micro、actor 0/1、age 0..3、NLL、accuracy、KL
与 argmax changed。Eligibility 必须同时满足：

1. control/audit macro outcome gain都 `>0`，两者等权 mean `>=0.0005`；
2. 两 partition micro、actor 0、actor 1 gain都 `>0`；
3. control+audit 等权 macro 的 age 2/3 gain都 `>0`；
4. macro/micro NLL delta都 `<=0.003`，accuracy下降都 `<=0.25pp`；
5. macro/micro KL都 `<=0.005`，合并 changed 位于 `[0.01,0.06]`；
6. parent/value不变，全部有限且 expert action合法。

合格 endpoint 按 `min(control_macro,audit_macro)`、两者 mean、较低最大 KL、较小
updates 依次机械排序。完整 value fit、OOF/TD、policy scan独立运行两次；排除耗时/
显存后 fold state、prediction、TD、sampler rows、逐 update/endpoint metric、
model/optimizer state 必须逐字段精确相同。first progress `<60 s`，两轮总计
`<600 s`。无合格 endpoint 即 NO-GO；GO 不直接复用 development state。

## Formal 与 fresh-root strength

Development GO 后另行实现 formal：从原输入重做两次冻结 pipeline，只从第二轮所选
policy state 导出 immutable CPU FP32 TorchScript bundle；value MLP/OOF payload不进
bundle。必须通过 8,192-state eager/TorchScript parity `<=1e-5`、C++ contract、真实
input smoke，以及空闲 DGX Spark 125-state 五 fresh process P95 `<=500 ms`、任一
request `<5 s`、RSS `<4 GiB`。

以下全新域只预注册，formal 全过前不得注册或读取：

| Stage | evaluation set | roots | games/比较 |
|---|---|---:|---:|
| Screen | `learner-trajectory-td-v1-screen` | `[62400,62416)` | 32 |
| Confirmation | `learner-trajectory-td-v1-confirmation` | `[62528,62560)` | 64 |
| Replication | `learner-trajectory-td-v1-replication` | `[62656,62720)` | 128 |

全部同 root 双座、workers `2`、root batch `1`。Screen candidate vs v6 要求 overall
`>=0.5625`、两 seat `>=0.50`。Confirmation 固定运行 candidate-vs-parent、
parent-vs-OneStep、candidate-vs-OneStep；direct overall `>=0.546875`、两 seat
`>0.50`，OneStep paired delta overall `>=0`、两 seat `>=-0.03125`。Replication
direct overall `>=0.55`、两 seat `>0.50`，OneStep delta不变。各阶段同时要求 P95/
RSS、零 illegal/NaN/crash/OOM/fallback/missing/duplicate/identity mismatch。约
`56.024%` 先手优势不能覆盖任何分座位门。

## 出口

- development、formal、Screen、Confirmation、Replication 全 GO：immutable
  candidate 成为 Rapid v30 seed GO，进入 #33 两个独立 12 小时 seed；
- 任一有效 value/policy/strength 门失败：NO-GO，关闭本 trajectory-TD 配方；
- 只有输入、代码、环境、确定性、完整性、时限或基础设施失效才是 INVALID；按同一
  冻结合同从全新 output root重跑当前 stage，不得保留训练 state或重复消费 root。
