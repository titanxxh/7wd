# Rapid v31：对局前 Elo 差的技能偏好策略

## 状态与目标

状态：**CLOSED / DEVELOPMENT NO-GO**。Private Elo sidecar 的两次独立构建逐字节
一致，两次 policy scan 也逐字段精确复现；但没有 endpoint 同时通过冻结的 skill、
outcome 与分层方向门，因此没有产生 formal/strength candidate，也没有读取任何新
strength、Selection、Validation、Test root。正式证据见
[Rapid v31 development NO-GO 报告](../../reports/ai-training/2026-08-05-rapid-v31-elo-gap-policy-no-go.md)。

Rapid v29/v30 已证明，同组终局结果直接广播给动作，或先从单个公开状态预测该结果，
都不能跨 replay group 泛化。v31 不扫描这些配方：它使用每局开始前已经冻结的双方
Elo，把高 Elo actor 相对低 Elo actor 的动作作为连续技能偏好。Elo 只产生 private
训练 label，不进入 information state、bundle、搜索或部署接口。

Development GO 只授权同一配方 formal 重跑；只有 formal、Screen、Confirmation、
Replication 全过才构成 #33 Rapid seed GO。

## 冻结输入与隔离

- parent：Rapid v6 bundle
  `artifacts/ai-training/rapid-v6-multigeneration-recovery/seed-20260803-v1/training/bundle`；
- parent bundle/policy/model-state SHA256：
  `a5432019bfae41c11b3376f84aba35624bbd08f5e4161432443278608ee95b31` /
  `9c2740f4fba26b1f2e74eb4184b6eac3cf5cb0ccbe8627e6c36365a3ed493071` /
  `ec1b0a5ebb9e8e6466a166bdea9d8f662ab7304e68fc22b1225724587620b9f6`；
- frozen zero value-state SHA256：
  `29a6d5c2a6c2c64b72e3f217db77f5b95962406903a42214445d0be3f53b2945`；
- demonstration/outcome semantic SHA256：
  `d60bb46b0674ad125bb521558ed80093677e89bfc441e116fa32009306bdaed1` /
  `f44e7e5bff48ed22e05c63fdd5655838aff946ad61ae350693e7dc70c8f736cd`；
- BGA split semantic SHA256：
  `dcea2713d9be42063f7b19990a6fd9a9f0cd286ebb9f93c01c6d6e7c285c25dd`；
- migrated evidence file SHA256：
  `4e29be3f6c7db8f9bc7b4e8355ea3df84e55dea4daf7a823e27c52b43c5d209c`；
- source `games.csv` file SHA256：
  `5747c8527c0a6e486208df634bacd37c621ef3e091883addeb092cb716b53cac`；
- selected capture identity SHA256：
  `483b6bdc702780e8214840aa11b865988291560df0fe979e9c0bfd15379d9ab1`；
- pinned image：`seven-wonders-duel-dgx:25.11-v1`，image ID
  `sha256:5eaae3d547b5b7fcb2e3bffb47eb51b320ca3f4ea639cec9fead199c3444fa13`。

真人 partition 固定为 update `329 groups / 984 games / 118,347 rows`、control
`64 / 226 / 27,686`、audit `64 / 165 / 19,264`。三者均已消费，只能用于
development 与回归保护，不构成独立确认。禁止读取 recovery supervised heldout、
旧比赛 payload、Selection `[60000,60511]`、Validation `[60512,61535]` 或 Test v1
`[40000,48191]`。

不重新抓 replay、不删局、不过滤 Elo 差或胜负，不生成 self-play/OneStep/search
target，不输出 source player ID、table ID 或绝对 Elo。不得停止或修改现有
vLLM/ComfyUI。

## Private Elo sidecar

按 outcome manifest 的 1,375 局原顺序构建唯一
`neural-search-elo-gap-index-v1`：

1. `game_id` 在 evidence 中唯一映射到冻结 capture；逐局重算 file/semantic hash；
2. `games.csv` 必须按 evidence 的 private table identity 恰有一行；
3. CSV 两个 source player ID 必须精确等于 capture `players[].source_id`；
4. 经 `source_id -> local_id -> bga_canonical.engine_seat_map` 映射到 engine seat；
5. 只保存每局 `elo_gap_seat0 = elo_seat0 - elo_seat1` 的 little-endian float64，
   manifest 只含匿名 game/group ID、row span 和内容 hash，不保存绝对 Elo/source ID。

全部 1,375 局必须成功且 gap 非零，否则 stage `INVALID`，禁止删缺失局。sidecar 从
原输入独立构建两次，排除 output path 后文件 bytes、manifest 与 aggregate 必须完全
相同；只保留第二份固定 output，文件/目录 mode `0600/0700`。

冻结输入诊断不是模型结果：update/control/audit 的 mean absolute gap 为
`76.987967 / 75.110487 / 63.767394` Elo，median 为
`63.60 / 61.81 / 53.05`，95th percentile 为
`188.316 / 178.9625 / 149.536`；三者 100% games/rows 非零。1,375 局中高 Elo
玩家胜率 `0.596363636`；gap 至少 100/150/200 Elo 时为
`0.6700 / 0.743243 / 0.836735`，rating gap 与 actor0 terminal result Pearson
correlation `0.233255697`。这些聚合不得用来筛局或选择阈值。

## 技能 advantage 与唯一测度

每局、每行先计算 actor-relative raw skill：

```text
raw_i = (elo_actor_i - elo_opponent_i) / 400
```

使用 v30 已验证的 group→game→decision canonical weight：

```text
weight_i = 1 / (partition_groups * games_in_group * decisions_in_game)
```

只在 update 上计算唯一 `raw_rms = sqrt(sum(weight_i * raw_i^2))`，然后三 partition
都使用 `skill_i = clip(raw_i / raw_rms, -2, 2)`。不得按 partition、age、seat、
winner 或 action family 重标度；400 是 BGA Elo expected-score 的固定尺度，不扫描。

Outcome protection 单独沿用 v30 的 game-level zero-sum residual，不混入训练：

```text
mu_g = mean_game(return_actor0)
outcome_residual(game, actor0) = return_actor0 - mu_g
outcome_residual(game, actor1) = -outcome_residual(game, actor0)
```

它只回答 skill update 是否明显反向终局证据，不能选择 advantage 或 endpoint。

## Development policy scan

每个 repetition 精确从 v6 parent 开始。sampler 为 NumPy PCG64 seed `20260805`，
按 group→game→decision 三级等概率取 batch `512`。Policy encoder、四个 residual
blocks、normalization 与 policy head可训练，原 value head永久冻结。固定：

- AdamW lr `1e-5`、betas `(0.9,0.95)`、weight decay `1e-4`；
- gradient clip `0.5`；
- objective：

```text
0.25 * expert_CE
+ 0.75 * mean(-skill * log pi(expert_action))
+ 2.0 * KL(pi_parent || pi_candidate)
```

唯一 endpoints 为 updates `1/2/4/8/16/32`。每个 endpoint 在完整 consumed control
与 audit 上，以 canonical macro 和 decision micro 报告：

```text
skill_gain_i   = skill_i * delta(log pi(expert_action_i))
outcome_gain_i = outcome_residual_i * delta(log pi(expert_action_i))
```

同时报告 actor 0/1、age 0..3、NLL、accuracy、KL、argmax changed。Eligibility 必须
同时满足：

1. control/audit macro skill gain都 `>0`，两者等权 mean `>=0.0005`；
2. 两 partition 的 micro、actor 0、actor 1 skill gain都 `>0`；
3. control+audit 等权 macro 的 age 2/3 skill gain都 `>0`；
4. control/audit macro outcome gain都 `>=-0.0001`，等权 mean `>=0`；
5. macro/micro NLL delta都 `<=0.003`，accuracy下降都 `<=0.25pp`；
6. macro/micro KL都 `<=0.005`，合并 changed 位于 `[0.01,0.06]`；
7. parent/value不变，全部 finite，expert action合法，sidecar/privacy/hash合同通过。

合格 endpoint 按 `min(control_skill,audit_skill)`、两者 mean、两者 outcome mean、较低
最大 KL、较小 updates 依次机械排序。完整 policy scan独立运行两次；排除耗时/显存
后 sampler rows、逐 update/endpoint metric、model/optimizer/value state 必须逐字段
精确相同。sidecar first progress `<120 s`，两次 sidecar build 加两次 scan 总计
`<360 s`。无合格 endpoint 即 NO-GO；GO 不直接复用 development state。

## Formal 与 fresh-root strength

Development GO 后另行实现 formal：从原始 frozen input 重建并核验 sidecar，重做两次
冻结 policy scan，只从第二轮所选 state 导出 immutable CPU FP32 TorchScript bundle。
必须通过 8,192-state eager/TorchScript parity `<=1e-5`、C++ contract、真实 input
smoke，以及空闲 DGX Spark 125-state 五 fresh process P95 `<=500 ms`、任一 request
`<5 s`、RSS `<4 GiB`。

以下域只预注册，formal 全过前不得注册或读取：

| Stage | evaluation set | roots | games/比较 |
|---|---|---:|---:|
| Screen | `learner-elo-gap-policy-v1-screen` | `[62800,62816)` | 32 |
| Confirmation | `learner-elo-gap-policy-v1-confirmation` | `[62928,62960)` | 64 |
| Replication | `learner-elo-gap-policy-v1-replication` | `[63056,63120)` | 128 |

全部同 root 双座、workers `2`、root batch `1`。Screen candidate vs v6 要求 overall
`>=0.5625`、两 seat `>=0.50`。Confirmation 固定运行 candidate-vs-parent、
parent-vs-OneStep、candidate-vs-OneStep；direct overall `>=0.546875`、两 seat
`>0.50`，OneStep paired delta overall `>=0`、两 seat `>=-0.03125`。Replication
direct overall `>=0.55`、两 seat `>0.50`，OneStep delta不变。全部同时要求 P95/RSS、
零 illegal/NaN/crash/OOM/fallback/missing/duplicate/identity mismatch。约 `56.024%`
先手优势不能覆盖任何分座位门。

## 出口

- development、formal、Screen、Confirmation、Replication 全 GO：immutable
  candidate 成为 Rapid v31 seed GO，进入 #33 两个独立 12 小时 seed；
- 任一有效 sidecar/policy/strength 门失败：NO-GO，关闭本 Elo-gap 配方；
- 只有输入、代码、环境、确定性、完整性、隐私、时限或基础设施失效才是 INVALID；
  按同一冻结合同从全新 output root重跑当前 stage，不得保留训练 state或重复消费 root。
