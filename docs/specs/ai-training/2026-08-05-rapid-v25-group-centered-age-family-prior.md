# Rapid v25：对局组中心化的 age-family margin prior

## 状态与问题

状态：**NO-GO**。正式结果见
[Rapid v25 confirmation NO-GO 报告](../../reports/ai-training/2026-08-05-rapid-v25-group-centered-age-family-prior-no-go.md)。

两次 update 复算逐 bit 一致；首次读取的 64 个 confirmation groups 得到正且不跨
0 的 group bootstrap CI，两个座位、age 2/3、NLL、KL 与零 argmax 变化门全部通过。
唯一实质失败是 macro outcome gain `0.000412079 < 0.0005`，因此没有写 delta、读取
strength roots 或创建 bundle。本页后续内容保留为运行前冻结合同。

Rapid v24 的常量 family bias 在 decision-micro、两个座位和 age 2/3 上都有正真人
outcome signal，但独立 group CI 跨 0 且 top-action accuracy 回退过大。v25 不扫描
v24 的 ridge、KL 或 scale，也不复用它的 control 作正式判定。已读 control 只作为
development，证据见
[Rapid v25 development 报告](../../reports/ai-training/2026-08-05-rapid-v25-group-centered-development.md)。

本轮改变估计量和决策机制：在每个对局组与绝对座位内中心化真人终局，按公开 age
拟合四个 family correction；部署 correction 按 parent action margin 逐 state 缩放，
严格保持 parent top action，只改变搜索使用的完整 softmax prior。唯一正式确认集是
Rapid v24 从未读取过 observation/model outputs 的 audit partition。

离线 NO-GO 立即关闭本机制；离线 GO 只授权另行实现 TorchScript bundle、parity、
性能和 fresh-root strength，不构成 #33 Rapid seed GO。

## 冻结输入与分区

### Parent

- Rapid v6 bundle：
  `artifacts/ai-training/rapid-v6-multigeneration-recovery/seed-20260803-v1/training/bundle`；
- bundle semantic SHA256：
  `a5432019bfae41c11b3376f84aba35624bbd08f5e4161432443278608ee95b31`；
- manifest file SHA256：
  `3ad10aa35ad097f414224ed1c0a127883fd3c53dbe9f488ea5d1800fbc1aef61`；
- `policy.ts` SHA256：
  `9c2740f4fba26b1f2e74eb4184b6eac3cf5cb0ccbe8627e6c36365a3ed493071`；
- eager model state SHA256：
  `ec1b0a5ebb9e8e6466a166bdea9d8f662ab7304e68fc22b1225724587620b9f6`；
- frozen zero value state SHA256：
  `29a6d5c2a6c2c64b72e3f217db77f5b95962406903a42214445d0be3f53b2945`。

### 真人 policy/outcome

- demonstration semantic SHA256：
  `d60bb46b0674ad125bb521558ed80093677e89bfc441e116fa32009306bdaed1`；
- outcome sidecar semantic SHA256：
  `f44e7e5bff48ed22e05c63fdd5655838aff946ad61ae350693e7dc70c8f736cd`；
- action descriptor SHA256：
  `55cf7841c7b62bb59c1c83b197adfbbdff0c6f25b4553b23606e2543c58bb2f5`；
- update：`329` groups、`984` games、`118,347` rows；
- confirmation：原 audit，`64` groups、`165` games、`19,264` rows；
- 原 control 的 observation/model outputs 正式运行不得读取；它只属于已封存的
  development 报告。

不重新抓取、生成 self-play、删局、补样或按胜负/局长重采样。运行前允许验证
confirmation sidecar/partition hash、shape、group/game/label count；两次 update
candidate bytes 锁定前不得把 confirmation observation 输入 parent，不得计算其
family mass、logit、margin 或模型输出。

## Group × actor 中心化

每个 partition 的 macro row weight 固定为
`1 / (partition_groups * rows_in_group)`。对该 partition 中每个 group 和 absolute
actor 分别计算：

```text
mu[group,actor] = weighted_mean(target_return | group, actor)
advantage_i = target_return_i - mu[group_i,actor_i]
```

每个 cell 必须非空，weighted residual mean 绝对值 `<=1e-12`。confirmation 的
`mu` 在 candidate bytes 锁定后只由 confirmation outcome labels 机械计算；它不使用
policy output，不反向修改 update direction。另报告未加权 decision-micro view，
但仍使用同一 macro-centered advantage。

禁止改用全局 winner、winner-only filter、class balancing、terminal reason、game
length、decision index、玩家 ID feature、raw game/group ID feature、value prediction、
OneStep、search visit 或 self-play return。group 只用于 outcome control variate，
不进入部署 candidate。

## 四个 age-family 自然梯度

从 parent 每行只提取 expert family、expert log probability、41 个 active families 的
合法 probability mass、每个 family 最高合法 action logit、actor、public age、group
和 target。payment-only family 41 固定 delta 为 0。parent value 必须全零，非法
probability 为 0，family mass sum 在 `1e-6` 内为 1；跨 family parent top 若在
`1e-7` 内并列则 Invalid。

对 update 的每个 public age `k=0..3`，使用该 age 的 macro weights（在 cell 内重新
归一）独立计算：

```text
g_k = E[advantage * (one_hot(expert_family) - parent_family_mass) | age=k]
F_k = E[diag(p) - p p^T | age=k]
direction_k = solve(F_k + 0.01 I, g_k)
direction_k -= dot(mean_family_mass_k, direction_k)
```

固定 float64 symmetric Cholesky；每个 `g_k @ direction_k >0` 且全部 finite。禁止
扫描 ridge、合并/拆分 age、加入 actor context、训练 encoder/trunk/policy weights 或
使用 optimizer。

唯一全局 scale 在 update macro 上用 64 次 float64 bisection从 `[0,64]` 求 raw
parent→candidate family KL `0.002` 的下界。canonical deploy delta 是 `4×42`
little-endian float32，family 41 全零；canonical raw update KL 与 target 误差
`<=1e-8`。

两次 repetition 必须各自从原 memmap 重做完整 update parent inference、中心化、
四个 Cholesky solve 与 scale，不得复用 logits/statistics/factorization。两次 delta
bytes、direction/gradient/Fisher hash 和 update metrics 必须 bit-exact。只有全部一致
后才能读取 confirmation observation/model outputs 一次。

## 固定 parent-argmax margin transform

每行 raw action bias 为 `delta[public_age,family(action)]`。以 parent exact top action
的 family 为 `t`，固定 reserve `r=1e-6`：

```text
alpha = 1
for each legal family j with raw_bias[j] > raw_bias[t]:
    bound = max(0, parent_family_top_logit[t]
                   - parent_family_top_logit[j] - r)
            / (raw_bias[j] - raw_bias[t])
    alpha = min(alpha, bound)
candidate_logit[action] = parent_logit[action] + alpha * raw_bias[action]
```

`alpha` clamp 到 `[0,1]`，全部计算先用 float64，候选身份仍由 canonical float32 delta
定义。同 family 内 action ordering 不变；confirmation 每行 candidate top family
必须与 parent 精确相同，因此 exact top action 和 expert accuracy 必须逐行相同。
不得改 reserve、用 margin threshold 选择行、只更新 winner、重标 action 或在 top
变化后回退到另一 scale。

离线 outcome gain 定义为：

```text
log_prob_delta_i = log pi_candidate(expert_action_i)
                   - log pi_parent(expert_action_i)
outcome_gain_i = advantage_i * log_prob_delta_i
```

报告 macro/micro gain、NLL、KL、exact accuracy、alpha mean/min/zero/capped fraction，
以及 actor 0/1、age 0..3 子组。confirmation 固定 SplitMix64 seed `20260805` 做
10,000 次 group bootstrap，并以 Hyndman-Fan type 7 取 95% CI；不得 bootstrap rows。

## 一次性 confirmation GO gate

confirmation 必须同时满足：

1. group-macro outcome gain `>=0.0005`，95% group bootstrap CI 下界严格 `>0`；
2. decision-micro outcome gain `>0`；
3. macro actor 0/1 outcome gain均 `>0`；
4. macro age 2/3 outcome gain均 `>0`；
5. macro/micro expert NLL delta均 `<=0.003`；
6. macro/micro effective `KL(parent||candidate)` 位于 `[0.0005,0.004]`；
7. 每行 parent/candidate top family相同、changed count `0`、macro/micro exact
   action accuracy delta均精确为 `0`；
8. parent/value state未变，只有 `4×41` active family delta 非零，所有值 finite；
9. 两次 update repetition bit-exact、输入/隔离/时限合同全部通过。

任一有效门失败即 `NO-GO`，不得读取 strength roots、写 bundle 或用 confirmation
结果调整 baseline、context、reserve、ridge、KL、scale 或门槛。输入、确定性、隔离、
数值、atomicity 或时限失败才是 `INVALID`，只允许修复基础设施后按相同合同重跑；
一旦 confirmation model outputs 已读，失败不得换输出目录重试统计结果。

## 输出与后续边界

固定输出根：

`artifacts/ai-training/rapid-v25-group-centered-age-family-prior/seed-20260805-v1/`

始终只写 private `report.json`，记录 source/runtime/image/input hashes、partition
identity、两轮 statistics/gradient/Fisher/direction/delta hash、raw/effective KL、
macro/micro/subgroup/CI、alpha、integrity/isolation、elapsed 与 peak CUDA/RSS。

- `GO`：confirmation 全过；另写 `age_family_delta.f32`（`4×42×4=672 B`），只
  授权另行预注册 TorchScript wrapper、8,192-state parity、CPU performance 与
  fresh-root strength；
- `NO-GO`：关闭 group-centered age-family margin prior；
- `INVALID`：只按上述基础设施边界处理。

第一条 update progress 必须在 `60 s` 内输出，总运行必须在 `360 s` 内完成。本轮不
创建 bundle、不修改 C++ runner、不运行比赛。若离线 GO，后续暂保留但本轮严禁读取：

| Stage | evaluation set | roots | games |
|---|---|---:|---:|
| Screen | `learner-group-centered-age-family-v1-screen` | `[56896,56912)` | 32 |
| Confirmation | `learner-group-centered-age-family-v1-confirmation` | `[57024,57056)` | 64 |
| Replication | `learner-group-centered-age-family-v1-replication` | `[57152,57216)` | 128 |

Selection `[60000,60511]`、Validation `[60512,61535]` 与 Test v1
`[40000,48191]` 全程保持未读。
