# Rapid v29：真人终局优势的上下文策略更新

## 状态与目标

状态：**CLOSED / DEVELOPMENT NO-GO**。两次完整 scan 逐字段精确复现，但六个
endpoint 都未通过 consumed control/audit 的 outcome 泛化门，因此没有冻结候选，
也没有读取任何新 strength、Selection、Validation 或 Test root。正式证据见
[Rapid v29 development NO-GO 报告](../../reports/ai-training/2026-08-05-rapid-v29-human-outcome-contextual-policy-no-go.md)。

Rapid v24/v25 已证明，按对局组与绝对座位中心化的真人终局结果在独立真人分组上有
稳定正信号，但只给 41 个 action family 加常量不能达到 effect-size 门。v29 保留这
个已经得到支持的控制变量，替换动作表示与决策机制：直接更新完整
`dense-resmlp-v1` 的 state/action policy，使同一匹配组中胜局的人类动作概率上升、
负局动作概率下降。它不训练 value，不使用 OneStep/search visit/self-play target，
也不把已有真人分区重新包装成独立确认集。

Development GO 只授权同一配方的 formal 重跑和全新双座 strength；只有 Screen、
Confirmation、Replication 全部通过，才构成 #33 Rapid seed GO。

## 冻结输入与隔离

- parent：Rapid v6 bundle
  `artifacts/ai-training/rapid-v6-multigeneration-recovery/seed-20260803-v1/training/bundle`；
- parent bundle semantic SHA256：
  `a5432019bfae41c11b3376f84aba35624bbd08f5e4161432443278608ee95b31`；
- parent `policy.ts` SHA256：
  `9c2740f4fba26b1f2e74eb4184b6eac3cf5cb0ccbe8627e6c36365a3ed493071`；
- parent model-state SHA256：
  `ec1b0a5ebb9e8e6466a166bdea9d8f662ab7304e68fc22b1225724587620b9f6`；
- frozen zero value-state SHA256：
  `29a6d5c2a6c2c64b72e3f217db77f5b95962406903a42214445d0be3f53b2945`；
- demonstration semantic SHA256：
  `d60bb46b0674ad125bb521558ed80093677e89bfc441e116fa32009306bdaed1`；
- human-outcome sidecar semantic SHA256：
  `f44e7e5bff48ed22e05c63fdd5655838aff946ad61ae350693e7dc70c8f736cd`；
- BGA split semantic SHA256：
  `dcea2713d9be42063f7b19990a6fd9a9f0cd286ebb9f93c01c6d6e7c285c25dd`；
- pinned image：`seven-wonders-duel-dgx:25.11-v1`，image ID
  `sha256:5eaae3d547b5b7fcb2e3bffb47eb51b320ca3f4ea639cec9fead199c3444fa13`。

真人分区固定为 update `329 groups / 984 games / 118,347 rows`、control
`64 / 226 / 27,686`、audit `64 / 165 / 19,264`。三者 observation/model outputs
都已被旧票消费，只能作为 development/回归保护，不提供独立选择证据。禁止读取
recovery supervised heldout、旧 strength 逐局 payload、Selection
`[60000,60511]`、Validation `[60512,61535]` 或 Test v1 `[40000,48191]`。

不重新抓 replay，不删局、补样、过滤胜者或按终局/局长重采样；不得停止或修改现有
vLLM/ComfyUI。所有训练使用 CUDA FP32/TF32 deterministic algorithms，value head
永久冻结为零。

## Group × actor 终局优势

每个 partition 内，对每个 replay group 与 absolute actor 分别计算：

```text
macro_weight_i = 1 / (partition_group_count * rows_in_group_i)
mu[group,actor] = weighted_mean(target_return | group, actor)
A_i = target_return_i - mu[group_i,actor_i]
```

`target_return` 只允许 actor-perspective `-1/+1`，`A` 必须 finite 且在 `[-2,2]`。
每个 group×actor cell 非空，weighted residual mean 绝对值 `<=1e-12`。group ID 只
用于中心化和 sampler，不进入模型输入。禁止改成全局 winner、winner-only、raw
target、预测 value、玩家 ID 或游戏 ID feature。

## Development scan

每个 repetition 精确从 v6 parent 开始。训练 sampler 固定 NumPy PCG64 seed
`20260805`，每行先等概率选 update group，再等概率选该 group 的一个 decision；
batch `512`，sampler stream
`rapid-v29-human-outcome-contextual-policy:update`。优化器和目标固定为：

- AdamW learning rate `1e-5`、betas `(0.9,0.95)`、weight decay `1e-4`；
- gradient clip `0.5`；
- policy encoder、四个 residual blocks、normalization 与 policy head可训练；value
  head无 gradient且 state bytes不变；
- objective：
  `0.25 * expert_CE + 0.75 * mean(-A * log pi(expert_action)) +
  2.0 * KL(pi_parent || pi_candidate)`；
- CE、advantage 与 KL 使用同一批合法动作 mask；KL 只在合法 action 上计算。

唯一 endpoints 为 updates `1/2/4/8/16/32`。禁止扫描 learning rate、loss weight、
batch、optimizer、advantage 定义、sampler、architecture 或额外 context。每个 endpoint
在完整 consumed control 与 audit 上计算：

```text
log_prob_delta_i = log pi_candidate(expert_action_i)
                   - log pi_parent(expert_action_i)
outcome_gain_i = A_i * log_prob_delta_i
```

报告每个 partition 的 group-macro、decision-micro、actor 0/1、age 0..3 outcome
gain，以及 expert NLL/accuracy delta、`KL(parent||candidate)` 和 argmax changed。
Development eligibility 必须同时满足：

1. control 与 audit 的 macro outcome gain 都严格 `>0`，两者等权平均
   `>=0.0005`；
2. 两个 partition 的 decision-micro、actor 0、actor 1 gain 都严格 `>0`；
3. control+audit 合并 macro 的 age 2 和 age 3 gain都严格 `>0`；
4. 两个 partition 的 macro/micro expert NLL delta都 `<=0.003`，accuracy下降都
   `<=0.25pp`；
5. 两个 partition的 macro/micro KL都 `<=0.005`；合并 argmax changed 位于
   `[0.01,0.06]`；
6. 全部值 finite、expert action合法、parent state不变、value state精确不变。

合格 endpoint 按 `min(control_macro_gain,audit_macro_gain)` 更大、两分区等权 macro
更大、最大 KL 更小、updates 更小依次机械排序，冻结唯一候选。完整 scan 做两次；
排除耗时/显存后，sampler rows、逐 update metrics、endpoint metrics、model/optimizer
state hash 必须逐字段精确相同。第一条 progress `<60 s`，两次 scan 总计 `<600 s`。

没有合格 endpoint 即 development `NO-GO`，不得写候选或读取 fresh roots。合格只
授权另写 formal 票/实现，从原 parent 以冻结 endpoint 重做两次训练；不得直接把
development state升级。

## Formal candidate 与运行门

Formal 必须复算全部输入 hash、中心化、sampler 和冻结 endpoint，两个 repetition
bit-exact；只从第二轮 eager state 导出 CPU FP32 TorchScript 和 immutable bundle。
候选还必须通过：

- 8,192 个冻结真人 state 的 eager/TorchScript 全 logits/value parity，最大绝对误差
  `<=1e-5`，argmax 全相同；
- C++ runner bundle contract、真实完整输入 smoke 与零 fallback；
- 空闲 DGX Spark 上 125-state、五个 fresh process，decision P95 `<=500 ms`、任一
  request `<5 s`、peak RSS `<4 GiB`；
- control/audit 复算仍满足所选 endpoint 的全部 development gates。

任何 identity、确定性、atomicity、parity、性能或资源失败均不授权 strength。

## Fresh-root 双座 strength

以下域现在只做预注册；formal bundle 全部门通过前不得注册到 runner 或读取：

| Stage | evaluation set | roots | games/比较 |
|---|---|---:|---:|
| Screen | `learner-human-outcome-contextual-v1-screen` | `[62000,62016)` | 32 |
| Confirmation | `learner-human-outcome-contextual-v1-confirmation` | `[62128,62160)` | 64 |
| Replication | `learner-human-outcome-contextual-v1-replication` | `[62256,62320)` | 128 |

每个 root 使用同一公开 root 交换 candidate seat `0/1`，workers `2`、root batch
`1`。约 `56.024%` 的历史先手优势只作背景；overall 与两个 candidate-seat 门都必须
分别通过。

Screen 只运行 candidate vs v6 parent，要求 overall `>=0.5625`、两个 seat 各
`>=0.50`，并满足 P95/RSS/正确性门；失败立即 `NO-GO`。

Screen GO 后，Confirmation 按固定顺序运行 candidate-vs-parent、
parent-vs-OneStep、candidate-vs-OneStep：

- direct overall `>=0.546875`，两个 candidate seat 均 `>0.50`；
- 相对 OneStep paired delta overall `>=0`，两个 candidate seat 均
  `>=-0.03125`；
- P95 `<=500 ms`、RSS `<4 GiB`，零 illegal、NaN/Inf、crash、OOM、fallback、
  missing/duplicate game 或 identity mismatch。

Confirmation GO 才授权 Replication。Replication 使用同样三组对阵，direct 要求
overall `>=0.55`、两个 seat 均 `>0.50`；OneStep delta 和全部运行门不变。不得追加
root、池化历史 stage、换 endpoint、放宽门槛或按比赛结果调配方。

## 出口

- development、formal、Screen、Confirmation、Replication 全部 `GO`：唯一
  immutable bundle 成为 Rapid v29 seed GO，授权进入 #33 的两个独立 12 小时 seed；
- 任一有效训练/离线/强度门失败：`NO-GO`，关闭本上下文真人优势配方；
- 只有代码、输入、环境、基础设施、时限或完整性失败才是 `INVALID`；修复后必须按
  同一冻结合同从全新 output root 重跑当前 stage，不得保留训练 state 或重读已经
  有效消费的 root。
