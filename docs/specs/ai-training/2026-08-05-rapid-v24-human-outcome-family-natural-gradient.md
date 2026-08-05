# Rapid v24：真人终局残差的动作族自然梯度先验

## 状态与问题

状态：**NO-GO**。正式结果见
[Rapid v24 真人终局动作族先验 NO-GO 报告](../../reports/ai-training/2026-08-05-rapid-v24-human-outcome-family-prior-no-go.md)。

两次独立运行逐 bit 一致，control micro、两座位和 age 2/3 的 outcome gain 均为
正，但 control group-macro gain `0.000915684` 未达到 `0.001`，10,000 次按 group
bootstrap 的 95% CI `[-0.000273126, 0.002130937]` 跨 0，macro accuracy 下降
`0.41424pp` 也超过 `0.25pp` 上限。因此 audit、candidate 文件与 strength roots 均
未读/未写；本页后续内容保留为运行前冻结合同。

Rapid v23 证明 actor-relative structured state 在 decision-micro 上有真人终局信号，
但独立 group 等权 macro 不能超过含先手项的 baseline，因而不能继续调 value 表示。
本轮不预测 value，而是把真人终局结果直接投影成一个低容量、可折叠到现有 policy
bias 的动作机制：赢家相对同 age/seat baseline 更常选择的 action family 增权，输家
相对 baseline 更常选择的 family 降权。

Rapid v5/v8 已关闭的是 self-play terminal return 对 search visits 的 winner/signed
distillation 以及 learned success embedding；它们更新完整 policy path。本轮 source
是互斥 group 的高分真人 action/outcome，唯一自由度是 41 个实际出现 action families
的常量 bias，并以 parent Fisher 和固定 KL trust region 求闭式方向。它不复用旧
success condition、search visit 或其 strength roots。

离线 NO-GO 立即关闭该机制；离线 GO 只允许另行预注册 bias fold/parity/fresh-root
strength，不构成 #33 Rapid seed GO。

## 冻结输入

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
- update/control/audit：`329/64/64` 个互斥 groups，分别
  `118,347 / 27,686 / 19,264` rows；
- action families 共 42 个；frozen update coverage 中 family 0..40 均至少被选
  `35` 次，payment-only family 41 在 policy corpus 中不合法、未被选择，因此固定
  delta 为 0，不进入 solve。

不重新抓取、生成 self-play、删局、补样或按胜负/局长重采样。endpoint 冻结前允许
验证 audit sidecar hash/shape/label count，但不得把 audit information state 输入
parent，不得计算 audit family mass、logit 或模型输出。

## Parent action-family sufficient statistics

每个 partition 使用全部 rows；macro sample weight 固定为
`1 / (partition_groups * rows_in_group)`，每个 group 总权重相同。另报告未加权
decision-micro view。

在固定 batch `512` 上执行 parent，必须验证 masked logits/value 与原 bundle forward
一致、value 全为冻结零。对每个 state 只保留：

- expert action 与其 action family；
- parent expert log probability；
- 41 个 active families 的合法 probability mass `p_i`；
- 每个 family 的最高合法 action logit，用于 exact argmax-family change；
- actor、age、group macro weight 与 terminal target。

不保存或输出逐 state/逐 game payload。family mass 之和必须为 1，非法 action
probability 为 0，expert action 必须合法。跨 family 的最高 action logit若在
`1e-7` 内并列则 Invalid，不能用 family ID 近似 action-ID tie-break。

## 去先手/阶段残差

只用 update macro weight 拟合 8 个 `age × absolute actor` mean return
`mu[age,actor]`。现有 game starter 恒为 engine seat 0，因此该 baseline 同时控制
age × starter relation。每行唯一 outcome residual 为：

```text
advantage_i = target_return_i - mu[age_i, actor_i]
```

不得改用 raw winner、winner-only filter、class balancing、terminal reason、game
length、decision index、value prediction、heuristic、OneStep、search visit 或逐
partition 重拟合 baseline。update 每个 age×actor residual weighted mean 必须在
`1e-12` 内为 0。

## 固定 41 维自然梯度

只在 update macro 上计算：

```text
g = sum_i w_i * advantage_i * (one_hot(expert_family_i) - p_i)
F = sum_i w_i * (diag(p_i) - p_i p_i^T)
direction = solve(F + 0.01 I, g)
direction -= dot(mean_family_mass, direction)
```

solve 固定为 float64 symmetric Cholesky；`g @ direction` 必须严格为正，全部值
finite。禁止扫描 Fisher ridge、改 family grouping、加入 state-dependent residual、
更新 encoder/trunk/policy weight 或使用 optimizer。

唯一 scale 由 update macro parent→candidate action KL 决定。对
`scale in [0,64]` 固定执行 64 次 float64 bisection，选择使
`mean KL(parent || candidate)=0.002` 的下界；最终误差必须 `<=1e-8`。若 scale 64
仍达不到 target 或方向为零则 Invalid，不换 target。candidate 每个合法 action
logit 只增加其 family 的 `scale * direction[family]`；family 41 增量为 0。

训练/求解从原 memmap 与 parent 独立运行两次，不得复用 logits、family mass、
sufficient statistics 或 factorization。两次 family delta bytes、update/control
统计、预测和所有指标必须 bit-exact。

## 离线指标

给定冻结 delta，对每行：

```text
log_prob_delta_i = log pi_candidate(expert_action_i)
                   - log pi_parent(expert_action_i)
outcome_gain_i = advantage_i * log_prob_delta_i
```

每个 view 报告 outcome gain、parent/candidate expert NLL、action accuracy、
`KL(parent||candidate)`、exact argmax-family changed fraction，以及 actor 0/1、
age 0..3、starter self/opponent 子组。control/audit residual 始终使用 update 的
`mu`。

group-macro 还先在每个 group 内按 row 等权求 mean outcome gain，再对 64 groups
等权。固定用 SplitMix64 seed `20260805` 做 10,000 次 group bootstrap，按既有
Hyndman-Fan type 7 取 95% CI；不得 bootstrap rows。

## Control GO gate

control 必须同时满足：

1. group-macro outcome gain `>=0.001`，且 95% bootstrap CI 下界 `>0`；
2. decision-micro outcome gain `>0`；
3. macro actor 0/1 outcome gain 均 `>0`；
4. macro age 2/3 outcome gain 均 `>0`；
5. candidate macro 与 micro expert NLL 相对 parent 增量均 `<=0.003`；
6. candidate macro 与 micro action accuracy 相对 parent下降均 `<=0.25pp`；
7. macro 与 micro `KL(parent||candidate) <=0.004`；
8. macro exact argmax-family changed fraction在 `[0.005,0.10]`；
9. value/non-policy state精确等于 parent，policy weight不变，只有可折叠 family
   bias 非零；
10. 两次 repetition bit-exact、finite、时限与输入合同通过。

任一失败即离线 NO-GO，`selected=null`，audit observation/model outputs 保持未读，
不写 delta 文件，不读取 strength roots。

## 一次性 audit confirmation

只有两次 control GO 且 delta bit-exact 后，才允许 repetition 1 冻结 delta 读取完整
audit observation。audit 必须同时满足：

1. group-macro outcome gain `>=0.0005`，95% bootstrap CI 下界 `>=0`；
2. micro、actor 0/1、age 2/3 outcome gain 均 `>0`；
3. macro/micro NLL 增量均 `<=0.005`；accuracy 下降均 `<=0.5pp`；
4. macro/micro KL `<=0.005`；macro argmax-family changed位于 `[0.0025,0.12]`；
5. delta/parent/value/policy-weight identity 与 control 冻结时相同。

失败为离线 NO-GO，不调整 scale、ridge、family 或门槛。

## 输出与后续边界

固定输出根：

`artifacts/ai-training/rapid-v24-human-outcome-family-natural-gradient/seed-20260805-v1/`

始终只写 private `report.json`，记录 source/runtime/image/input hashes、partition
reference、baseline、两轮 `g/F/direction/delta` hash、macro/micro/subgroup/CI、
integrity、audit 读取状态、elapsed、peak CUDA/RSS 与机械 verdict。

- `GO`：control/audit 全过；另写 42 个 canonical little-endian float32
  `family_delta.f32`，只授权另行预注册 bias fold/parity/strength；
- `NO-GO`：运行有效但 control/audit 未过；关闭本次固定 family natural-gradient
  机制；
- `INVALID`：输入/hash/schema/概率/求解/确定性/隔离/时限/atomicity 任一失败；
  只允许修复基础设施后按相同合同重跑。

第一条 parent-family progress 必须在 `60 s` 内输出，两轮加可能的一次 audit 必须在
`360 s` 内完成。本轮不创建 bundle、不修改 C++ runner、不运行任何比赛。若离线 GO，
后续 formal 暂保留全新 roots：screen `[56576,56592)`、confirmation
`[56704,56736)`、replication `[56832,56896)`；本轮严禁读取，旧 root 不得复用。
