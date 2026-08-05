# Rapid v40：actor-stratified 末段 full-OneStep 资格

状态：**CLOSED / DEVELOPMENT NO-GO**。clean source `17e8ca6` 上的正式双跑在
`340.391 s` 内完成，首 root `12.623 s`，reproducible/integrity/时限全部通过；但只有
`2/12` roots 对 OneStep action 有严格正 improvement，actor 0 mean 为 `0`、median 为
`0`，因此有效 `NO-GO`。正式证据见
[v40 报告](../../reports/ai-training/2026-08-05-rapid-v40-actor-stratified-late-full-onestep-no-go.md)。

本票关闭 second-last branching 上的 actor-stratified full-OneStep improvement operator；
不得按失败 root、actor、generation、action count、Q range 或 tie 事后过滤挽救。

## 独立边界

Rapid v39 从 pair metadata 直接按 digest 取每个 partition×generation 的一个末段 root，
在 `6.78 s` outcome-free 重建后发现 actor `0/1=7/5`。预注册要求 `6/6` 且禁止同票换
root，所以 v39 已在 C++ runner、OneStep、terminal/Q 前 INVALID。

v40 使用一个事前定义、与胜负/动作/teacher 无关的 actor-stratified selector。root actor
来自 policy-only shard 的 `actor[row_start + second_last_branching_decision]`，并必须由 raw
prefix 的 current player 逐项重放证明。actor 只用于满足固定分层，不读取 terminal、
winner、return、chosen root target、visits 或任何 v34–v39 effect payload。

## 冻结输入与 selector

输入、hash 和隔离继承
[v39 规格](2026-08-05-rapid-v39-late-full-onestep-improvement.md)：既有 g1–g4
self-play、Rapid v15 pair split、policy-only fields 和 `one_step:v1`。仍不得 map/hash/open
`terminal_return` 或 map `visit_counts`；禁止 BGA/recovery heldout、新 self-play、旧/新
strength、Selection `[60000,60511]`、Validation `[60512,61535]`、Test
`[40000,48191]`、replay refetch 或服务修改。

partition index 固定 `update=0, control=1, audit=2`。每个 cell 的目标 actor：

```text
target_actor(partition, generation) = (partition_index + generation) mod 2
```

所以 update g1–g4 为 `1/0/1/0`，control 为 `0/1/0/1`，audit 为 `1/0/1/0`，总计
严格 `6/6`。每个 cell 排除 v38 与 v39 共 24 个公开 root identities，再只在 actor 等于
目标的 candidates 中计算：

```text
SHA256("rapid-v40-actor-stratified-late-full-onestep-v1:"
       + partition + ":" + generation + ":" + target_actor + ":" + pair_index)
```

按 digest、pair index 取最小项。该算法在任何 OneStep/terminal 输出前冻结为：

- update g1/g2/g3/g4：`10 / 108 / 99 / 25`；
- control g1/g2/g3/g4：`34 / 101 / 122 / 74`；
- audit g1/g2/g3/g4：`18 / 44 / 87 / 80`；
- 含 target actor 的 identity semantic SHA256：
  `9acdd3027041869a2fb03f3ad9ef78436ecc09311a53615235df60c0744e8001`。

outcome-free pre-registration replay 已确认 selected actor 精确 `6/6`、12 roots 均有至少
两个 branching decisions、每 root 恰好 16 个唯一 compatible worlds；该 replay 没有
调用 OneStep 或产生 terminal/Q。正式双跑仍必须从 raw prefix 和空 state 独立重证，
不能复用本次 serializations。

## 冻结 teacher 与 runner

逐 bit 继承 v39：每 root 取倒数第二个 branching decision；16 个 midpoint belief
worlds；在未改变 root 上对 16 worlds 调用 OneStep 并要求 action/verbose trace 信息集
不变；随后强制每个合法动作，双方 full `one_step:v1` 到真实 terminal。Q、best action
和 improvement 定义不变。

复用已经通过 Clang 17 build/CTest 的只读 C++ seam：

```text
rapid-v39-late-full-onestep-terminal-rollout
rapid-v39-late-full-onestep-terminal-rollout-input-v1
rapid-v39-late-full-onestep-terminal-rollout-output-v1
rapid-v39-late-full-onestep-chance-v1
```

复用不等于读取 v39 effect：v39 从未启动该 runner。v40 使用全新 root identities，
chance word 仍排除 root action、按 world 使用 common random number；20 worker-local bots，
不加载 TorchScript/CUDA/RPC/网络。

## 双跑、时限与机械 GO 门

- repetition 1 首 root 完整 terminal payload `<60 s`；
- 12-root 双 repetition 总计 `<600 s`；
- 首 root 与后续每个 root 都单独使用一个 20-thread runner process，不嵌套并发；
- 两次分别重放 raw prefix、重建 16 worlds、创建新 bots/空 statistics；排除 timing/RSS
  后 root/world/action、root OneStep、terminal/reason、Q/best/improvement 和 trace 逐 bit
  相同；
- output：
  `artifacts/ai-training/rapid-v40-actor-stratified-late-full-onestep/qualification-v1/report.json`；
  report `0600`，scratch `0700` 且退出清除，不保存 serialized state、verbose trace、
  source root action/visits/outcome、模型、方向、bundle 或 candidate。

身份、隔离、信息边界、完整 lattice、复现和时限全过后，效果门与 v39 完全相同：

1. 至少 `8/12` roots 的 Q range `>=1/16`；
2. 至少 `7/12` improvement `>0`，至少 `4/12 >=2/16`；
3. mean improvement `>=1/16`，median严格 `>0`；
4. actor 0/1 mean improvement各严格 `>0`；
5. 四代各至少一个 positive root；
6. best action 与 root OneStep action至少 `4/12` 不同；
7. 每 root improvement 非负，全部 Q finite/`[-1,1]`，双跑 semantic exact。

效果门失败为 **NO-GO**；输入、actor、build、信息、runner、时限、完整性或复现失败为
**INVALID**。不得换 root、world、chance、动作、阈值或按结果过滤。

## 唯一出口

资格 GO 只授权新的 fresh current-parent late-target extraction + information-state policy
correction + offline audit + bundle/parity/performance + fresh-root 双座位 strength 票。后续再
GO 才构成 #33 Rapid Seed，进入两个 12 小时 seed。NO-GO 关闭 actor-stratified
second-last/full-OneStep operator；INVALID 只修实现、不改本合同。
