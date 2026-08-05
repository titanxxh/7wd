# Rapid v41：workload-capped 倒数第三分支 full-OneStep 资格

状态：**CLOSED / DEVELOPMENT NO-GO**。clean source `19ce067` 上的正式双跑在
`51.600 s` 内完成，首 root `8.637 s`，reproducible/integrity/时限全部通过；但
`0/12` roots 对 OneStep action 有严格正 improvement，两个 actor mean 与四代 positive
count 全为 `0`，因此有效 `NO-GO`。正式证据见
[v41 报告](../../reports/ai-training/2026-08-05-rapid-v41-third-last-full-onestep-no-go.md)。

本票关闭 workload-capped third-last/full-OneStep operator；不得按失败 root、actor、
generation、action count、Q range 或 tie 事后过滤挽救。

## 假设与相对 v40 的独立性

Rapid v40 在倒数第二个 branching decision 上完成 12-root、16-world、全动作
full-OneStep terminal 双跑，但 OneStep 在 `10/12` roots 已是自身 continuation 的 fixed
point，两个严格正 improvement 又都属于 actor 1。v41 只检验一个新假设：把同一
policy-improvement operator 前移到**倒数第三个 branching decision**，是否能在仍可快速
穷举的边界上产生跨 actor、跨 generation 的非短视改进。

v40 的 Q、best action、improvement、terminal reason、逐 root runtime 或两个 positive
root 不得成为 v41 selector、target、过滤条件或 gate 输入。v41 使用全新 root identities，
并排除 v38、v39、v40 的全部 36 个公开 roots。

## 冻结输入与禁止输入

输入、hash、16 个 midpoint belief quantiles、信息集边界和 `one_step:v1` 身份继承
[v39 规格](2026-08-05-rapid-v39-late-full-onestep-improvement.md)：

- Rapid v6 g1–g4 既有 self-play policy-only shard；
- Rapid v15 pair split 的 `update/control/audit × g1..g4`；
- 只 map `information_state`、`actor`、`visit_offsets`、`visit_actions`；
- raw game 只按冻结 prefix 重放到选定 decision；选定 root 前的 chosen action 只用于重放；
- 不 map/hash/open `terminal_return`，不 map `visit_counts`，不读取 source outcome、winner、
  root target 或任何 v34–v40 effect payload。

禁止 BGA/recovery heldout、新 self-play、旧/新 strength payload、Selection
`[60000,60511]`、Validation `[60512,61535]`、Test `[40000,48191]`、replay refetch、
网络访问或服务修改。

## Outcome-free workload selector

合同与 selector domain 均为：

```text
rapid-v41-third-last-full-onestep-v1
```

partition index 固定 `update=0, control=1, audit=2`，目标 actor 继承 v40：

```text
target_actor(partition, generation) = (partition_index + generation) mod 2
```

对每个未排除的 pair descriptor，只从 policy-only offsets/actor 计算：

```text
branching = [decision where legal_action_count > 1]
selected_decision = branching[-3]
remaining_source_decisions = total_decisions - selected_decision - 1
workload_proxy = legal_action_count * remaining_source_decisions
```

少于三个 branching decisions、actor 不等于 cell 目标或 `workload_proxy > 20` 的 descriptor
不合格。每个 cell 在合格项中按下式的 digest、pair index 取最小项：

```text
SHA256("rapid-v41-third-last-full-onestep-v1:"
       + partition + ":" + generation + ":" + target_actor + ":" + pair_index)
```

`workload_proxy` 只保证快速执行，不使用 action identity、chosen action、visits、teacher、
terminal 或 outcome。outcome-free replay 得到的合格候选数为：

| partition | g1 | g2 | g3 | g4 |
|---|---:|---:|---:|---:|
| update | 29 | 35 | 22 | 26 |
| control | 6 | 9 | 9 | 8 |
| audit | 7 | 8 | 8 | 11 |

冻结的 canonical cell-order roots 为：

| partition | generation | pair | actor | decision | actions | remaining | proxy |
|---|---:|---:|---:|---:|---:|---:|---:|
| update | 1 | 31 | 1 | 104 | 9 | 2 | 18 |
| update | 2 | 1 | 0 | 128 | 3 | 3 | 9 |
| update | 3 | 2 | 1 | 119 | 5 | 2 | 10 |
| update | 4 | 106 | 0 | 146 | 5 | 2 | 10 |
| control | 1 | 87 | 0 | 130 | 6 | 2 | 12 |
| control | 2 | 72 | 1 | 123 | 7 | 2 | 14 |
| control | 3 | 7 | 0 | 121 | 2 | 3 | 6 |
| control | 4 | 64 | 1 | 129 | 2 | 2 | 4 |
| audit | 1 | 57 | 1 | 130 | 9 | 2 | 18 |
| audit | 2 | 39 | 0 | 118 | 2 | 2 | 4 |
| audit | 3 | 27 | 1 | 126 | 8 | 2 | 16 |
| audit | 4 | 124 | 0 | 123 | 4 | 2 | 8 |

身份字段为 partition、generation、pair index、target actor、decision index、
`branching_offset=-3`、legal action count、remaining source decisions 和 workload proxy；
其 semantic SHA256 为：

```text
b0f3b27aee5c345d6083388fa23d530948a1b95b49efd32fb3c30f8321a55da5
```

预注册 replay 只重放 raw prefix 和构造 belief support，已确认 actor `0/1=6/6`、12/12
roots 各有 16 个唯一 compatible worlds；没有调用 OneStep 或继续到 terminal。正式运行
必须从空 state 重建，不得复用本次 serialization。

## 执行顺序与快速反馈

gate/report 的 canonical 顺序仍为上表 cell order。runner 执行顺序固定按：

```text
(workload_proxy, legal_action_count, partition_index, generation, pair_index)
```

因此依次为 `control-g4/p64`、`audit-g2/p39`、`control-g3/p7`、
`audit-g4/p124`、`update-g2/p1`、`update-g3/p2`、`update-g4/p106`、
`control-g1/p87`、`control-g2/p72`、`audit-g3/p27`、`update-g1/p31`、
`audit-g1/p57`。每 repetition 共 992 条 action×world trajectories，proxy 总和 129。

- repetition 1 第一个完整 root payload 必须 `<60 s`；
- 12-root 双 repetition 总计必须 `<600 s`；
- 每 root 单独启动一个 20-thread runner process，不嵌套 root 并行；
- 任一时限失败为 `INVALID`，不得把 partial effect 当作结果。

## Teacher、runner 与完整性

每 root 的 16 worlds、root OneStep 信息集不变检查、强制每个合法 root action、双方
full `one_step:v1` 到真实 terminal、common-random-number chance、Q/best/improvement
定义，逐 bit 继承 v39/v40。复用只读 C++ seam：

```text
rapid-v39-late-full-onestep-terminal-rollout
rapid-v39-late-full-onestep-terminal-rollout-input-v1
rapid-v39-late-full-onestep-terminal-rollout-output-v1
rapid-v39-late-full-onestep-chance-v1
```

runner 不加载 TorchScript、CUDA、RPC 或网络。两次 repetition 必须分别重放 prefix、
重建 worlds、创建 bots/空 statistics；排除 timing/RSS 后 root/world/action、root
OneStep action/trace、terminal return/reason、Q/best/improvement 和 aggregate trace 逐字段
一致。12 roots 必须保持 actor `6/6`、worlds `192`、trajectories `992`，所有输入身份、
信息边界、round-trip、chance、合法动作、runner/hash/隔离检查均通过。

## 机械效果门

只有身份、隔离、完整性、复现和时限全部通过后才计算，阈值逐项继承 v40：

1. 至少 `8/12` roots 的 Q range `>=1/16`；
2. 至少 `7/12` improvement `>0`，至少 `4/12 >=2/16`；
3. mean improvement `>=1/16`，median 严格 `>0`；
4. actor 0/1 mean improvement各严格 `>0`；
5. 四代各至少一个 positive root；
6. best action 与 root OneStep action至少 `4/12` 不同；
7. 每 root improvement 非负，所有 Q finite 且在 `[-1,1]`。

效果门失败为 **NO-GO**；输入、actor、selector、build、信息、runner、时限、完整性或
复现失败为 **INVALID**。不得换 root/world/chance、改变 cap/执行顺序/阈值、只保留正
root、按 actor/generation/action count/Q range 过滤或追加 repetition。

## 输出与唯一出口

唯一输出：

```text
artifacts/ai-training/rapid-v41-third-last-full-onestep/qualification-v1/report.json
```

report mode `0600`，parent/scratch `0700`，退出清除 scratch；不保存 serialized state、
verbose trace、source root action/visits/outcome、模型、方向、bundle 或 candidate。

资格 GO 只授权新票：在全新 current-parent roots 上提取相同 third-last improvement，训练
information-state policy correction，并依次通过 offline audit、bundle/parity/performance 和
fresh-root 双座位 strength。该后续再次 GO 才构成 #33 Rapid Seed，进入两个 12 小时
seed。NO-GO 关闭 workload-capped third-last/full-OneStep operator；INVALID 只修实现，
不改变本合同。
