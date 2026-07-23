# 阶段 4C-R10：二选一前沿 Greedy Head 强度恢复

状态：已预注册，待执行（2026-07-23）

## Problem Statement

R9 的 `ismcts:v7` 为每个 retained root action 下双方首次内部信息集各创建一个
Greedy head，L2 性能初筛 P95 为 `87.949273 ms`，但 Development total/seat
0/seat 1 仅为 `0.53125/0.484375/0.578125`。四档均未同时满足 total
`>=0.55` 和两个 seat `>0.50`，所以 Tune V7、Holdout V7、Validation 和 Test
均未读取。

公开 125-state corpus 的临时诊断统计 3461 个展开节点，平均每决策 27.69 个；
其中 748 个只有两个合法动作，平均 5.98 个。V7 在双方首次节点之后仍按 Action
ID 展开这些低成本二选一前沿。它们只占完整 V5 action-evaluation work 的小部分，
但任意选错一个就会改变深层 tactical continuation。诊断字段和代码已删除。

## Fixed Policy Contract

候选升级为 `ismcts:v8`。保留 V7 的 primary head，并为每个
`(retained root action, current player)` 增加一个 binary reserve：

1. primary head 仍用于该 pair 第一次到达的非根信息集；
2. primary 已消费后，第一次到达的、恰有两个合法动作的非根信息集可消费
   binary reserve；若该节点已由其他路径创建，只复用既有 action order；
3. primary 本身若恰为二选一节点，不同时消费 binary reserve，保证 reserve 用于
   一个后续深层二选一前沿；
4. 同一 pair 后续节点按 Action ID 展开，不恢复 V5 的无界 head；
5. 每个决策的 primary 与 binary head 各不超过 `2 * retained actions`，总
   `greedy_head_nodes` 不超过 `4 * retained actions`；L1/L2 最多 8，L3 最多
   16，且总数不超过展开的非根节点。

新增 canonical verbose 字段 `binary_greedy_head_nodes`，只计实际创建的 binary
head。canonical expansion 固定为
`first-per-player-plus-binary-frontier-greedy-head-v1`。四档必须具有真实 canonical
bytes SHA256 及其前 64 位 policy ID，runner 级测试直接重算并校验。

belief、root proof、OneStep guidance、Top-K、paired rounds、UCT、override
margin、leaf、depth、chance/belief stream 和 64 simulation 预算全部保持 V7
不变。四档仍为 L0 no-search、L1 Top-2/32/margin 0、L2
Top-2/32/margin `1/32`、L3 Top-4/16/margin `1/16`。

## Root Domains

| Set | Roots | Rule |
| --- | --- | --- |
| Development | `[20000,20063]` | 仅 go/no-go，不进入 selector |
| Sealed V1-V7 | `[20064,20895]` | 永久拒绝，不得改作 V8 数据 |
| Tune V8 | `[20896,20959]` | 每个性能合格档一次 |
| Holdout V8 | `[20960,21023]` | 机械选中档一次 |
| Validation | `[30000,30255]` | 冻结 V8 后才可读取 |
| Test | `[40000,48191]` | 阶段 4C 禁止读取 |

校准 token 只接受 Development、Tune V8、Holdout V8。Holdout 通过后才能注册
唯一 final `ismcts:v8`，且 final token 只接受 Validation。

## TDD and Acceptance

沿用公开 `IsmctsBot::StepVerbose`、runner policy description 和 root-domain
protocol seam，不增加 private testing seam。

- RED：固定完整游戏状态只有 primary heads，
  `binary_greedy_head_nodes` 不存在且 total heads 不超过 `2 * retained`。
- GREEN：同一状态至少创建一个 binary head，total heads 大于
  `2 * retained` 且不超过 `4 * retained`；binary 与 total 计数确定、合法并可
  重复，shared-node 夹具不重复计算或重排行为。
- 冻结一个 binary head 不等于最小 Action ID 的 worked example、精确搜索均值、
  canonical bytes/hash/ID、新旧域拒绝和 final-token 隔离。
- 聚焦 C++、runner contract、Python evaluation 全绿后，L2 在干净机器跑一个
  fresh 125-state 初筛；要求 P95 `<=100 ms`、RSS `<4 GiB`、zero invalid。
- 初筛通过后，完整 4C-0B 串行跑两次并逐字节一致：512 局、59036 决策根、
  944583 反事实对、双 viewer/seat、41 动作族、W01-W16、10 cross-wonder、
  全部扩展流程和零反例；再跑 Clang 17 Release 全量 enabled CTest。
- L0-L3 在 Development 固定 64 roots、一个 worker、双座运行。至少一档 total
  `>=0.55` 且两个 seat `>0.50`，否则在正式性能前停止。
- 每个 Development 合格档运行五个 fresh 125-state process，要求 median P95
  `<=80 ms`、每轮 P95 `<=100 ms`、RSS `<4 GiB`、checksum 一致、zero invalid。
- 仅性能合格档运行一次 Tune V8；最高 paired score 获选，`0.01` 内按较低
  median P95、再按较低 policy ID 决胜。
- 唯一选中档只运行一次 Holdout V8，要求 total `>=0.55` 且两个 seat
  `>0.50`；失败不回退、不调参。
- Holdout 通过后冻结唯一 V8，重跑信息、规则、生成器、Python AI、512/512
  PHP/C++ 差分、local syntax、Node、server/browser smoke 和 stress。
- 最后对 OneStep、Greedy、冻结 50M PPO、Uniform 各运行 256-root 双座
  Validation 并独立复跑。OneStep 要求 total `>=0.55`、95% 下界 `>0.50`、
  双座 `>0.50`；四组 rerun canonical hash 必须一致。

## Recovery Boundaries

- Development 与五轮性能通过前不读取 Tune；selector 前不读取 Holdout；
  Holdout 与完整门禁通过前不冻结 final 或读取 Validation。
- 任一门禁失败即保留 ignored artifacts、提交停止证据并预注册下一版本；不得
  fallback、改阈值、复用旧 calibration roots 或从 Validation 调参。
- Test roots 始终禁止读取，Validation 结果不得改变策略。

## Out of Scope

- PHP/C++ 规则、奇迹、Pantheon/Agora、information/belief 语义；
- Greedy、OneStep、DuelHeuristic、root proof、Top-K、UCT、margin、simulation、
  depth、leaf scale 或随机 stream；
- 三个以上合法动作节点的额外 reserve、V5 无界 head、线程扩张、新依赖；
- 神经 prior、PPO leaf、跨回合树、运行时调参面、浏览器 UI 或生成 registry。

## Completion Evidence

最终报告必须记录实现/证据 commit、Clang/runner hash、policy bytes/SHA/ID、
4C-0B hash/count、Development/Tune/Holdout/Validation W/D/L、区间、双座、五类
终局、五轮 latency/RSS、差分/local/stress、失败与静态限制，并提供完整
requirement-to-evidence checklist。原始报告只保留在 ignored `artifacts/`。
