# 阶段 4C-R11：并行三选一前沿强度恢复

状态：已停止，性能门禁未通过（2026-07-23）

## Problem Statement

R10 的 `ismcts:v8` 以 primary 与 binary reserve 将 L2 初筛 P95 控制在
`92.501192 ms`，但 Development total/seat 0/seat 1 为
`0.5390625/0.53125/0.546875`，距离 total 门槛还差两个胜局等价。四档均未同时
满足 total `>=0.55` 和两个 seat `>0.50`，因此 Tune V8、Holdout V8、
Validation 和 Test 均未读取。

只增加 head 会危及正式 median P95 `<=80 ms`。公开 125-state 诊断证明，将
既有 Greedy head 的合法动作评分并行化时 checksum 保持
`138d2631e56c0312`，P95 从 `92.501192 ms` 降至 `82.840771 ms`；让调用线程承担
一个 worker 后为 `80.903472 ms`。continuation head 与 unordered tree 没有稳定
收益，相关临时代码已删除。

## Fixed Policy Contract

候选升级为 `ismcts:v9`。保留 V8 的 primary 与 binary reserve，并为每个
`(retained root action, current player)` 增加一个 ternary reserve：

1. primary 仍用于该 pair 第一次到达的非根信息集；
2. primary 已消费后，第一次恰有两个合法动作的节点可消费 binary reserve；
3. primary 已消费后，第一次恰有三个合法动作的节点可消费 ternary reserve；
4. primary 本身为二选一或三选一时不消费对应 reserve；shared node 消费资格但
   只复用既有 action order；
5. 其余节点继续按 Action ID 展开，不恢复 V5 的无界 head。

每个 pair 最多 primary、binary、ternary 各一个 head。每次决策各类 head 均不
超过 `2 * retained actions`，总 `greedy_head_nodes` 不超过
`6 * retained actions` 或展开的非根节点；L1/L2 最多 12，L3 最多 24。

所有 head 仍调用完全相同的 canonical one-world Greedy rollout。只把候选动作
评分按索引并行执行：每个 worker 显式继承 `belief_world_limit=1`、
`evaluate_opponent_threats=false`，worker 内禁止嵌套并行；调用线程承担一个任务，
其余最多创建 `task_count - 1` 个线程。结果仍按原索引聚合和 Action ID 决胜，线程
调度不得改变 head、搜索均值或最终动作。

新增 verbose 字段 `ternary_greedy_head_nodes`。canonical expansion 固定为
`first-per-player-plus-binary-and-ternary-frontier-greedy-head-v1`。四档必须使用
真实 canonical bytes SHA256 及其前 64 位 policy ID，runner 级测试直接重算。

belief、root proof、OneStep guidance、Top-K、paired rounds、UCT、margin、leaf、
depth、chance/belief stream、64 simulation 预算和 L0-L3 参数全部保持 V8 不变。

## Root Domains

| Set | Roots | Rule |
| --- | --- | --- |
| Development | `[20000,20063]` | 仅 go/no-go，不进入 selector |
| Sealed V1-V8 | `[20064,21023]` | 永久拒绝，不得改作 V9 数据 |
| Tune V9 | `[21024,21087]` | 每个性能合格档一次 |
| Holdout V9 | `[21088,21151]` | 机械选中档一次 |
| Validation | `[30000,30255]` | 冻结 V9 后才可读取 |
| Test | `[40000,48191]` | 阶段 4C 禁止读取 |

校准 token 只接受 Development、Tune V9、Holdout V9。Holdout 通过后才能注册
唯一 final `ismcts:v9`，且 final token 只接受 Validation。

## TDD and Acceptance

沿用公开 `IsmctsBot::StepVerbose`、runner policy description 和 root-domain
protocol seam，不增加 private testing seam。

- RED：V8 没有 `ternary_greedy_head_nodes`，三选一后续节点不能取得 reserve；
  并行上下文继承与调用线程 worker 行为没有合同测试。
- GREEN：固定状态至少创建一个 ternary head，三类计数确定且满足各自与总上限；
  shared node 不重复评分，串行 worked example 的 head、精确均值和动作保持一致。
- 冻结 canonical bytes/hash/ID、新旧根域拒绝、final-token 隔离及并行异常传播。
- 聚焦 C++、runner contract、18 项 Python evaluation 全绿后，机器空闲时运行
  一个 fresh L2 125-state 初筛；要求 P95 `<=100 ms`、RSS `<4 GiB`、zero
  invalid。
- 初筛通过后，L0-L3 在 Development 固定 64 roots、每档一个 worker、双座运行；
  至少一档 total `>=0.55` 且两个 seat `>0.50`。
- 每个 Development 合格档运行五个 fresh 125-state process；要求 median P95
  `<=80 ms`、每轮 P95 `<=100 ms`、RSS `<4 GiB`、checksum 一致、zero invalid。
- 只有上述廉价 go/no-go 全部通过，才串行跑两次完整 4C-0B 并要求逐字节一致，
  再跑 Clang 17 Release 全量 enabled CTest。此顺序只延后昂贵正确性复验，不减少
  Tune 前的任何门禁。
- 仅同时通过 Development、性能、4C-0B、CTest 的档位运行一次 Tune V9；最高
  paired score 获选，`0.01` 内按较低 median P95、再按较低 policy ID 决胜。
- 唯一选中档只运行一次 Holdout V9，要求 total `>=0.55` 且两个 seat
  `>0.50`；失败不回退、不调参。
- Holdout 通过后冻结唯一 V9，重跑信息、规则、生成器、Python AI、512/512
  PHP/C++ 差分、local syntax、Node、server/browser smoke 和 stress。
- 最后对 OneStep、Greedy、冻结 50M PPO、Uniform 各运行 256-root 双座
  Validation 并独立复跑。OneStep 要求 total `>=0.55`、95% 下界 `>0.50`、
  双座 `>0.50`；四组 rerun canonical hash 必须一致。

## Execution Evidence

V9 由 `b8b3790` 实现。聚焦 C++、runner contract 和 18 项 Python evaluation
测试通过。机器空闲时的 L2 125-state 初筛为 P50 `33.342910 ms`、P95
`82.825514 ms`、max `145.408410 ms`、peak RSS `608739328 B`、checksum
`6a85516236215e64`，非法动作和非有限值均为零，满足 Development 前门槛。

L0-L3 随后在 Development `[20000,20063]` 上以每档一个 worker、每 root 双座
对战 `one_step:v1`，每档完成 64 对、128 局：

| Profile | Policy contract SHA256 | W/D/L | Total | Seat 0 | Seat 1 | Terminal C/M/S/P/D | Wall time | Canonical result SHA256 |
| --- | --- | --- | ---: | ---: | ---: | --- | ---: | --- |
| L0 | `8e697cba8b3b03d24f851aec6c3548e347eee1bd4d14fb47450c192fe3036691` | 63/2/63 | 0.5000000 | 0.5078125 | 0.4921875 | 83/10/24/9/2 | 339.92 s | `9a2cf25f9afdbdb7e249ec373b5a0648088e02f24ee213715c2b1f1fb3567aa5` |
| L1 | `56d1a42734c6438d64a418fc74905d4cfb5c0cec7f451b34214a3c31207a9182` | 73/1/54 | **0.5742188** | **0.5781250** | **0.5703125** | 79/16/27/5/1 | 449.62 s | `a3aeedfe3d83609fe9f532079b902966da07795a6ea7714ecca48834d98b2481` |
| L2 | `e23bed7c5e5ebe512aeea456410892dd432ac4c5a6877d7ae95ab46f7456ccd7` | 69/0/59 | 0.5390625 | 0.5312500 | 0.5468750 | 84/13/25/6/0 | 434.49 s | `062ec04cc97d46477322170243f6f16f88c2b87fa081b7c484d45d44a81a3841` |
| L3 | `bdd415de40e14dee35141cddbd0b801a4af8440a127feac548dc144b51804c16` | 64/1/63 | 0.5039062 | 0.4843750 | 0.5234375 | 82/12/29/4/1 | 428.42 s | `4aa0ed3520da2dd782d095cacd957ef2ba0330810db81c25b3e04a98230f07d5` |

L1 是唯一满足 total `>=0.55` 且两个 seat 均 `>0.50` 的档位。其五个 fresh
125-state process 的 P95 分别为 `80.335758`、`85.110803`、`83.601049`、
`87.962143`、`86.716562 ms`；median P95 为 `85.110803 ms`，max P95 为
`87.962143 ms`，peak RSS 为 `70483968 B`。五轮 checksum 均为
`0a420b81fa26401f`，非法动作和非有限值均为零。

L1 满足单轮 P95、RSS、checksum 和输出合法性门槛，但 median P95 超过
`80 ms`。R11 因此按预注册规则停止；未运行两次 4C-0B、全量 CTest、Tune V9、
Holdout V9、Validation 或 Test，也未注册 final policy。runner SHA256 为
`6c80f2d8ddc188f09284404f80b89508ac2bf79ccf4465b8fb744fdcd4b5d724`。

## Recovery Boundaries

- Development 与五轮性能通过前不读取 Tune；selector 前不读取 Holdout；
  Holdout 与完整门禁通过前不冻结 final 或读取 Validation。
- 任一门禁失败即保留 ignored artifacts、提交停止证据并预注册下一版本；不得
  fallback、改阈值、复用旧 calibration roots 或从 Validation 调参。
- Test roots 始终禁止读取，Validation 结果不得改变策略。

## Out of Scope

- PHP/C++ 规则、奇迹、Pantheon/Agora、information/belief 语义；
- Greedy、OneStep、DuelHeuristic 评分、root proof、Top-K、UCT、margin、
  simulation、depth、leaf scale 或随机 stream；
- 四个以上合法动作节点的额外 reserve、V5 无界 head、搜索树 key、线程池、
  神经 prior、PPO leaf、跨回合树或新增依赖；
- 浏览器 UI、生成 registry、训练 checkpoint 或 Test 数据。

## Completion Evidence

最终报告必须记录实现/证据 commit、Clang/runner hash、policy bytes/SHA/ID、
4C-0B hash/count、Development/Tune/Holdout/Validation W/D/L、区间、双座、五类
终局、五轮 latency/RSS、差分/local/stress、失败与静态限制，并提供完整
requirement-to-evidence checklist。原始报告只保留在 ignored `artifacts/`。
