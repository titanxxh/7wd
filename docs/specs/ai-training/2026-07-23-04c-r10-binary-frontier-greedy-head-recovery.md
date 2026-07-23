# 阶段 4C-R10：二选一前沿 Greedy Head 强度恢复

状态：已执行，Development 未通过（2026-07-23）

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

## Execution Evidence

V8 由 `a1582df` 实现。公开 `StepVerbose` 固定状态实际创建 binary head，且
total heads 大于 `2 * retained`、不超过 `4 * retained`；聚焦 C++、runner
contract 和 18 项 Python evaluation 测试通过。四档 canonical bytes 的 SHA256
与其前 64 位 policy ID 均由 runner 级测试直接重算验证。

机器空闲时的 L2 125-state 初筛为 P50 `34.295140 ms`、P95
`92.501192 ms`、max `180.737946 ms`、peak RSS `577724416 B`、checksum
`138d2631e56c0312`，非法动作和非有限值均为零，满足 Development 前门槛。

两次完整 4C-0B 用时 `781.92 s`、`784.40 s`，canonical JSON 逐字节相同，
SHA256 均为
`b6ba58a3e9883d02299cfe9acfc812f217ed82e4490708060541b99fcabff864`。
每份覆盖 512 局、59036 个决策根、944583 个反事实对、两个 viewer/seat、
41 类动作、W01-W16、10 个 cross-wonder contract、全部扩展流程且零反例。

Clang 17 Release 重建成功；全量 CTest 的 31/31 个 enabled 测试通过，总计
`2436.68 s`，其中 `duel_mccfr_subgame_test` 为 `2436.67 s`；283 个上游
OpenSpiel 测试按配置保持 `Disabled`。runner SHA256 为
`f599c37fb95184281dc93b9cbd5837f2140481352eb67f2d44b3bf79233fbe27`，配置后的
`pyspiel` 导入成功。

L0-L3 随后在 Development `[20000,20063]` 上以每档一个 worker、每 root
双座对战 `one_step:v1`，每档完成 64 对、128 局：

| Profile | Policy contract SHA256 | W/D/L | Total | Seat 0 | Seat 1 | Terminal C/M/S/P/D | Wall time | Canonical result SHA256 |
| --- | --- | --- | ---: | ---: | ---: | --- | ---: | --- |
| L0 | `5123ad94127c8b3e91a42e2d241a1b4cc088ed8c5f5beba7eeeb7c6018625743` | 63/2/63 | 0.5000000 | 0.5078125 | 0.4921875 | 83/10/24/9/2 | 337.03 s | `67a9cec14b96c25df3c0d1fc3a5e2d65478ad27b2eb01d6cddc917fca4502829` |
| L1 | `96eac869d2d148cefc53f3689c8bdeb29a1cb1a8a2ae926d7ff5889bd65c9a57` | 70/0/58 | 0.5468750 | 0.6250000 | 0.4687500 | 77/16/25/10/0 | 451.82 s | `b6ef0a0181891df7807b81b5bcf0fe5f771ca282017a6264e9f2b29d352ba932` |
| L2 | `1f67d218bcf4ca57a06982ce0227e39b349468f9165a72030b288a684735d873` | 69/0/59 | 0.5390625 | 0.5312500 | 0.5468750 | 91/10/23/4/0 | 429.78 s | `d444e155df00c15c859070e9d274a17e2371b1d8bf9d6d165f7b30258caec644` |
| L3 | `2f014d30614424699022124a34eb72cfbf8e34c62e51ab4dbf3c794cca928436` | 65/1/62 | 0.5117188 | 0.4843750 | 0.5390625 | 84/11/28/4/1 | 424.88 s | `586c995d03c78619c42b8405594717157c9341747c6fe77c87433d5db56fab98` |

没有档位同时满足 total `>=0.55` 且两个 seat 均 `>0.50`。R10 因而按
预注册规则在正式五轮性能门禁前停止；Tune V8 `[20896,20959]`、Holdout V8
`[20960,21023]`、Validation 和 Test roots 均未读取，`ismcts:v8` 未注册为
final policy。后续恢复必须另行预注册新版本，不得重新选择或解释 V8 结果。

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
