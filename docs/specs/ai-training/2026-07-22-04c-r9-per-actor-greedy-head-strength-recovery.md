# 阶段 4C-R9：按行动玩家限额的内部 Greedy Head 强度恢复

状态：已执行，Development 未通过（2026-07-23）

## Problem Statement

R8 的 `ismcts:v6` 把内部 Greedy head 从 V5 的每个新节点收紧为每个 retained
root action 的第一个新信息集。L2 的公开 125-state P95 从约 `174 ms` 降至
`86.192638 ms`，但 Development total/seat 0/seat 1 仅为
`0.5390625/0.4921875/0.5859375`；L0-L3 均未同时满足 total `>=0.55` 和
两个 seat `>0.50`，因此 V6 在正式五轮性能门禁前停止。

V6 对每个根动作通常只引导对手的首个应对，随后根玩家的首个反应又退回
Action ID 顺序。V5 的完整内部引导证明过 L2 Development 强度，但每个决策
创建的 head 中位数为 31、P95 为 45，性能不可接受。R9 只补回每个行动玩家的
首次内部引导，不恢复无界展开。

## Fixed Policy Contract

候选升级为 `ismcts:v7`。对每个 retained root action 和每个行动玩家，最多在
其第一次到达的非根信息集创建一个 observation-closed Greedy head：

1. 以 `(root action, current player)` 记录本次 `Step()` 已消费的引导资格；
2. 第一次到达时若节点是新的，使用既有 canonical belief、Greedy 和
   DuelHeuristic 创建 head；若节点已被另一条路径创建，只复用其 action order；
3. 同一 `(root action, current player)` 的后续新节点按 Action ID 展开；
4. 每个决策的 `greedy_head_nodes` 不超过 `2 * retained root actions`，L1/L2
   最多 4，L3 最多 8；共享信息集不重复计算或重排。

belief、root proof、OneStep root guidance、Top-K、配对 sample rounds、UCT、
override margin、leaf、深度、chance stream 和 64 simulation 预算均保持 V6
不变。四档仍为 L0 no-search、L1 Top-2/32/margin 0、L2
Top-2/32/margin `1/32`、L3 Top-4/16/margin `1/16`。

canonical bytes 中 expansion 固定为
`first-information-set-per-root-action-and-player-greedy-head-v1`。四档必须有
不同的完整 SHA256 和前 64 位 policy ID；runner 级测试必须直接验证
`SHA256(canonical bytes) == contract hash` 和 policy ID，禁止手工常量互证。

## Root Domains

| Set | Roots | Rule |
| --- | --- | --- |
| Development | `[20000,20063]` | 仅 go/no-go，不进入 selector |
| Sealed V1-V6 | `[20064,20767]` | 永久拒绝，不得改作 V7 数据 |
| Tune V7 | `[20768,20831]` | 每个性能合格档一次 |
| Holdout V7 | `[20832,20895]` | 机械选中档一次 |
| Validation | `[30000,30255]` | 冻结 V7 后才可读取 |
| Test | `[40000,48191]` | 阶段 4C 禁止读取 |

校准 token 只接受 Development、Tune V7 和 Holdout V7。Holdout 通过后才能
注册唯一 final `ismcts:v7`，且 final token 只接受 Validation。

## TDD and Acceptance

沿用已确认的公开 seam：`IsmctsBot::StepVerbose`、runner policy description 和
evaluation root-domain protocol；不增加 private testing seam。

- RED：固定公开完整游戏状态的 L1/L2 只报告两个 Greedy head，无法同时证明
  两个 retained root action 下双方首次内部信息集均被引导。
- GREEN：同一状态报告确定的四个 head，head 数不超过 `2 * retained` 和非根
  expanded nodes；共享信息集夹具仍只创建一次 action order。
- 固定一个 Greedy head 不等于最小 Action ID 的 worked example、精确搜索均值、
  legal action、policy bytes/hash/ID 和重复 `StepVerbose` 输出。
- 先运行聚焦 C++、runner contract 和 Python evaluation tests，再运行两份
  字节一致的完整 4C-0B；要求 512 局、59036 个决策根、944583 个反事实对、
  两个 viewer/seat、41 类动作、W01-W16、10 个 cross-wonder、全部扩展和零反例。
- 使用 Clang 17 Release 重建并运行所有 enabled CTest。
- Development 前，以干净机器上的一个 fresh L2 125-state process 要求 P95
  `<=100 ms`、RSS `<4 GiB`、checksum 稳定且零非法/非有限值；失败则停止 V7。
- L0-L3 在 Development 上使用固定 roots、一个 worker、双座位。至少一档必须
  total `>=0.55` 且两个 seat 均 `>0.50`，否则在正式性能门禁前停止。
- 每个 Development 合格档运行五个 fresh 125-state process。要求 median P95
  `<=80 ms`、每轮 P95 `<=100 ms`、RSS `<4 GiB`、checksum 一致且零无效输出。
- 仅性能合格档运行一次 Tune V7。选择 paired score 最高者；`0.01` 内优先
  median P95 更低者，再按 policy ID 更低者。
- 选中档只运行一次 Holdout V7，要求 total `>=0.55` 且两个 seat 均 `>0.50`；
  失败即停止，不回退或重调。
- Holdout 通过后冻结一个 final V7，重跑信息、规则、生成器、Python AI、
  512/512 PHP/C++ 差分、local syntax、Node、server/browser smoke 和 stress。
- 最后对 OneStep、Greedy、冻结 50M PPO、Uniform 各运行 256-root 双座
  Validation 并独立复跑。OneStep 要求 total `>=0.55`、95% 下界 `>0.50`、
  两个 seat 均 `>0.50`；四组复跑 canonical hash 必须一致。

## Recovery Boundaries

- 不读取任何 V7 Tune root，直到 Development 和五轮性能均通过。
- 不读取 Holdout，直到 selector 机械选出唯一候选；Holdout 失败不允许 fallback。
- 不冻结 final token或读取 Validation，直到 Holdout 通过及 policy 合同固定。
- Validation 结果不得改变策略；Test roots 始终禁止读取。
- 任一门禁失败，保留 ignored artifacts、提交停止证据，并预注册新版本后再改动。

## Execution Evidence

V7 由 `d7e049e` 实现。公开 `StepVerbose` 固定状态从两个 head 变为四个；共享
对手信息集夹具只创建三个 head，证明共享 action order 不重复计算。三项聚焦
C++ 测试和 18 项 Python evaluation 测试通过，runner 级测试直接验证四档
canonical bytes、SHA256 和 64 位 ID。

机器空闲时的 L2 125-state 初筛为 P50 `31.931989 ms`、P95
`87.949273 ms`、max `164.975750 ms`、peak RSS `69312512 B`、checksum
`7519eb1fb94f21db`，非法动作和非有限值均为零，满足 Development 前门槛。

两次完整 4C-0B 用时 `782.54 s`、`782.61 s`，canonical JSON 逐字节相同，
SHA256 均为
`c9002a41e8f1ceedec9e9837b97eaf073d189aecf48845b981e7495630890fac`。
每份覆盖 512 局、59036 个决策根、944583 个反事实对、两个 viewer/seat、
41 类动作、W01-W16、10 个 cross-wonder contract、全部扩展流程且零反例。

Clang 17 Release 重建成功；全量 CTest 的 31/31 个 enabled 测试通过，总计
`2688.28 s`，其中 `duel_mccfr_subgame_test` 为 `2297.27 s`；283 个上游
OpenSpiel 测试按配置保持 `Disabled`。runner SHA256 为
`4283bd54916be9a0629e992319d4dfd4ce0e43f4f8d2ad6796410badbc7ec874`，
配置后的 `pyspiel` 导入成功。

L0-L3 随后在 Development `[20000,20063]` 上以单 worker、每 root 双座对战
`one_step:v1`，每档完成 64 对、128 局：

| Profile | Policy contract SHA256 | W/D/L | Total | Seat 0 | Seat 1 | Terminal C/M/S/P/D | Wall time | Canonical result SHA256 |
| --- | --- | --- | ---: | ---: | ---: | --- | ---: | --- |
| L0 | `9d6829c78bc6e218be3befa890d8547b0dec62e52d789e94804ba78e7ff9ed05` | 63/2/63 | 0.5000000 | 0.5078125 | 0.4921875 | 83/10/24/9/2 | 295.13 s | `2cb5b90970414b53b7364d63d065c405935bae1df3b03294ad9e72a614bcc0cb` |
| L1 | `a45ab5bde35c5065b73e60a83a2141c87066af9dcfe4f895efec12500c74387c` | 65/0/63 | 0.5078125 | 0.4843750 | 0.5312500 | 81/9/30/8/0 | 406.46 s | `fb3a242425214577b10a281a6d8735d464483894c78bd3c210567e942dac6a35` |
| L2 | `6506c32ccafa63f1f85a353ece23c41f7425260cec3af6e8767e77f8e22e7d69` | 68/0/60 | 0.5312500 | 0.4843750 | 0.5781250 | 86/11/27/4/0 | 375.73 s | `7a8847cc4b69c26806e4115a2651a1529cc6ef339f1231f625706eebbc165c64` |
| L3 | `c489c6128d0322781c07b720d9aebe490e5c598332d11af2302c89bfaa82448b` | 63/1/64 | 0.4960938 | 0.4687500 | 0.5234375 | 86/9/27/5/1 | 369.52 s | `c18539df2973577a4fe91a24fffe37322ba41e1d8b6afdfbfd3ab5b3d72a8015` |

没有档位同时满足 total `>=0.55` 且两个 seat 均 `>0.50`。R9 因而按
预注册规则在正式五轮性能门禁前停止；Tune V7 `[20768,20831]`、Holdout V7
`[20832,20895]`、Validation 和 Test roots 均未读取，`ismcts:v7` 未注册为
final policy。后续恢复必须另行预注册新版本，不得重新选择或解释 V7 结果。

## Out of Scope

- 修改 PHP/C++ 规则、奇迹效果、Pantheon/Agora 默认值或 information/belief 语义；
- 修改 Greedy、OneStep、DuelHeuristic 权重、root proof、Top-K、UCT、margin、
  simulation、深度、leaf scale 或 chance/belief stream；
- 恢复 V5 的无界 head、增加线程、放宽延迟/强度门槛或用 Validation 调参；
- 神经 prior、PPO 叶值、跨回合树、运行时配置面或新增依赖；
- 浏览器 UI、生成 action/material registry 或既有 PPO checkpoint 改动。

## Completion Evidence

最终报告必须记录实现与证据 commit、Clang/runner hash、四档 canonical bytes、
policy SHA/ID、4C-0B hash/count、Development/Tune/Holdout/Validation 的 W/D/L、
区间、双座和五类终局、五轮延迟/RSS、差分/local/stress 结果、失败及静态限制，
并提供 requirement-to-evidence checklist。原始报告保留在 ignored `artifacts/`。
