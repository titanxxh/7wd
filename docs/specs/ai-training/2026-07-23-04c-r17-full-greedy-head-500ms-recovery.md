# 阶段 4C-R17：500ms 下恢复完整 Greedy Head

状态：已预注册，待执行（2026-07-23）

## Problem Statement

R16 已将内部 belief/chance 采样与 policy ID 解耦，但 L0-L3 在 Development
`[20000,20063]` 上的 total 仅为
`0.50000000/0.48437500/0.48828125/0.42578125`，没有档位同时达到 total
`>=0.55` 且两个 seat 均 `>0.50`。R16 未读取 Tune、Holdout、Validation 或
Test。

历史 V5 的独立变化是为每个新内部信息集计算 observation-closed Greedy head。
其 L2 在相同 Development 上达到 total `0.578125`、seat 0 `0.546875`、seat 1
`0.609375`，但五轮 median/max P95 `174.207575/181.625895 ms` 超过当时
`80/100 ms` 门槛，因而未读取 Tune。用户现已将单动作 P95 门槛放宽为
`500 ms`，所以优先恢复这项已有强度证据的语义，不新增搜索算法。

## Fixed Policy Contract

候选升级为 `ismcts:v13`。每个首次插入搜索树的非根 information-state node
都使用现有 one-world、无 opponent-threat 的 Greedy selector 排列 expansion
head。评分继续使用确定性的 parallel indexed aggregation；共享 node 只评分一次。
多动作根满足 `greedy_head_nodes == expanded_nodes - 1`，且不超过实际
simulations；单动作根两者均为零。

恢复 V5 的固定矩阵，并继续使用 R16 的
`kIsmctsScheduleId = 0x5343484544554c31`：

| Profile | Top-K | Rounds/action | Max simulations | Max choice depth | Override margin |
| --- | ---: | ---: | ---: | ---: | ---: |
| L0 | 1 | 0 | 0 | 8 | 0 |
| L1 | 2 | 32 | 64 | 8 | 0 |
| L2 | 2 | 32 | 64 | 8 | `1/32` |
| L3 | 4 | 16 | 64 | 8 | `1/16` |

proof transitions/root action 固定为 256。canonical bytes 记录
`expansion=all-new-information-set-greedy-head-v1`，其余规则、belief、
DuelHeuristic、OneStep、Greedy、根证明、根 guidance、动作排序、paired schedule、
UCT、叶值、chance stream 和信息边界不变。不增加依赖、运行时参数或跨决策缓存。

## Root Domains

| Set | Roots | Rule |
| --- | --- | --- |
| Development | `[20000,20063]` | 只作 V13 go/no-go，固定双座位 |
| Sealed V1-R16 | `[20064,21791]` | 永久拒绝 |
| Tune V13 R17 | `[21792,21855]` | 合格档各一次 |
| Holdout V13 R17 | `[21856,21919]` | selector 选中档一次 |
| Validation | `[30000,30255]` | final V13 冻结后才可读取 |
| Test | `[40000,48191]` | 阶段 4C 禁止读取 |

校准 token 只接受 Development、Tune V13 R17 和 Holdout V13 R17。Holdout 通过后
才能注册唯一 final `ismcts:v13`；final token 只接受 Validation。

## TDD and Acceptance Order

1. RED：公开 `StepVerbose` fixture 锁定每个新非根 node 都有 Greedy head、四档
   矩阵、V13 canonical bytes/SHA/ID 和新根域；V12 的有界 head 实现失败。
2. GREEN：聚焦 bot、protocol、runner contract 和 18 项 Python evaluation
   测试全绿；即时胜负、阻断、trap、非法动作和固定 schedule 测试不变。
3. 空闲机器上为 L1-L3 各跑一个 preliminary 125-state process；要求 P95
   `<=500 ms`、RSS `<4 GiB`、checksum 合法且 invalid 为零。
4. surviving profiles 与 L0 在 Development 使用固定 roots、单 worker、双座位
   对战 `one_step:v1`。至少一档必须 total `>=0.55` 且两个 seat 均 `>0.50`。
5. 每个 Development 合格档运行五个 fresh 125-state process；median P95 和任一
   P95 均须 `<=500 ms`，RSS `<4 GiB`、checksum 五轮一致且 invalid 为零。
6. 串行运行两次完整 4C-0B，要求 canonical JSON 逐字节一致、512 局、59,036
   roots、944,583 counterfactual pairs、41 类动作、W01-W16、10 个
   cross-wonder contract、全部扩展流程且零反例；随后运行全部 enabled CTest。
7. 仅全部门禁合格档在 Tune V13 R17 各运行一次。最高 paired score 获选；
   `0.01` 内依次选择 median P95 更低、policy ID 更小者。
8. 唯一选中档在 Holdout V13 R17 运行一次；要求 total `>=0.55` 且两个 seat
   均 `>0.50`。失败时停止，不回退、不调参、不读取 Validation。
9. Holdout 通过后冻结 final V13，重跑信息、规则、生成器、Python AI、512/512
   PHP/C++ 差分、local syntax、Node、server/browser smoke 和 stress。
10. 对 OneStep、Greedy、冻结 50M PPO、Uniform 各运行 256-root 双座 Validation
    并独立复跑。OneStep 要求 total `>=0.55`、95% 下界 `>0.50`、双座
    `>0.50`；四组 rerun canonical hash 必须一致。

所有重 CPU 命令固定 `taskset -c 0-23`，构建最多 24 路。性能证据只在其他重 CPU
任务空闲时采集。所有场景固定 seed，base + Pantheon + Agora 始终启用。

## Recovery Boundaries

- preliminary 和 Development 通过前不运行昂贵门禁；五轮性能、两次 4C-0B 与
  全量 CTest 通过前不读取 Tune；selector 前不读取 Holdout。
- Holdout 与完整最终门禁通过前不注册 final 或读取 Validation；Validation 结果
  不得改变策略；Test roots 始终禁止读取。
- 任一门禁失败即保留 ignored artifacts、提交停止证据并预注册下一恢复；不得
  放宽门槛、选择 schedule seed、复用旧 calibration roots 或分析失败 Holdout
  单局记录。

## Completion Evidence

最终报告必须记录实现和证据 commit、Clang/runner hash、固定 schedule ID、四档
policy bytes/SHA/ID、Development/Tune/Holdout/Validation W/D/L、区间、双座、
五类终局、latency/RSS、4C-0B hash/count、差分/local/stress、失败与静态限制，
并提供 requirement-to-evidence checklist。原始报告只保留在 ignored artifacts。
