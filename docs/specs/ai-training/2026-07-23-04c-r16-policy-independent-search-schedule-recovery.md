# 阶段 4C-R16：与策略版本解耦的搜索采样恢复

状态：已预注册，待执行（2026-07-23）

## Problem Statement

R15 的 L0-L3 在 Development `[20000,20063]` 上 total 分别为
`0.5000000/0.45703125/0.5078125/0.4765625`，没有档位同时达到 total
`>=0.55` 且两个 seat 均 `>0.50`。因此 R15 未读取 Tune、Holdout、Validation
或 Test。

源码审计发现 `RunIsmctsSimulation` 将完整 policy ID 传入
`IsmctsBeliefWord` 和 `IsmctsChanceWord`。任何 canonical bytes、预算或版本变化
都会改变 policy ID，并重新随机化全部 belief/chance 样本。因此 R15 的预算比较
没有共享样本前缀，无法只测量 simulation 数量。

## Fixed Policy Contract

候选升级为 `ismcts:v12`。新增固定
`kIsmctsScheduleId = 0x5343484544554c31`，四档内部搜索都只用该值生成 belief 和
planning chance word；policy ID 仍只标识策略合同，不再作为搜索 seed。正式游戏
的 chance、policy sampling 和 evaluation root schedule 不变。

| Profile | Top-K | Rounds/action | Max simulations | Max choice depth | Override margin |
| --- | ---: | ---: | ---: | ---: | ---: |
| L0 | 1 | 0 | 0 | 8 | 0 |
| L1 | 2 | 32 | 64 | 8 | 0 |
| L2 | 2 | 64 | 128 | 8 | 0 |
| L3 | 2 | 128 | 256 | 8 | 0 |

proof transitions/root action 固定为 256。L1 的 64 次 simulation 是 L2 的严格
前缀，L2 是 L3 的严格前缀；同一 sample round 的两个根动作继续共享相同 world
与 semantic chance word。

`StepVerbose` 增加 `simulation_schedule_id`。canonical bytes 记录
`simulation-schedule=policy-independent-v1`、固定 ID，并将 belief/chance stream
升级为 V3。除此之外不修改规则、belief、DuelHeuristic、OneStep、Greedy、根证明、
动作排序、扩展、UCT、叶值、信息边界或运行时配置面。

## Root Domains

| Set | Roots | Rule |
| --- | --- | --- |
| Development | `[20000,20063]` | 只作 V12 go/no-go，固定双座位 |
| Sealed V1-R15 | `[20064,21663]` | 永久拒绝 |
| Tune V12 R16 | `[21664,21727]` | 合格档各一次 |
| Holdout V12 R16 | `[21728,21791]` | selector 选中档一次 |
| Validation | `[30000,30255]` | final V12 冻结后才可读取 |
| Test | `[40000,48191]` | 阶段 4C 禁止读取 |

校准 token 只接受 Development、Tune V12 R16 和 Holdout V12 R16。Holdout 通过后
才能注册唯一 final `ismcts:v12`，final token 只接受 Validation。

## TDD and Acceptance Order

1. RED：protocol 和 `StepVerbose` 测试锁定固定 schedule ID、V12
   canonical bytes/SHA/ID、四档预算、稳定前缀及新根域；旧实现因使用 policy ID
   失败。
2. GREEN：聚焦 bot、protocol、runner contract 和 18 项 Python evaluation 测试
   全绿；既有 trap、即时胜负、阻断和非法动作测试不变。
3. 空闲机器上为 L1-L3 各跑一个 preliminary 125-state process；要求 P95
   `<=500 ms`、RSS `<4 GiB`、checksum 合法且 invalid 为零。
4. surviving profiles 与 L0 在 Development 使用固定 roots、单 worker、双座位
   对战 `one_step:v1`。至少一档必须 total `>=0.55` 且两个 seat 均 `>0.50`。
5. 每个 Development 合格档运行五个 fresh 125-state process；median P95 和任一
   P95 均须 `<=500 ms`，RSS `<4 GiB`、checksum 五轮一致且 invalid 为零。
6. 串行运行两次完整 4C-0B，要求 canonical JSON 逐字节一致、512 局、59,036
   roots、944,583 counterfactual pairs、41 类动作、W01-W16、10 个
   cross-wonder contract、全部扩展流程且零反例；随后运行全部 enabled CTest。
7. 仅全部门禁合格档在 Tune V12 R16 各运行一次。最高 paired score 获选；
   `0.01` 内依次选择 median P95 更低、policy ID 更小者。
8. 唯一选中档在 Holdout V12 R16 运行一次；要求 total `>=0.55` 且两个 seat
   均 `>0.50`。失败时停止，不回退、不调参、不读取 Validation。
9. Holdout 通过后冻结 final V12，重跑信息、规则、生成器、Python AI、512/512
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
  选择 schedule seed、放宽门槛、复用旧 calibration roots 或查看失败 Holdout
  单局记录。

## Completion Evidence

最终报告必须记录实现和证据 commit、Clang/runner hash、固定 schedule ID、四档
policy bytes/SHA/ID、Development/Tune/Holdout/Validation W/D/L、区间、双座、
五类终局、latency/RSS、4C-0B hash/count、差分/local/stress、失败与静态限制，
并提供 requirement-to-evidence checklist。原始报告只保留在 ignored artifacts。
