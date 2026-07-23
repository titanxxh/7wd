# 阶段 4C-R16：与策略版本解耦的搜索采样恢复

状态：已执行，Development 未通过（2026-07-23）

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

## Execution Evidence

`9cc0cbc` 按 RED→GREEN 实现固定 schedule ID、V12 canonical bytes/SHA/ID、
四档预算和 R16 Tune/Holdout 根域。聚焦 bot 测试、C++ protocol/runner contract
2/2 和 Python evaluation 18/18 均通过。Clang 17 Release runner SHA256 为
`b56b2477b82484e940d5f18a372c234417af3338141877a3c58d9ab898f77a29`。

空闲机器上的 preliminary 结果如下，三档均满足 P95 `<=500 ms`、RSS `<4 GiB`、
checksum 合法且 illegal/non-finite 为零：

| Profile | P95 ms | Max ms | Peak RSS B | Checksum |
| --- | ---: | ---: | ---: | --- |
| L1 | 82.550938 | 163.174657 | 69,820,416 | `d171bb828b91d618` |
| L2 | 93.768832 | 180.649642 | 70,131,712 | `24b8a7cfedba761c` |
| L3 | 117.754819 | 200.268300 | 69,873,664 | `d2e8986d99679138` |

四档随后在 Development `[20000,20063]` 上以单 worker、双座位对战
`one_step:v1`：

| Profile | W/D/L | Total | Seat 0 | Seat 1 | Terminal C/M/S/P/D |
| --- | --- | ---: | ---: | ---: | --- |
| L0 | 63/2/63 | 0.50000000 | 0.5078125 | 0.4921875 | 83/10/24/9/2 |
| L1 | 62/0/66 | 0.48437500 | 0.4687500 | 0.5000000 | 80/13/23/12/0 |
| L2 | 62/1/65 | 0.48828125 | 0.5546875 | 0.4218750 | 73/15/31/8/1 |
| L3 | 54/1/73 | 0.42578125 | 0.3359375 | 0.5156250 | 76/11/26/14/1 |

L0-L3 canonical result SHA256 依次为
`89d5de3e8a0a1c3aba45cac6d672f5900ef2af6ada4a296a28545bdd46588d4b`、
`4ec5766b4ae7b19fd73268cc6efb34583c664a70e8c4e1045caeb6c3ed3f4c86`、
`13da756a24a0d18ebb299bb908e4638df1641e009ca9ad0a141765b11619b4f4`、
`51dfb8b30ad0671fe8e789216aac8b2f933bbec88d8a5b549c093212b2917e16`；
报告文件 SHA256 依次为
`7318c55415d833382383bd5eec4930add01392dbef7f8156c60c8b0494a68c9e`、
`b5e35be37ea6263aa3d599d95b669e618cd5c600d07f61ccf79a0585deba11c1`、
`2d5402a476f2ea80349421f935465e1ccdcf3998c1ad42a410894162151a1852`、
`0ec019895c24035a940215f7a0bab8403844be35b63a09008d3789e8ee00d56a`；
用时依次为 `295.8/403.5/468.5/595.0 s`。

没有档位同时达到 total `>=0.55` 且两个 seat 均 `>0.50`，R16 因此在
Development 停止。没有运行五轮性能、4C-0B、全量 CTest、Tune 或 Holdout，
没有注册 final V12，也没有读取 Validation 或 Test roots。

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
