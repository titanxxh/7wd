# 阶段 4C-R20：完整 Greedy Head 的上档预算恢复

状态：已预注册，待执行（2026-07-23）

## Problem Statement

R19 的 L0-L3 在 Development `[20000,20063]` 上 total 分别为
`0.5000000/0.4765625/0.4921875/0.5546875`。L3 的 seat 0/1 为
`0.6250000/0.4843750`，因 seat 1 未严格大于 `0.50` 而停止。本恢复只使用这些
聚合结果和公开合同，不读取 R19 单局记录。

R19 的 192 simulations 已接近强度门槛，125-state preliminary P95 为
`242.337315 ms`，RSS 为 `73,101,312 B`，仍有明确的 `500 ms` 预算余量。R15/R16
虽测试过 256 simulations，但使用的是 bounded Greedy head；完整 Greedy head
从未使用 256 以上的固定 schedule 预算。R20 因此不新增算法，只继续扩大这一项。

## Fixed Policy Contract

候选升级为 `ismcts:v16`：

| Profile | Top-K | Rounds/action | Max simulations | Choice depth | Override margin |
| --- | ---: | ---: | ---: | ---: | ---: |
| L0 | 1 | 0 | 0 | 8 | 0 |
| L1 | 2 | 128 | 256 | 8 | 0 |
| L2 | 2 | 160 | 320 | 8 | 0 |
| L3 | 2 | 192 | 384 | 8 | 0 |

proof transitions/root action 固定为 256。L1 schedule 是 L2 的严格前缀，L2 是
L3 的严格前缀；同一 round 的两个根动作共享 belief/chance word。每个新建非根
信息集继续使用一次完整 Greedy head。根动作排序、search mean 选择、margin `0`、
固定 schedule ID `0x5343484544554c31`、UCT、叶值和随机流保持 V15 语义：

```text
ismcts:v16
root-prior=none
root-selection=conservative-search-mean-guidance-order-v1
```

规则、belief、OneStep、Greedy、DuelHeuristic、根证明、schema/hash 和信息边界
不变。参数仍为编译期常量，不新增依赖、运行时开关或抽象。

## Root Domains

| Set | Roots | Rule |
| --- | --- | --- |
| Development | `[20000,20063]` | 只作 V16 go/no-go |
| Sealed V1-R19 | `[20064,22175]` | 永久拒绝 |
| Tune V16 R20 | `[22176,22239]` | 合格档各一次并确认强度 |
| Holdout V16 R20 | `[22240,22303]` | selector 选中档一次 |
| Validation | `[30000,30255]` | final V16 冻结后才可读取 |
| Test | `[40000,48191]` | 阶段 4C 禁止读取 |

校准 token 只接受上述 Development、Tune 和 Holdout。Holdout 通过后才能注册
唯一 final `ismcts:v16`；final token 只接受 Validation。

## Selection Contract

继续使用 Selection Contract V3。只有 Development、L1-L3 trap、闭包、五轮性能
和 Tune 均合格的档位可选。Tune 必须 total `>=0.55` 且两个 seat 均 `>0.50`；
最高 paired score 获选，`0.01` 内依次选择 median P95 更低、policy ID 更小者。
无 Tune 确认合格档立即停止，不读取 Holdout。

## TDD and Acceptance Order

1. RED：公开 config/`StepVerbose` 锁定四档预算、严格 schedule 前缀、实际 visits、
   V16 canonical bytes/SHA/ID；protocol 锁定新根域。
2. GREEN：聚焦 bot、protocol、runner contract 和 Python evaluation 全绿；
   即时胜负、阻断、非法动作、完整 Greedy head、固定 schedule 及 L1-L3 trap
   保持通过。
3. 空闲机器为 L1-L3 各跑一个 125-state preliminary；要求 P95 `<=500 ms`、
   RSS `<4 GiB`、checksum 合法且 invalid 为零，失败档不进入 Development。
4. surviving profiles 与 L0 在 Development 固定 64 roots、单 worker、双座对战
   `one_step:v1`；至少一档 total `>=0.55` 且两个 seat 均 `>0.50`。
5. 每个 Development 合格档运行五个 fresh process；median 和任一 P95 均
   `<=500 ms`，RSS `<4 GiB`、checksum 一致且 invalid 为零。
6. 串行运行两次完整 4C-0B；要求 canonical JSON 逐字节一致、512 局、59,036
   roots、944,583 counterfactual pairs、41 类动作、W01-W16、10 个 cross-wonder
   contract、全部扩展流程且零反例；随后运行全部 enabled CTest。
7. 合格档在 Tune V16 R20 各运行一次，只把满足 Selection Contract V3 的档位交给
   selector。无合格档立即停止。
8. 唯一选中档在 Holdout V16 R20 运行一次；要求 total `>=0.55` 且两个 seat
   均 `>0.50`。失败时停止，不回退、不调参、不读取 Validation。
9. Holdout 通过后冻结 final V16，重跑信息、规则、生成器、Python AI、512/512
   PHP/C++ 差分、local syntax、Node、server/browser smoke 和 stress。
10. 对 OneStep、Greedy、冻结 50M PPO、Uniform 各运行 256-root 双座 Validation
    并独立复跑。OneStep 要求 total `>=0.55`、95% 下界 `>0.50`、双座
    `>0.50`；四组 rerun canonical hash 必须一致。

所有重 CPU 命令固定 `taskset -c 0-23`，构建最多 24 路。性能证据只在其他重 CPU
任务空闲时采集；所有场景固定 seed，base + Pantheon + Agora 始终启用。

## Recovery Boundaries

- preliminary 和 Development 通过前不运行昂贵门禁；五轮性能、两次 4C-0B 与
  全量 CTest 通过前不读取 Tune；selector 前不读取 Holdout。
- Tune、Holdout 与最终门禁通过前不注册 final 或读取 Validation；Test roots
  始终禁止读取。
- 任一门禁失败即保留 ignored artifacts、提交停止证据并预注册下一恢复；不得
  放宽门槛、选择 schedule seed、复用旧 calibration roots 或分析失败校准单局。

## Completion Evidence

最终报告必须记录实现和证据 commit、Clang/runner hash、固定 schedule、四档
policy bytes/SHA/ID、Development/Tune/Holdout/Validation W/D/L、区间、双座、
五类终局、latency/RSS、4C-0B hash/count、差分/local/stress、所有失败与静态
限制，并提供 requirement-to-evidence checklist。原始报告只保留在 ignored
`artifacts/`。
