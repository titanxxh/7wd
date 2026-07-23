# 阶段 4C-R19：完整 Greedy Head 的搜索预算恢复

状态：已执行，Development 未通过并停止（2026-07-23）

## Problem Statement

R18 只改变 OneStep 根先验强度，但 L0-L3 在 Development 的 total 分别为
`0.50000000/0.47265625/0.48828125/0.47656250`，没有档位满足 total
`>=0.55` 且两个 seat 均 `>0.50`。本恢复只使用这些聚合结果和公开合同，不读取
R18 单局记录。

R17 的完整 Greedy head、Top-2、32 rounds/action、margin `1/32` 是最近唯一通过
Development 的合同，但其 64 simulations 在 Tune/Holdout 未泛化。R19 RED 在
读取任何 calibration root 前发现该档没有通过既有 trap：更优搜索动作仅领先
约 `0.0167`，`1/32` margin 会强制保留确定失败的 OneStep guidance。R17 当时只用
margin `0` 的 L1 运行全局 trap，错误地把该结果当作所有档位的 `tactical_pass`。

因此 R19 以实际通过 trap 的 R17 L1 合同为基线：完整 Greedy head、Top-2、
32 rounds/action、margin `0`，只比较更多固定 simulations。失败的 V14 prior
不再保留，也不新增选择规则或放宽战术门禁。

## Fixed Policy Contract

候选升级为 `ismcts:v15`：

| Profile | Top-K | Rounds/action | Max simulations | Choice depth | Override margin |
| --- | ---: | ---: | ---: | ---: | ---: |
| L0 | 1 | 0 | 0 | 8 | 0 |
| L1 | 2 | 32 | 64 | 8 | 0 |
| L2 | 2 | 64 | 128 | 8 | 0 |
| L3 | 2 | 96 | 192 | 8 | 0 |

proof transitions/root action 固定为 256。L1 的搜索 schedule 是 L2 的严格前缀，
L2 是 L3 的严格前缀；同一 round 的两个根动作共享 belief/chance word。所有新建
非根信息集继续使用一次完整 Greedy head。删除 `root_prior_visits`、
`root_posterior_value` 和 posterior 选择，恢复既有 search mean 比较：

```text
ismcts:v15
root-prior=none
root-selection=conservative-search-mean-guidance-order-v1
```

规则、belief、OneStep、Greedy、DuelHeuristic、根证明、根动作顺序、UCT、叶值、
固定 schedule ID、随机流、schema/hash 和信息边界不变。参数仍为编译期常量，不
新增依赖、运行时开关或抽象。

## Root Domains

| Set | Roots | Rule |
| --- | --- | --- |
| Development | `[20000,20063]` | 只作 V15 go/no-go |
| Sealed V1-R18 | `[20064,22047]` | 永久拒绝 |
| Tune V15 R19 | `[22048,22111]` | 合格档各一次并确认强度 |
| Holdout V15 R19 | `[22112,22175]` | selector 选中档一次 |
| Validation | `[30000,30255]` | final V15 冻结后才可读取 |
| Test | `[40000,48191]` | 阶段 4C 禁止读取 |

校准 token 只接受上述 Development、Tune 和 Holdout。Holdout 通过后才能注册
唯一 final `ismcts:v15`；final token 只接受 Validation。

## Selection Contract

继续使用 Selection Contract V3：只有 Development、战术、闭包、五轮性能和 Tune
均合格的档位可选。Tune 必须 total `>=0.55` 且两个 seat 均 `>0.50`；最高 paired
score 获选，`0.01` 内依次选择 median P95 更低、policy ID 更小者。无 Tune 确认
合格档立即停止，不读取 Holdout。

## TDD and Acceptance Order

1. RED：公开 config/`StepVerbose` 锁定 prior 字段删除、四档预算、严格 schedule
   前缀、实际 visits、V15 canonical bytes/SHA/ID；protocol 锁定新根域。
2. GREEN：聚焦 bot、protocol、runner contract 和 Python evaluation 全绿；
   即时胜负、阻断、非法动作、完整 Greedy head 与固定 schedule 保持通过，L1-L3
   分别通过既有 trap。
3. 空闲机器为 L1-L3 各跑一个 125-state preliminary；要求 P95 `<=500 ms`、
   RSS `<4 GiB`、checksum 合法且 invalid 为零。
4. surviving profiles 与 L0 在 Development 固定 64 roots、单 worker、双座对战
   `one_step:v1`；至少一档 total `>=0.55` 且两个 seat 均 `>0.50`。
5. 每个 Development 合格档运行五个 fresh process；median 和任一 P95 均
   `<=500 ms`，RSS `<4 GiB`、checksum 一致且 invalid 为零。
6. 串行运行两次完整 4C-0B；要求 canonical JSON 逐字节一致、512 局、59,036
   roots、944,583 counterfactual pairs、41 类动作、W01-W16、10 个 cross-wonder
   contract、全部扩展流程且零反例；随后运行全部 enabled CTest。
7. 合格档在 Tune V15 R19 各运行一次，只把满足 Selection Contract V3 的档位交给
   selector。无合格档立即停止。
8. 唯一选中档在 Holdout V15 R19 运行一次；要求 total `>=0.55` 且两个 seat
   均 `>0.50`。失败时停止，不回退、不调参、不读取 Validation。
9. Holdout 通过后冻结 final V15，重跑信息、规则、生成器、Python AI、512/512
   PHP/C++ 差分、local syntax、Node、server/browser smoke 和 stress。
10. 对 OneStep、Greedy、冻结 50M PPO、Uniform 各运行 256-root 双座 Validation
    并独立复跑。OneStep 要求 total `>=0.55`、95% 下界 `>0.50`、双座
    `>0.50`；四组 rerun canonical hash 必须一致。

所有重 CPU 命令固定 `taskset -c 0-23`，构建最多 24 路。性能证据只在其他重 CPU
任务空闲时采集；所有场景固定 seed，base + Pantheon + Agora 始终启用。

## Execution Evidence

`3ad143a` 按 RED→GREEN 实现 V15。RED 在读取 calibration roots 前发现
margin `1/32` 的搜索档没有通过既有 trap，因此按本文修订为 margin `0`，并由
L1-L3 分别锁定该 fixture。聚焦 bot、protocol、runner contract 3/3 与 Python
evaluation 25/25 通过。Clang 17 Release runner SHA256 为
`c11f519b89689722e4136da5c366ac66794bb633b2ba65beb0958845b93a9567`。

| Profile | Policy contract SHA256 | Policy ID |
| --- | --- | --- |
| L0 | `e30256658ea1c9e81ed7fb8692453ab7533dda4f92c0ccbe928edf61bb80ae72` | `0xe30256658ea1c9e8` |
| L1 | `5844745ed0e94303f32052503a991485d7a9a72c346ef2a8923cf7300e581069` | `0x5844745ed0e94303` |
| L2 | `d0480c0dd9204fffa56b6b3736c7eed8a8acec42fe8454e059bcb79129cf04c3` | `0xd0480c0dd9204fff` |
| L3 | `2e069fd77c8741e60024310f9997a1c52e83ca0f9801fb114c128bdadd1d738b` | `0x2e069fd77c8741e6` |

空闲机器上的 preliminary 均满足 P95 `<=500 ms`、RSS `<4 GiB`，且非法动作和
非有限值均为零：

| Profile | P50/P95/max ms | Peak RSS B | Checksum |
| --- | --- | ---: | --- |
| L1 | `56.370794/123.691495/175.173149` | 72,847,360 | `cdb8b748a70f240a` |
| L2 | `92.724473/188.910552/223.670308` | 72,986,624 | `a065d0e9eeb5efcb` |
| L3 | `129.436137/242.337315/311.526688` | 73,101,312 | `9321d3e46b38713d` |

四档随后在 Development `[20000,20063]` 完成 64 对、128 局：

| Profile | W/D/L | Total | Seat 0 | Seat 1 | Terminal C/M/S/P/D | Wall s | Canonical result SHA256 |
| --- | --- | ---: | ---: | ---: | --- | ---: | --- |
| L0 | 63/2/63 | 0.5000000 | 0.5078125 | 0.4921875 | 83/10/24/9/2 | 293.6 | `e9f55af8bd00ae97a097d1775d4fa4bbf13a1f6d8376196ee3f6c2b75b456efb` |
| L1 | 61/0/67 | 0.4765625 | 0.4218750 | 0.5312500 | 69/13/27/19/0 | 516.2 | `032bf6f22a2200a382c6ad5afc3484405e759378ca9a66525d59e50f0f224747` |
| L2 | 63/0/65 | 0.4921875 | 0.5468750 | 0.4375000 | 73/11/32/12/0 | 757.4 | `f81e8e2ed40ce72cfdaddc4524a2cadea35986d519d1e1b3c20173f6bb299b03` |
| L3 | 71/0/57 | 0.5546875 | 0.6250000 | 0.4843750 | 77/13/29/9/0 | 1014.9 | `24314b3003e208f3ccdec77d18ac703d2d9996748b3897095940f173aeb520b7` |

L3 达到 total 门槛但 seat 1 未严格大于 `0.50`，其余档位 total 未达
`0.55`，所以没有 Development 合格档。R19 按预注册规则停止；未运行五轮正式
性能、两次 4C-0B、全量 CTest、Tune、selector、Holdout、Validation 或 Test，
也未注册 final policy。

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
