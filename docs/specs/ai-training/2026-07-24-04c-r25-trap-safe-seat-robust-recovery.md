# 阶段 4C-R25：Trap-Safe 双座稳健恢复

状态：已预注册，尚未实现或读取新 calibration roots（2026-07-24）

## Problem Statement

R24 在读取任何 calibration root 前被既有多步 trap 拒绝。288 与 320 次搜索均
选择可获胜的 building 35，但 352 次搜索把 building 35 相对 OneStep guidance
divinity 15 的优势估为小于固定 `1/256` margin，因而保留确定失败的 guidance。

R25 不修改规则、belief、启发式、根证明、根选择、margin 或 UCT，只把候选预算
限制在已通过 trap 的区间，并插入一个中间预算。R24 的 Selection Contract V4
和严格双座校准门槛原样保留。

## Fixed Policy Contract

候选升级为 `ismcts:v21`：

| Profile | Top-K | Rounds/action | Simulations | Root margin | UCT |
| --- | ---: | ---: | ---: | ---: | ---: |
| L0 | 1 | 0 | 0 | 0 | 0 |
| L1 | 2 | 144 | 288 | `1/256` | `1/8` |
| L2 | 2 | 152 | 304 | `1/256` | `1/8` |
| L3 | 2 | 160 | 320 | `1/256` | `1/8` |

L1-L3 使用相同 policy-independent schedule 且严格前缀嵌套。choice depth 8、
proof transitions/root action 256、完整 Greedy head、belief/chance 配对、
根 guidance、动作排序、叶值、规则、schema/hash 和信息边界保持 V19 不变。
canonical bytes 仅升级版本与固定预算；不新增依赖、运行时参数、缓存或 shortcut。

## Root Domains

| Set | Roots | Rule |
| --- | --- | --- |
| Sealed calibration V1-R24 | `[20000,23455]` | 永久拒绝 |
| Development V21 R25 | `[23456,23583]` | 四档 go/no-go，128 roots |
| Tune V21 R25 | `[23584,23711]` | Development 合格档各一次 |
| Holdout V21 R25 | `[23712,23839]` | selector 选中档一次 |
| Sealed Validation V19-R24 | `[30000,30511]` | 永久拒绝 |
| Validation V21 | `[30512,30767]` | final V21 冻结后才可读取 |
| Test | `[40000,48191]` | 阶段 4C 禁止读取 |

当前 runner 升级到 V21 calibration 后不暴露 V19/V20 final。校准 token 只接受
R25 Development、Tune、Holdout；Holdout 通过后注册的 final `ismcts:v21`
只接受 Validation V21。

## Selection Contract V4

Development、Tune 与 Holdout 均要求：

- paired score `>=0.57`；
- paired 95% CI 下界严格 `>0.50`；
- seat 0 和 seat 1 point estimate 均 `>=0.55`；
- 聚焦 trap、4C-0B、性能及确定性门禁全部通过。

selector 依次最大化 `min(seat_0, seat_1)`、paired score，再最小化 median P95
和 policy ID。不使用等价带，不回退失败档，不读取任何旧 Validation 结果。

## TDD and Acceptance Order

1. RED 锁定 V21 config、canonical bytes/SHA/ID、三档严格前缀、V4 selector、
   新根域、旧根域拒绝以及 V19/V20 final 退役。
2. GREEN 后 L1-L3 必须全部通过既有多步 trap；任一失败立即停止。
3. 空闲机器逐档运行 125-state preliminary；P95 `<=500 ms`、RSS `<4 GiB`、
   checksum 合法且 invalid/non-finite 为零。
4. surviving profiles 与 L0 在 Development V21 单 worker、双座对战
   `one_step:v1`；至少一档满足 V4。
5. Development 合格档各运行五个 fresh performance process，随后串行运行
   两次完整 4C-0B 与全部 enabled CTest。
6. 合格档在 Tune V21 各运行一次并执行 V4 selector；选中档在 Holdout V21
   唯一运行一次并满足 V4。
7. Holdout 通过后注册唯一 final `ismcts:v21`，重跑信息、规则、生成器、
   Python AI、512/512 PHP/C++ 差分、local syntax、Node、server/browser smoke
   和 stress。
8. 在 Validation V21 对 OneStep、Greedy、冻结 50M PPO、Uniform 各运行
   256-root 双座首跑与独立复跑。OneStep 门槛为 paired score `>=0.55`、
   95% 下界 `>0.50`、两个 seat 均 `>0.50`；四组 canonical hash 必须逐组一致。

所有重 CPU 命令固定 `taskset -c 0-23`，构建最多 24 路。OneStep/Greedy 使用
`--workers 1`，PPO/Uniform 使用 `--workers 24`，正式评测
`--root-batch-size 1`。固定 seed，base + Pantheon + Agora 始终启用。

## Recovery Boundaries

- 任一门禁失败即保留 ignored artifacts、提交停止证据并预注册下一恢复；
- 不放宽门槛、不复用已分配根域、不分析失败 calibration/Validation 单局；
- Holdout 与全部 final 门禁通过前不得注册 final 或读取 Validation V21；
- Validation V21 主门禁失败即停止，不继续其他对手或复跑；
- Test roots 始终禁止读取。

## Completion Evidence

最终报告必须记录 R23-R25 停止/恢复链、实现与证据 commit、runner hash、
policy bytes/SHA/ID、V4 selector、Development/Tune/Holdout/Validation 汇总、
双座/区间/终局、latency/RSS、4C-0B、差分/local/stress、全部失败与静态限制，
并提供 requirement-to-evidence checklist。原始报告只保留在 ignored
`artifacts/`。
