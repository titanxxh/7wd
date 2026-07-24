# 阶段 4C-R24：双座稳健搜索预算恢复

状态：聚焦 trap 门禁失败，已停止（2026-07-24）

## Problem Statement

R23 final `ismcts:v19` 在 OneStep Validation `[30000,30255]` 首跑得到
`282/4/226`，paired score `0.5546875`、95% CI
`[0.513671875,0.5947265625]`；seat 0/1 为
`0.62109375/0.48828125`。总分和区间通过，但 seat 1 未严格大于 `0.50`，
因此 R23 按预注册边界停止，没有运行复跑或其他对手。

本恢复只使用上述汇总和既有公开合同，不读取或分析 Validation 单局。R23 的
Development、Tune、Holdout 都只要求 seat point estimate `>0.50`，selector
又优先 paired score，未对最弱座位保留裕量。R24 同时收紧校准门槛与选择顺序，
并在 `500 ms` 预算内只比较更多低 UCT 搜索轮次。

## Fixed Policy Contract

候选升级为 `ismcts:v20`：

| Profile | Top-K | Rounds/action | Simulations | Root margin | UCT |
| --- | ---: | ---: | ---: | ---: | ---: |
| L0 | 1 | 0 | 0 | 0 | 0 |
| L1 | 2 | 144 | 288 | `1/256` | `1/8` |
| L2 | 2 | 160 | 320 | `1/256` | `1/8` |
| L3 | 2 | 176 | 352 | `1/256` | `1/8` |

L1-L3 使用相同 policy-independent schedule；L1 是 L2 的严格前缀，L2 是
L3 的严格前缀。choice depth 8、proof transitions/root action 256、完整
Greedy head、belief/chance 配对、根证明、根 guidance、动作排序、叶值、
规则、schema/hash 和信息边界保持 V19 不变。

canonical bytes 仅升级版本并记录上述固定预算。参数仍为编译期常量，不新增
运行时调参面、依赖、缓存或规则 shortcut。

## Root Domains

| Set | Roots | Rule |
| --- | --- | --- |
| Sealed calibration V1-R23 | `[20000,23071]` | 永久拒绝 |
| Development V20 R24 | `[23072,23199]` | 四档 go/no-go，128 roots |
| Tune V20 R24 | `[23200,23327]` | Development 合格档各一次 |
| Holdout V20 R24 | `[23328,23455]` | selector 选中档一次 |
| Sealed Validation V19 | `[30000,30255]` | 永久拒绝 |
| Validation V20 | `[30256,30511]` | final V20 冻结后才可读取 |
| Test | `[40000,48191]` | 阶段 4C 禁止读取 |

校准 token 只接受新 Development、Tune、Holdout。final `ismcts:v20` 只接受
Validation V20。当前 runner 升级到 V20 calibration 后不再暴露 V19 final；
V19 只能由已冻结的 runner 与 artifact 重放，不能进入任何 R24 根域。

## Selection Contract V4

Development 和 Tune 的合格条件全部固定为：

- paired score `>=0.57`；
- paired 95% CI 下界严格 `>0.50`；
- seat 0 和 seat 1 point estimate 均 `>=0.55`；
- 聚焦 trap、4C-0B、性能及确定性门禁全部通过。

selector 先最大化 `min(seat_0, seat_1)`，再最大化 paired score；精确同分时
依次选择 median P95 更低、policy ID 更小者。不再使用 `0.01` paired-score
等价带。Holdout 使用相同三个强度门槛；失败时停止，不回退到其他档位。

这些门槛和排序在读取任何新 calibration root 前冻结。旧 Validation 结果不得
作为 selector 输入，也不得用于选择 schedule seed 或座位特化策略。

## TDD and Acceptance Order

1. RED：公开 config、canonical bytes、SHA/ID、verbose、protocol 和 Python
   evaluation 测试锁定 V20、三档预算、V4 selector 及全部新根域；旧根域和
   Test roots 必须被拒绝。
2. GREEN：最小实现通过聚焦 bot、protocol、runner contract、selector 和
   Python evaluation 测试；即时胜负、阻断、非法动作、完整 Greedy head、
   固定 schedule 及既有 trap 保持通过。
3. 空闲机器为 L1-L3 各跑一个 125-state preliminary；要求 P95 `<=500 ms`、
   RSS `<4 GiB`、checksum 合法且 invalid/non-finite 为零。不合格档不得进入
   Development。
4. surviving profiles 与 L0 在 Development V20 单 worker、双座位对战
   `one_step:v1`；至少一档满足 V4 全部合格条件。
5. 每个 Development 合格档运行五个 fresh performance process；median 与任一
   P95 均 `<=500 ms`，RSS、checksum、invalid/non-finite 门禁不变。
6. 串行运行两次完整 4C-0B，要求 canonical JSON 逐字节一致、512 局、
   59,036 roots、944,583 counterfactual pairs、41 类动作、W01-W16、
   10 个 cross-wonder contract、全部扩展流程且零反例；随后运行全部 enabled
   CTest。
7. 合格档在 Tune V20 各运行一次并执行 V4 selector；无合格档立即停止。
8. 唯一选中档在 Holdout V20 运行一次；使用 V4 强度门槛。通过后才注册唯一
   final `ismcts:v20`。
9. final 冻结后重跑信息、规则、生成器、Python AI、512/512 PHP/C++ 差分、
   local syntax、Node、server/browser smoke 和 stress。
10. 在 Validation V20 对 OneStep、Greedy、冻结 50M PPO、Uniform 各运行
    256-root 双座位首跑和独立复跑。OneStep 发布门槛保持 paired score
    `>=0.55`、95% 下界 `>0.50`、两个 seat 均 `>0.50`；四组 canonical hash
    必须逐组一致。

所有重 CPU 命令固定 `taskset -c 0-23`，构建最多 24 路。OneStep/Greedy 使用
`--workers 1`，PPO/Uniform 使用 `--workers 24`，正式评测
`--root-batch-size 1`。固定 seed，base + Pantheon + Agora 始终启用。

## Recovery Boundaries

- 任一门禁失败即保留 ignored artifacts、提交停止证据并预注册下一恢复；
- 不放宽门槛、不复用任何已读 calibration/Validation roots、不分析失败单局；
- 未通过 Holdout 和全部 final 门禁前不得注册 final 或读取 Validation V20；
- Validation V20 任一发布门禁失败即停止，不继续其他对手或复跑；
- Test roots 始终禁止读取。

## Stop Evidence

RED/GREEN 聚焦测试在读取任何 R24 calibration root 前执行。L1 的 288 次与 L2
的 320 次搜索均选择预期 building 35；L3 的 352 次搜索却保留 OneStep guidance
divinity 15。该状态下 building 35/action 52 与 divinity 15/action 2070 的
search mean 分别为 `-0.05915447419371777` 与
`-0.06250249081619795`，差值小于固定 `1/256` margin，因此 L3 违反既有
“正确动作获胜、guidance 动作失败”trap。

按 Recovery Boundaries 立即停止，没有运行 preliminary、Development、Tune、
Holdout、Validation 或 Test，也没有将失败 L3 静默删出 R24。分配给 R24 的
calibration 与 Validation roots 均保持未读并永久封存。

## Completion Evidence

最终报告必须记录 R23 停止证据、实现与证据 commit、Clang/runner hash、
policy bytes/SHA/ID、V4 selector 输入与输出、Development/Tune/Holdout/
Validation W/D/L、区间、双座、五类终局、latency/RSS、4C-0B hash/count、
差分/local/stress、所有失败与静态限制，并提供 requirement-to-evidence
checklist。原始报告只保留在 ignored `artifacts/`。
