# 阶段 4C-R26：叶值信号尺度恢复

状态：聚焦 trap 门禁失败，已停止（2026-07-24）

## Problem Statement

R25 的 L0-L3 在 Development `[23456,23583]` 上 paired score 为
`0.50000000/0.52734375/0.51171875/0.53906250`，seat 1 为
`0.37500000/0.42968750/0.44531250/0.50000000`，没有档位满足 Selection
Contract V4。R24 已证明 352 simulations 配合 `1/256` margin 会破坏既有
多步 trap，R25 的 288-320 simulations 也没有产生稳定的预算收益，因此不再
扩大预算或按 seat 分叉策略。

当前非终局叶值仍固定为 `tanh((player_zero-player_one)/8192)`。在 UCT `1/8`
下，中等 heuristic 差异可能仍弱于探索项。R26 回到 R23 已通过
Development、Tune、Holdout 和全部 pre-Validation 门禁的 256-simulation
合同，只比较叶值尺度；不修改规则、belief、启发式权重或根选择。

## Fixed Policy Contract

候选升级为 `ismcts:v22`：

| Profile | Top-K | Rounds/action | Simulations | Leaf scale | Root margin | UCT |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| L0 | 1 | 0 | 0 | 8192 | 0 | 0 |
| L1 | 2 | 128 | 256 | 8192 | `1/256` | `1/8` |
| L2 | 2 | 128 | 256 | 6144 | `1/256` | `1/8` |
| L3 | 2 | 128 | 256 | 4096 | `1/256` | `1/8` |

L1-L3 使用相同 policy-independent schedule，差异只有非终局 search leaf 的
固定 scale。终局仍直接返回 `+1/0/-1`；OneStep guidance、完整 Greedy head、
choice depth 8、proof transitions/root action 256、belief/chance 配对、
根证明、Top-2、动作排序和 schema/hash 保持 V19 不变。L1 的搜索动作和
benchmark checksum 必须与 V19 L1 一致。

`IsmctsConfig`、`StepVerbose` 和 canonical bytes 公开 `leaf_scale`。scale 必须
有限且严格为正；不增加运行时参数、依赖、缓存、先验或 shortcut。

## Root Domains

| Set | Roots | Rule |
| --- | --- | --- |
| Sealed calibration V1-R25 | `[20000,23839]` | 永久拒绝 |
| Development V22 R26 | `[23840,23967]` | 四档 go/no-go，128 roots |
| Tune V22 R26 | `[23968,24095]` | Development 合格档各一次 |
| Holdout V22 R26 | `[24096,24223]` | selector 选中档一次 |
| Sealed Validation V19-R25 | `[30000,30767]` | 永久拒绝 |
| Validation V22 | `[30768,31023]` | final V22 冻结后才可读取 |
| Test | `[40000,48191]` | 阶段 4C 禁止读取 |

当前 runner 不暴露旧 final。校准 token 只接受 R26 Development、Tune、
Holdout；Holdout 通过后注册的 final `ismcts:v22` 只接受 Validation V22。

## Selection Contract V4

Development、Tune 与 Holdout 均要求：

- paired score `>=0.57`；
- paired 95% CI 下界严格 `>0.50`；
- seat 0 和 seat 1 point estimate 均 `>=0.55`；
- 聚焦 trap、4C-0B、性能及确定性门禁全部通过。

selector 依次最大化 `min(seat_0, seat_1)`、paired score，再最小化 median P95
和 policy ID。不使用等价带，不读取旧 Validation 结果。

## TDD and Acceptance Order

1. RED 锁定 V22 config、leaf scale、canonical bytes/SHA/ID、相同 schedule、
   V4 selector、新根域、旧根域拒绝和旧 final 退役。
2. GREEN 后 L1-L3 全部通过既有多步 trap；L1 与 V19 L1 搜索结果一致。
3. 空闲机器逐档运行 125-state preliminary；P95 `<=500 ms`、RSS `<4 GiB`、
   checksum 合法且 illegal/non-finite 为零。
4. L0-L3 在 Development V22 单 worker、双座对战 `one_step:v1`；至少一档
   满足 V4。
5. Development 合格档各运行五个 fresh performance process，随后串行运行
   两次完整 4C-0B 与全部 enabled CTest。
6. 合格档在 Tune V22 各运行一次并执行 V4 selector；选中档在 Holdout V22
   唯一运行一次并满足 V4。
7. Holdout 通过后注册唯一 final `ismcts:v22`，重跑信息、规则、生成器、
   Python AI、512/512 PHP/C++ 差分、local syntax、Node、server/browser smoke
   和 stress。
8. 在 Validation V22 对 OneStep、Greedy、冻结 50M PPO、Uniform 各运行
   256-root 双座首跑与独立复跑。OneStep 门槛为 paired score `>=0.55`、
   95% 下界 `>0.50`、两个 seat 均 `>0.50`；四组 canonical hash 逐组一致。

所有重 CPU 命令固定 `taskset -c 0-23`，构建最多 24 路。OneStep/Greedy 使用
`--workers 1`，PPO/Uniform 使用 `--workers 24`，正式评测
`--root-batch-size 1`。固定 seed，base + Pantheon + Agora 始终启用。

## Stop Evidence

RED 证明 V21 缺少 leaf scale 和 R26 根域。最小 V22 实现后 protocol 测试通过，
L1/L2 通过既有多步 trap，但 L3/scale 4096 选择了失败的 OneStep guidance
divinity 15，而不是可获胜的 building 35。两者 search mean 分别为
`-0.11642939964841215` 与 `-0.11419223551141006`，正确动作优势
`0.00223716413700209` 小于固定 `1/256` margin。

失败日志 SHA256 为
`58d22f7b3a2424669a3e6712aa70f0651753087c70961abc8d2684594ba8652b`。
未通过实现撤销；没有运行 preliminary、Development、Tune、Holdout、
Validation 或 Test。R26 已分配的 calibration 与 Validation 根域永久封存。

## Recovery Boundaries

- 任一门禁失败即保留 ignored artifacts、提交停止证据并预注册下一恢复；
- 不放宽门槛、不复用已分配根域、不分析失败 calibration/Validation 单局；
- Holdout 与全部 final 门禁通过前不得注册 final 或读取 Validation V22；
- Validation V22 主门禁失败即停止，不继续其他对手或复跑；
- Test roots 始终禁止读取。

## Completion Evidence

最终报告必须记录 R23-R26 停止/恢复链、实现与证据 commit、runner hash、
policy bytes/SHA/ID、V4 selector、Development/Tune/Holdout/Validation 汇总、
双座/区间/终局、latency/RSS、4C-0B、差分/local/stress、全部失败与静态限制，
并提供 requirement-to-evidence checklist。原始报告只保留在 ignored
`artifacts/`。
