# 阶段 4C-R13：紧凑隐藏世界身份恢复

状态：需求变更后取消，未实现（2026-07-23）

> 用户将可接受单动作 P95 明确放宽到 `500 ms`。V9-L1 已远低于新门槛，
> 因此不再为追求旧 `80 ms` 门槛修改 belief identity；本规格未产生代码、
> calibration、Validation 或 Test 访问。

## Problem Statement

R12 将 L1 每 125 次决策的 `clone3` 从 `10681` 降到 `144`，但 P95 仍为
`85.226437 ms`，且 `futex` 累计开销反增，因此未保留执行器试验。R11 的唯一
Development 合格档 L1 仍因五轮 median P95 `85.110803 ms` 无法进入 Tune。

R11 的公开 DWARF profile 显示 `DuelBeliefSampler::Sample` 累计占 `35.34%`，
其中 `DuelState::Serialize` 占 `28.56%`、JSON destroy 占 `11.41%`、
`SerializeData` 占 `9.74%`、JSON dump 占 `7.07%`。当前每个 synthetic world
为取得 64-bit ID 都构造和销毁完整持久化 JSON；搜索实际只需要稳定、唯一、包含
当前信息边界和隐藏赋值的身份。

## Fixed Policy Contract

候选升级为 `ismcts:v10`。只为 ISMCTS root belief 和 ISMCTS 内部 one-world
Greedy head 新增 `BeliefWorldIdentity::kKnowledgeAndHiddenMaterialsV4`：

1. fingerprint 以固定标签、viewer、`KnowledgeHash`、隐藏材料数量开头；
2. 按 MaterialIndex 升序写入每个对 viewer 不可见材料的 index、zone、position、
   owner、known_to、flags，全部使用固定宽度整数；
3. 再按顺序写入 canonical opponent visible history 的 kind、actor、action、
   material、zone、position、owner、flags；
4. 使用既有 `StableBytesHash` 得到 64-bit ID；world 仍按 ID 升序、重复 ID 仍视为
   冲突，weight 和完整信息集验证保持不变；
5. fingerprint 必须在完整 `DuelState` 构造和规则验证之后使用，不跳过
   `ValidateData`、合法动作或 information-state 检查。

默认 `DuelBeliefSampler::Sample` 仍使用 `kFullSyntheticStateV3`。GreedyBot、
OneStepBot、root-guidance `one_step:v1` 的 world ID、canonical bytes、policy ID、
动作和 checksum 全部冻结。只有 `ValidatedBelief` 与 ISMCTS head 的 SearchContext
显式选择 V4；并行 local context 必须继承该枚举。

V10 canonical bytes 固定加入：

```text
ismcts:v10
world-id=knowledge-plus-hidden-materials-v4
greedy-head-world-id=knowledge-plus-hidden-materials-v4
```

其余 belief、root proof、OneStep guidance、Top-K、paired rounds、UCT、margin、
primary/binary/ternary head、并行索引聚合、leaf、depth、chance stream 和 64
simulation 预算全部保持 V9 不变。四档必须使用真实 canonical bytes SHA256 及其
前 64 位 policy ID，runner 合同测试直接重算。

## Root Domains

| Set | Roots | Rule |
| --- | --- | --- |
| Development | `[20000,20063]` | 仅 go/no-go，不进入 selector |
| Sealed V1-V9 R12 | `[20064,21279]` | 永久拒绝，不得改作 V10 数据 |
| Tune V10 | `[21280,21343]` | 每个性能合格档一次 |
| Holdout V10 | `[21344,21407]` | selector 机械选中档一次 |
| Validation | `[30000,30255]` | final V10 冻结后才可读取 |
| Test | `[40000,48191]` | 阶段 4C 禁止读取 |

校准 token 只接受 Development、Tune V10、Holdout V10。Holdout 通过后才能注册
唯一 final `ismcts:v10`，且 final token 只接受 Validation。

## TDD and Acceptance

复用公开 `DuelBeliefSampler::Sample`、`IsmctsBot::StepVerbose`、runner policy
description、root-domain protocol 和 125-state benchmark seam，不增加 private
testing seam。

- RED：V9 canonical 仍声明 full synthetic JSON v3；sampler 没有显式 V4；L1
  正式 median P95 为 `85.110803 ms`。
- GREEN：counterfactual fixtures 的五个隐藏轴在 V3/V4 下都保持 information-set
  等价、左右世界 ID/顺序相同、不同世界 ID 唯一、权重和为一、完整 state
  serialization round-trip 一致；不同公共知识产生不同 V4 belief hash。
- Greedy/OneStep canonical bytes、policy hash/ID 与固定动作必须完全不变；V10
  worked example 的 head、精确 search mean、verbose 与新 hash/ID 必须冻结。
- 聚焦 belief、bot、protocol、runner contract 和 18 项 Python evaluation 测试
  全绿后，在空闲机器运行一个 fresh L1 125-state 初筛；要求 P95 `<=80 ms`、
  RSS `<4 GiB`、zero invalid。
- 初筛通过后，L0-L3 在 Development 固定 64 roots、每档一个 worker、双座运行；
  至少一档 total `>=0.55` 且两个 seat `>0.50`。
- 每个 Development 合格档运行五个 fresh 125-state process；要求 median P95
  `<=80 ms`、每轮 P95 `<=100 ms`、RSS `<4 GiB`、checksum 一致、zero invalid。
- 只有廉价 go/no-go 全部通过，才串行跑两次完整 4C-0B 并要求逐字节一致，再跑
  Clang 17 Release 全量 enabled CTest。
- 仅同时通过 Development、性能、4C-0B、CTest 的档位运行一次 Tune V10；最高
  paired score 获选，`0.01` 内按较低 median P95、再按较低 policy ID 决胜。
- 唯一选中档只运行一次 Holdout V10，要求 total `>=0.55` 且两个 seat
  `>0.50`；失败不回退、不调参。
- Holdout 通过后冻结唯一 V10，重跑信息、规则、生成器、Python AI、512/512
  PHP/C++ 差分、local syntax、Node、server/browser smoke 和 stress。
- 最后对 OneStep、Greedy、冻结 50M PPO、Uniform 各运行 256-root 双座
  Validation 并独立复跑。OneStep 要求 total `>=0.55`、95% 下界 `>0.50`、
  双座 `>0.50`；四组 rerun canonical hash 必须一致。

所有重 CPU 命令固定 `taskset -c 0-23`，构建最多 24 路；性能证据只在其他重 CPU
任务空闲时采集。所有随机场景使用固定 seed，base + Pantheon + Agora 始终启用。

## Recovery Boundaries

- Development 与五轮性能通过前不读取 Tune；selector 前不读取 Holdout；
  Holdout 与完整门禁通过前不读取 Validation。
- 任一门禁失败即保留 ignored artifacts、提交停止证据并预注册 R14；不得放宽
  门槛、复用旧 calibration roots、改变 Greedy/OneStep 或从 Validation 调参。
- Test roots 始终禁止读取，Validation 结果不得改变策略。

## Out of Scope

- PHP/C++ 规则、奇迹、Pantheon/Agora、information/belief world 枚举语义；
- Greedy/OneStep/DuelHeuristic、root proof、Top-K、UCT、head 数量、搜索预算、
  depth、leaf、chance stream、线程执行器或跨决策缓存；
- 持久化 state format、JSON Serialize/Deserialize、生成 registry、新依赖；
- 浏览器 UI、PPO checkpoint 或 Test 数据。

## Completion Evidence

最终报告必须记录实现/证据 commit、Clang/runner hash、V3/V4 belief 合同、四档
policy bytes/SHA/ID、Development/Tune/Holdout/Validation W/D/L、区间、双座、
五类终局、五轮 latency/RSS、4C-0B hash/count、差分/local/stress、失败与静态
限制，并提供完整 requirement-to-evidence checklist。原始报告只保留在 ignored
`artifacts/`。
