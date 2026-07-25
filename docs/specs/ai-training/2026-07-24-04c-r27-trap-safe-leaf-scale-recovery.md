# 阶段 4C-R27：Trap-Safe 叶值尺度恢复

状态：已在 Development 停止（2026-07-25）

## Problem Statement

R26 在读取任何 calibration root 前被既有多步 trap 拒绝。scale 8192 和 6144
均选择可获胜的 building 35；scale 4096 下 building 35 相对失败 guidance
divinity 15 的 search mean 优势仅为 `0.00223716413700209`，小于固定
`1/256` margin。

R27 不放宽 trap 或改变其他搜索轴，只在已通过 trap 的 `[6144,8192]` 区间插入
一个中间 scale。预算回到 R23 已通过全部 pre-Validation 门禁的固定合同。

## Fixed Policy Contract

候选升级为 `ismcts:v23`：

| Profile | Top-K | Rounds/action | Simulations | Leaf scale | Root margin | UCT |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| L0 | 1 | 0 | 0 | 8192 | 0 | 0 |
| L1 | 2 | 128 | 256 | 8192 | `1/256` | `1/8` |
| L2 | 2 | 128 | 256 | 7168 | `1/256` | `1/8` |
| L3 | 2 | 128 | 256 | 6144 | `1/256` | `1/8` |

L1-L3 使用相同 policy-independent schedule，差异只有非终局 search leaf 的
固定 scale。终局直接返回 `+1/0/-1`。OneStep guidance、完整 Greedy head、
choice depth 8、proof transitions/root action 256、belief/chance 配对、
根证明、Top-2、动作排序、规则和 schema/hash 保持 V19 不变。L1 的搜索结果和
去除版本化身份字段后的 benchmark checksum 必须与 V19 L1 一致。

`IsmctsConfig`、`StepVerbose` 和 canonical bytes 公开 `leaf_scale`。不增加
运行时参数、依赖、缓存、先验或 shortcut。

## Pre-Calibration Contract Clarification

在读取任何 R27 calibration root 前发现，raw benchmark checksum 会哈希完整
`StepVerbose`，因此 V23 必然因新的 policy contract/ID 和 `leaf_scale` 字段而
不同于 V19。临时未提交诊断仅移除 `leaf_scale`、将 contract/ID 归一为 V19，
125-state L1 checksum 得到 `f6c4844294201623`，与 R23 五轮完全一致；正式源码
随即恢复并重建。V23 raw checksum 为 `8788e50be333d81c`，后续只要求其在 V23
轮次内稳定。该澄清不改变搜索配置、强度门槛、根域或执行顺序。

## Root Domains

| Set | Roots | Rule |
| --- | --- | --- |
| Sealed calibration V1-R26 | `[20000,24223]` | 永久拒绝 |
| Development V23 R27 | `[24224,24351]` | 四档 go/no-go，128 roots |
| Tune V23 R27 | `[24352,24479]` | Development 合格档各一次 |
| Holdout V23 R27 | `[24480,24607]` | selector 选中档一次 |
| Sealed Validation V19-R26 | `[30000,31023]` | 永久拒绝 |
| Validation V23 | `[31024,31279]` | final V23 冻结后才可读取 |
| Test | `[40000,48191]` | 阶段 4C 禁止读取 |

当前 runner 不暴露旧 final。校准 token 只接受 R27 Development、Tune、
Holdout；Holdout 通过后注册的 final `ismcts:v23` 只接受 Validation V23。

## Selection Contract V4

Development、Tune 与 Holdout 均要求 paired score `>=0.57`、paired 95% CI
下界严格 `>0.50`、seat 0 和 seat 1 point estimate 均 `>=0.55`，并通过
trap、4C-0B、性能及确定性门禁。

selector 依次最大化 `min(seat_0, seat_1)`、paired score，再最小化 median P95
和 policy ID。不使用等价带，不读取旧 Validation 结果。

## TDD and Acceptance Order

1. RED 锁定 V23 config、leaf scale、canonical bytes/SHA/ID、相同 schedule、
   V4 selector、新根域、旧根域拒绝和旧 final 退役。
2. GREEN 后 L1-L3 全部通过既有多步 trap；L1 与 V19 L1 搜索结果一致。
3. 空闲机器逐档运行 125-state preliminary；P95 `<=500 ms`、RSS `<4 GiB`、
   checksum 合法且 illegal/non-finite 为零。
4. L0-L3 在 Development V23 单 worker、双座对战 `one_step:v1`；至少一档
   满足 V4。
5. Development 合格档各运行五个 fresh performance process，随后串行运行
   两次完整 4C-0B 与全部 enabled CTest。
6. 合格档在 Tune V23 各运行一次并执行 V4 selector；选中档在 Holdout V23
   唯一运行一次并满足 V4。
7. Holdout 通过后注册唯一 final `ismcts:v23`，重跑信息、规则、生成器、
   Python AI、512/512 PHP/C++ 差分、local syntax、Node、server/browser smoke
   和 stress。
8. 在 Validation V23 对 OneStep、Greedy、冻结 50M PPO、Uniform 各运行
   256-root 双座首跑与独立复跑。OneStep 要求 paired score `>=0.55`、
   95% 下界 `>0.50`、两个 seat 均 `>0.50`；四组 canonical hash 逐组一致。

所有重 CPU 命令固定 `taskset -c 0-23`，构建最多 24 路。OneStep/Greedy 使用
`--workers 1`，PPO/Uniform 使用 `--workers 24`，正式评测
`--root-batch-size 1`。固定 seed，base + Pantheon + Agora 始终启用。

## Stop Evidence

实现提交为 `2c75d79`，benchmark identity 澄清提交为 `2c2d35e`。执行分支
`ai/stage4c-r27-completion` 从 `072639b` 建立。Clang 17 fresh Release 构建后，
聚焦 bot、evaluation protocol、Python evaluation 与 runner policy-contract
检查全部通过。runner SHA256 为
`2f83c894f9369007dc8d07beca8510de634229a315b02c376ea4a02b1fe0ac33`，
benchmark SHA256 为
`d4c88886fdbf0812cfcd3e3ec09df629d5cb05d85b80c43c375de1e240cfc0fe`。

四档 fresh preliminary 均满足 P95 `<=500 ms`、RSS `<4 GiB`、checksum 合法，
且非法动作和非有限输出为零：

| Profile | P95 ms | Peak RSS bytes | Checksum |
| --- | ---: | ---: | --- |
| L0 | 70.153341 | 146,067,456 | `5c3d6fa91527f84f` |
| L1 | 301.859201 | 142,147,584 | `8788e50be333d81c` |
| L2 | 302.574480 | 145,960,960 | `8efbbcecee980ca6` |
| L3 | 387.963995 | 146,079,744 | `4675403a9b31c135` |

V23 L0-L3 policy contract SHA256 依次为
`46908ecc4a35137e69717f91df4a745dfe3deece2ebcda215aef120715220489`、
`cf11748163f8378038ffbeaff4c19d7bf6538c9e56bc0fdf6645101ce776496b`、
`a4080a20883121488cd6042022943a54106431bd2b79dc74c27d9cb4cb89c1e0`
和 `5c3bdda5804f50c56973cf9d299a76aba0cd05a2caada566c571a62004b0136d`。
对应 policy ID 为各 SHA 的前 16 个十六进制字符。

四档随后在 Development V23 `[24224,24351]` 上各以 single-worker、双座位对战
OneStep；profile 之间可并行，但不把受载时延作为性能证据：

| Profile | W/D/L | Paired | 95% CI | Seat 0 | Seat 1 | Canonical SHA256 |
| --- | ---: | ---: | --- | ---: | ---: | --- |
| L0 | 127/2/127 | 0.500000000 | [0.500000000, 0.500000000] | 0.542968750 | 0.457031250 | `db0eccf5b21fa8dbb6f9d4df33204e6659f1d27abf18785d75715fc12eab5317` |
| L1 | 136/1/119 | 0.533203125 | [0.474609375, 0.591796875] | 0.625000000 | 0.441406250 | `8156758cbd3b340df86d17334eab0d23f5d3b2ec64b82fa3fd8d22b61626e8e7` |
| L2 | 138/0/118 | 0.539062500 | [0.480468750, 0.597656250] | 0.632812500 | 0.445312500 | `74a620f3a39c1d13a8888f36b639eb814b40ab589c40d8d9c0f574cee807f0cb` |
| L3 | 139/2/115 | 0.546875000 | [0.490234375, 0.603515625] | 0.601562500 | 0.492187500 | `07bd2216cb8ec41ef60fcf02dbfc20ba7ba067e23da03c528f9603d185300f61` |

机械 V4 检查确认合格档数量为零；最高分 L3 仍同时未满足 paired `>=0.57`、
CI 下界 `>0.50` 和 seat 1 `>=0.55`。按 Recovery Boundaries 立即停止，没有
运行五轮性能、4C-0B、完整 CTest、Tune、Holdout、Validation 或 Test，也没有
读取或分析 Development 单局。Development V23 根域永久封存；Tune、Holdout、
Validation 和 Test 根域保持未读。没有执行 selector 或注册 final
`ismcts:v23`。

## Recovery Boundaries

- 任一门禁失败即保留 ignored artifacts、提交停止证据并预注册下一恢复；
- 不放宽门槛、不复用已分配根域、不分析失败 calibration/Validation 单局；
- Holdout 与全部 final 门禁通过前不得注册 final 或读取 Validation V23；
- Validation V23 主门禁失败即停止，不继续其他对手或复跑；
- Test roots 始终禁止读取。

## Completion Evidence

最终报告必须记录 R23-R27 停止/恢复链、实现与证据 commit、runner hash、
policy bytes/SHA/ID、V4 selector、Development/Tune/Holdout/Validation 汇总、
双座/区间/终局、latency/RSS、4C-0B、差分/local/stress、全部失败与静态限制，
并提供 requirement-to-evidence checklist。原始报告只保留在 ignored
`artifacts/`。
