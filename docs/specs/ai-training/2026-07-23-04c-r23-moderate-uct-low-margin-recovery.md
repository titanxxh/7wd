# 阶段 4C-R23：中等 UCT 与低 Margin 恢复

状态：Validation 主门禁未通过，已停止（2026-07-24）

## Problem Statement

R22 在读取任何 calibration root 前被聚焦 trap 拒绝。`c=0` 把正确 building 35
估得低于失败的 divinity 15；`c=1/8` 则把正确动作估高
`0.00784302919585211`，但固定 `1/64` margin 阻止了覆盖。R23 因此排除零探索，
只比较中等 UCT，并把三个搜索档统一为严格低于该已见优势的 `1/256` margin。

本恢复不改变规则、启发式、belief、根配对 schedule、完整 Greedy head 或搜索
预算。R22 已分配但未读取的根域仍永久封存，R23 使用全新根域。

## Fixed Policy Contract

候选升级为 `ismcts:v19`：

| Profile | Top-K | Rounds/action | Simulations | Root margin | UCT exploration |
| --- | ---: | ---: | ---: | ---: | ---: |
| L0 | 1 | 0 | 0 | 0 | 0 |
| L1 | 2 | 128 | 256 | `1/256` | `1/8` |
| L2 | 2 | 128 | 256 | `1/256` | `1/4` |
| L3 | 2 | 128 | 256 | `1/256` | `1/2` |

多动作内部信息集先完整展开每个动作一次；之后按
`mean + c * sqrt(log(parent_visits) / action_visits)` 选择，精确同分按 Action ID。
L1-L3 差异只有 `c`。根节点继续使用配对 sample rounds 和 minimum advantage，
不使用 UCT。

choice depth 8、proof transitions/root action 256、Top-2、完整 Greedy head、
固定 schedule ID `0x5343484544554c31`、belief/chance 配对、叶值、根证明、
动作排序、规则、schema/hash 和信息边界保持 V17 不变。canonical bytes 固定记录：

```text
ismcts:v19
uct=<0|1/8|1/4|1/2>
root-override-margin=<0|1/256>
root-selection=paired-search-mean-minimum-advantage-v1
```

`IsmctsConfig` 和 `StepVerbose` 必须公开精确 UCT exploration；参数仍为编译期
常量，不新增依赖、运行时开关或抽象。

## Root Domains

| Set | Roots | Rule |
| --- | --- | --- |
| Sealed V1-R22 calibration | `[20000,22815]` | 永久拒绝 |
| Development V19 R23 | `[22816,22943]` | 四档 go/no-go，128 roots |
| Tune V19 R23 | `[22944,23007]` | 合格档各一次并确认强度 |
| Holdout V19 R23 | `[23008,23071]` | selector 选中档一次 |
| Validation | `[30000,30255]` | final V19 冻结后才可读取 |
| Test | `[40000,48191]` | 阶段 4C 禁止读取 |

校准 token 只接受上述 Development、Tune 和 Holdout。Holdout 通过后才能注册
唯一 final `ismcts:v19`；final token 只接受 Validation。

## Selection Contract

继续使用 Selection Contract V3。只有 Development、L1-L3 trap、闭包、五轮性能
和 Tune 均合格的档位可选。Development 和 Tune 均必须 total `>=0.55` 且两个
seat 均 `>0.50`；最高 Tune paired score 获选，`0.01` 内依次选择 median P95
更低、policy ID 更小者。无 Tune 确认合格档立即停止，不读取 Holdout。

## TDD and Acceptance Order

1. RED：公开 config/`StepVerbose` 锁定三档 UCT 常数、相同 root schedule、
   `1/256` margin、实际 visits、V19 canonical bytes/SHA/ID；protocol 锁定新
   根域并拒绝全部旧 calibration roots。
2. GREEN：聚焦 bot、protocol、runner contract 和 Python evaluation 全绿；
   即时胜负、阻断、非法动作、完整 Greedy head、固定 schedule 及 L1-L3 trap
   保持通过。
3. 空闲机器为 L1-L3 各跑一个 125-state preliminary；要求 P95 `<=500 ms`、
   RSS `<4 GiB`、checksum 合法且 invalid 为零。
4. surviving profiles 与 L0 在新 Development 固定 128 roots、单 worker、双座
   对战 `one_step:v1`；至少一档 total `>=0.55` 且两个 seat 均 `>0.50`。
5. 每个 Development 合格档运行五个 fresh process；median 和任一 P95 均
   `<=500 ms`，RSS `<4 GiB`、checksum 一致且 invalid 为零。
6. 串行运行两次完整 4C-0B；要求 canonical JSON 逐字节一致、512 局、59,036
   roots、944,583 counterfactual pairs、41 类动作、W01-W16、10 个 cross-wonder
   contract、全部扩展流程且零反例；随后运行全部 enabled CTest。
7. 合格档在 Tune V19 R23 各运行一次并执行 selector；无合格档立即停止。
8. 唯一选中档在 Holdout V19 R23 运行一次；要求 total `>=0.55` 且两个 seat
   均 `>0.50`。失败时停止，不回退、不调参、不读取 Validation。
9. Holdout 通过后冻结 final V19，重跑信息、规则、生成器、Python AI、512/512
   PHP/C++ 差分、local syntax、Node、server/browser smoke 和 stress。
10. 对 OneStep、Greedy、冻结 50M PPO、Uniform 各运行 256-root 双座 Validation
    并独立复跑。OneStep 要求 total `>=0.55`、95% 下界 `>0.50`、双座
    `>0.50`；四组 rerun canonical hash 必须一致。

所有重 CPU 命令固定 `taskset -c 0-23`，构建最多 24 路。性能证据只在其他重 CPU
任务空闲时采集；所有场景固定 seed，base + Pantheon + Agora 始终启用。

## Recovery Boundaries

- preliminary 和新 Development 通过前不运行昂贵门禁；五轮性能、两次 4C-0B 与
  全量 CTest 通过前不读取 Tune；selector 前不读取 Holdout。
- Tune、Holdout 与最终门禁通过前不注册 final 或读取 Validation；Test roots
  始终禁止读取。
- 任一门禁失败即保留 ignored artifacts、提交停止证据并预注册下一恢复；不得
  放宽门槛、选择 schedule seed、复用旧 calibration roots 或分析失败校准单局。

## Pre-Validation Evidence

实现提交为 `e77b23d`，final token 提交为 `7c6c7a3`。L0-L3 Development
score 分别为 `0.5000000`、`0.5644531`、`0.5546875`、`0.4960938`；只有
L1、L2 同时通过总分和双座门槛。L1/L2 五轮性能的 median/max P95 分别为
`309.949765/429.815469 ms`、`307.315731/411.862728 ms`，最大 RSS 分别为
`76,615,680`、`75,763,712` bytes，checksum 稳定且非法/非有限计数为零。

两次校准前及两次 final 4C-0B 均逐字节得到
`6f9d705591558c97e1d611192884ff1c6248c8297f22574472137123aeda09a2`：
512 局、59,036 roots、944,583 counterfactual pairs、41 类动作、W01-W16、
10 个 cross-wonder contract、双 viewer/seat 且零反例。

合法 single-worker Tune 中，L1 为 `71/0/57`、score `0.5546875`、双座
`0.5625/0.546875`；L2 为 `66/0/62`、score `0.515625`、双座
`0.484375/0.546875`。Selection Contract V3 输入 SHA 为
`aec0b49f1d777681f8def92c9be966861bc3951d8588e62db396b6d8eb74f436`，
唯一选择 L1。single-worker Holdout 为 `77/0/51`、score `0.6015625`、双座
`0.625/0.578125`。曾误用 24 workers 的三次校准保留在 ignored
`invalid-workers24/`，不作为证据；纠正后的 canonical result hashes 与误跑
逐项一致。

final `ismcts:v19` 精确复用 L1 contract
`38d19912e2c9a480d3cd8970c8c737add52202493da05d9f92917a65a33546c0`
和 ID `0x38d19912e2c9a480`，只接受 Validation；Clang runner SHA 为
`ef305dad9d3fc62ee8ea005c0c9878fda4dc24638efcda772f4a315148448abf`。
冻结后 31/31 enabled CTest、244/244 Python AI、generator、512/512 PHP/C++
差分及 177/177 Node 测试通过。server/browser smoke 均固定 95 步到
`gameEnd`，Pantheon、Agora、10/10 扩展机制、双 viewer、刷新恢复、
fit-to-screen 和背景检查通过。截至本节证据冻结时，Validation/Test roots
尚未读取。

## Validation Stop Evidence

OneStep 首跑使用 Validation `[30000,30255]`、`256` roots、双座位、
`--root-batch-size 1 --workers 1`，于 `5,149.7 s` 完成。结果为
`282/4/226`、paired score `0.5546875`、95% CI
`[0.513671875,0.5947265625]`；seat 0/1 分别为
`0.62109375/0.48828125`，因此 seat 1 未满足严格 `>0.50` 门槛。终局为
民事/军事/科学/政治/平局 `303/52/115/38/4`。

canonical result SHA256 为
`ef1488a2f1ac425ef7576c7ca8c4330c4c866ca4699788d55ebe1b29cfe589ab`，
原始报告 SHA256 为
`e50e3a354d559de987f68c54003bc32399e908cc4c31c6db46148365d0661734`；
256 个 root 分片均完整提交。按 Recovery Boundaries 立即停止，未运行
OneStep 复跑及 Greedy、50M PPO、Uniform Validation，未读取 Test roots，
也未分析 Validation 单局或据此调整 V19。

## Completion Evidence

最终报告必须记录实现和证据 commit、Clang/runner hash、固定 schedule、四档
policy bytes/SHA/ID、Development/Tune/Holdout/Validation W/D/L、区间、双座、
五类终局、latency/RSS、4C-0B hash/count、差分/local/stress、所有失败与静态
限制，并提供 requirement-to-evidence checklist。原始报告只保留在 ignored
`artifacts/`。
