# 阶段 4C-R21：配对搜索最小优势恢复

状态：Development 强度门禁失败，已停止（2026-07-23）

## Problem Statement

R20 的 V16 L1 在 Development `[20000,20063]` 达到 total/seat 0/seat 1
`0.5546875/0.5468750/0.5625000`，但在独立 Tune `[22176,22239]` 仅为
`0.5078125/0.5625000/0.4531250`。本恢复只使用这些聚合结果和公开合同，不读取
失败 Tune 的单局记录。

V16 对配对 search mean 使用 margin `0`：只要替代动作的估计均值比 OneStep
guidance 高超过 `1e-12` 就覆盖。该规则会把有限样本噪声当作真实优势。历史 R19
RED 已证明既有多步 trap 的替代动作约领先 `0.0167`，所以 R21 只在该上界内
比较三个非零最小优势，不改变搜索树、规则或启发式。

旧 Development 已被 R1-R20 反复观察，不能继续充当泛化证据。R21 将其永久
封存，改用一块全新的 128-root Development；Tune 和 Holdout 仍各为独立
64-root 块。

## Fixed Policy Contract

候选升级为 `ismcts:v17`。四档固定如下：

| Profile | Top-K | Rounds/action | Max simulations | Choice depth | Minimum advantage |
| --- | ---: | ---: | ---: | ---: | ---: |
| L0 | 1 | 0 | 0 | 8 | 0 |
| L1 | 2 | 128 | 256 | 8 | `1/256` |
| L2 | 2 | 128 | 256 | 8 | `1/128` |
| L3 | 2 | 128 | 256 | 8 | `1/64` |

对按 OneStep 从优到劣排列的配对 search mean，默认选择第一个动作。替代动作必须
严格大于 guidance mean 加本档 minimum advantage 和 `1e-12` 才能覆盖；多个
合格动作仍按 search mean、再按 guidance 顺序选择。L1-L3 使用完全相同的
128-round schedule，差异只有 minimum advantage。

proof transitions/root action 固定为 256。完整 Greedy head、固定 schedule ID
`0x5343484544554c31`、belief/chance 配对、UCT、叶值、Top-2、根证明、动作排序、
规则、schema/hash 和信息边界保持 V16 不变。canonical bytes 固定记录：

```text
ismcts:v17
root-override-margin=<0|1/256|1/128|1/64>
root-prior=none
root-selection=paired-search-mean-minimum-advantage-v1
```

参数仍为编译期常量，不新增依赖、运行时开关或抽象。

## Root Domains

| Set | Roots | Rule |
| --- | --- | --- |
| Sealed V1-R20 calibration | `[20000,22303]` | 永久拒绝 |
| Development V17 R21 | `[22304,22431]` | 四档 go/no-go，128 roots |
| Tune V17 R21 | `[22432,22495]` | 合格档各一次并确认强度 |
| Holdout V17 R21 | `[22496,22559]` | selector 选中档一次 |
| Validation | `[30000,30255]` | final V17 冻结后才可读取 |
| Test | `[40000,48191]` | 阶段 4C 禁止读取 |

校准 token 只接受上述 Development、Tune 和 Holdout。Holdout 通过后才能注册
唯一 final `ismcts:v17`；final token 只接受 Validation。

## Selection Contract

继续使用 Selection Contract V3。只有 Development、L1-L3 trap、闭包、五轮性能
和 Tune 均合格的档位可选。Development 和 Tune 均必须 total `>=0.55` 且两个
seat 均 `>0.50`；最高 Tune paired score 获选，`0.01` 内依次选择 median P95
更低、policy ID 更小者。无 Tune 确认合格档立即停止，不读取 Holdout。

## TDD and Acceptance Order

1. RED：公开 config/`StepVerbose` 锁定四档 margin、相同 schedule、实际 visits、
   严格覆盖边界、V17 canonical bytes/SHA/ID；protocol 锁定新根域并拒绝全部旧
   calibration roots。
2. GREEN：聚焦 bot、protocol、runner contract 和 Python evaluation 全绿；
   即时胜负、阻断、非法动作、完整 Greedy head、固定 schedule 及 L1-L3 trap
   保持通过。
3. 空闲机器为 L1-L3 各跑一个 125-state preliminary；要求 P95 `<=500 ms`、
   RSS `<4 GiB`、checksum 合法且 invalid 为零，失败档不进入 Development。
4. surviving profiles 与 L0 在新 Development 固定 128 roots、单 worker、双座
   对战 `one_step:v1`；至少一档 total `>=0.55` 且两个 seat 均 `>0.50`。
5. 每个 Development 合格档运行五个 fresh process；median 和任一 P95 均
   `<=500 ms`，RSS `<4 GiB`、checksum 一致且 invalid 为零。
6. 串行运行两次完整 4C-0B；要求 canonical JSON 逐字节一致、512 局、59,036
   roots、944,583 counterfactual pairs、41 类动作、W01-W16、10 个 cross-wonder
   contract、全部扩展流程且零反例；随后运行全部 enabled CTest。
7. 合格档在 Tune V17 R21 各运行一次，只把满足 Selection Contract V3 的档位交给
   selector。无合格档立即停止。
8. 唯一选中档在 Holdout V17 R21 运行一次；要求 total `>=0.55` 且两个 seat
   均 `>0.50`。失败时停止，不回退、不调参、不读取 Validation。
9. Holdout 通过后冻结 final V17，重跑信息、规则、生成器、Python AI、512/512
   PHP/C++ 差分、local syntax、Node、server/browser smoke 和 stress。
10. 对 OneStep、Greedy、冻结 50M PPO、Uniform 各运行 256-root 双座 Validation
    并独立复跑。OneStep 要求 total `>=0.55`、95% 下界 `>0.50`、双座
    `>0.50`；四组 rerun canonical hash 必须一致。

所有重 CPU 命令固定 `taskset -c 0-23`，构建最多 24 路。性能证据只在其他重 CPU
任务空闲时采集；所有场景固定 seed，base + Pantheon + Agora 始终启用。

## Execution Evidence

`af2a2d1` 按 RED→GREEN 实现 V17。聚焦 bot、protocol、runner contract 3/3 与
Python evaluation 25/25 通过。Clang 17 Release runner SHA256 为
`23fe154abef35ca519461f50e18df7a79006600508a9d904040ded091454b208`。

| Profile | Policy contract SHA256 | Policy ID |
| --- | --- | --- |
| L0 | `8c18d2dce6ab859ac4683e97de87b2c6c91ad3be1ffd8d5acab93dafbc12bceb` | `0x8c18d2dce6ab859a` |
| L1 | `c78900225d9853a9ef4803ecaa22a112f281f2451d5caeaa92da3d57062372e1` | `0xc78900225d9853a9` |
| L2 | `5381448340dba24f38378248298309114f20eceb632bdde60b6650f7b26356d4` | `0x5381448340dba24f` |
| L3 | `301ee43673e99128182d3c4338a3604b11f81963e4f6ca97772d147c42183023` | `0x301ee43673e99128` |

空闲机器上的 preliminary 均满足 P95 `<=500 ms`、RSS `<4 GiB`，且非法动作和
非有限值均为零：

| Profile | P50/P95/max ms | Peak RSS B | Checksum |
| --- | --- | ---: | --- |
| L1 | `180.165384/318.990035/442.412470` | 411,938,816 | `048be6c2ef7b8e45` |
| L2 | `174.118837/314.545838/415.191792` | 411,586,560 | `e91b9cce6d3575f6` |
| L3 | `171.738225/308.890823/408.840292` | 411,697,152 | `93780969203ddd54` |

四档随后在新 Development `[22304,22431]` 完成 128 对、256 局：

| Profile | W/D/L | Total | Seat 0 | Seat 1 | Terminal C/M/S/P/D | Wall s | Canonical result SHA256 |
| --- | --- | ---: | ---: | ---: | --- | ---: | --- |
| L0 | 128/0/128 | 0.500000000 | 0.5234375 | 0.4765625 | 172/22/46/16/0 | 607.6 | `e0920a3c2e3ce9f36926a67b89ef71c59a80a51febcd81036c2b932a8f8f108f` |
| L1 | 127/4/125 | 0.503906250 | 0.5312500 | 0.4765625 | 142/31/60/19/4 | 2659.2 | `c21130d08cfb2cfccb75501577328379c42f41e84114a6d149ea66033cecc2c5` |
| L2 | 135/1/120 | 0.529296875 | 0.5273438 | 0.5312500 | 157/26/56/16/1 | 2612.1 | `9766460c3b0e08e71aa2ceba93d084cb4dd9f7f9db0cf43ff012b691d7be7584` |
| L3 | 135/2/119 | 0.531250000 | 0.5625000 | 0.5000000 | 160/26/55/13/2 | 2611.4 | `9df65e8013ed28b9b4d05e06e4789abc874c5b87664fb2af906cc4af11c81551` |

L0-L3 报告文件 SHA256 依次为
`07fe552e3ba611341e7b3ae00a50dd4f05f56cd206ea0cffe430aa23a5f633ac`、
`3cedf0e26a09956b23eef97a5e259a9686140a0302e8801e7cc0131bace02c0c`、
`7625c3cf3a229f16c10a3da77bf3038d9f91fbb763b780a43033f9060166983c`、
`f3966f346eba331025c095b0acd550d86aa203e37cac62cf4dcb6d67a7517496`。

更大的 minimum advantage 改善了 total 和座位平衡，但 L3 的 seat 1 仍恰为
`0.50`，且所有搜索档 total 均低于 `0.55`。R21 因此按预注册规则停止；没有
运行五次正式性能、两次 4C-0B、全量 CTest、Tune 或 selector，没有读取
Holdout、Validation 或 Test roots，也没有注册 final policy。

## Recovery Boundaries

- preliminary 和新 Development 通过前不运行昂贵门禁；五轮性能、两次 4C-0B 与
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
