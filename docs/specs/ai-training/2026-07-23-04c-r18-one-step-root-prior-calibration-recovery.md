# 阶段 4C-R18：OneStep 根先验与双校准恢复

状态：已执行，Development 未通过（2026-07-23）

## Problem Statement

R17 的完整 Greedy head L2 在 Development 达到 total/seat 0/seat 1
`0.578125/0.562500/0.593750`，但 Tune 仅为
`0.484375/0.500000/0.468750`，一次性 Holdout 仅为
`0.4921875/0.546875/0.437500`。V13 根选择完全丢弃 OneStep 数值，只比较每个
根动作 32 次模拟的 search mean；Development 的单块通过没有跨 root 泛化。
本恢复只使用这些聚合值和公开合同，不读取失败 Holdout 单局记录。

## Fixed Policy Contract

候选升级为 `ismcts:v14`。对每个保留根动作计算：

```text
posterior =
  (root_prior_visits * one_step_value + search_visits * search_mean) /
  (root_prior_visits + search_visits)
```

根动作仍按 OneStep 从优到劣排列，posterior 同分仍保留前者。先验只参与最终根
选择，不进入 UCT tree、不增加 simulations，也不改变 tactical proof、legal gate
或信息边界。多动作根的 verbose 为每个动作公开 `root_posterior_value`，顶层公开
`root_prior_visits`；单动作根直接返回且 simulations 为零。

固定矩阵只比较先验强度：

| Profile | Top-K | Rounds/action | Max simulations | Prior visits | Search weight |
| --- | ---: | ---: | ---: | ---: | ---: |
| L0 | 1 | 0 | 0 | 0 | 0 |
| L1 | 2 | 32 | 64 | 96 | 0.25 |
| L2 | 2 | 32 | 64 | 32 | 0.50 |
| L3 | 2 | 32 | 64 | 0 | 1.00 |

所有档位 maximum choice depth 为 8、proof transitions/root action 为 256、
override margin 为 0。继续使用 R16 固定
`kIsmctsScheduleId = 0x5343484544554c31`、V13 全新非根信息集 Greedy head 和
parallel indexed aggregation。canonical bytes 固定记录：

```text
ismcts:v14
root-prior=one-step-pseudocount-v1
root-prior-visits=<profile value>
root-selection=posterior-mean-guidance-order-v1
```

其余规则、belief、Greedy、OneStep、DuelHeuristic、动作排序、UCT、叶值、随机流、
schema/hash 和信息边界不变。

## Root Domains

| Set | Roots | Rule |
| --- | --- | --- |
| Development | `[20000,20063]` | 只作 V14 首块 go/no-go |
| Sealed V1-R17 | `[20064,21919]` | 永久拒绝 |
| Tune V14 R18 | `[21920,21983]` | 合格档各一次，并作独立强度确认 |
| Holdout V14 R18 | `[21984,22047]` | selector 选中档一次 |
| Validation | `[30000,30255]` | final V14 冻结后才可读取 |
| Test | `[40000,48191]` | 阶段 4C 禁止读取 |

校准 token 只接受上述 Development、Tune 和 Holdout。Holdout 通过后才能注册唯一
final `ismcts:v14`；final token 只接受 Validation。

## Selection Contract V3

selection input 升级为 version 3，输出使用 `ismcts-selection:v3`。候选除既有
Development、战术、闭包、五轮性能门禁外，Tune 也必须 total `>=0.55` 且两个
seat 均 `>0.50`。selector 从 Tune 确认合格档选择最高 paired score；`0.01`
内依次选择 median P95 更低、policy ID 更小者。Tune 失败档保留报告但不得参与
选择；没有确认合格档立即停止，不读取 Holdout。

## TDD and Acceptance Order

1. RED：公开 `StepVerbose` fixture 锁定 posterior 公式、先验保留/覆盖行为、四档
   配置、V14 canonical bytes/SHA/ID；protocol 锁定新根域；selector V2 尚会接受
   Tune 弱档。
2. GREEN：聚焦 bot、protocol、runner contract 和 Python evaluation 全绿；
   即时胜负、阻断、trap、非法动作、全 Greedy head 与固定 schedule 测试不变。
3. 空闲机器为 L1-L3 各跑一个 preliminary 125-state process；要求 P95
   `<=500 ms`、RSS `<4 GiB`、checksum 合法且 invalid 为零。
4. surviving profiles 与 L0 在 Development 固定 64 roots、单 worker、双座对战
   `one_step:v1`；至少一档 total `>=0.55` 且两个 seat 均 `>0.50`。
5. 每个 Development 合格档运行五个 fresh process；median 与任一 P95 均
   `<=500 ms`，RSS `<4 GiB`、checksum 一致且 invalid 为零。
6. 串行运行两次完整 4C-0B 并要求 canonical JSON 逐字节一致、512 局、
   59,036 roots、944,583 counterfactual pairs、41 类动作、W01-W16、10 个
   cross-wonder contract、全部扩展流程且零反例；随后运行全部 enabled CTest。
7. 合格档在 Tune V14 R18 各运行一次；只把满足 Selection Contract V3 强度确认
   的档位交给 selector。无合格档立即停止。
8. 唯一选中档在 Holdout V14 R18 运行一次；要求 total `>=0.55` 且两个 seat
   均 `>0.50`。失败时停止，不回退、不调参、不读取 Validation。
9. Holdout 通过后冻结 final V14，重跑信息、规则、生成器、Python AI、512/512
   PHP/C++ 差分、local syntax、Node、server/browser smoke 和 stress。
10. 对 OneStep、Greedy、冻结 50M PPO、Uniform 各运行 256-root 双座 Validation
    并独立复跑。OneStep 要求 total `>=0.55`、95% 下界 `>0.50`、双座
    `>0.50`；四组 rerun canonical hash 必须一致。

所有重 CPU 命令固定 `taskset -c 0-23`，构建最多 24 路。性能证据只在其他重 CPU
任务空闲时采集；所有场景固定 seed，base + Pantheon + Agora 始终启用。

## Execution Evidence

`32482de` 按 RED→GREEN 实现 V14 根 posterior、四档 prior、Selection Contract
V3 和新根域。聚焦 bot、protocol、runner contract 3/3 与 Python evaluation
25/25 通过；四档 canonical SHA256/ID 经 runner 独立复算一致。Clang 17 Release
runner SHA256 为
`35646fabfd29e4e4c9a098083234e1bade41f19c09e201de70e99879c032b4c9`。

空闲机器上的 preliminary 均满足 P95 `<=500 ms`、RSS `<4 GiB` 且
illegal/non-finite 为零：

| Profile | P95 ms | Max ms | Peak RSS B | Checksum |
| --- | ---: | ---: | ---: | --- |
| L1 | 125.086453 | 199.945694 | 70,356,992 | `771abbfcd1f41214` |
| L2 | 129.177222 | 182.448325 | 70,557,696 | `2d6561daf8d21d75` |
| L3 | 140.245197 | 202.050116 | 70,643,712 | `07d2cba696228522` |

四档随后在 Development `[20000,20063]` 完成固定 64 对、128 局：

| Profile | W/D/L | Total | Seat 0 | Seat 1 | Terminal C/M/S/P/D | Wall s |
| --- | --- | ---: | ---: | ---: | --- | ---: |
| L0 | 63/2/63 | 0.50000000 | 0.5078125 | 0.4921875 | 83/10/24/9/2 | 294.7 |
| L1 | 60/1/67 | 0.47265625 | 0.4765625 | 0.4687500 | 96/9/18/4/1 | 533.5 |
| L2 | 62/1/65 | 0.48828125 | 0.4843750 | 0.4921875 | 83/8/29/7/1 | 538.6 |
| L3 | 61/0/67 | 0.47656250 | 0.4218750 | 0.5312500 | 69/13/27/19/0 | 512.5 |

L0-L3 canonical result SHA256 依次为
`225f0abb9689c4b40e0ffd2719d2081d817f39fdb7ee8e3abe2b4e72f35dda58`、
`58e5d04a83e82f5b7b0695cace10ada6e4d7b73a04921cbe460ef56d8c6b7800`、
`879e48be83340025b5d1d740e4a86795abb2bea4d9b19dd414b992a489f0585a`、
`57393efeb389a5eddb1111cf28c5f4c28c791047b27c5c905a44d28ec4b7e2aa`；
报告文件 SHA256 依次为
`624e6523f357507ebe08a0e1a4dae843132d869f8af3224e5c9f864f38200735`、
`6643b0723f80d9a9e013194a648c944b855c8d907f379000e344e17dc0259e4b`、
`3f810404408919d361fe115c560a9154748d7f481404bdc81ed051e78bd95930`、
`d5067f4837dad8e411bc76ee36d09bdaedb7bb0f6a87b255e65526f7da8dbfbc`。

没有档位达到 total `>=0.55` 且两个 seat 均 `>0.50`，因此按预注册协议停止。
没有运行五轮性能、4C-0B、全量 CTest、Tune、selector 或 Holdout，没有注册 final
V14，也没有读取 Validation/Test roots。

## Recovery Boundaries

- preliminary 和 Development 通过前不运行昂贵门禁；五轮性能、两次 4C-0B 与
  全量 CTest 通过前不读取 Tune；selector 前不读取 Holdout。
- Tune、Holdout 与最终门禁通过前不注册 final 或读取 Validation；Test roots
  始终禁止读取。
- 任一门禁失败即保留 ignored artifacts、提交停止证据并预注册下一恢复；不得
  放宽门槛、选择 schedule seed、复用旧 calibration roots 或分析失败 Holdout
  单局记录。

## Completion Evidence

最终报告必须记录实现和证据 commit、Clang/runner hash、固定 schedule、四档
policy bytes/SHA/ID、Development/Tune/Holdout/Validation W/D/L、区间、双座、
五类终局、latency/RSS、4C-0B hash/count、差分/local/stress、所有失败与静态
限制，并提供 requirement-to-evidence checklist。原始报告只保留在 ignored
`artifacts/`。
