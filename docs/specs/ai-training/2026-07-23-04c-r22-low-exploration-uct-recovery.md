# 阶段 4C-R22：低探索 UCT 恢复

状态：聚焦 trap 门禁失败，已停止（2026-07-23）

## Problem Statement

R21 在全新 Development `[22304,22431]` 上证明非零 root minimum advantage 能
改善稳定性，但 L1-L3 total 仅为 `0.50390625/0.529296875/0.53125000`，没有
档位满足 total `>=0.55` 且两个 seat 均 `>0.50`。本恢复只使用这些聚合结果和
公开合同，不读取 R21 单局记录。

V17 内部 UCT 探索常数仍固定为 `sqrt(2)`。非终局叶值却是
`tanh((player_score-opponent_score)/8192)`，常见启发式差异远小于终局
`+1/-1`；在 128 visits 下，`sqrt(2) * sqrt(log(N)/n)` 会长期压过叶值差。
完整 Greedy head 只决定新信息集的第一次展开，之后过大的探索项仍会稀释该指引。
R22 只比较更低的 UCT 探索常数，不改变规则、启发式、belief 或根选择。

R21 的 Development/Tune/Holdout 块全部永久封存。R22 使用一块新的 128-root
Development，再保留独立的 64-root Tune 和 Holdout。

## Fixed Policy Contract

候选升级为 `ismcts:v18`。四档固定如下：

| Profile | Top-K | Rounds/action | Simulations | Root margin | UCT exploration |
| --- | ---: | ---: | ---: | ---: | ---: |
| L0 | 1 | 0 | 0 | 0 | 0 |
| L1 | 2 | 128 | 256 | `1/64` | 0 |
| L2 | 2 | 128 | 256 | `1/64` | `1/8` |
| L3 | 2 | 128 | 256 | `1/64` | `1/4` |

多动作内部信息集先完整展开每个动作一次；之后仍按
`mean + c * sqrt(log(parent_visits) / action_visits)` 选择，精确同分按 Action ID。
L1-L3 差异只有 `c`。根节点继续使用配对 sample rounds 和 minimum advantage
选择，不使用 UCT。

choice depth 8、proof transitions/root action 256、Top-2、完整 Greedy head、
固定 schedule ID `0x5343484544554c31`、belief/chance 配对、叶值、根证明、
动作排序、规则、schema/hash 和信息边界保持 V17 不变。canonical bytes 固定记录：

```text
ismcts:v18
uct=<0|1/8|1/4>
root-override-margin=<0|1/64>
root-selection=paired-search-mean-minimum-advantage-v1
```

`IsmctsConfig` 和 `StepVerbose` 必须公开精确 UCT exploration；参数仍为编译期
常量，不新增依赖、运行时开关或抽象。

## Root Domains

| Set | Roots | Rule |
| --- | --- | --- |
| Sealed V1-R21 calibration | `[20000,22559]` | 永久拒绝 |
| Development V18 R22 | `[22560,22687]` | 四档 go/no-go，128 roots |
| Tune V18 R22 | `[22688,22751]` | 合格档各一次并确认强度 |
| Holdout V18 R22 | `[22752,22815]` | selector 选中档一次 |
| Validation | `[30000,30255]` | final V18 冻结后才可读取 |
| Test | `[40000,48191]` | 阶段 4C 禁止读取 |

校准 token 只接受上述 Development、Tune 和 Holdout。Holdout 通过后才能注册
唯一 final `ismcts:v18`；final token 只接受 Validation。

## Selection Contract

继续使用 Selection Contract V3。只有 Development、L1-L3 trap、闭包、五轮性能
和 Tune 均合格的档位可选。Development 和 Tune 均必须 total `>=0.55` 且两个
seat 均 `>0.50`；最高 Tune paired score 获选，`0.01` 内依次选择 median P95
更低、policy ID 更小者。无 Tune 确认合格档立即停止，不读取 Holdout。

## TDD and Acceptance Order

1. RED：公开 config/`StepVerbose` 锁定三档 UCT 常数、相同 root schedule、
   root margin、实际 visits、V18 canonical bytes/SHA/ID；protocol 锁定新根域并
   拒绝全部旧 calibration roots。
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
7. 合格档在 Tune V18 R22 各运行一次，只把满足 Selection Contract V3 的档位交给
   selector。无合格档立即停止。
8. 唯一选中档在 Holdout V18 R22 运行一次；要求 total `>=0.55` 且两个 seat
   均 `>0.50`。失败时停止，不回退、不调参、不读取 Validation。
9. Holdout 通过后冻结 final V18，重跑信息、规则、生成器、Python AI、512/512
   PHP/C++ 差分、local syntax、Node、server/browser smoke 和 stress。
10. 对 OneStep、Greedy、冻结 50M PPO、Uniform 各运行 256-root 双座 Validation
    并独立复跑。OneStep 要求 total `>=0.55`、95% 下界 `>0.50`、双座
    `>0.50`；四组 rerun canonical hash 必须一致。

所有重 CPU 命令固定 `taskset -c 0-23`，构建最多 24 路。性能证据只在其他重 CPU
任务空闲时采集；所有场景固定 seed，base + Pantheon + Agora 始终启用。

## Execution Evidence

TDD RED 先证明 V17 公开 config 不包含 UCT 字段。最小 V18 实现随后在既有多步
trap 上失败，因此没有提交生产代码：

| Profile | UCT | Margin | Selected | Required | Search means `(building 35, divinity 15)` |
| --- | ---: | ---: | --- | --- | --- |
| L1 | 0 | `1/64` | divinity 15 | building 35 | `(-0.06469948191151742, -0.053153043198713563)` |
| L2 | `1/8` | `1/64` | divinity 15 | building 35 | `(-0.05729122545894034, -0.06513425465479245)` |

L1 的低探索续步直接把失败动作估得更高；L2 虽把正确动作估高
`0.00784302919585211`，仍不足以越过 `1/64`。任一失败已足以停止，故没有继续
运行 L3、preliminary 或 Development，也没有读取 Tune、Holdout、Validation
或 Test roots。失败日志 SHA256 为
`f568c7bb2f2ae3f29902b9fb64eee69f853ff46181adb16e6e8851ecba00490d` 和
`a6164c4f72c295306fd43b71c358f6af1dcdfd366af347e536d2c6166bb0fc92`。
未通过实现已撤销；恢复后的 V17 `duel_bot_test` 与
`duel_evaluation_protocol_test` 均通过。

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
