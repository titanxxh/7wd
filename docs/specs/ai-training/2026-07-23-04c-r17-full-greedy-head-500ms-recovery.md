# 阶段 4C-R17：500ms 下恢复完整 Greedy Head

状态：Holdout 未通过，已停止（2026-07-23）

## Problem Statement

R16 已将内部 belief/chance 采样与 policy ID 解耦，但 L0-L3 在 Development
`[20000,20063]` 上的 total 仅为
`0.50000000/0.48437500/0.48828125/0.42578125`，没有档位同时达到 total
`>=0.55` 且两个 seat 均 `>0.50`。R16 未读取 Tune、Holdout、Validation 或
Test。

历史 V5 的独立变化是为每个新内部信息集计算 observation-closed Greedy head。
其 L2 在相同 Development 上达到 total `0.578125`、seat 0 `0.546875`、seat 1
`0.609375`，但五轮 median/max P95 `174.207575/181.625895 ms` 超过当时
`80/100 ms` 门槛，因而未读取 Tune。用户现已将单动作 P95 门槛放宽为
`500 ms`，所以优先恢复这项已有强度证据的语义，不新增搜索算法。

## Fixed Policy Contract

候选升级为 `ismcts:v13`。每个首次插入搜索树的非根 information-state node
都使用现有 one-world、无 opponent-threat 的 Greedy selector 排列 expansion
head。评分继续使用确定性的 parallel indexed aggregation；共享 node 只评分一次。
多动作根满足 `greedy_head_nodes == expanded_nodes - 1`，且不超过实际
simulations；单动作根两者均为零。

恢复 V5 的固定矩阵，并继续使用 R16 的
`kIsmctsScheduleId = 0x5343484544554c31`：

| Profile | Top-K | Rounds/action | Max simulations | Max choice depth | Override margin |
| --- | ---: | ---: | ---: | ---: | ---: |
| L0 | 1 | 0 | 0 | 8 | 0 |
| L1 | 2 | 32 | 64 | 8 | 0 |
| L2 | 2 | 32 | 64 | 8 | `1/32` |
| L3 | 4 | 16 | 64 | 8 | `1/16` |

proof transitions/root action 固定为 256。canonical bytes 记录
`expansion=all-new-information-set-greedy-head-v1`，其余规则、belief、
DuelHeuristic、OneStep、Greedy、根证明、根 guidance、动作排序、paired schedule、
UCT、叶值、chance stream 和信息边界不变。不增加依赖、运行时参数或跨决策缓存。

## Root Domains

| Set | Roots | Rule |
| --- | --- | --- |
| Development | `[20000,20063]` | 只作 V13 go/no-go，固定双座位 |
| Sealed V1-R16 | `[20064,21791]` | 永久拒绝 |
| Tune V13 R17 | `[21792,21855]` | 合格档各一次 |
| Holdout V13 R17 | `[21856,21919]` | selector 选中档一次 |
| Validation | `[30000,30255]` | final V13 冻结后才可读取 |
| Test | `[40000,48191]` | 阶段 4C 禁止读取 |

校准 token 只接受 Development、Tune V13 R17 和 Holdout V13 R17。Holdout 通过后
才能注册唯一 final `ismcts:v13`；final token 只接受 Validation。

## TDD and Acceptance Order

1. RED：公开 `StepVerbose` fixture 锁定每个新非根 node 都有 Greedy head、四档
   矩阵、V13 canonical bytes/SHA/ID 和新根域；V12 的有界 head 实现失败。
2. GREEN：聚焦 bot、protocol、runner contract 和 18 项 Python evaluation
   测试全绿；即时胜负、阻断、trap、非法动作和固定 schedule 测试不变。
3. 空闲机器上为 L1-L3 各跑一个 preliminary 125-state process；要求 P95
   `<=500 ms`、RSS `<4 GiB`、checksum 合法且 invalid 为零。
4. surviving profiles 与 L0 在 Development 使用固定 roots、单 worker、双座位
   对战 `one_step:v1`。至少一档必须 total `>=0.55` 且两个 seat 均 `>0.50`。
5. 每个 Development 合格档运行五个 fresh 125-state process；median P95 和任一
   P95 均须 `<=500 ms`，RSS `<4 GiB`、checksum 五轮一致且 invalid 为零。
6. 串行运行两次完整 4C-0B，要求 canonical JSON 逐字节一致、512 局、59,036
   roots、944,583 counterfactual pairs、41 类动作、W01-W16、10 个
   cross-wonder contract、全部扩展流程且零反例；随后运行全部 enabled CTest。
7. 仅全部门禁合格档在 Tune V13 R17 各运行一次。最高 paired score 获选；
   `0.01` 内依次选择 median P95 更低、policy ID 更小者。
8. 唯一选中档在 Holdout V13 R17 运行一次；要求 total `>=0.55` 且两个 seat
   均 `>0.50`。失败时停止，不回退、不调参、不读取 Validation。
9. Holdout 通过后冻结 final V13，重跑信息、规则、生成器、Python AI、512/512
   PHP/C++ 差分、local syntax、Node、server/browser smoke 和 stress。
10. 对 OneStep、Greedy、冻结 50M PPO、Uniform 各运行 256-root 双座 Validation
    并独立复跑。OneStep 要求 total `>=0.55`、95% 下界 `>0.50`、双座
    `>0.50`；四组 rerun canonical hash 必须一致。

所有重 CPU 命令固定 `taskset -c 0-23`，构建最多 24 路。性能证据只在其他重 CPU
任务空闲时采集。所有场景固定 seed，base + Pantheon + Agora 始终启用。

## Execution Evidence

`b8b902f` 按 RED→GREEN 实现 V13。聚焦 bot、protocol、runner contract 和
18 项 Python evaluation 测试通过。空闲机器 preliminary 的 L1/L2/L3 P95 分别为
`117.997930/126.788700/129.567864 ms`，peak RSS 均低于 `72 MB`，非法动作和
非有限值均为零。

四档随后在 Development `[20000,20063]` 上完成 64 对、128 局：

| Profile | W/D/L | Total | Seat 0 | Seat 1 | Terminal C/M/S/P/D | Wall s |
| --- | --- | ---: | ---: | ---: | --- | ---: |
| L0 | 63/2/63 | 0.5000000 | 0.5078125 | 0.4921875 | 83/10/24/9/2 | 297.0 |
| L1 | 61/0/67 | 0.4765625 | 0.4218750 | 0.5312500 | 69/13/27/19/0 | 515.0 |
| L2 | 74/0/54 | **0.5781250** | **0.5625000** | **0.5937500** | 91/8/21/8/0 | 519.0 |
| L3 | 68/0/60 | 0.5312500 | 0.5312500 | 0.5312500 | 88/10/26/4/0 | 465.6 |

仅 L2 合格。其五轮 P95 为 `134.260669`、`117.802996`、`129.682511`、
`125.309697`、`129.106451 ms`，median/max P95 为
`129.106451/134.260669 ms`，peak RSS 为 `73,449,472 B`；checksum 均为
`6bb7490c607d33ca`，非法动作和非有限值均为零。

两次完整 4C-0B canonical JSON 逐字节一致，文件 SHA256 均为
`dbc4cf2ebdf917871a25203e85e788b07eb410e3182eaeb7299aae31cd7992a0`。
每份覆盖 512 局、59,036 个决策根、944,583 个反事实对、41 类动作、
W01-W16、10 个 cross-wonder contract 和全部扩展流程，双层 counterexample
均为空。首次运行本体成功后，包装脚本因误用 zsh 只读变量 `status` 返回 1，
但完整 JSON 已被严格解析并与第二次成功退出的 794 秒运行逐字节核对；该包装错误
不作为测试失败或被静默忽略。全量 enabled CTest 31/31 通过，用时
`2782.02 s`，其中 `duel_mccfr_subgame_test` 为 `2389.08 s`；283 项上游测试
保持 Disabled。runner SHA256 为
`8631be599b6d9cace8adcabb2415aff3e6bb73ae70ceeee1945f48c551fee523`。

L2 在 Tune `[21792,21855]` 完成 62/0/66，total/seat 0/seat 1 为
`0.484375/0.500000/0.468750`，canonical result SHA256 为
`f2c1d75875d1d5622653dd3c94720feb3e038f8d1025576c2b734c37d6c89d13`。
仅 L2 符合 Development、性能、战术和闭包资格，selector 因而机械选中 L2；
selection input/closure canonical SHA256 分别为
`240a24b6d0f6eb5cdd8ad1ff3834b5fdb60d3ea45cc13b6ac6442cf956db4355`/
`d0d508f6aa9822a8fd98acd2c781656f6ca88fde14b32189d70252c4244401fe`。

机械选中的 L2 随后在 Holdout `[21856,21919]` 唯一运行一次，完成 64 对、
128 局，W/D/L 为 `63/0/65`，total/seat 0/seat 1 为
`0.4921875/0.546875/0.437500`，民事/军事/科学/政治/平局终局为
`91/15/14/8/0`。canonical result/report file SHA256 分别为
`bf1827d3e3053a2c2e63af4fe5749bd44d6e7327744a9af11f707006ca209dd9`/
`dffa09e803dfd993733b37f3695efa3ea9e9ae2b9f63989234675af2a83ae3e4`。
该结果不满足冻结门槛，V13 因此停止；没有回退、注册 final token 或读取
Validation/Test roots，也没有使用 Holdout 单局记录设计后续恢复。

## Recovery Boundaries

- preliminary 和 Development 通过前不运行昂贵门禁；五轮性能、两次 4C-0B 与
  全量 CTest 通过前不读取 Tune；selector 前不读取 Holdout。
- Holdout 与完整最终门禁通过前不注册 final 或读取 Validation；Validation 结果
  不得改变策略；Test roots 始终禁止读取。
- 任一门禁失败即保留 ignored artifacts、提交停止证据并预注册下一恢复；不得
  放宽门槛、选择 schedule seed、复用旧 calibration roots 或分析失败 Holdout
  单局记录。

## Completion Evidence

最终报告必须记录实现和证据 commit、Clang/runner hash、固定 schedule ID、四档
policy bytes/SHA/ID、Development/Tune/Holdout/Validation W/D/L、区间、双座、
五类终局、latency/RSS、4C-0B hash/count、差分/local/stress、失败与静态限制，
并提供 requirement-to-evidence checklist。原始报告只保留在 ignored artifacts。
