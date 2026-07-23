# 阶段 4C-R15：扩大搜索预算的强度恢复

状态：已按预注册顺序停止（2026-07-23）

## Problem Statement

R14 的 `ismcts:v9` L1 通过 Development、500ms 性能、4C-0B、CTest 和 Tune，
但在一次性 Holdout `[21472,21535]` 上仅为 `61/0/67`，total/seat 0/seat 1
为 `0.4765625/0.578125/0.375`，未达到冻结门槛。该恢复只使用上述聚合结果和
公开 Development/Tune 证据，不读取或分析 Holdout 单局记录。

此前所有强度恢复都受 `80 ms` 门槛约束，搜索档最多执行 64 simulations；用户已
明确接受 `500 ms`。R15 因此只扩大固定搜索预算并比较深度，不修改规则、belief、
DuelHeuristic、OneStep、Greedy、根证明、根动作排序、扩展策略、UCT 常数、叶值、
随机流或可见信息边界。

取消且未实现的 R13 已占用 V10 规格名；R15 使用新的 policy contract 版本
`ismcts:v11`，不得复用任何 V9/V10 hash 或 calibration 数据。

## Fixed Candidate Matrix

| Profile | Top-K | Rounds/action | Max simulations | Max choice depth | Override margin |
| --- | ---: | ---: | ---: | ---: | ---: |
| L0 | 1 | 0 | 0 | 8 | 0 |
| L1 | 2 | 64 | 128 | 8 | 0 |
| L2 | 2 | 128 | 256 | 8 | 0 |
| L3 | 2 | 128 | 256 | 12 | 0 |

每档 proof transitions/root action 固定为 256。实际 simulations 等于保留动作数
乘以 rounds/action，不能超过表中 max；单动作根仍直接返回。所有其他 canonical
字段与 V9 相同，仅 policy 首行、上述配置及其 SHA256/64 位 ID 改变。参数为编译期
常量，不增加运行时开关。

L1 隔离预算翻倍效果，L2 隔离预算四倍效果，L3 只在 L2 基础上比较深度 12。
V9 的 Top-4 与正 override margin 在公开 Development 上均弱于 L1，因此本轮不再
重复这两个轴。

## Root Domains

| Set | Roots | Rule |
| --- | --- | --- |
| Development | `[20000,20063]` | 只作 V11 go/no-go，固定双座位 |
| Sealed V1-R14 | `[20064,21535]` | 永久拒绝，不得改作 R15 数据 |
| Tune V11 R15 | `[21536,21599]` | 全部门禁通过后仅合格档各一次 |
| Holdout V11 R15 | `[21600,21663]` | selector 机械选中档一次 |
| Validation | `[30000,30255]` | final V11 冻结后才可读取 |
| Test | `[40000,48191]` | 阶段 4C 禁止读取 |

校准 token 只接受 Development、Tune V11 R15 和 Holdout V11 R15。Holdout 通过后
才能注册唯一 final `ismcts:v11`，final token 只接受 Validation。

## TDD and Acceptance Order

1. RED：公开 config/`StepVerbose` 测试锁定四档矩阵、配对 schedule、实际 visits、
   最大预算、V11 canonical bytes/hash/ID；协议测试锁定新根域并拒绝 R11-R14。
2. GREEN：聚焦 bot、protocol、runner contract 和 18 项 Python evaluation 测试
   全绿；既有 trap、即时胜负、阻断和非法动作测试不变。
3. 在空闲机器上为 L1-L3 各跑一个 preliminary 125-state process；P95 必须
   `<=500 ms`、RSS `<4 GiB`、checksum 合法且 invalid 为零，否则该档不进入
   Development。
4. surviving profiles 与 L0 在 Development 使用固定 roots、单 worker、双座位
   对战 `one_step:v1`。至少一档必须 total `>=0.55` 且两个 seat 均 `>0.50`。
5. 每个 Development 合格档运行五个 fresh 125-state process；median P95 和任一
   P95 均须 `<=500 ms`，RSS `<4 GiB`，checksum 五轮一致且 invalid 为零。
6. 串行运行两次完整 4C-0B，要求 canonical JSON 逐字节一致、512 局、59,036
   roots、944,583 counterfactual pairs、41 类动作、W01-W16、10 个
   cross-wonder contract、全部扩展流程且零反例；随后运行全部 enabled CTest。
7. 仅同时通过上述门禁的档位在 Tune V11 R15 各运行一次。最高 paired score
   获选；`0.01` 内依次选择 median P95 更低、policy ID 更小者。
8. 唯一选中档在 Holdout V11 R15 运行一次；要求 total `>=0.55` 且两个 seat
   均 `>0.50`。失败时停止，不回退、不调参、不读取 Validation。
9. Holdout 通过后冻结 final V11，重跑信息、规则、生成器、Python AI、512/512
   PHP/C++ 差分、local syntax、Node、server/browser smoke 和 stress。
10. 最后对 OneStep、Greedy、冻结 50M PPO、Uniform 各运行 256-root 双座
    Validation 并独立复跑。OneStep 要求 total `>=0.55`、95% 下界 `>0.50`、
    双座 `>0.50`；四组 rerun canonical hash 必须一致。

所有重 CPU 命令固定 `taskset -c 0-23`，构建最多 24 路；性能证据只在其他重 CPU
任务空闲时采集。所有随机场景使用固定 seed，base + Pantheon + Agora 始终启用。

## Execution Evidence

`1e9777c` 按 RED→GREEN 实现 V11 四档矩阵、canonical bytes/SHA/ID 及 R15
Tune/Holdout 根域，并永久拒绝 R14 根域。聚焦 bot 测试、C++ protocol/runner
contract 2/2 和 Python evaluation 18/18 均通过。Clang 17 Release runner SHA256
为 `16417245fff0a5dfa7137ce0fd46bbf2f74effa863f1484554ad5fa65d77344e`。

空闲机器上的 preliminary 结果如下，三档均满足 P95 `<=500 ms`、RSS `<4 GiB`、
checksum 合法且 illegal/non-finite 为零：

| Profile | P95 ms | Max ms | Peak RSS B | Checksum |
| --- | ---: | ---: | ---: | --- |
| L1 | 92.857660 | 161.600463 | 575,696,896 | `aa17c8d21be0ca4a` |
| L2 | 119.608156 | 199.574998 | 574,746,624 | `17c20357510da729` |
| L3 | 114.679610 | 190.714061 | 574,799,872 | `bf4cad4571a3d825` |

四档随后在 Development `[20000,20063]` 上以单 worker、双座位对战
`one_step:v1`：

| Profile | W/D/L | Total | Seat 0 | Seat 1 | Terminal C/M/S/P/D |
| --- | --- | ---: | ---: | ---: | --- |
| L0 | 63/2/63 | 0.5000000 | 0.5078125 | 0.4921875 | 83/10/24/9/2 |
| L1 | 58/1/69 | 0.45703125 | 0.4921875 | 0.421875 | 70/9/35/13/1 |
| L2 | 65/0/63 | 0.5078125 | 0.46875 | 0.546875 | 80/13/23/12/0 |
| L3 | 60/2/66 | 0.4765625 | 0.4453125 | 0.5078125 | 73/13/32/8/2 |

L0-L3 canonical result SHA256 依次为
`d46f501a4e4b0a8dd436689d8cbca7e550e6f0dddd5988aeca005ff793ac2777`、
`c77b4b557885d056aa01f7cca0c70758f0e0b14c90db841b81608fe8bd55c8d7`、
`e5bb04ea7a83e54bb1c2b5434ed63e2fc934bba290972fd4998416eaffb7f204`、
`9715103f47e5263765a6aae8e9c10685fbbf6d5fb5ec1fa54eaebb8946352951`；
报告文件 SHA256 依次为
`ac1d4f3fca3362d25736ba69b247ff58cefa0ada5100167c78084b5b647eb3bc`、
`af06d00222380eca3178375187cf2ef06b4e85a7db45a75775827907f34b50c3`、
`7da395e87237f53d1e0ab714b38a396c4f79374c38ab94ef7bb7c57a347e3558`、
`cfd472dc12cead351345c734b6009002d60d2a93775cdbbbc55c6099a681c626`；
用时依次为 `295.7/464.2/596.1/609.5 s`。

没有档位同时达到 total `>=0.55` 且两个 seat 均 `>0.50`，R15 因此在
Development 停止。没有运行五轮性能、4C-0B、全量 CTest、Tune 或 Holdout，
没有注册 final V11，也没有读取 Validation 或 Test roots。

## Recovery Boundaries

- preliminary 和 Development 通过前不运行完整昂贵门禁；五轮性能、两次 4C-0B
  与全量 CTest 通过前不读取 Tune；selector 前不读取 Holdout。
- Holdout 与完整最终门禁通过前不注册 final 或读取 Validation；Validation 结果
  不得改变策略；Test roots 始终禁止读取。
- 任一门禁失败即保留 ignored artifacts、提交停止证据并预注册下一恢复；不得
  放宽强度/信息/规则门槛或查看失败 Holdout 的单局记录。

## Completion Evidence

最终报告必须记录实现和证据 commit、Clang/runner hash、四档 policy bytes/SHA/ID、
Development/Tune/Holdout/Validation W/D/L、区间、双座、五类终局、latency/RSS、
4C-0B hash/count、差分/local/stress、失败与静态限制，并提供完整
requirement-to-evidence checklist。原始报告只保留在 ignored `artifacts/`。
