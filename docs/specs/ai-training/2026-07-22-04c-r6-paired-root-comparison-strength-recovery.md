# 阶段 4C-R6：配对根比较的 ISMCTS V4 强度恢复

状态：已执行，Development 未通过（2026-07-22）

## Problem Statement

R5 的 `ismcts:v3` 已通过两次完整 4C-0B、全部 enabled CTest 和四类胜利
覆盖，但四档在 Development `[20000,20063]` 的 total score 仅为
`0.5000000/0.4648438/0.4921875/0.4609375`，没有档位同时满足 total
`>=0.55`、seat 0/1 均 `>0.50`。Tune V3、Holdout V3、Validation 和 Test
roots 均未读取，V3 未冻结。

V3 按全局 simulation index round-robin 分配根动作。Top-K 中第 `j` 个动作只
取得 `j, j+K, j+2K, ...` 对应的 belief world 和 chance stream；不同根动作
因此在互不重叠的样本上比较。最终再取最大搜索均值，会把样本噪声误当动作
收益。Development 中 L1-L3 的每一局最终都偏离 OneStep，而改善和退化近乎
对消，与该 winner's curse 一致。

R6 只修复这个已隔离的根比较问题。根以下新节点仍按既有最小 Action ID 展开，
避免同时改变两项机制后无法归因；若 R6 失败，该问题保留给新版本处理。

## Fixed Policy Contract

候选升级为 `ismcts:v4`。belief、bounded root proof、OneStep guidance、最高
`TacticalRank`、Top-K 排序、根以下 information-state UCT、深度、叶值和
transition guard 均保持 V3 语义，仅作以下变化：

1. 根模拟按 `(sample_round, guidance_index)` 顺序执行；
2. 同一 `sample_round` 的全部根动作把相同 round 传给 belief/chance stream，
   因而选择相同 belief CDF 位置，并对共同出现的 chance descriptor 使用相同
   随机词；路径特有 descriptor 不要求人工对齐；
3. 每个保留动作精确取得相同 rounds 和真实 visits，不使用伪访问；
4. `root_guidance_action` 是默认选择。其他动作只有在其搜索均值严格大于 guidance
   均值加本档 `override_margin` 和 `1e-12` 时才能替换；多个合格动作按搜索均值
   降序、再按 guidance 顺序选择；
5. K=1 仍直接返回 OneStep guidance，零次模拟。

四档固定如下，total simulations 均指实际执行的根动作模拟数：

| Profile | Top-K | Rounds/action | Total simulations | Override margin |
| --- | ---: | ---: | ---: | ---: |
| L0 | 1 | 0 | 0 | 0 |
| L1 | 2 | 32 | 64 | 0 |
| L2 | 2 | 32 | 64 | `1/32` |
| L3 | 4 | 16 | 64 | `1/16` |

`1/N` margin 表示在 N 个配对样本中至少一个 terminal-equivalent 单位优势，防止
`10^-4` 量级 heuristic 叶值噪声覆盖 OneStep。canonical bytes 首行固定为
`ismcts:v4`，并记录 paired sample-round 合同、Top-K、rounds、total
simulations、override margin、既有 schema/hash；四档必须具有不同的完整
SHA256 和 64 位 policy ID。

## Root Domains

| Set | Roots | Rule |
| --- | --- | --- |
| Development | `[20000,20063]` | 仅诊断和 go/no-go，不进入 selector |
| Sealed V1/V2/V3 | `[20064,20383]` | 永久拒绝，不得改作 V4 数据 |
| Tune V4 | `[20384,20447]` | 每个性能合格档一次 |
| Holdout V4 | `[20448,20511]` | 机械选中档一次 |
| Validation | `[30000,30255]` | 冻结 V4 后才可读取 |
| Test | `[40000,48191]` | 阶段 4C 禁止读取 |

校准 token 只接受 Development/Tune V4/Holdout V4。最终 `ismcts:v4` 只在
Holdout 通过并冻结后注册，且只接受 Validation。

## TDD and Acceptance

实现前 RED 必须覆盖：

- setup 与非 setup 的 L0 动作精确等于 OneStep；
- L1/L2 的两个根动作各得到 rounds `0..31`，L3 的四个根动作各得到
  `0..15`，相同 round 的 belief/chance 派生词相同；
- total simulations 精确为 64，每个保留动作 visits 精确等于 rounds；
- 搜索优势不超过 margin 时保留 guidance，严格超过时才 override，等值按
  guidance 顺序；
- 固定 `{100000,55}` 多步 trap 中，L1 的两个根动作各取得 32 个配对样本，
  并选择固定 Greedy continuation 从 `-1` 改善到 `+1` 的动作；旧
  `{100000,11}` 在配对后 guidance/替代动作均值为 `-0.023294/-0.024146`，
  已证明不是 V4 的有效搜索正例；
- verbose、policy bytes/hash/ID、V4 root domains、旧域拒绝和 final-token 隔离。

GREEN 后依次运行聚焦 C++/Python 测试、两次字节一致的完整 4C-0B、Clang 17
全量 enabled CTest。随后四档只在 Development 双座位对战 OneStep；至少一档
必须同时满足 total score `>=0.55`、seat 0/1 均 `>0.50`，否则 R6 停止且不
读取 Tune V4、Holdout V4 或 Validation。

通过后，每个候选做五个 fresh 125-state 单 runner benchmark，资格保持 median
P95 `<=80 ms`、任一 P95 `<=100 ms`、peak RSS `<4 GiB`。仅性能合格档运行
一次 Tune V4；沿用 `0.01` 等价带、延迟、policy ID 的机械 tie-break。选中档
只运行一次 Holdout V4，必须 total `>=0.55` 且两个座位均 `>0.50`。

Holdout 通过后才冻结并注册唯一 `ismcts:v4`，重跑最终 4C-0B、全部规则、差分、
local 和 stress 门禁，再执行原 4C 四组 Validation 及独立复跑。主 Validation
门槛保持 total `>=0.55`、95% 下界 `>0.50`、两个座位均 `>0.50`；W01-W16、
10 个 cross-wonder、41/41 action family 和全扩展流程门槛不变。

## Execution Result

V4 实现通过聚焦 C++ 测试、22 个 Python evaluation 测试、Clang 17 Release
全量构建和 30 个 enabled CTest；`duel_mccfr_subgame_test` 用时 `2350.34 s`，
全量 CTest 用时 `2741.58 s`。两次完整 4C-0B 均覆盖 512 局、59036 个决策根、
944583 个反事实对、41 类动作、W01-W16 和 10 个 cross-wonder，无反例且字节
相同，报告 SHA256 均为
`eef0e7d833998e78bb85e4f8d5f717260904bd75021d2ce2b39f6e4d4e279120`。

四档随后在 Development `[20000,20063]` 上以单 worker、双座位对战
`one_step:v1`：

| Profile | Total | Seat 0 | Seat 1 | Canonical result SHA256 |
| --- | ---: | ---: | ---: | --- |
| L0 | 0.5000000 | 0.5078125 | 0.4921875 | `7a62c24bd7e63bd0a6c8d050f79ea0d9e46f915d11a15a1da9017fe52391e66b` |
| L1 | 0.4960938 | 0.4375000 | 0.5546875 | `ef5b1d7220b6ad6504a6c1c3b80bc02c352ea7849eb565ebdab856d5106e6ff1` |
| L2 | 0.5585938 | 0.5000000 | 0.6171875 | `a88e7b016a3933f4d287740aae0860070716b91aad38ad04c5fedb91a3c7aef6` |
| L3 | 0.4960938 | 0.4843750 | 0.5078125 | `7f1af7693c5512ebe9238c9495c2e043dab86e63ed2f0b9898c0d2a2af81a48a` |

L2 达到 total `>=0.55`，但 seat 0 恰为 `0.50`，没有档位满足两个座位均
`>0.50`，因此 R6 按预注册规则停止。Tune V4、Holdout V4、Validation 和 Test
roots 均未读取，`ismcts:v4` 未注册为 final policy。

配对根比较恢复了部分强度，但没有消除座位不平衡。仍未改变的下一处独立机制是
根以下新节点按最小 Action ID 首次展开并立即在该叶截断；后续版本必须先预注册
该单项变化，不得重新解释或选择 V4 结果。

## Out of Scope

- 修改规则、belief、DuelHeuristic 或冻结的 Greedy/OneStep 策略；
- 修改根以下展开顺序、UCT 常数、叶值 scale 或增加 simulations；
- 使用 PPO 叶值、跨回合树或运行时可调参数；
- 读取任何旧 Tune/Holdout、Validation 或 Test roots；
- 放宽阶段 4C 的强度、性能、信息封闭或规则门槛。
