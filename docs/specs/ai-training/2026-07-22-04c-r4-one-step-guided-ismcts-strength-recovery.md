# 阶段 4C-R4：OneStep 引导的 ISMCTS V2 强度恢复

状态：Development go/no-go 失败，已停止（2026-07-22）

## Problem Statement

V1 完成四档 4C-P 后只有 L0 合格。机械 selector 选择 L0，其 Tune score 为
`0.42578125`；随后在唯一一次 roots `[20064,20127]` Holdout 上得到总 score
`0.40625`，seat 0/1 分别为 `0.421875`/`0.390625`，W/D/L 为 `52/0/76`。
Holdout canonical result SHA256 为
`a2d642c6e0bb6cd46c994f309e023fbc151262a15eb9afe953e603ab89c8c2ba`，
完整报告 canonical SHA256 为
`9b6485884b52c19aed23eb35142664dc50b2d39bd6543b45b2bfbd2f3154f7e2`。

原规格要求失败后不回退、不调参、不读取 Validation，后续变化使用新 policy
版本和新规格。因此 `ismcts:v1` 不得冻结，旧 Holdout 永久封存；R4 以
`ismcts:v2`、新校准根域和未读取的 Validation 继续整个阶段 4C。

源码诊断显示，V1 的 64 次 UCT 在每个新节点按最小 Action ID 展开，并在首次
扩展后立即使用 `DuelHeuristic` 叶值。高分支根中，每个动作只获得少量单世界
样本，无法稳定复现 OneStep 对全部 belief worlds 和对手回应的确定性比较。
R4 不修改规则、belief 或启发式，而把既有 OneStep 根评估变成 UCT 的固定先验。

## Solution

### 策略语义

每次决策只使用 acting player 的同一个 `ValidatedBelief`：

1. 对每个根动作执行既有 bounded information-frontier 战术证明；
2. 在相同 weighted worlds 上执行既有 OneStep 根动作评估；
3. 先按根证明删除 `proven_immediate_loss`，再只保留 OneStep 最高
   `TacticalRank` 的动作；
4. 对每个保留动作加入固定数量的相等伪访问，其初值为
   `tanh(one_step_breakdown_total / 8192)`；
5. 在该根先验上运行既有 UCT，非根节点、chance stream、叶值、tie-break 和
   transition guard 不变；最终仍按根访问数、均值、Action ID 选择。

OneStep 评估与根证明并行计算，二者只读同一组 belief worlds；UCT 在二者完成后
运行。不得调用公开状态之外的数据，不得从某个真实隐藏世界生成先验。若战术门禁
只剩一个动作，直接返回且 simulations 为零。

### 固定候选档位

四档都固定为 64 simulations、maximum choice depth 8、每根动作 proof-work
256，只改变预注册的根伪访问数：

| Profile | Root prior visits |
| --- | ---: |
| L0 | 4 |
| L1 | 8 |
| L2 | 16 |
| L3 | 32 |

canonical policy bytes 首行升级为 `ismcts:v2`，并记录 OneStep policy hash、
根 tactical-rank gate、先验公式、prior visits 和全部既有搜索合同。四档必须产生
不同的完整 SHA256 与 64 位 ID；最终只把 selector 选中的档位冻结为
`ismcts:v2`。开发 token 仍为 `ismcts:l0` 至 `ismcts:l3`，但其 V2 contract
必须由 runner 完整回报，不能沿用 V1 hash/ID。

### 根域与防泄漏

Python 与 C++ runner 增加以下固定域：

| Set | Roots | 用途 |
| --- | --- | --- |
| Development | `[20000,20063]` | 已公开 V1 Tune，可重复开发诊断 |
| Sealed V1 Holdout | `[20064,20127]` | 永久拒绝再次运行 |
| Tune V2 | `[20128,20191]` | 每个性能合格档一次 |
| Holdout V2 | `[20192,20255]` | 选中档一次 |
| Validation | `[30000,30255]` | 冻结 V2 后才可读取 |
| Test | `[40000,48191]` | 本阶段禁止读取 |

`development` 不进入 selector。校准 token 只接受 Development/Tune/Holdout，
最终 `ismcts:v2` 只接受 Validation；所有 token 都拒绝 sealed V1 Holdout 和 Test。
旧 Holdout 只允许在失败报告中引用上述聚合值和 hash，不用逐局结果设计或选择
V2。

## User Stories

1. 作为本地玩家，我希望搜索至少不重复 OneStep 已能避免的短期战术错误。
2. 作为 AI 维护者，我希望 UCT 保留多步 trap 优势，同时用完整 belief 根评估
   降低 64 次模拟的方差。
3. 作为信息集审核者，我希望 proof、guidance 和 UCT 都只依赖同一玩家可见信息。
4. 作为评测维护者，我希望失败的 V1 Holdout 不被重跑或用于调参。
5. 作为阶段 4C 审核者，我希望 V2 仍通过原有正确性、性能和 Validation 门槛。

## Testing Decisions

### TDD 与正确性

- RED：相同信息集的 counterfactual worlds 必须要求相同 OneStep guidance、根
  先验、动作和 verbose；V1 实现因没有 guidance 字段而失败。
- GREEN：固定 fixture 精确验证 tactical-rank gate、四个 prior visits、先验
  公式、64 次真实 simulations 和根总访问数。
- 既有多步 trap 继续选择固定 Greedy continuation 下优于 OneStep 的动作。
- 四种即时胜利和阻断、W01-W16、10 个 cross-wonder、五种终局、全扩展流程、
  41/41 action family 和 16/16 奇迹 sweep 全部保持。
- protocol 测试锁定 Development/Tune/Holdout/Validation 域、sealed V1 Holdout
  拒绝、V2 canonical bytes/hash/ID，以及任何 token 均拒绝 Test roots。
- 连续两次完整 4C-0B 必须逐字节一致且所有 V2 profile 零差异。

### 开发集 go/no-go

只在 V1 已公开 Tune roots `[20000,20063]` 上运行四个 V2 profile，对手固定
`one_step:v1`，单 worker、双座位。至少一个 profile 必须同时满足总 score
`>=0.55`、两个座位均 `>0.50`，否则 R4 停止，不读取 Tune V2、Holdout V2 或
Validation。

### 性能与正式选择

空闲机器上每档运行五个 fresh 125-state benchmark，固定
`taskset -c 0-23`。资格门槛保持 median P95 `<=80 ms`、任一 P95 `<=100 ms`、
peak RSS `<4 GiB`、零非法动作和零非有限值。只对合格档位运行一次 Tune V2，
沿用既有 `0.01` 等价带、median P95 和 policy ID tie-break，selector 必须先原子
写入 selection report。

选中档只运行一次 Holdout V2。R4 的冻结门槛提高为总 score `>=0.55` 且两个
座位均 `>0.50`；失败时不回退、不改参数、不读取 Validation。通过后才注册
`ismcts:v2`，重复最终 4C-0B，并执行原阶段 4C 全量 Clang 17、Python、
PHP/C++ 差分、local、stress 和 Validation 门禁。

Validation 仍使用 `[30000,30255]`，对 `one_step:v1` 的门槛保持 score
`>=0.55`、95% 下界 `>0.50`、两个座位均 `>0.50`；其余三个固定对手和独立
完整复跑要求不变。不得读取 Test roots。

## Implementation Order

1. 固化 V1 失败报告和根域拒绝测试。
2. 提取复用 OneStep 全动作评估，先写 guidance/先验 RED 测试。
3. 实现 V2 根 tactical gate、伪访问和并行 proof/guidance。
4. 完成聚焦测试、4C-0B、全量 enabled CTest 和 Development go/no-go。
5. 通过后执行四档 fresh 4C-P、Tune V2、selector、一次 Holdout V2。
6. 通过后冻结 `ismcts:v2`，继续原 Issue 09 及全部 Stage 4C 验收。

## Execution Result

V2 通过了聚焦 C++/Python 测试、两次字节一致的完整 4C-0B 和全部 30 个
enabled CTest。4C-0B 文件 SHA256 均为
`c242e1b1cdde40097d628ea6a17c55f74aa94b7b17ef8f795fc99314647f14c6`，
四档各验证 `944583` 个 structurally closed pairs，`counterexample=null`。
Clang 17 runner SHA256 为
`6791e37738e93c8fb5b4afa6abce03dd4064058c23a9878c0caf38447566b377`。

四档随后各在 Development `[20000,20063]` 上按单 worker、双座位对战
`one_step:v1`：

| Profile | Total | Seat 0 | Seat 1 | Canonical result SHA256 |
| --- | ---: | ---: | ---: | --- |
| L0 | 0.453125 | 0.40625 | 0.50000 | `8c2adb7f8a98ed5c6dc167ef39be648d5bda046c8af4ecd615e6be77aba1daa8` |
| L1 | 0.484375 | 0.62500 | 0.34375 | `20bb62149d64b209fc7117c20c239d170249278f1c9a7e84e90b2fcd8e988580` |
| L2 | 0.4765625 | 0.40625 | 0.546875 | `aed9fa9c6fcd453bd03834f102f79d2929961fd18c30c96d2fec75bb15911dee` |
| L3 | 0.4921875 | 0.453125 | 0.53125 | `8a981ba9d056484c17f4ab78a593fb5d403aca1973d9c05866c938570c171f2d` |

没有 profile 同时满足 total `>=0.55` 和两个座位 `>0.50`。因此 R4 按预注册
规则终止；Tune V2、Holdout V2、Validation 和 Test roots 均未读取，
`ismcts:v2` 未冻结。

## Out of Scope

- 修改 BGA/PHP/C++ 规则、Pantheon/Agora 默认配置或奇迹效果；
- 修改 `DuelHeuristic` 权重、OneStep/Greedy policy、belief 分布或隐藏信息边界；
- 使用 PPO 叶值、训练神经网络、持久化跨回合树或增加运行时调参入口；
- 降低原性能/Validation 门槛、重跑 V1 Holdout、读取 Test roots；
- 根据 Tune V2、Holdout V2 或 Validation 结果自动生成新参数。

## Further Notes

V1 selection report canonical SHA256 为
`24f475a864c31c3f68efadbe703af81c4833454dcd0a164e5b9f09619ad692e8`；
L0 Tune report canonical SHA256 为
`08edbf44ddcf428e2ad54d82fe24e5265db903a6a49592754ca1aab65c18002d`。
这些 ignored artifacts 是失败审计输入，不是 V2 selector 输入。R4 不声称达到
Nash equilibrium、全局 belief 枚举或精确后验。
