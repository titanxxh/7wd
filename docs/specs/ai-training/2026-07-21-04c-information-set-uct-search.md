# 阶段 4C：完整游戏观测封闭 UCT 搜索

> 状态：V1 一次性 Holdout 失败；R4 的 `ismcts:v2` 与 R5 的 `ismcts:v3`
> 四档随后均未通过各自 Development go/no-go。V1/V2/V3 均未冻结；Tune V2、
> Holdout V2、Tune V3、Holdout V3、Validation 和 Test roots 未读取。R6 已按
> 独立规格预注册 `ismcts:v4`，尚未执行。

> V1 结果：L0 是唯一 4C-P 合格档，Tune score 为 `0.42578125`；预选后在
> roots `[20064,20127]` 的一次性 Holdout score 为 `0.40625`，seat 0/1
> 分别为 `0.421875`/`0.390625`，因此按本规格停止。

## Problem Statement

### 路线位置

阶段 4A 的 50M Masked PPO 已成为 PPO champion，但它对冻结 OneStepBot 的
Validation score 只有 `0.10546875`。阶段 4B 只验证四个条件子博弈中的 Deep
CFR 鲁棒性，不产生完整游戏策略。当前完整游戏强度顺序为：

```text
OneStepBot > GreedyBot > frozen 50M PPO
```

本阶段先把现有 belief 从“条件夹具内已验证”提升为“对完整游戏信息状态观测
封闭”，再用真实 C++ 规则引擎增加固定预算的信息集 UCT 搜索候选。它新增
保守的根战术证明，并复用模块化启发式，不训练神经网络，不把当前弱 PPO
用作叶节点评估器。PPO 只保留为非门禁对手。

### 用户目标

1. 新增原生 C++ `IsmctsBot`，在完整基础游戏、Pantheon 和 Agora 上决策。
2. 先证明 `InformationStateString` 只包含规则允许该玩家知道的信息，再对所有
   可达玩家决策状态证明完整游戏观测封闭：相同 acting player 和信息状态必须
   产生相同 belief 与策略输出。
3. 用固定 belief、模拟次数、搜索深度、随机流和 tie-break 产生可复现策略。
4. 继续优先保证四种即时胜利及阻断，再用多步搜索改善 OneStepBot 的短视。
5. 在固定双座位 Validation 上稳定超过 OneStepBot，同时满足首个 CPU 交付
   性能门槛。
6. 长评测可以并行、查看进度、在分片边界恢复，并固定使用 CPU `0-23`。

### 问题边界与术语

`DuelBeliefSampler` 当前证明的是 `conditional-root-v1` 条件边界：它在最多
16 个已验证条件世界内保持 viewer 的 information state、合法动作和引擎
invariant，但不枚举所有公共信息兼容历史，也不提供精确贝叶斯后验。

五轴夹具不能支持完整游戏候选。阶段 4C 新增更强但不同于“全局枚举”的合同：

**完整游戏观测封闭**要求任意两个合法、可达、非终局、非 chance 的裁判状态
`s` 和 `t`，在行动玩家 `p` 相同且满足：

```text
s.InformationStateString(p) == t.InformationStateString(p)
```

时，必须得到相同合法动作、规范 belief 分布、根战术证明向量和最终策略
输出。它证明实现不读取同一信息状态之外的裁判隐藏事实。

它仍不声称枚举同一信息状态的全部兼容历史，也不声称 16 个世界构成精确
贝叶斯后验。因此 `ismcts:v1` 的准确含义是：

```text
observation-closed bounded determinization + information-state UCT + heuristic leaf
```

实现和报告可以使用 `IsmctsBot` 及 `ismcts:v1` 名称，但必须同时记录上述
限定。结果不能写成“全局信息集已枚举”“精确 belief”或“理论正确的完美
ISMCTS”。

## User Stories

1. 作为规则维护者，我希望搜索始终运行完整基础游戏、Pantheon 与 Agora，从而 AI 不依赖删减规则。
2. 作为规则维护者，我希望先证明玩家视图符合规则可见性，从而搜索不能读取裁判隐藏事实。
3. 作为 AI 研究者，我希望相同 information state 产生相同合法动作、belief 和策略输出，从而候选满足完整游戏观测封闭。
4. 作为评审者，我希望门禁覆盖两个 viewer、两个座位和全部可达决策节点，从而单侧夹具不能冒充完整证据。
5. 作为评审者，我希望 512 条 PHP/C++ 差分轨迹与定向规则夹具共同提供证据，从而固定 seed 只负责复现而不替代覆盖率。
6. 作为规则维护者，我希望 W01-W16、10 个 cross-wonder contract 和 41 个 action family 始终通过，从而搜索工作不能掩盖规则回退。
7. 作为玩家，我希望 AI 优先识别并阻止军事、科学、政治和民事即时胜负，从而普通经济分不能覆盖终局战术。
8. 作为玩家，我希望 AI 能搜索嵌套支付、神祇、阴谋、议院、奇迹 draft 和额外回合，从而强度超过一步启发式的短视边界。
9. 作为维护者，我希望搜索只复用唯一 C++ 规则引擎和现有 heuristic，从而不产生第二套规则或评分系统。
10. 作为维护者，我希望搜索树按玩家 information state 建索引，从而节点不保存隐藏材料身份。
11. 作为测试维护者，我希望每个随机流、展开顺序和 tie-break 固定，从而相同输入得到字节一致的 canonical verbose。
12. 作为发布负责人，我希望 policy contract 使用完整 SHA256 和可核对的 64 位 ID，从而候选身份不能只依赖碰撞概率更高的短 hash。
13. 作为评测维护者，我希望 runner 对内建确定性策略只调用一次 `StepVerbose()`，从而报告动作与实际执行动作不会分叉。
14. 作为训练操作员，我希望长评测按 root 原子分片、最多 24 workers 并可恢复，从而中断不会重跑已验证结果。
15. 作为 benchmark 操作员，我希望评测进程组可用 `SIGSTOP/SIGCONT` 暂停恢复，从而其他 CPU benchmark 可以独占机器。
16. 作为评审者，我希望四档搜索预算只在 Tune、一次 Holdout 和固定性能语料上选择，从而 Validation 不参与调参。
17. 作为评审者，我希望性能门槛在单 runner、单 worker、空闲机器上测量，从而并发吞吐不能掩盖单动作延迟。
18. 作为玩家，我希望最终候选在固定双座位 Validation 上稳定超过 OneStepBot，从而阶段 4C 产生可玩的完整扩展 AI。
19. 作为评审者，我希望四组 Validation 独立完整复跑并得到相同结果 hash，从而确定性声明有可重放证据。
20. 作为发布负责人，我希望 Test roots 在阶段五登记前始终不可读，从而最终发布评测保持未见。
21. 作为维护者，我希望任何可见性或 belief 反例立即阻断搜索实现并保留最小 counterexample，从而缺陷不会被策略代码静默掩盖。
22. 作为项目接手者，我希望最终报告记录命令、版本、hash、覆盖率、强度、延迟和失败边界，从而结果可以独立复核。

## Solution

先以 4C-0V/4C-0A 证明规则可见性与完整游戏观测封闭，再在现有 C++ bot 模块内实现固定预算的根战术证明和 information-set UCT。通过 4C-0B 后，仅使用预注册 Tune、一次 Holdout 和固定性能语料选择一个编译期 profile；最后由 protocol v2 runner 完成可恢复的四组双座位 Validation 与独立复跑。

### 阶段 4C-0：完整游戏观测封闭门禁

本门禁分成三个顺序检查点：4C-0V 先证明玩家视图符合规则可见性；搜索实现前
的 4C-0A 检查合法动作与 belief；IsmctsBot 实现后的 4C-0B 逐个检查四档校准
profile 的根证明与策略输出，选中档位生成最终 token 后再检查一次。对应策略
通过 4C-0B 前不得运行任何强度试验；不得用胜率、固定 seed 或条件夹具通过来
掩盖信息泄漏或隐藏状态依赖。

#### 4C-0V：规则可见性

可见性以 Repos Production 的[基础游戏规则][base-rules]、
[Pantheon 规则][pantheon-rules]和[Agora 规则][agora-rules]为规则依据；
规则书未规定数字传输细节时，以仓库 PHP 的玩家定向数据与通知为实现依据。
PHP 明确把神祇和阴谋
身份只发给选择者，同时向双方公开其类型或槽位；阴谋余牌放到牌堆顶部或底部
的选择也向双方公开（`modules/php/Divinity.php`、
`modules/php/Conspiracy.php`、
`modules/php/States/ChooseConspireRemnantPositionTrait.php`）。

本门禁检查证据语料中每个玩家决策根的两个 viewer，而不只检查 acting
player。每个序列化字段必须冻结为以下一种可见性类别：

| 类别 | 字段与规则 |
| --- | --- |
| 公开身份与状态 | 已揭示、已建造、已弃置和已触发材料；奇迹、进度、神祇、Mythology/Offering token；金币与 Astarte 金币；Senate、军事轨、终局及公开 action |
| 公开存在或位置、隐藏身份 | 未翻开的结构牌、牌堆和移出游戏材料；Age I Pantheon 神祇；未触发阴谋；从移出游戏区秘密锁定的进度标记 |
| 仅持有者可见 | 神祇或阴谋抽牌候选及身份、未公开的牌堆身份记忆、秘密进度候选、私有 action 参数 |
| 公开信息的派生值 | `current`/`pending` 阶段、公开 effect source、`pending_turn`、`pending_opponent_building_type`、`may_trigger_prepared_conspiracy`、资源/科学/分数汇总 |
| 裁判专用，不得进入视图 | future chance counters、`pending_shuffle`、另一玩家私有历史、不可见 `known_to` 位，以及 viewer 不知道身份材料上的 `kLocked` flag |

静态审计没有预先批准任何 observation 语义改动。当前实现只有满足以下全部
证据后才登记为 `rules-visible-v1`：

1. 对五个 `AppendPrivateAction` 调用族——准备阴谋、私有进度选择、Age I 神祇
   选择、秘密锁定进度、选择阴谋——分别构造合法成对状态，只改变持有者已知的
   私有部分并固定公开投影；公开披露前或秘密持续存在时，非持有者的
   `ObservationString/Tensor` 与 `InformationStateString/Tensor` 必须逐值相同，
   持有者视图必须按规则发生变化；
2. 为私有进度取得、神祇 Age II 翻开、阴谋触发、法令翻开、结构牌翻开和公开
   来源的进度锁定建立披露转换测试；身份公开后两个 viewer 的视图都必须变化；
   阴谋余牌身份继续隐藏，但公开的 top/bottom 选择必须保留；
3. 在全部语料根扫描 `current` 和每个 `pending` frame：非零 material source
   必须 `known_to == kKnownToBoth` 且 `kFaceUp`，或是已公开应用的军事 token；
   source 不满足时不能原样序列化；
4. 对 `referee_players` 的 resources、science、10 类 score 和 total 逐项证明只
   依赖双方公开材料；改变任一隐藏身份、私有 flag、私有 history 或 future
   chance counter 后，汇总必须不变；
5. 非持有者的 `kPrivateActionOccurred` 必须始终满足 `action == null`、
   `material == 0`，只允许携带规则公开的 zone/position/owner/public flags；
   `kMaterialDiscovered` 只能在身份对该 viewer 公开时出现；
6. 报告按字段、私有 action family、披露转换、viewer、`NodeKind` 记录覆盖数，
   任一零覆盖必须由定向 fixture 补齐。

4C-0V 失败立即阻断 4C-0A。修复必须进入独立的 versioned observation-hardening
规格，同时升级 observation schema/hash 并重跑 PHP/C++ 差分、规则测试和
4C-0V；不得在 `IsmctsBot` 改动中静默脱敏。若无需语义改动即通过，则保留当前
schema/hash 和冻结 Greedy/OneStep policy hash。

[base-rules]: https://cdn.svc.asmodee.net/production-rprod/storage/downloads/games/7wonders-duel/en/7du-rules-us-15990558193s5I6.pdf
[pantheon-rules]: https://cdn.svc.asmodee.net/production-rprod/storage/downloads/games/7wonders-duel-pantheon/en/7dpa-rules-en-1624535175WPszB.pdf
[agora-rules]: https://cdn.svc.asmodee.net/production-rprod/storage/downloads/games/7wonders-duel-agora/en/7dag-rules-en-1624535505VDrdL.pdf

#### 规范签名

对状态 `s` 和行动玩家 `p` 定义：

```text
InformationKey = (p, InformationStateString(p))
BeliefSignature = ordered[(world.Serialize(), bit_cast<uint64_t>(weight))]
RootProofSignature(profile) = ordered[(action, RootTacticalProof)]
PolicySignature(profile) = canonical StepVerbose fields excluding timing
```

`BeliefHash` 和 64 位 `KnowledgeHash` 只用于索引与报告；门禁比较完整字符串、
完整 world serialization 和 weight bits，不能用 hash 相等代替内容相等。

任意同 `InformationKey` 的有效反事实对必须满足：

1. 4C-0A：升序 `LegalActions()` 完全相同；
2. 4C-0A：`BeliefSignature` 完全相同；
3. 4C-0B：逐 profile 的根 `RootProofSignature` 完全相同；
4. 4C-0B：逐 profile 的 `PolicySignature` 完全相同。

#### 字段完备审计

对 `DuelStateData` 的每个字段建立并冻结分类，新增字段时必须更新合同：

| 字段族 | 处理要求 |
| --- | --- |
| `current`、`pending` | 先通过 4C-0V source 公开性扫描，再要求同 key 下逐值相同 |
| players、`referee_players` | 只能由公开金币、公开材料及公开位置派生；隐藏反事实下必须不变 |
| senate、tracks、terminal、`pending_turn`、`may_trigger_prepared_conspiracy`、`pending_opponent_building_type` | 必须通过 4C-0V 的公开或公开派生分类，并在同 key 下逐值相同 |
| materials | 已知身份和公开 placement 固定；未知身份、不可见 `known_to` 位与私有 flags 必须从玩家视图规范化 |
| `visible_history[p]` | 只复制玩家可见历史 |
| `visible_history[1-p]` | 只能由玩家可见事件与规范私有候选重建，不能复制裁判历史 |
| `chance_invocation_counters` | 使用版本化规则规范化，不能保留裁判未来计数 |
| `pending_shuffle` | 玩家决策根必须为空，否则拒绝采样 |

该字段分类、`rules-visible-v1`、observation schema hash、state schema hash
和规范化版本共同组成 `observation-closed-v1` contract。规则可见性不是进入
阶段五时再补的并列检查，而是运行 4C-0A 前必须先通过的前置门禁。

#### 反事实证据

证据语料复用 seeds `10000..10255` 的 512 条 PHP/C++ 双座位差分轨迹，并合并
W01-W16、10 个 cross-wonder、41 个 action family 和完整扩展流程中的全部玩家
决策根。测试报告必须列出每个可达玩家 `NodeKind` 的根数量，零覆盖项由合法
定向 fixture 补齐。

每个根对所有适用隐藏字段类生成 `ValidateData()` 可接受的反事实：

- 每种 material kind、结构 subtype 和可达隐藏 zone 的未知身份置换；
- viewer 不可见的 `known_to` 位和私有 `kLocked` flag；
- 对手私有阴谋、神祇候选、进度标记和对应私有历史重建；
- 未揭示建筑、法令、神祇牌堆及其他未来材料顺序；
- 非 setup chance invocation counter；
- 至少一个同时改变全部适用隐藏字段类的组合反事实。

每个反事实必须先证明 acting player、`InformationStateString` 和合法动作不变，
再比较四个规范签名。公开信息反例必须使 `InformationKey` 改变，避免测试把
所有状态错误折叠为同一 key。

#### 通过与失败

现有五轴条件夹具继续作为聚焦回归，但不能单独通过本门禁。字段审计、合法
动作和 belief 在全部反事实及两个座位零差异后，4C-0A 才把 sampler 登记为
`observation-closed-v1`；根证明与策略签名随后零差异，4C-0B 才允许对应校准
profile 进入 4C-P。最终 `ismcts:v1` 必须在 Validation 前重复该检查。

若当前 `DuelBeliefSampler` 无行为修改即可通过 4C-0A，GreedyBot 和
OneStepBot 的既有 policy hash 保持不变。4C-0A 出现任一反例时保留最小
counterexample，停止阶段 4C，并另立 versioned belief-hardening 规格；不得在
本搜索改动中静默改变冻结 Greedy/OneStep 基线的 sampler 语义。4C-0B 失败则
作为搜索实现错误修复，并从 4C-0A 重新执行完整门禁。

## Implementation Decisions

### 复用边界

实现只修改既有高层 seam：

- `CMakeLists.txt`：只把既有 bot/belief/heuristic 源链接进
  `duel_benchmark`，不新增 target 或依赖；
- `cpp/evaluation/protocol.h`：增加搜索专用随机域和 protocol v2 stable trace
  hash，不改变既有 chance/policy 流；
- `cpp/bots/duel_bots.h`：声明 `IsmctsBot`、policy ID 和完整 policy contract
  SHA256；
- `cpp/bots/duel_bots.cc`：复用匿名 namespace 中的 `SearchContext`、
  `ResolveForcedPrefix` 和 `DuelHeuristic`，实现局部根战术证明与 UCT；
- `cpp/evaluation/duel_evaluation_runner.cc`：注册四个开发校准 token 和最终
  `ismcts:v1`，严格隔离开发与 Validation root domain；
- `cpp/benchmarks/duel_benchmark.cc`：复用现有 125 个固定状态增加单线程搜索
  延迟校准，不改变已有规则引擎 benchmark；
- `cpp/tests/duel_bot_test.cc`：增加搜索、信息边界、胜负和 policy sweep；
- `cpp/tests/duel_evaluation_protocol_test.cc`：冻结 token、ID 和报告合同；
- `tools/ai/run_rule_diff.py`：可选地把 512 局差分已经验证的 C++ action history
  原子写入 ignored corpus，供 4C-0 全轨迹门禁重放，不复制规则或状态投影；
- `tools/ai/ppo/evaluation.py`、`tools/ai/evaluate_agent.py`：识别内建策略并
  为既有 root batch 增加固定并发和可恢复分片；
- `tools/ai/tests/test_rule_diff_runner.py`：验证 corpus 完整性与原子写入；
- `tools/ai/tests/test_ppo_evaluation.py`、
  `tools/ai/tests/test_agent_evaluation.py`：验证并发、恢复和规范合并。

不新增 C++ 搜索框架、通用 tree library 或第三方依赖。根战术证明是已有 bot
模块内的小型 memoized DFS；现有 GreedyBot/OneStepBot 的
`CandidateEvaluation`、`TacticalRank`、控制期行为和 policy hash 保持冻结。

### 策略合同与冻结流程

策略选择深度、belief worlds、UCT 常数和 leaf scale 在本节冻结。simulations、
最大选择深度与每个根动作的 proof-work 上限只能由 4C-P 从四档编译期配置中
选择一次；最终配置不提供生产 CLI 调权。

| 项目 | 合同 |
| --- | --- |
| Belief contract | `observation-closed-v1` |
| Belief worlds | 最多 `16` |
| Simulations per decision | 4C-P 选中档位的 `64/128/256/512` |
| Maximum choice depth per simulation | 对应档位的 `8/12/16/24` |
| Proof transitions per root action | 对应档位的 `256/1024/4096/16384` |
| UCT exploration constant | `sqrt(2)` |
| Tree scope | 每次 `Step()` 新建，返回动作后销毁 |
| Tree node key | 当前玩家 + 完整 `InformationStateString` |
| Node legal actions | 升序全局 Action ID，作为 key 的校验字段 |
| Leaf value | 玩家 0 视角 `tanh((player_zero - player_one) / 8192.0)`，玩家 1 取反 |
| Terminal value | 真实引擎 return，胜 `1`、和 `0`、负 `-1` |
| Root choice | visits 最大，其次 mean value，最后最小 Action ID |
| Decision threading | 单线程 |

`DuelHeuristic` 的玩家 1 值是玩家 0 值的相反数，且非终局
`immediate_threat` 单方幅度可达 `8000`。旧草案 scale `100` 会把差值 `200`
映射到 `0.964`、差值 `1000` 映射到接近 `1`，使普通 heuristic leaf 几乎等同
终局。scale `8192` 分别映射为 `0.024`、`0.121`，而最大即时威胁差值 `16000`
映射为 `0.961`，保留威胁优先级但不冒充确定终局。

#### 4C-P：开发集预算校准

只编译以下四档校准配置，不支持任意 simulations、depth、proof-work 或 leaf
scale 参数：

| Profile | Simulations | Maximum choice depth | Proof transitions / root action |
| --- | ---: | ---: | ---: |
| `L0` | 64 | 8 | 256 |
| `L1` | 128 | 12 | 1024 |
| `L2` | 256 | 16 | 4096 |
| `L3` | 512 | 24 | 16384 |

一个 proof transition 是根战术证明 frontier 中对一个具体 world/outcome 的一次
`ApplyAction()`；每个根动作独立计数，memo 命中不计数。达到本档上限而尚未
完成证明时，该动作只能返回 `unresolved`。

校准 root domain 固定且互不复用：

| 集合 | Roots | 用途 |
| --- | --- | --- |
| Tune | `[20000,20063]` | 四档对 OneStepBot 的双座位选择 |
| Holdout | `[20064,20127]` | 只运行一次选中档位，确认未明显退化 |

校准 token 只能读取上述开发 roots；`ismcts:v1` 的 Validation 仍只接受
`[30000,30255]`，阶段五 Test `[40000,48191]` 始终拒绝。四档必须先通过
4C-0B 和全部即时胜负、阻断及非 Greedy 嵌套续步 fixture，任何信息边界反例
停止整个阶段；因 proof-work 耗尽而无法完成必需战术证明的档位不具备候选资格。

性能筛选复用 `duel_benchmark` 已有的 119 个轨迹状态和复杂支付、W06、W13、
W16、Senate/Influence、即时胜利各一个定向状态，共 125 个。无其他 CPU 密集
任务时固定运行 `taskset -c 0-23`，每档五个 fresh 单线程轮次。五轮 median P95
必须不高于 `500 ms`、任一轮 P95 不得高于 `500 ms`，peak RSS 必须低于
`4 GiB`；不合格档位不进入 Tune。

每个合格档位在 Tune 上使用同一 deterministic chance schedule、单 worker、
双座位对战 `one_step:v1`。选择 paired score 最高者；与最高分相差不超过
`0.01` 时，依次选择 median P95 更低、profile ID 更小者。若无合格档位，阶段
停止；性能或战术门槛只能由明确的需求变更另行修订。

选中档位随后只在 Holdout 运行一次。总 score 必须至少 `0.50`，两个座位必须
各至少 `0.45`；失败时停止，不回退到其他档位、不调参、不读取 Validation。
通过后在校准报告中冻结 profile、全部数值、四档结果和报告 hash，再生成唯一
`ismcts:v1` policy contract SHA256 与 policy ID，并重复 4C-0B；只有再次零
差异才可读取 Validation。后续任何变化使用新 policy 版本和新规格。

### 决策流程

#### 1. 根状态与 belief

`Step()` 只接受非终局、非 chance 的 `DuelState` 玩家决策节点。阶段 4C-0
通过后，它记录根玩家的完整 `InformationStateString` 和 `KnowledgeHash`，调用
已登记为 `observation-closed-v1` 的 `DuelBeliefSampler::Sample()` 得到最多
16 个 `WeightedWorld`。

每个世界必须满足：

- 根玩家 information state 与真实输入相同；
- 根合法动作集合完全相同；
- weight 有限、严格为正且总和误差不超过 `1e-12`；
- world ID 唯一；
- `ValidateData()` 与已有引擎 invariant 通过。

任一条件失败立即终止决策，不允许退回真实 `Clone()` 或 OneStepBot。

#### 2. 根战术证明门禁

现有 Greedy/OneStep 的 `CandidateEvaluation` 使用 Greedy 续步，只能评价其
选中的控制期路线；它不能证明其他嵌套选择不存在，因此不得用于 ISMCTS
硬剪枝、初始 visits 或 value。现有 `TacticalRank` 仅保留给冻结基线。

对每个根合法动作计算：

```text
RootTacticalProof = proven_immediate_win
                  | proven_immediate_loss
                  | unresolved
```

`proven_immediate_win` 表示应用根动作后，根玩家存在一个信息集一致的策略，能在
控制权首次交给对手前，对全部正权重 belief world 和全部正概率 chance outcome
到达己方胜利终局。额外回合仍属于同一控制期。

`proven_immediate_loss` 表示对全部上述世界与 chance outcome，根动作直接产生
己方失败，或控制权交给对手后，对手存在一个信息集一致的策略，能在控制权
返回根玩家前到达对手胜利终局。其余情况均为 `unresolved`；该值不表示安全
或成功阻断。

证明使用真实引擎做局部 AND/OR DFS：chance 和 belief world 是 AND 分支；控制
方的多动作节点是 OR 分支。每层同时维护全部存活 world/outcome，并按
`(player, InformationStateString(player))` 分组；同组必须选择同一 action，只有
observation 不同时策略才能分叉。单动作节点自动推进，终局使用真实 returns，
不调用 heuristic，也不采样 chance。相同信息集出现不同合法动作立即失败；
证明工作上限耗尽只返回 `unresolved`，上限使用 4C-P 选中档位。

门禁只依据已完成的证明：

1. 存在 `proven_immediate_win` 时只保留该类动作；
2. 否则，若存在非 `proven_immediate_loss` 动作，只删除已证明必败的动作；
3. 若全部动作均已证明必败，则全部保留，让 UCT 按冻结的根选择规则决定。

局部 DFS 可按规范信息状态和 world set memoize，但不扩展为通用求解器。

#### 3. 确定化选择与 chance

每个 simulation index 使用由以下公开合同派生的独立 SplitMix64 流：

```text
policy ID + root KnowledgeHash + simulation index + semantic scope
```

belief world 按 weight 做 inverse-CDF 选择。模拟中的 chance 继续读取
`CurrentChanceDescriptor()`，但派生词额外包含 simulation index，使同一世界、
同一根动作的重复模拟可以探索不同合法 chance 结果。它不读取正式评测的 root
seed、future schedule 或对局 transcript。

每次模拟单独维护从 `0` 开始的 `chance_ordinal`，每应用一个 chance action 后
递增。chance 派生词同时包含 descriptor scope、invocation index 和
`chance_ordinal`；它不复用 choice depth，因此连续 chance 节点不会得到同一
随机词，也不会消耗策略选择深度。

新流使用独立 domain tag，不改变 GreedyBot、OneStepBot 或正式评测 schedule
的既有随机语义。流算法和 tag 进入 policy canonical bytes。

#### 4. 信息集树

每次模拟 clone 选中的完整世界，然后使用真实 `DuelState::ApplyAction()` 推进。
chance 节点只采样，不创建 UCT node。玩家节点 key 为：

```text
(current_player, InformationStateString(current_player))
```

node 首次出现时保存升序合法动作。后续相同 key 若出现不同合法动作集合，立即
失败；不能拆成 full-state node，也不能忽略差异。node 只保存 visits，以及
每个动作的 visits 和 value sum，不保存隐藏材料身份。

**策略选择深度**（choice depth）只统计真实分支：在非终局、非 chance 的
玩家节点取得升序合法动作后，仅当动作数至少为 `2`，选择并应用一个动作才将
choice depth 加 `1`。根动作计为第 `1` 层。不能按 `NodeKind`、actor 是否变化
或是否仍处于同一回合判断深度。

每次应用搜索动作后，统一推进到下一个选择边界：

```text
terminal                         -> stop
chance                           -> sample, ApplyAction, chance_ordinal++, continue
player with zero legal actions   -> fail
player with one legal action     -> ApplyAction(the only action), continue
player with 2+ legal actions     -> stop at next choice boundary
```

chance 和单动作玩家节点都不创建 UCT node、不增加 choice depth。每次
`ApplyAction()` 都增加独立的 `transition_count`；单次 simulation 超过
`kMaxGameLength` 时作为规则或搜索推进错误失败，不能把该状态当作 heuristic
leaf。root 本身只有一个合法动作时直接返回该动作并记录零次 simulation。

未访问动作按最小全局 Action ID 展开。全部动作访问后按 acting player 视角：

```text
mean_value + sqrt(2) * sqrt(log(node_visits) / action_visits)
```

选择最大项，数值相同时选择最小 Action ID。每个 node 回传该 node 行动玩家
的价值，因此双方都会最大化自己的零和收益。嵌套支付、阴谋、神祇、议院、
开局玩家和奇迹 draft 只要有至少两个合法动作，都是新的策略选择并消耗一层。
控制期不能因为 actor 未变化而折叠多动作节点；额外回合产生的新主行动同样
消耗一层，并继续使用实际 acting player 的价值视角。

#### 5. 叶值与回传

终局直接使用引擎 returns。以下任一条件出现时截断：

- 展开一个此前未访问的 action，并已推进完随后的 chance/单动作前缀；
- 达到冻结后的 maximum choice depth，并已推进到下一个选择边界。

非终局 heuristic leaf 必须位于合法动作数至少为 `2` 的选择边界。终局优先于
截断返回真实引擎 returns；`transition_count` 达到安全上限属于失败，不属于
第三种叶值。

非终局叶节点分别调用：

```text
player_zero = DuelHeuristic::EvaluateState(state, 0).Total()
player_one = DuelHeuristic::EvaluateState(state, 1).Total()
value[0] = tanh((player_zero - player_one) / 8192.0)
value[1] = -value[0]
```

非有限 breakdown、差值或叶值立即失败。`8192.0` 只做固定尺度变换，不增加
第二套评分权重；终局仍绕过 heuristic，直接返回真实引擎 returns。

#### 6. 根动作

选中档位的固定 simulations 完成后，只在根战术证明门禁保留的动作中选择：

1. visits 最大；
2. visits 相同则 root-player mean value 最大；
3. 仍相同则全局 Action ID 最小。

若证明门禁只剩一个动作，可以直接返回，但 verbose 输出仍记录 belief、门禁、
预算和零次模拟。`StepVerbose()` 至少输出：action、`policy_contract_sha256`、
`policy_id`、knowledge hash、belief hash、root tactical proof、proof work、
simulations、expanded nodes、maximum choice depth、maximum transition count、
root action visits 和 root action mean values。

### 确定性与策略身份

相同 compatible x86_64 CPU 环境、Clang 17 build、状态和策略合同必须产生相同
动作及 canonical verbose 字段。wall-clock、线程调度和 timing 不进入策略选择
或 canonical result hash。

最终 canonical policy bytes 使用 UTF-8，计算完整 `policy_contract_sha256`；
`policy_id` 是其前 16 个十六进制字符按无符号 64 位大端整数解析的结果。
`StepVerbose()`、Validation report 和阶段五 manifest 必须同时记录二者，不能
用 64 位 ID 代替完整 contract hash。

policy canonical bytes 至少包含：

- `ismcts:v1`；
- 4C-P profile ID 和选中的数值；
- belief/world/knowledge 合同版本；
- 根战术证明、控制期边界与 proof-work 上限版本；
- simulations、最大 choice depth、UCT 常数；
- branching-node、single-action prefix、chance ordinal 和 transition guard 版本；
- node key、扩展和根 tie-break 版本；
- leaf 公式和 scale；
- simulation/chance 流版本；
- state schema、action registry、material 和 wonder-contract hash。

同一 build 的独立完整复跑必须得到相同 `policy_contract_sha256`、`policy_id`、
每局 transcript 和 canonical result SHA256。

### 长评测执行

现有 `evaluate_agent.py` 保持唯一入口，增加 `--workers` 和
`--scratch-dir`：

| 对手 | `--workers` | `--scratch-dir` |
| --- | ---: | --- |
| `one_step:v1` | `1` | `artifacts/ismcts/validation-vs-one-step` |
| `greedy:v1` | `1` | `artifacts/ismcts/validation-vs-greedy` |
| frozen 50M PPO | `24` | `artifacts/ismcts/validation-vs-ppo` |
| `uniform` | `24` | `artifacts/ismcts/validation-vs-uniform` |

正式 256-root Validation 使用 `--root-batch-size 1`。每个分片只包含一个 root
的双座位两局，由临时文件原子提交；manifest 冻结 runner、candidate、opponent、
policy ID、root 范围、batch size 和 schedule hash。恢复时只跳过 manifest 与
payload 全部通过既有验证的分片，半写、重复、越界或 hash 不一致立即失败。

`--workers` 必须位于 `[1,24]`。对 Greedy/OneStep 使用 `1`，避免它们既有的
动作并行与进程并行嵌套；对 uniform/PPO 使用 `24`。所有子进程继承：

```bash
taskset -c 0-23
```

合并时严格按 `(root_seed, candidate_seat)` 排序，因此完成顺序不影响结果。
SIGSTOP/SIGCONT 可以暂停和恢复整个评测进程组；进程被终止后从已原子提交的
root 分片恢复，不新增第二套 checkpoint 协议。

性能门槛必须在其他 CPU 密集任务停止后，用单 runner、单 worker 单独测量；
24-worker loaded timing 只用于进度估算，不能作为验收证据。

## Testing Decisions

### 聚焦测试

#### 搜索与战术

- 同一状态两次运行得到相同 action、root visits、values 和 canonical verbose；
- 固定可达小树中访问总数等于选中档位 simulations，未访问动作按 Action ID
  展开；
- chance fixture 能访问至少两个正概率结果，独立复跑计数一致；
- 组合 fixture 按“多动作 -> chance -> 单动作 -> 多动作”推进，choice depth 只
  增加 `2`，chance ordinal 和 transition count 分别精确增加；
- 嵌套支付、阴谋、神祇、议院、开局玩家、奇迹 draft 与额外回合的多动作节点
  均增加 choice depth，actor 不变化也不能折叠；
- 单动作 root 直接返回且 simulations 为零；达到 maximum choice depth 时先
  推进强制前缀再评价，超过 transition guard 则失败；
- 四种即时胜利、军事/科学/政治阻断和允许失败在双方座位通过；
- 非 Greedy 嵌套续步可以获胜的 fixture 中，根动作不得被证明门禁删除；
- chance 任一正概率结果或 belief 任一正权重世界不能保证胜负时，证明结果必须
  为 `unresolved`；证明工作上限耗尽时同样不得误报胜负；
- proof-work 对每个根动作独立按 frontier `ApplyAction()` 精确计数，memo 命中
  不增加计数；
- 非有限叶值、非法节点、空合法动作和 information-set legal mismatch 失败；
- 一个真实多步 trap 中，IsmctsBot 与 OneStepBot 选择不同动作，且固定后续
  策略下 IsmctsBot 的真实结果更好。

#### 信息边界

- 阶段 4C-0V 的五类私有 action、披露转换、node source、referee aggregate 和
  history redaction 在两个 viewer 全部通过；
- 阶段 4C-0 的字段完备审计、全轨迹语料、全部隐藏字段类和组合反事实通过；
- 既有未揭示建筑、未揭示法令、对手私有阴谋、对手私有神祇候选、未来神祇
  牌堆五轴夹具继续通过；
- 每个座位分别验证：对每个校准 profile 及最终选中策略，相同
  `InformationKey` 必须得到相同 `BeliefSignature`、`RootProofSignature` 和
  `PolicySignature`；
- 改变公开信息必须改变 information-set key 或搜索结果证据；
- tree key、verbose 和错误文本不得包含未对 viewer 可见的 material identity。

#### 规则与动作覆盖

- 41/41 generated action family 均能被搜索合法、有限地评价；
- 16/16 可建奇迹完成 policy sweep；
- W01-W16、10 个 cross-wonder contract 和所有既有奇迹差分测试继续通过；
- 军事、科学、政治、民事、draw 五种终局及全扩展流程继续通过；
- 奇迹效果仍由真实规则和 contract 裁决，搜索测试不复制效果实现。

#### 评测恢复

- fake runner 证明最多 24 个分片并发且结果规范排序；
- 中断后只补跑缺失分片；
- manifest、runner、policy、root 或 payload hash 改变时拒绝恢复；
- 连续、并发和中断恢复三种运行的 canonical result hash 相同；
- timing 不进入 canonical hash，非法或失败分片不会进入最终报告。

#### 预算校准

- runner 拒绝校准 token 读取 Validation/Test roots，也拒绝 `ismcts:v1` 读取
  Tune/Holdout roots；
- 四档之外的 simulations、depth、proof-work 或 leaf scale 无法通过 CLI
  构造；
- 固定合成结果验证资格过滤、`0.01` 等价带、延迟/profile tie-break、Holdout
  失败不回退及无合格档位停止；
- 125 个性能状态类别计数固定，五轮排序和选择结果可复现。

### 固定 Validation 矩阵

只使用 roots `[30000,30255]`，每个 root 交换座位，共 256 对、512 局。Test
roots 不得读取。

| Candidate | Opponent | 作用 | 门槛 |
| --- | --- | --- | --- |
| `ismcts:v1` | `one_step:v1` | 主强度 gate | score `>= 0.55`；95% 下界 `> 0.50`；seat 0/1 均 `> 0.50` |
| `ismcts:v1` | `greedy:v1` | 搜索层级诊断 | 完整报告，不另设门槛 |
| `ismcts:v1` | frozen 50M PPO | 冻结神经策略对照 | 完整报告，不另设门槛 |
| `ismcts:v1` | `uniform` | 基础合法性对照 | 完整报告，不另设门槛 |

四组均报告 W/D/L、paired score 与 95% CI、两个座位、五种终局、双方决策
时延、单局时长、峰值 RSS 和 canonical result hash。四组完成后独立完整
复跑，canonical result hash 必须逐组一致。

PPO 对照失败或胜出都不能改变搜索参数。若主 gate 未通过，保留报告并判定
阶段失败；不得在看到同一轮结果后自动增加 simulations、深度或调整 leaf
scale。后续变化使用新 policy 版本和单独评审。

### 性能门槛

在无其他 CPU 密集任务时运行单进程 fresh 性能测量：

- IsmctsBot 五轮 median P95 和任一轮 P95 均不高于 `500 ms`；
- 单进程峰值 RSS 低于 `4 GiB`；
- 非有限值、非法动作选择或规则 shortcut 数量为零；
- 性能运行不能关闭 Pantheon、Agora、belief、信息状态或合法动作校验。

若强度通过但性能失败，`ismcts:v1` 仍不能进入阶段五；不能以 24-worker 的
throughput 掩盖单动作延迟。

### Fresh 完成门禁

1. 阶段 4C-0V、4C-0A 与 4C-0B 的规则可见性、字段审计、完整语料及反事实
   门禁均以两个 viewer、两个座位零差异通过；
2. `rules-visible-v1` 与 `observation-closed-v1` 的 schema/hash/normalization
   合同写入报告；
3. 4C-P 四档性能、Tune 和一次 Holdout 完整执行，选中 profile 与报告 hash
   在读取 Validation 前冻结；
4. Clang 17 Release configure/build 与全部 enabled CTest 通过；
5. IsmctsBot、evaluation protocol 和 Python 分片恢复聚焦测试通过；
6. W01-W16、10 个 cross-wonder、五种终局和全扩展流程通过；
7. Python AI tests、generator 和 512/512 PHP/C++ 双座位差分通过；
8. local syntax、Node tests、server smoke 和 browser smoke 通过；
9. 固定 Validation 四组首跑与独立复跑完成，主强度、座位、确定性和性能
   门槛全部通过；
10. 报告记录命令、版本、hash、counts、timings、失败与静态边界；
11. Test roots、PPO 权重、浏览器 UI、generated registry 和规则语义未修改；
12. `git diff --check` 通过，build、`.venv`、scratch 和 artifacts 未跟踪。

## Out of Scope

- 不重训、微调、蒸馏或改造 PPO；
- 不实现 PPO 引导 PUCT、AlphaZero、ReBeL、R-NaD 或 Expert Iteration；
- 不建立第二套规则、轻量模拟器或 Python 游戏环境；
- 不持久化跨真实回合的搜索树；
- 不接入浏览器、本地 UI 或 BGA 线上服务；
- 不声称达到 Nash equilibrium、全局精确 belief 或通用 ISMCTS 正确性；
- 不读取阶段五 Test roots。

## Further Notes

### 阶段五交接边界

阶段五主协议已登记 `builtin_deterministic` candidate kind。阶段 4C 全部门禁
通过后，`ismcts:v1` 以完整 policy contract SHA256、64 位 policy ID、exact
runner binary SHA256、选中 profile 及 4C 报告 hash 登记；不伪造 checkpoint
或动作概率。

正式 runner 对它每次只调用一次 `StepVerbose()`，直接使用合法 Action ID，
不消费 `PolicyWord()`，并记录逐局 canonical verbose trace hash。chance
schedule、Test roots、双座位、置信区间、OneStep 非劣和性能门槛与训练型
candidate 相同；PPO 专属 checkpoint、概率和训练 baseline 门禁不适用。

本阶段通过只授予“可登记阶段五 manifest”资格，仍不得直接打开 Test roots。
必须先写入完整只追加 manifest 并验证 evaluation protocol v2；Test 结果出现后
不得修改 policy、binary、阈值或 opponent 集合。

### 交付物

- `ismcts:v1` 原生 C++ policy、完整 contract SHA256 与可核对 policy ID；
- 4C-P 四档校准、选中档位和 Holdout 的结构化报告；
- 可恢复的固定 Validation 四组结构化报告；
- `docs/reports/ai-training/2026-07-21-stage4c-ismcts-validation.md`；
- 一条固定 root、双座位的本地复现命令；
- 明确记录 `observation-closed-v1` 的证明范围、未读取 Test roots 和未使用
  PPO 叶值。

阶段 4C 只有在全部完成门禁通过后才产生“可提交阶段五协议修订”的 candidate。
执行完成但主强度或性能门槛失败时，报告状态必须是“执行完成、候选失败”，
不能继续打开 Test epoch。
