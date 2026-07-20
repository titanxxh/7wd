# 阶段 1：C++ OpenSpiel 高速规则引擎

## 路线位置

本阶段是训练路线的第一阶段。后续阶段依次为：

1. 当前文档：C++ OpenSpiel 高速规则引擎；
2. [PHP/C++ 规则差分验证](2026-07-14-02-php-cpp-rule-parity.md)；
3. [External-Sampling MCCFR 与信息集验证](2026-07-14-03-mccfr-information-set-validation.md)；
4A. [单机 Masked PPO 主训练方案](2026-07-15-04a-masked-ppo-single-machine-training.md)；
4B. [封闭子博弈 Deep CFR 诊断](2026-07-14-04-deep-cfr-single-machine-training.md)；
5. [AI 强度评测与交付](2026-07-14-05-agent-evaluation.md)。

第二、三阶段均已通过，验收证据见[阶段 2 报告](../../reports/ai-training/2026-07-15-stage2-validation.md)与[阶段 3 报告](../../reports/ai-training/2026-07-15-stage3-validation.md)。规则、差分和信息集前置门禁已解除；完整游戏训练遵守阶段 4A，封闭子博弈诊断遵守阶段 4B。

## 目标

实现原生 C++20 OpenSpiel `Game`/`State`，完整支持《7 Wonders Duel》基础规则、Pantheon 和 Agora，并让两个扩展始终启用。引擎必须：

- 在单进程内存中执行，不经过浏览器、HTTP、PHP 或数据库；
- 将随机事件建模为显式 chance node；
- 将公开状态、玩家观察和完整裁判状态分开；
- 支持廉价 `Clone()`，供 CFR 遍历分支；
- 以终局胜负返回 `[+1, -1]`、`[-1, +1]` 或 `[0, 0]`；
- 从第一版开始可被 Python 训练代码通过 `pyspiel` 调用。

OpenSpiel 的核心游戏接口由 C++ 实现并暴露给 Python；其显式 chance node 和 information state 正好覆盖本游戏的随机性与私有信息。[OpenSpiel 概念](https://github.com/google-deepmind/open_spiel/blob/6a1458e8a7d52b1f38265fc7ed85cfb1a3dbc85f/docs/concepts.md)

规则实现的第一优先级是 16 个奇迹。奇迹效果尚未全部通过阶段二的逐项契约与 PHP/C++ 差分前，即使完整对局能够结束，也不得开始 MCCFR、Masked PPO 或 Deep CFR。

## 固定决策

### 技术栈

- 语言标准：C++20。
- 构建系统：CMake 3.25 或更高版本。
- 唯一支持与验收的编译器：Clang 17。
- OpenSpiel 固定到提交 `6a1458e8a7d52b1f38265fc7ed85cfb1a3dbc85f`。
- Python 基线：Python 3.11。
- 神经网络框架不进入本阶段；阶段 4A/4B 只使用 PyTorch。
- OpenSpiel 源码按固定提交获取并参与同一次构建，不链接系统中版本不明的 `libopen_spiel`。

当前参考主机为 32 vCPU Intel Xeon Platinum 8336C、62 GiB 内存，未检测到 NVIDIA GPU。所有阶段一性能门槛都以该主机的 Release 构建为准，GPU 不是完成本阶段的条件。

### 游戏类型

`GameType` 必须声明：

- sequential；
- explicit stochastic chance；
- imperfect information；
- zero-sum；
- terminal rewards；
- exactly two players。

训练游戏只有一个公开注册名：`seven_wonders_duel`。Pantheon 和 Agora 不提供关闭参数，避免训练、评测和生产规则组合发生分叉。

### 随机事件

C++ 状态中不得保存会自动推进规则的伪随机数生成器。所有洗牌、随机移除、随机抽取和随机放置都拆成显式 chance node：

1. `CurrentPlayer()` 返回 `kChancePlayerId`；
2. `ChanceOutcomes()` 返回局部槽位 `0..remaining-1` 及其准确概率，满足 OpenSpiel 对 chance action 小于 `MaxChanceOutcomes()` 的约束；
3. `CurrentChanceDescriptor()` 按槽位保存排序后的 material ID，外部采样器选择一个槽位；
4. `ApplyAction()` 通过 descriptor 将槽位映射为 canonical material ID，再将该 outcome 写入完整裁判状态；
5. 只有规则要求公开时，该 outcome 才进入对应玩家的观察历史。

随机排列用“无放回逐张选择”表示，不枚举 `n!` 个完整排列。候选数为 `n` 时，每个 outcome 的概率必须是 `1/n`。

每个 chance node 还提供不进入模型 observation 的稳定描述：

```cpp
struct ChanceDescriptor {
  uint32_t semantic_scope_id;
  uint32_t invocation_index;
  std::vector<MaterialIndex> sorted_material_ids;
};
```

`semantic_scope_id` 来自版本化全局 registry；`invocation_index` 是本局内同一 scope 从 0 开始、包含候选数为 0 或 1 的语义调用次数。每次语义调用都追加一条 `ChanceInvocation` 到只供 C++ 差分 adapter 使用的 ledger，记录 descriptor、是否随机及已应用的 canonical material outcome；adapter 持有 cursor，并可读取 `ChanceInvocationsSince(cursor)`。候选数为 0 或 1 时 ledger 仍递增，但不制造 chance node；`CurrentChanceDescriptor()` 只在真实 chance node 合法，其 `sorted_material_ids[i]` 必须与 `ChanceOutcomes()` 的局部 action `i` 一一对应。

registry hash 进入 schema、差分 artifact、训练 checkpoint 和评测 manifest。`CurrentChanceDescriptor()` 和 ledger 是 C++ 项目扩展，不加入 `pyspiel` binding；阶段五的正式评测 runner 直接使用 C++ `DuelState`。它们都不能进入任一玩家的 observation 或 information state。

完整 invocation ledger 只由 `DuelDiffAdapter` 的 test factory 显式启用；训练、MCCFR、正式评测和性能 benchmark 不分配或复制该日志，只保留生成当前 descriptor 所需的每 scope 小型计数器。这样差分可审计性不能降低 `Clone()` 热路径性能。

### 状态与身份

`DuelState` 保存完整裁判状态，包括所有暗牌、牌堆顺序和双方私有选择。该状态只能被规则实现、差分测试和 OpenSpiel 遍历器访问，不能作为模型输入。

玩家身份固定为 OpenSpiel 的 `0` 和 `1`；PHP 的玩家 `1` 和 `2` 只在第二阶段 adapter 中转换。座位转换必须集中在一个函数中，规则代码不得散落 `+1`/`-1`。

### 动作编码

规则内部使用：

```cpp
struct CanonicalAction {
  ActionKind kind;
  std::array<int16_t, 4> arguments;
  uint8_t argument_count;
};
```

玩家动作空间由两层不可变 registry 组成：从 action schema 和 material 表生成的 4,506 个 PHP-backed `CanonicalAction` 使用 ID `0..4505`；C++ 规则环境为可观察但 PHP controller 没有独立入口的支付决策保留 6 个内部动作，按 `Coin/Clay/Wood/Stone/Glass/Papyrus` 固定使用 ID `4506..4511`。玩家节点的 `LegalActions()` 返回完整 4,512 动作空间的升序子集，`ApplyAction(action_id)` 按所属层解码；chance 节点不使用这两层 registry，而是使用 `0..remaining-1` 的局部槽位，并通过 `CurrentChanceDescriptor()` 映射到 material ID。

内部支付动作只在 Decree 5–8 产生多个最低总价方案、这些方案的实际贸易金币不同且对手拥有 Economy 时出现。它们进入 OpenSpiel history、双方 visible history、observation/information state 和序列化，不能伪装成 chance，也不能复用旧动作 ID。原 4,506 动作的 generated hash 保持不变；完整 4,512 动作空间另有 game action registry version/hash。序列化使用完整 hash；训练 checkpoint 与评测 manifest 同时记录完整 hash 和 generated hash，以定位 PHP schema 漂移。

必须满足以下不变量：

- 同一个 Action ID 在所有状态中始终表示同一个 `ActionKind + typed arguments`；
- 同一 information set 中的所有状态产生完全相同的 Action ID 集合；
- `NumDistinctActions()` 精确等于 4,506 个 generated 动作加 6 个内部支付动作，即 4,512；不是某个状态的最大分支数，也不使用随意放大的常量；
- 不在当前 `LegalActions()` 中的 Action ID 在 `ApplyAction()` 中立即失败；
- Offering Token 等集合参数按 ID 升序且不重复，保证同一动作只有一种编码；
- `ActionToString()` 对两层动作都输出稳定 canonical 文本，供差分失败报告使用。

动作参数覆盖 `sevenwondersduel.action.php` 中除 `actionAdminFunction` 外的所有玩家动作。四个参数的上限来自 `actionActivateDivinity` 的一个 Divinity ID 加最多三个 Offering Token ID；其余动作不得为了方便读取未使用参数。

### 深模块 seam

训练端只需要理解 OpenSpiel `Game`/`State` interface。材料表、支付搜索、状态栈、扩展效果和玩家可见性全部留在实现内部。

引擎实现放在 `cpp/`：

| 位置 | 职责 |
| --- | --- |
| `cpp/game/` | `Game`/`State`、动作编码、chance、观察与序列化 |
| `cpp/generated/` | 从 PHP material 导出的只读 C++ 数据 |
| `cpp/tests/` | 规则、状态不变量和 OpenSpiel 兼容测试 |
| `cpp/benchmarks/` | clone、step、完整随机轨迹吞吐 |
| `cpp/cmake/` | 固定 OpenSpiel 提交和构建选项 |

静态 material ID、费用、颜色、得分和基础属性由 PHP 导出工具生成 C++ 表，不能手工维护第二份卡牌目录。特殊效果的行为仍由 C++ 实现，并以 material ID 分派。

## OpenSpiel interface

`DuelGame` 至少实现：

- `NumDistinctActions()`；
- `NewInitialState()`；
- `MaxChanceOutcomes()`；
- `NumPlayers() == 2`；
- `MinUtility() == -1`、`MaxUtility() == 1`、`UtilitySum() == 0`；
- `InformationStateTensorShape()`；
- `ObservationTensorShape()`；
- `MaxGameLength()`；
- `MaxChanceNodesInHistory()`；
- `MakeObserver()`；
- deterministic state deserialize。

`DuelState` 至少实现：

- `ToString()`；
- `CurrentPlayer()`；
- `LegalActions()`；
- `ChanceOutcomes()`；
- `CurrentChanceDescriptor()`，作为项目扩展的 sampler/test interface；
- `ChanceInvocationsSince(cursor)`，作为只供 C++ 差分测试使用的 append-only ledger；
- `DoApplyAction()`；
- `Clone()`；
- `IsTerminal()`；
- `Returns()`；
- `ObservationString/Tensor(player)`；
- `InformationStateString/Tensor(player)`；
- `Serialize()`；
- `ActionToString()`。

游戏通过 `REGISTER_SPIEL_GAME` 注册，并提供 `RegisterSingleTensorObserver`。C++ 游戏对象直接参与固定 OpenSpiel 提交的构建，由现有 `pyspiel` 绑定暴露；不新增项目私有 pybind 层。

## 观察与 information state

每个玩家维护 append-only 的可见事件历史。事件只记录该玩家实际知道的内容：

- 所有公开动作与公开结果；
- 自己执行过的动作；
- 规则只向自己公开的阴谋牌、候选、Enki Token 和锁定标记；
- 暗牌或法令公开后的 material ID；
- 对手私有选择只记录“发生过一次私有选择”，不记录内容。

`ObservationTensor` 表示当前可见局面。`InformationStateTensor` 还包含完整可见事件历史，使用固定上限和 padding。玩家合法动作由全局 Action ID mask 单独提供，不把玩家状态局部动作重新编号；chance 合法动作使用 descriptor 对应的局部槽位。两者都由版本化 schema 生成；schema hash 和 action-registry hash 必须进入训练 checkpoint。

`InformationStateString` 是无损的 perfect-recall 表示。任何两个只在对手私牌或未来牌序上不同的裁判状态，只要当前玩家的可见历史相同，就必须产生相同 information state。

候选是否公开不能由 C++ 自行推断；Great Library、Curia Julia 和 Divine Theater 等可见性严格复用阶段二已裁决的 wonder contract。

## 规则实现范围

本阶段结束时，C++ 引擎必须能从初始化运行到终局，并覆盖：

- 八次奇迹选择与起始玩家选择；
- 三个时代的牌阵、遮挡、揭牌、建造、弃牌和建造奇迹；
- 资源、金币、支付、连锁免费建造、额外回合；
- 军事、科学、平民和完全平局终局；
- Pantheon 的神话标记、神祇放置与激活、Offering Token 和特殊神祇效果；
- Agora 的 Senator、影响力、议会控制、法令、阴谋与政治胜利；
- 两个扩展和基础卡牌效果之间的交互；
- 当前 PHP 状态栈能够产生的全部插入选择。

内部实现可以按规则域拆分，但对训练端仍只暴露 OpenSpiel interface。

## 奇迹优先实现门禁

实现顺序固定为：

1. 奇迹共用语义：支付、牺牲建筑、得分、状态栈、额外回合、第七个奇迹限制；
2. `Material.php` 中 ID 1 至 16 的全部奇迹；
3. 其余 Building、Progress Token、Divinity、Conspiracy 和 Decree 效果。

每个奇迹在 C++ 侧至少有：

- 一条直接效果单元测试；
- 一条非法或空目标测试；纯数值奇迹改为支付边界测试；
- 一条与 Theology、Decree 14、时代结束、即时胜利或扩展状态栈相关的适用交互测试；
- 稳定的 `CanonicalAction`、序列化和双视角断言。

具体 16 项效果与分支由[阶段二奇迹效果 P0 门禁](2026-07-14-02-php-cpp-rule-parity.md#奇迹效果-p0-门禁)定义。这里的 C++ 单元测试、阶段二 PHP 契约测试和逐步差分测试必须引用同一个版本化 contract ID，不能各自维护不同预期。

## 验证

### 正确性检查

- OpenSpiel game load、随机完整轨迹和序列化往返检查通过；
- 所有 chance node 概率均大于零且总和误差不超过 `1e-12`；
- `Clone()` 后修改子状态不影响父状态；
- 完整轨迹 root seed 固定为闭区间 `[100000, 199999]`，动作策略 seed 固定为 `root seed + 1000000`，100,000 条轨迹全部合法结束；
- 每条轨迹的玩家决策数不超过 `MaxGameLength()`，包含 chance outcome 的完整历史长度不超过 `MaxHistoryLength()`；
- 每种终局都至少有一条 C++ 定向轨迹；
- information state 不含完整裁判状态地址、未公开 material ID 或内部牌堆顺序；
- material 导出结果与 PHP 源数据 hash 一致。
- 16 个奇迹的 C++ 单元测试 `16/16`、跨奇迹测试 `10/10` 通过，且每个 contract ID 都存在。

### 性能检查

Release 构建在参考主机上运行五轮，每轮至少 30 秒，记录中位数：

- 单线程 `Clone() + ApplyAction()` 不低于 100,000 次/秒；
- 32 worker 聚合状态转移不低于 1,000,000 次/秒；
- `Clone() + ApplyAction()` 的 p95 延迟不高于 10 微秒；
- benchmark 热路径不执行文件 IO、JSON 编解码、PHP 或 Python。

若未达到门槛，必须先用 profiler 给出前三个热点并优化，不能通过减少规则、观察历史或合法动作来获得虚假吞吐。

## 验收标准

- `pyspiel.load_game("seven_wonders_duel")` 成功，且两个扩展始终启用；
- C++ 游戏可在显式 chance sampler 下完成 100,000 局；
- OpenSpiel interface、clone、序列化、观察隔离和终局测试全部通过；
- material 目录不存在手工维护的第二份标量数据；
- 16 个奇迹的直接、边界和适用交互测试 `16/16`，跨奇迹测试 `10/10` 全部通过；
- Release benchmark 达到上述三个性能门槛；
- 未调用第二阶段差分测试前，文档和命令明确标记该引擎“不可用于训练”。

## 非目标

- 不修改 BGA 生产 PHP 使其调用 C++；
- 不支持关闭 Pantheon 或 Agora；
- 不实现浏览器 UI、机器人席位或线上部署；
- 不在本阶段实现 MCCFR、Masked PPO、Deep CFR、ReBeL 或 Student of Games；
- 不用 PHP snapshot 作为模型 observation。

## 参考资料

- [OpenSpiel 官方仓库](https://github.com/google-deepmind/open_spiel)
- [OpenSpiel Developer Guide：添加 C++ 游戏](https://openspiel.readthedocs.io/en/latest/developer_guide.html)
- [OpenSpiel Core API](https://openspiel.readthedocs.io/en/stable/api_reference.html)
- [Liar's Dice：chance 与不完全信息 C++ 范例](https://github.com/google-deepmind/open_spiel/tree/6a1458e8a7d52b1f38265fc7ed85cfb1a3dbc85f/open_spiel/games/liars_dice)
- [Repos Production：7 Wonders Duel](https://www.rprod.com/en/press/7-wonders-duel)
- [Repos Production：Pantheon](https://www.rprod.com/en/games/7-wonders-duel/pantheon)
- [Repos Production：Agora](https://www.rprod.com/index.php/en/games/7-wonders-duel/agora)
