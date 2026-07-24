# 阶段 3：External-Sampling MCCFR 与信息集验证

> 状态：已完成。核心实现、条件夹具以及 2026-07-16 审计提出的 P0/P1/P2 加固门禁均已通过；现有证据见[阶段 3 验收报告](../../reports/ai-training/2026-07-15-stage3-validation.md)。

## 路线位置

前置：[PHP/C++ 规则差分验证](2026-07-14-02-php-cpp-rule-parity.md)

后续：[单机 Masked PPO 主训练方案](2026-07-15-04a-masked-ppo-single-machine-training.md)；平行诊断：[封闭子博弈 Deep CFR](2026-07-14-04-deep-cfr-single-machine-training.md)

## 目标

在投入任何完整规则神经网络训练前，验证三件事：

1. OpenSpiel 游戏满足两人零和不完全信息博弈的结构要求；
2. information set 没有隐藏信息泄漏，并保持 perfect recall；
3. External-Sampling MCCFR 在可穷举的小树上收敛到低可利用策略。

本阶段是规则表示和求解器的正确性 gate，不负责训练完整游戏的最终 AI。

本阶段不重新定义奇迹规则。开始任何 solver run 前，阶段二必须报告 `16/16 wonder contracts`、`10/10 cross-contracts` 且 hash 匹配；任一奇迹回归失败时立即停止 MCCFR。

External-Sampling MCCFR 在遍历当前更新玩家时枚举其全部动作，对 chance 和对手动作采样；其期望 regret update 与 CFR 一致，同时降低单次遍历成本。[MCCFR 原论文](https://papers.nips.cc/paper_files/paper/2009/hash/00411460f7c92d2124a67ea0f4cb5f85-Abstract.html)

## 固定实现

- 使用固定 OpenSpiel 提交中已有的 External-Sampling MCCFR，不重写求解器；
- 先在 OpenSpiel 自带 Kuhn Poker 上验证工具链；
- Duel 验证使用固定合法轨迹或阶段二已验证 contract 前缀形成的晚局状态，不发明一套“迷你 Duel”规则；
- tabular strategy 只用于这些受限子树；
- 所有 solver 和轨迹测试都使用明确的固定 seed；
- 完整游戏不计算精确 exploitability，因为其博弈树不可穷举。
- solver 二进制记录并校验阶段二 wonder-contract hash。

固定 OpenSpiel 提交明确提供 External-Sampling MCCFR、CFR、best response 和 exploitability 实现。[OpenSpiel algorithms](https://github.com/google-deepmind/open_spiel/blob/6a1458e8a7d52b1f38265fc7ed85cfb1a3dbc85f/docs/algorithms.md)

## 信息集封闭的公共子博弈夹具

不能从一个固定全部暗牌的 `DuelState::Serialize()` 直接截断子树：这会把根部隐藏世界泄漏为唯一世界，并切断跨根 information set。每个夹具实现为只用于测试的 `DuelSubgame` wrapper `Game`：

1. 选择固定合法轨迹中的公共历史边界，或复用阶段二已经过 PHP/C++ 契约验证的合法状态前缀；
2. 枚举与双方公共知识一致的全部可达隐藏历史；
3. 按原始 chance reach probability 归一化；
4. `DuelSubgame::NewInitialState()` 返回一个根 chance node；
5. 根 chance outcome 选择完整隐藏历史，但只向各玩家恢复其在原历史中实际可见的事件；
6. outcome 后完全委托同一个 `DuelState` 规则实现继续游戏。

测试必须证明根部分布对 information set 封闭：夹具包含任一 information state 时，也包含该公共根下与之兼容的全部隐藏世界；根 chance outcome 本身不进入玩家 observation。用于生成公共历史的玩家动作固定且不依赖隐藏信息，因此条件权重只由 chance probability 决定。

夹具保存或在构建时派生：

- 每个兼容世界的标签、`DuelState::Serialize()` 和归一化概率；
- 两位玩家在每个世界中的 observation、information-state string/tensor 和合法动作；
- 根 information-set closure 审计结果；
- 完整枚举节点数上限。

OpenSpiel 的 External-Sampling MCCFR 每轮从 `Game::NewInitialState()` 启动，因此 solver 直接接收这个 wrapper game，不增加“从任意 state 启动”的私有 solver 分支。wrapper 只定义根分布，不删改后续规则或动作。

每个公共子博弈的全部根世界与后续节点合计不超过 1,000,000，使 tabular CFR、best response 和 exploitability 可以在本机完成。

至少包含四类子树：

| 子树 | 验证重点 |
| --- | --- |
| Age III 暗牌 | 未揭示 building、揭牌后的 information-set 分叉 |
| 私有阴谋 | 对手不知道 conspiracy ID，准备或触发后公开信息变化 |
| Pantheon 私有选择 | 神祇候选、Enki Progress Token 和返回牌序知识 |
| Agora 议会终局 | 隐藏法令、影响力动作和政治即时胜利 |

如一个夹具无法同时保持信息集封闭、合法状态和小于节点上限，应选择更晚的公共历史边界或阶段二已验证的 contract 前缀，而不是固定暗牌、删减规则或修改终局收益。

其中必须至少包含三条奇迹专用信息集夹具：

- `W06 Great Library`：当前玩家能看见三个候选 Progress Token，对手只能看见选择正在发生，选择公开后双方信息同步；
- `W13 Curia Julia`：两张 Conspiracy 候选和剩余 card ID 只进入选择者历史；公开的 remnant 顶/底动作进入双方历史；
- `W16 Divine Theater`：严格复用阶段二的证据分级与项目裁决；官方要求公开被揭示的全部 Divinity 和 face-up Enki token，项目把玩家确定的余牌顺序也记入双方历史，不保留只对当前玩家可见的候选 card/token ID。

这些夹具的每个根世界都复用阶段二已通过的 contract 前缀，不能单独制作另一套奇迹预期。

## Information-set 不变量

### 隐藏状态等价

构造两条合法 chance tape，使两个完整状态只在当前玩家不可见的信息上不同。对该玩家必须满足：

- `ObservationString/Tensor` 相同；
- `InformationStateString/Tensor` 相同；
- `LegalActions()` 的全局 Action ID、顺序和 canonical 含义相同；
- 当前策略概率相同。

覆盖的隐藏差异至少包括：

- 对手持有的阴谋 ID；
- 未公开 building；
- 未公开 decree；
- 对手私有神祇候选；
- 当前玩家尚未观察到的未来牌堆顺序。

### 公开后的分叉

同一对状态在对应对象公开后，information state 必须不同。测试不能只检查“隐藏时相同”，还要检查“公开后确实可区分”。

### Perfect recall

`InformationStateString` 必须编码玩家此前看到的公开事件、私有事件和自己的动作。抽样验证维护：

```text
information_state -> player-visible history + own action history
```

如果同一个 information-state key 对应两条不同历史，立即失败。

`InformationStateTensor` 与 string 使用同一事件 ledger。在固定抽样集中：

- string 相同则 tensor 字节完全相同；
- string 不同则 tensor 不同；
- tensor padding 区域全部为零；
- mask 后不存在未公开 material ID。

### 合法动作一致性

同一 information set 中的所有完整状态必须拥有同一动作集合。否则玩家会通过“某动作是否可选”反推出隐藏信息。

## Chance 验证

对每类 chance node 检查：

- outcome 不重复；
- outcome 局部槽位为连续的 `0..remaining-1`，且通过 `CurrentChanceDescriptor()` 与剩余候选 material ID 一一映射；
- 每个概率大于零；
- 概率和与 1 的误差不超过 `1e-12`；
- 无放回抽取后，下一个 chance node 的 descriptor 不再包含已选 material ID；
- 玩家 observation 只在规则要求公开时变化。

固定 seed 只控制测试中的采样选择，不进入 `DuelState`。

## MCCFR 基准

本文所有 exploitability 门槛都指固定 OpenSpiel 提交的原生 C++ `open_spiel::algorithms::Exploitability(game, average_policy)`：终局 utility 固定为 `[-1, 1]`，两人零和时该值等于 `NashConv / 2`。`ExpectedReturns` 和 `NashConv` 显式使用 state-based policy 查询，使 MCCFR 尚未访问的信息集按 `UniformPolicy` 回退；报告同时输出 exploitability 和 NashConv，阈值只与前者比较，不得把 NashConv 代入同一阈值。

### Kuhn Poker

使用固定 solver seeds `[11, 23, 37, 53, 71]`，每个运行 200,000 iterations：

- 平均博弈值与 `-1/18` 的绝对误差不超过 `0.01`；
- 五个运行的 median exploitability 不高于 `0.02`；
- 相同 seed 的重复运行产生相同策略文件 hash。

### Duel 子树

每个真实子树分别运行：

1. uniform random policy 的初始 exploitability；
2. tabular CFR 固定运行 200,000 iterations，作为参考；
3. External-Sampling MCCFR 对上述每个 solver seed 固定运行 500,000 iterations；
4. best response 计算最终 exploitability。

每个子树必须满足：

- External-Sampling MCCFR 的 median exploitability 不高于 `0.05`；
- 相对 uniform policy 至少下降 80%；
- 与 tabular CFR 的 expected value 差异不超过 `0.02`；
- 相同 seed 重跑得到相同平均策略。

MCCFR 的单次 checkpoint 指标允许波动；测试比较固定预算后的最终值和五个 seed 的 median，不要求每次迭代单调下降。

## 抽样结构检查

除可穷举子树外，对完整游戏执行 100,000 条固定 seed 采样轨迹。root seed 固定为闭区间 `[100000, 199999]`，动作策略 seed 固定为 `root seed + 1000000`：

- information-state key 不发生 perfect-recall 冲突；
- 同 key 的 legal-action table 完全相同；
- 双方 observation 均无私有信息泄漏；
- chance 概率合法；
- 所有轨迹的玩家决策数不超过 `MaxGameLength()`，包含 chance outcome 的完整历史长度不超过 `MaxHistoryLength()`。

五种终局、全部核心扩展机制以及 `16/16 + 10/10` 奇迹契约由固定种子的合法定向 fixture 保证，不要求随机策略自然撞中稀有分支。这项检查不计算完整游戏 exploitability。

## 失败诊断

information-set 失败必须输出：

- 玩家；
- 两个完整状态的序列化 hash；
- 两条 chance/action 历史；
- 首个可见历史差异；
- information-state string；
- tensor 首个差异 offset；
- 两边 legal-action table。

MCCFR 收敛失败必须保留 solver seed、iteration 数、每个检查点的 exploitability、game value 和平均策略文件。

## 验收标准

- OpenSpiel 的顺序博弈、chance、clone、serialization 和 perfect-recall 检查通过；
- Kuhn Poker 的 value、exploitability 和确定性门槛全部通过；
- 四类 Duel 真实子树均达到 MCCFR exploitability 门槛；
- 100,000 条完整游戏抽样轨迹无 information-state 冲突或泄漏；
- 同一 information set 的 legal-action table 零差异；
- 所有测试固定 seed，可通过单条命令重复；
- 阶段二规则差分测试继续零差异；
- 奇迹报告保持 `16/16 wonder contracts`、`10/10 cross-contracts`，并与生成物锁定的 wonder-contract hash 一致。

## 验收后加固任务

现有 MCCFR 数值结果继续证明当前条件根分布下的受限子树可收敛，但不等同于完整游戏所有公共信息兼容历史的全局封闭证明。以下测试继续使用完整基础规则、Pantheon 与 Agora，且全部随机过程固定 seed。

> 完成状态：P0/P1/P2 已于 2026-07-16 全部通过，满足启动阶段 4A 完整游戏训练和阶段 4B 子博弈诊断的前置条件；证明边界仍限定为下述条件根分布。

### P0：训练前完成

1. **恢复夹具来源证明。** 每个 `DuelSubgameFixture` 保存或派生公共 action 前缀、chance 前缀、版本化 public-state hash、条件变量和未归一化 chance reach weight。四类子树必须能从 `NewInitialState()` 或阶段二 contract 前缀重放到相同序列化状态；Agora 不再直接构造终局状态，W06、W13、W16 复用阶段二前缀。验收要求重放状态逐字节一致，归一化概率和误差不超过 `1e-12`。
2. **让信息集审计产生有效等价类。** 为未公开 Building、Decree、对手 Conspiracy、Pantheon 私有候选和未来牌序分别生成固定 seed 的成对反事实 chance tape。每类至少形成一个包含两个不同裁判状态的 information set，并断言隐藏时 observation、information state、legal actions 和策略概率相同，公开后 information state 分叉。100,000 条独立轨迹只保留为压力测试，不单独承担封闭性证明。
3. **穷举条件子树不变量。** 按 information-state key 分组四个子树的全部缓存节点，逐组校验 legal-action ID、顺序、canonical 含义、tensor 和 state-based policy 概率一致；同时记录非单例 information set 数量、最大组大小和公开后的分叉见证。封闭性结论必须明确限定到夹具声明的条件根分布。

### P1：证据加固

4. **细化奇迹证据账本。** 将 W01–W16 及 10 个跨奇迹 contract 拆成 spec 中的必测分支，为每个分支记录规则来源、PHP 定向测试、C++ 定向测试和真实可达差分测试符号。只有所有必测分支的证据均存在且实际执行时，报告才显示 `16/16 + 10/10`。
5. **明确确定性和抽样范围。** 报告固定写明 Duel 重放使用的 seed；若只重放 seed 11，不表述为五个 seed 全部重放。完整轨迹报告同时输出 information-state 总数、非单例组数、string/tensor 抽样数及抽样规则。

### P2：性能代表性

6. **扩充固定 benchmark 状态集。** 复用现有 `BuildSamples`，加入复杂支付、W06、W13、W16、Senate/Influence 和即时胜利状态；继续使用相同五轮吞吐与 p95 门槛，不通过增加随机局数替代代表状态。

执行顺序固定为 P0 来源证明、成对反事实、子树穷举，再处理 P1/P2；上述门禁现已全部通过，可启动阶段 4A 完整游戏训练和阶段 4B 子博弈诊断。

## 非目标

- 不在完整游戏上运行 tabular CFR；
- 不以 MCCFR 子树策略作为最终 AI；
- 不用完整 snapshot、对手私牌或未来牌序帮助求解；
- 不为达到收敛门槛修改真实规则或终局奖励；
- 不在本阶段设计神经网络或分布式训练。

## 参考资料

- [Monte Carlo Sampling for Regret Minimization in Extensive Games](https://papers.nips.cc/paper_files/paper/2009/hash/00411460f7c92d2124a67ea0f4cb5f85-Abstract.html)
- [OpenSpiel External-Sampling MCCFR C++ 实现](https://github.com/google-deepmind/open_spiel/tree/6a1458e8a7d52b1f38265fc7ed85cfb1a3dbc85f/open_spiel/algorithms)
- [OpenSpiel CFR Python 实现与平均策略说明](https://github.com/google-deepmind/open_spiel/blob/6a1458e8a7d52b1f38265fc7ed85cfb1a3dbc85f/open_spiel/python/algorithms/cfr.py)
