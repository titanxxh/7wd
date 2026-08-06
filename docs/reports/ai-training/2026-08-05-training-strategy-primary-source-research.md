# Seven Wonders Duel 训练路线一手资料调研

日期：2026-08-05

## 结论先行

当前最值得做的不是继续增加同配方 PPO 决策数，也不是把普通 AlphaZero/MuZero
MCTS 直接套到完整游戏。结合仓库刚完成的训练证据和一手文献，建议顺序是：

1. **先把 policy-gradient 基线真正调强**：历史 4A PPO 是
   `18134 -> 256 -> 256 -> 4512` 的 flat head，entropy coefficient 只有 `0.01`，并直接
   使用终局 Monte Carlo return；当前可恢复的 g0--g4/frozen-v6 则是更大的
   `DenseResMlp`，不能把两条模型谱系混称“当前 PPO”。
   ICLR 2026 的 7,000-run 不完全信息 benchmark 发现，调好的 PPO/MMD 等通用
   policy-gradient 方法并不弱于所测的 FP/DO/CFR-based 深度算法；其中跨游戏平均较好的
   entropy coefficient 在 `0.05--0.2`。因此最先应做受控 entropy sweep、MMD 对照和
   同构 parent 上的 regularization 对照，再单独评估 action-conditioned residual，而不是
   直接承担完整 PSRO 或 R-NaD 重构。
2. **把 VRPO/Q-boosting 作为最贴近本题的新算法实验**：2026 年预印本专门研究
   不完全信息、随机均衡策略、动态离散动作和终局奖励，指出普通 GAE 仍保留未来动作
   抽样方差，并用 centralized Q critic + Expected SARSA(`lambda`) 降方差。它比只加
   GAE 更对症，但目前仍是未经充分独立复现的预印本，必须先做小预算消融。
3. **先建交叉 payoff matrix，再决定是否上 PSRO/league-lite**：当前已有 `80/20`
   current/history 自博弈，缺的是“是否真的存在循环、遗忘和可利用弱点”的 population
   证据。只有 cross-play 显示这些问题后，才把历史池改为 payoff-aware mixture 或加入
   exploiter；不预设一个新的固定 checkpoint 配比就是答案。
4. **把 CFR 系算法保留在 closed subgame、teacher 和评测角色**：CFR/MCCFR/
   Deep CFR 理论上最对题，但仓库已经证明完整游戏遍历和样本内存不现实。下一步若做
   搜索，应走 early public-belief boundary + learned leaf value 的 ReBeL/Student of
   Games 路线，而不是继续扩大末段 determinization/OneStep teacher。
5. **ESCHER 只保留为 closed-subgame 研究分支**：它用 fixed full-support sampler 和
   history-Q 避免 regret estimator 的 reach importance weight，但不是现有 PPO 上的一项
   loss。完整实现还需要两套 regret 网络、history-value 网络、平均策略网络和三类长期
   buffer；OpenSpiel 默认 dense buffer 代入本项目维度约为 1.196 TB，不能直接完整游戏
   运行。详见[专项实施调研](./2026-08-06-escher-implementation-fit.md)。
6. **R-NaD 很匹配问题类型，但应先做 closed-subgame 原型**：Stratego 与本项目同为
   双人零和、长时序、不完全信息、离散动作；不过 R-NaD 是一套特定的正则化博弈动力学，
   不能把已有的 KL loss 当成 R-NaD，完整迁移成本高。

下面每节都将“**来源明确支持**”和“**对本项目的推断**”分开。后者是基于本仓库
证据形成的工程判断，不声称论文已经在 Seven Wonders Duel 上验证过。

**2026-08-06 实施修正：** artifact state inspection 证明 T0 的 g0--g4/frozen-v6 均是
13,706,657 参数的 `dense-resmlp-v1`（width 512、4 residual blocks），而不是 4A 的
5,868,193 参数 `SharedActorCritic`。下一训练实验必须先由 T0 机械选择 raw parent，再对
同一个 `DenseResMlp` state 做 loss-only 对照；详见
[实施调研](./2026-08-06-regularized-pg-vrpo-implementation-research.md)。

## 本仓库最近训练到底卡在哪里

### 已经做对的基础

- OpenSpiel 引擎把 chance、动态合法动作和玩家信息状态明确分开；
  `InformationStateString/Tensor` 由同一可见事件 ledger 生成并验证 perfect recall，
  不是只看当前棋面的无记忆 observation。见
  [阶段 3 信息集规格](../../specs/ai-training/2026-07-14-03-mccfr-information-set-validation.md)
  和 [阶段 1 引擎规格](../../specs/ai-training/2026-07-14-01-cpp-openspiel-engine.md)。
- PPO 的全局动作空间使用严格 legal mask，训练和推理的非法动作概率为零；这与
  Huang、Ontañón 对 policy-gradient invalid-action masking 的理论与实验结论一致：
  mask 是有效做法，而且非法空间越大越重要
  （[论文原文](https://arxiv.org/abs/2006.14171)）。
- 评测使用固定 root、交换座位、冻结 policy/hash，并隔离 Development、Selection、
  Validation、Test。这比只报单个自博弈胜率可靠得多，应保留。

### 4A PPO 的强度平台

[阶段 4A 报告](../../specs/ai-training/2026-07-16-04a-training-report.md)显示：

- 50M 相对 10M 的双座位 Validation score 为 `0.5615234375`，说明继续训练确实学到
  了东西；但对 GreedyBot 和 OneStepBot 只有 `0.123046875` 和 `0.10546875`。
- 训练网络只是共享 `[256,256]` MLP；每 update 使用 256 个完整游戏，所有决策都用
  最终 `-1/0/+1`，没有 reward shaping、GAE 或 episode truncation。
- 50M 前累计约 51.6 万局，但 science 终局仅 `49` 次，political 终局 `3,550` 次，
  phase 13 在自然训练中仍为 `0`。规则测试覆盖没有问题，但自然 policy-gradient
  数据对罕见战略路径极不均衡。
- 历史策略池只保留最近 7 个 milestone；每 5 局有 1 局对历史策略，且
  [实现](../../../tools/ai/ppo/history.py)对池内策略等概率抽样。它有防遗忘作用，
  但没有使用交叉胜率、Nash 权重或弱点定向对手。

### Rapid 路线暴露出的共同失败模式

- [Rapid v6](./2026-08-04-rapid-v6-v2-multigeneration-go.md)在 32 个 confirmation
  roots 上曾以 `60.9375%` 击败 g0；到
  [Rapid v7](./2026-08-04-rapid-v7-multigeneration-replication.md)的独立 64-root 域只剩
  `52.34375%`，未过预注册的 `55%` 门。小评测域的乐观点估计没有稳定复制。
- [Rapid v34](./2026-08-05-rapid-v34-information-set-terminal-reanalysis-no-go.md)
  和 [Rapid v37](./2026-08-05-rapid-v37-two-onestep-prefix-no-go.md)都有正的平均 teacher
  gain，但收益由少数 roots 驱动，不能跨 actor、generation 和 bootstrap 稳定通过。
- 最新的 [Rapid v40](./2026-08-05-rapid-v40-actor-stratified-late-full-onestep-no-go.md)
  在 12 个末段 roots、每 root 16 个 sampled worlds、全部合法动作上完成 terminal
  teacher；OneStep 在 `10/12` roots 已经是同 continuation 下的 fixed point，只有
  actor 1 的 `2/12` roots 有严格正 improvement。末段局部改进已没有足够作用范围。
- 随后的 [Rapid v41](./2026-08-05-rapid-v41-third-last-full-onestep-no-go.md)
  又把同一 operator 前移到倒数第三个 branching decision。正式双跑给出可复现的
  **NO-GO**（不是 INVALID）：`51.60 s` 内完成 12 roots、actor
  `6/6`、192 worlds、992 trajectories；只有 `2/12` roots 的 Q 非 tied，正 improvement
  为 `0/12`，mean、median 和双方 actor mean improvement 全为 `0`。这已经足以停止继续
  增量前移 late-OneStep/terminal teacher 的探针路线。
- [Rapid v38](./2026-08-05-rapid-v38-late-sampled-belief-mccfr-invalid.md)的末段
  sampled-belief MCCFR 连第一个 root 都无法在 60 秒内返回；这只是否定该资格的运行时，
  不是证明 MCCFR 无效。更早的
  [Deep CFR ADR](../../adr/0001-limit-deep-cfr-to-closed-subgames.md)也记录了完整游戏
  20 秒扩展 220 万节点仍未完成一次 traversal，且原 dense sample 合同约需
  `88.6 GiB / 1M samples`。

另外有一个证据保留问题：4A 报告仍在，但报告引用的本机目录
`artifacts/ppo/4a-main` 当前不存在，无法从原始 checkpoint/manifest 在本机重做 4A 审计。
这不推翻已记录结果，但下一次长训练应把保留策略写入合同，而不只留下文档中的 hash。

**对本项目的推断：**当前最有证据的瓶颈是三件事叠加：

1. 历史 4A 的 `18134 -> 256 -> 256 -> 4512` 容量可能不足；当前可恢复 population 已换成
   13.7M 参数 `DenseResMlp`，但仍用单个 4512-way flat policy projection，动作语义共享
   仍是未验证的归纳偏置假设，不能把 4A 的容量诊断直接套到它身上；
2. 完整终局回报对长序列的信用分配方差大，罕见胜利路径信号尤其薄；
3. late-OneStep/terminal teacher 在 v40--v41 已近无作用范围，而更强的 tabular
   imperfect-information search 又超过当前运行时预算。

对手池是否过窄、是否存在非传递循环仍是待 cross-play matrix 验证的假设，不应在看到
matrix 之前当作已定位的主因。

## 方法一：可靠地继续 PPO，而不是只“再跑更多 PPO”

### 来源明确支持

- PPO 用 clipped surrogate objective 允许对一批 on-policy 数据做多个 minibatch
  epochs；原论文给出的是样本效率、实现简单度和 wall time 的折中，不提供多智能体
  自博弈收敛到 Nash 的保证
  （[Schulman et al., 2017](https://arxiv.org/abs/1707.06347)）。
- GAE 用 value bootstrap 在 bias/variance 之间折中，目标正是降低 policy-gradient
  估计方差
  （[Schulman et al., 2015](https://arxiv.org/abs/1506.02438)）。
- OpenAI Five 面对长时序、部分可观测和复杂离散动作时使用 PPO、GAE
  `lambda=0.95`、recurrent policy，以及 `80%` 最新策略自博弈、`20%` 旧策略对局。
  论文消融还显示 rollout staleness 增大和样本重复使用都会显著拖慢学习
  （[OpenAI Five 论文](https://arxiv.org/abs/1912.06680)）。
- ICLR 2026 的
  [不完全信息 policy-gradient benchmark](https://arxiv.org/abs/2502.08938)在 5 个
  large games、350 组超参数、超过 7,000 次训练中比较 NFSP、PSRO、ESCHER、R-NaD、
  MMD、PPO 和 PPG；在该实验范围内，FP/DO/CFR-based 深度方法没有优于通用 PG 方法。
  其 entropy 消融的跨游戏最佳平均区间为 `0.05--0.2`，明显高于常用实现的
  `0--0.01`。这是一项覆盖特定 benchmark 的实证结论，不是 PPO 普遍收敛到 Nash 的
  定理。
- [MMD 原论文](https://arxiv.org/abs/2206.05825)把 regularized mirror-descent update
  同时用于 equilibrium solving 和 self-play RL，并在 tabular IIG 上得到接近 CFR 的
  结果；它提供了一个比“只换对手池”更轻的 game-aware PG 对照。
- 任意 dense shaping 可能改变最优策略；在 stochastic games 中，potential-based
  shaping 才有保持 Nash equilibrium 不变的理论结果
  （[Lu et al., 2014](https://arxiv.org/abs/1401.3907)）。

### 对本项目的推断

- legal mask 已经正确，不应把探索预算浪费在“惩罚非法动作”上。
- legacy 4A entropy coefficient `0.01` 正好位于 2026 benchmark 所比较的常用默认值上沿，
  低于其跨游戏较优区间。最便宜的下一步是保持数据、网络和评测不变，预注册
  `0.01/0.05/0.1/0.2` sweep；这些值不是本游戏的已知最优值，不能直接把 `0.1` 固定为
  新默认。
- 当前信息状态已显式包含完整可见历史，因此“部分可观测”并不自动意味着必须先换
  LSTM。普通 actor-relative GAE 可作为便宜诊断，但 2026 VRPO 结果提示它本身仍含
  stochastic self-play 的未来动作噪声；信用分配主实验应包含 Q-boosting，而不是只做
  `lambda` 微调。
- 当前 value head 不能简单删除：Rapid v3 的两个 no-value arm 都出现明显后手弱项
  （[报告](./2026-08-04-rapid-v3-learner-ablation.md)）。更合理的是改善 value target、
  calibration 和结构，而不是去掉 baseline。
- 如果尝试 shaping，只应使用双方反对称、potential-based 的形式，并继续以原始终局
  payoff 做正式评测。按军事、科学、政治进度随意加分，可能训练出强度看似上升但
  minimax 行为已经改变的策略。
- OpenAI Five 的规模结果证明 PPO 能处理长时序，但其算力、网络和工程规模远高于本
  项目；不能据此推断“把当前 50M 延长到 500M 就会追上 OneStepBot”。

## 方法二：VRPO/Q-boosting 与 action-conditioned policy

### 来源明确支持

2026 年 5 月的预印本
[GAE Falls Short in Imperfect-Information Self-Play RL](https://arxiv.org/abs/2605.19235)
指出：不完全信息均衡通常要求随机策略，GAE 的多步 trace 会继承未来动作抽样噪声，且
这种方差即使在 state-value critic 精确时仍存在。论文提出的 VRPO：

- 采用 CTDE，actor 只看玩家可见信息，centralized critic 可在训练时看完整 state；
- 让 centralized Q critic 对动作估值，用 Expected SARSA(`lambda`) 对下一步策略分布
  求期望，构造 Q-boosting advantage，同时保留 PPO clipped actor update；
- 在 APTTT、Dark Hex、Liar's Dice、Dou Dizhu 和 HUNL 上报告强于调优基线的结果；
- 统一架构用 causal Transformer 编码 observation history，并独立编码每个 candidate
  action，再以 state/action feature 内积打分。小型 exact-exploitability 游戏中
  `alpha_base=0.1` 最好，但论文也显示该超参数需要调节。

这仍是 v1 预印本；其 `alpha=0.1`、`lambda=0.95`、PPO clip `0.02`、网络和训练规模均
不能当作 Seven Wonders Duel 已验证配方。

### 对本项目的推断

它与当前问题比“直接加普通 GAE”更接近：本项目也是 `gamma=1` 的终局回报、动态合法
动作、随机自博弈和长序列。建议把 cheap GAE 只当诊断对照，把 VRPO 作为真正的
信用分配候选。实现时必须满足：

1. actor 永远只消费 18,134 维 information state；critic 使用 world state 只能发生在
   训练端，不得进入导出 policy 或推理路径；
2. policy expectation、Q target、entropy、log-prob 和 KL 全部使用完全一致的 legal mask；
3. Q 必须保持固定玩家视角，不能在 actor 交替或同一玩家连续行动时机械翻转符号；
4. 先在短轨迹 fixture 验证 Expected SARSA trace，再比较 advantage variance、critic
   calibration 和 held-out cross-play，而不只看 training loss。

当前可恢复 `DenseResMlp` 的 flat policy projection 从 512 hidden units 一次输出 4,512 个
registry logits，没有显式共享“取牌/造奇观/触发效果”等动作结构。VRPO 的 candidate
scorer 不能证明换 head 单独
就会增益，但它给出一个直接可测的结构假设：从 action registry/schema 生成动作 token，
只对 legal candidates 做共享 scorer，或在保持 4,512-vector 导出合同的同时用
state/action embedding 内积产生 logits。这个 head 应先在最佳 PPO 配方上独立消融，
再与 centralized Q critic 组合，避免把表示增益误归因给 VRPO。

## 方法三：PSRO、policy pool 与 league

### 来源明确支持

- PSRO 维护策略集合，估计策略间的 empirical payoff table，由 meta-solver 产生
  mixture，再用 RL 训练对 mixture 的 approximate best response。原论文指出，独立
  RL 容易对训练中的其他策略过拟合，并在部分可观测任务和 poker 中验证了该框架
  （[Lanctot et al., 2017](https://papers.nips.cc/paper_files/paper/2017/hash/3323fe11e9595c09af38fe67567a9394-Abstract.html)）。
- OpenSpiel 官方仓库已有
  [PSRO v2](https://github.com/google-deepmind/open_spiel/tree/master/open_spiel/python/algorithms/psro_v2)
  和多种 meta-strategy 实现；这说明算法组件可参考，但不意味着能无改动接入本仓库的
  TorchScript/runner 合同。
- AlphaStar 将“遗忘并循环追逐自己”作为普通 self-play 的核心问题。其 league 同时
  训练面向总体的 main agents 和专门暴露弱点的 exploiters，并从 league 的策略分布
  中形成最终策略
  （[Nature 论文](https://www.nature.com/articles/s41586-019-1724-z)，
  [DeepMind 官方说明](https://deepmind.google/blog/alphastar-grandmaster-level-in-starcraft-ii-using-multi-agent-reinforcement-learning/)）。
- OpenAI Five 的 `80/20` 最新/历史对手配比说明一个很小的历史池也能作为实用稳定器；
  PSRO/league 的新增价值不是“有旧对手”，而是根据 payoff 和弱点决定该练谁。

### 对本项目的推断

仓库已经具备冻结 checkpoint、稳定 policy ID、双座位 runner、历史池和 root 隔离，
因此 **cross-play/payoff matrix 是立即该做的诊断**；但 2026 benchmark 中 PSRO 没有
优于调好的通用 PG，所以还不能据此把完整 PSRO 定为第一训练实验。先补齐：

1. 冻结 policy pool 的完整交叉 payoff matrix；
2. 基于 matrix 的 Nash/fictitious-play/PFSP 类 opponent weights；
3. 至少一种只针对 current champion 或其高胜率 counter 的 exploiter；
4. 对 population 而不是只对单一 parent 的晋级门。

现有 `80/20` current/history 与最近 7 个 milestone 等概率池只对时间维度取样。若存在
A 克 B、B 克 C、C 克 A 的
非传递循环，单一 Elo 或“新 checkpoint 胜旧 checkpoint”都可能把循环误报为进步；
payoff matrix 会直接暴露它。只有矩阵确实显示循环、遗忘或集中弱点，才试验 payoff-aware
mixture/exploiter；不从 OpenAI Five 或其他游戏外推新的固定历史占比。训练产物也不一定
非得立刻压成单网：先允许“开局采样一个
冻结策略”的 mixed policy 做研究基线；若产品最终只允许单 bundle，再做 average-policy
distillation，并单独验证它没有丢掉 mixture 的互补性。

## 方法四：NFSP

### 来源明确支持

NFSP 将 fictitious self-play 与深度 RL 结合：一个网络学习对对手历史平均策略的
approximate best response，另一个监督网络学习自己的 average strategy；它使用
reservoir sampling 避免有限窗口伪影，并用 anticipatory dynamics 跟踪对手变化。在
Leduc poker 中 NFSP 接近 Nash，而普通 RL 方法发散；论文也显示滑动窗口替代 reservoir
会导致发散
（[Heinrich & Silver, 2016](https://arxiv.org/abs/1603.01121)）。

### 对本项目的推断

NFSP 的问题类型匹配度高，但不是当前最低成本选择：它需要新的 off-policy best-response
learner、average-policy 网络和大型 reservoir；本项目单个 information tensor 有
18,134 个元素，直接保存原始 reservoir 会很贵。建议先用“PPO 作为 approximate response
oracle”的 PSRO/league-lite 获得 population 收益；只有当需要把 population 压成一个
行为平均策略时，再借 NFSP 的 reservoir/average-policy 设计，而不是先重写完整 NFSP。

## 方法五：CFR、MCCFR 与 Deep CFR

### 来源明确支持

- CFR 在每个 information set 最小化 counterfactual regret；双人零和 extensive-form
  game 中，average strategy 可收敛到 Nash
  （[Zinkevich et al., 2007](https://papers.nips.cc/paper_files/paper/2007/file/08d98638c6fcd194a4b1e6992063e944-Paper.pdf)）。
- MCCFR 的 outcome sampling 和 external sampling 在期望上做 CFR regret update，
  以更多迭代换取更低单次成本，并保留高概率 regret bound
  （[Lanctot et al., 2009](https://papers.nips.cc/paper_files/paper/2009/hash/00411460f7c92d2124a67ea0f4cb5f85-Abstract.html)）。
- Deep CFR 用神经网络近似 advantage/regret 和 average strategy，在大型 poker 上减少
  手工 abstraction 需求
  （[Brown et al., 2019](https://proceedings.mlr.press/v97/brown19b.html)）。

### 对本项目的推断

理论适配度很高，完整游戏工程适配度却很低。仓库的结构探针、内存估算和 v38 runtime
已经给出比“论文能解大 poker”更直接的本机证据。因此：

- 保留 exact CFR/Deep CFR 作为四个 information-closed subgames 的收敛与 exploitability
  标尺；
- MCCFR 可以做新的、严格限定 public boundary 的 teacher，但不能用少量 sampled worlds
  冒充“完整 information set”。若只做 belief sampling，应明确报告 sampler 与权重；
- 不建议再以“完整游戏 Deep CFR”作为下一张训练票，除非先有新的 traversal
  compression、streaming 和 learned-leaf 设计证明数量级变化。

## 方法六：ESCHER

### 来源明确支持

ESCHER 使用更新玩家固定且全支撑的行为策略采样轨迹，以 learned history-action value
直接估计到访信息集所有合法动作的即时 regret；regret estimator 不再除以 trajectory
reach probability。oracle-value/tabular 情形有高概率 regret bound，但常数依赖固定
sampler 到达各信息集的概率，function-approximation error 也会进入附加 regret 项
（[McAleer et al., 2023](https://arxiv.org/abs/2206.04122)）。最终交付物是跨迭代的
average-policy network，而不是最后一次 regret-matched policy。

OpenSpiel 固定 revision 已提供 Apache-2.0 的 PyTorch 参考实现，但官方算法表将其标为
“implemented but lightly tested”，smoke 只覆盖 Kuhn/Leduc 各两轮。它默认给 value、
regret、average-policy buffer 各预分配 100 万条 dense float64 样本；代入 18,134 信息维、
4,512 动作和两玩家拼接 history 后，逻辑 payload 为 1,196.040 GB。

### 对本项目的推断

它不要求递归展开完整 game tree，但也不能复用当前 PPO `Decision`：必须新建固定采样器、
versioned full-history Q、两位玩家 regret 网络、平均策略网络和三类 compact/ragged memory。
长路径下 fixed-uniform sampler 的最小信息集 reach 可能很小；官方实现的 chance-child、
device transfer 和 dense storage 也都需重做。因此当前只在既有 information-closed
subgames 上用 exact exploitability 验证，优先级排在
`T0 → regularized DenseResMlp PPO → VRPO` 之后。完整证据、许可和内存计算见
[ESCHER 专项报告](./2026-08-06-escher-implementation-fit.md)。

## 方法七：ReBeL、Student of Games 与 public-belief search

### 来源明确支持

- ReBeL 把 self-play RL 与 search 扩展到双人零和不完全信息游戏，在 public belief
  states 上学习 value，并用 CFR 类 subgame solving；论文给出任意双人零和游戏的
  Nash 收敛框架。论文也明确指出，AlphaZero 式既有 RL+search 不能直接处理不完全信息
  （[Brown et al., 2020](https://papers.nips.cc/paper_files/paper/2020/hash/c61f571dbd2fb949d3fe5ae1608dd48b-Abstract.html)）。
- Meta 的[官方 ReBeL 代码](https://github.com/facebookresearch/REBEL)只发布了 Liar's
  Dice 实现，而且说明 CFR 数据生成会很慢、推荐多 GPU；这是真实工程成本信号。
- Student of Games 使用 growing-tree CFR（GT-CFR）非均匀扩展最相关 public states，
  并用 full-game outcome 与递归 sub-search 训练 counterfactual value-and-policy
  network。它在 poker 之外还验证了更长时序的不完全信息游戏 Scotland Yard，并强调
  普通 MCTS 在不完全信息游戏中不 sound
  （[Schmid et al., 2023](https://pmc.ncbi.nlm.nih.gov/articles/PMC10651118/)）。

### 对本项目的推断

这是最合理的**长期搜索架构**，但前置工作比再做一个 OneStep teacher 大：

1. 定义 public state 与双方 private range/belief 的版本化表示；
2. 证明每个训练 fixture 的 conditioned public boundary，或明确采用有偏/无偏 sampler，
   不能把 4 或 16 个 selected worlds 描述成全局闭合 information set；
3. 学习双方 counterfactual values，而不是只用 acting-player scalar value；
4. 用 growing/shallow search 和 learned leaf 控制早期分支，而不是 terminal rollout 到底。

v40 已说明末段 OneStep 接近 fixed point，v41 再前移一个 branching decision 后更得到
`0/12` positive roots。因此若继续 search distillation，应改用 learned leaf 的更早、全新
public boundaries，而不是继续逐 decision 前移同一个 terminal operator；也不应复用
v40/v41 的逐 root Q 来选“容易成功”的 roots。

## 方法八：RLSearch

### 来源明确支持

RLSearch 用 blueprint policy 初始化一个局部 policy，在决策时通过 model-based rollout
和 RL fine-tuning 搜索参数空间，而不是为每个状态建立 tabular tree。论文在 cooperative
Hanabi 和 Atari Ms. Pacman 上优于相应 tabular search；作者也明确指出 upfront cost
很高，且弱 blueprint 可能受局部最优限制
（[Fickinger et al., 2021](https://arxiv.org/abs/2109.15316)）。

### 对本项目的推断

它解决的是“如何让在线搜索跨相似状态泛化”，不是双人零和不完全信息中的 Nash-sound
search；主要多智能体证据来自 cooperative Hanabi。因此它适合作为局部 teacher/
decision-time improvement 原型，不应替代 population training 或 ReBeL/GT-CFR。当前
500 ms P95 门也比论文中秒级在线 fine-tuning 更苛刻，部署前景有限。

## 方法九：MuZero、普通 MCTS 与 ISMCTS

### 来源明确支持

- AlphaGo Zero 用 MCTS 产生更强的 policy target 和 value target，再通过 self-play
  迭代提升网络
  （[Silver et al., 2017](https://www.nature.com/articles/nature24270)）。
- MuZero 学习只保留 reward、policy、value 所需的 dynamics model，并在 Atari、Go、
  chess、shogi 上结合 MCTS
  （[Schrittwieser et al., 2020](https://www.nature.com/articles/s41586-020-03051-4)）。
- 这些结果不是不完全信息 equilibrium search 的证据；ReBeL 和 Student of Games
  明确将普通 AlphaZero/MCTS 与 imperfect-information sound search 区分开。
- ISMCTS 搜索 information-set tree 而不是 determinized state minimax trees，原论文
  在三个 hidden-information domains 上优于既有 determinization 方法
  （[Cowling et al., 2012](https://pure.york.ac.uk/portal/en/publications/information-set-monte-carlo-tree-search/)）。

### 对本项目的推断

不建议做“MuZero + 普通 MCTS”主线：规则模型已经精确存在，真正困难是隐藏信息与策略
一致性，不是学不到 dynamics。ISMCTS 仍可做可部署启发式 baseline 或 teacher，但仓库
已经对它做过大量性能/强度恢复，结果说明仅扩大 budget 或微调 UCT 不足以跨过当前强度
门。下一代 search 应显式建模 public belief/counterfactual value，而非重新
determinize 更多 worlds。

## 方法十：R-NaD / DeepNash

### 来源明确支持

DeepNash 针对 Stratego：双人零和、不完全信息、超大博弈树、数百步长时序、离散动作，
且动作到终局结果没有明显局部联系。R-NaD 不做 search 或显式 opponent belief model，
而是重复三步：用 regularization policy 做 policy-dependent reward transform、在修改后的
博弈上运行 dynamics 到 fixed point、再把 fixed point 更新为下一轮 regularizer；论文
给出该序列向原博弈 Nash equilibrium 收敛的论证，并将其扩展为 DeepNash
（[Perolat et al., 2022](https://arxiv.org/abs/2206.15378)，
[DeepMind 官方说明](https://deepmind.google/blog/mastering-stratego-the-classic-game-of-imperfect-information/)）。

### 对本项目的推断

R-NaD 的问题形态匹配度可能是所有 model-free 方法中最高的，也避免了当前 MCCFR 的
tree explosion。但它不是“给 PPO loss 再加一个 KL”：正则 reward、reference-policy
outer loop、replicator/NeuRD 类 update 和策略更新节奏共同构成算法。完整迁移需要新
learner 与新合同，论文规模也不能证明单机预算足够；而 2026 benchmark 在其 5 个游戏和
调参范围内也没有观察到 R-NaD 胜过通用 PG。应先把 tuned PPO/MMD/VRPO 跑清楚；若之后
仍研究 R-NaD，只在已有四个 closed subgames
上复现 exact exploitability 下降，再决定是否做完整游戏 smoke。

## 评测与防过拟合

### 来源明确支持

- PSRO 的核心评测对象是策略集合的 empirical payoff table，而非单策略对前一代的一个
  分数；它能为 meta-strategy 和 approximate best response 提供数据。
- OpenSpiel 同时提供 best response、exploitability/NashConv、PSRO、CFR、Deep CFR、
  ISMCTS 等算法与评测组件
  （[官方算法目录](https://github.com/google-deepmind/open_spiel/blob/master/docs/algorithms.md)，
  [OpenSpiel 论文](https://arxiv.org/abs/1908.09453)）。
- 深度 RL 对随机种子和实现细节的方差可能很大；Henderson 等要求多次运行、显著性指标
  和标准化报告，而不是用单 run 点估计宣称改进
  （[Henderson et al., 2018](https://ojs.aaai.org/index.php/AAAI/article/view/11694)）。
- Procgen 的核心实验结论是：训练和评估需要覆盖多样环境分布，并用未见实例测
  generalization
  （[Cobbe et al., 2020](https://proceedings.mlr.press/v119/cobbe20a.html)）。

### 对本项目的推断

现有 root 分区、双座位配对和 Test 封存应继续作为硬边界，并补上以下 population 视角：

1. **交叉 payoff matrix**：候选、多个历史 milestone、GreedyBot、OneStepBot、main
   exploiter 两两比赛；同时报总体、两个座位和置信区间。
2. **population robustness**：报告对 meta-Nash mixture 的期望分、最差支持策略分数，
   以及新 exploiter 能取得的优势。单一 Elo 只作为摘要，不作为晋级门。
3. **closed-subgame exploitability**：四个信息闭合 fixture 继续算 exact exploitability；
   完整游戏只称“approximate best-response/exploiter score”，不要冒充 exact NashConv。
4. **多训练种子**：小规模机制至少 3 个独立 learner seeds；root seed 固定只保证对局
   可复现，不代表训练方差已覆盖。
5. **随机策略语义**：正式评测继续从 legal probability distribution 采样，不用 argmax
   把 equilibrium 所需的 stochasticity 消掉。
6. **分层但不事后筛选**：预先报告 age、actor、generation、terminal reason 和关键
   phase；这些 slice 用于保护门和诊断，不能在看过结果后删除负 cell。
7. **Test 一次性**：Development 选机制，Selection 选候选，Validation 晋级；Test 仅在
   完整训练路线冻结后打开。当前 Rapid 工作没有读取这些域，这一点应保持。

## 建议的少量可实施实验

### 实验 0：checkpoint cross-play matrix（立即做，先不训练）

目标：先判定是否真的存在 non-transitive cycle、遗忘或单一集中弱点，再决定是否改对手池。

- 对当前仍可恢复的跨度 checkpoint、Rapid g0--g4、GreedyBot、OneStepBot 做完整两两
  对局；4A artifact 若无法恢复，就明确标成 unavailable，不从报告 hash 伪造 policy。
- 只用全新 Development roots，双座位、common random numbers；16-root 只允许 fail-fast，
  任何正结论至少用独立 `64+` roots 确认。
- 报完整 payoff matrix、两个座位、terminal profile、paired CI、empirical Nash mixture
  和每个策略对 mixture 的 deviation gain；Elo 只作摘要。
- 若 matrix 没有明显循环，暂不改 history sampler；若有，再立 PSRO/league-lite 新合同。

该实验现已冻结为
[T0 population cross-play](../../specs/ai-training/2026-08-06-t0-population-crossplay.md)：
raw 与 search-bundle 各 27 comparisons、合计 6912 games；实现与 preflight 已通过，正式
Development 仍等待 clean commit 与空闲机器窗口，尚未读取合法 roots。

### 实验 A：regularized PPO/MMD 开发基准（下一主实验）

目标：回答“4A 是 PPO 不适合，还是 regularization 配方没调到 IIG 区间”，但正式实验
从 T0 选出的可恢复 `DenseResMlp` raw parent 出发，不伪造已丢失的 4A checkpoint。

- 控制组保留 legacy loss coefficient entropy `0.01`；开发 sweep 预注册
  `0.05/0.1/0.2`，另设一个 MMD-style
  regularization arm。先用小预算只排除数值不稳定配置，再在独立 Development roots 上
  确认，不能把同一小 screen 同时当选模和 GO 证据。
- 所有 arms strict-load 同一 T0 parent，固定网络、初始化 state、rollout 数、
  current/history 分布、PPO epochs 和 legal mask；现有 `PpoLearner` 只支持旧
  `SharedActorCritic`，必须先建立显式 `DenseResMlp` learner seam；
  每个进入确认的配置至少 3 个 learner seeds、约 1M--2M current-policy decisions。
- 报 entropy/KL/clip fraction/value calibration、双座位 cross-play、Greedy/OneStep 分数和
  rare terminal coverage；不打开 Selection、Validation 或 Test。
- 只有跨 seed、跨座位优于 `0.01` 控制组，才授权 10M 级训练；不因 loss 更平滑而 GO。

### 实验 B：action-conditioned policy head（表示实验）

目标：验证 flat 4,512-way head 是否妨碍动作间统计共享和罕见动作学习。

- 从 action registry 的源 schema 生成稳定 token/feature：action kind、对象、card/wonder、
  slot、payment/target 等；不手改 `cpp/generated/`。
- state encoder 与每个 legal action encoder 产生 embedding，只在 legal candidates 上共享
  scorer；导出时仍能重建 4,512 维 masked logits，保持 runner/action registry 合同。
- 以 T0 parent 为 frozen 行为锚，zero-initialized residual 必须与 parent 的
  logits/probabilities/action/TorchScript bit/parity-equivalent；再做 BC/offline parity、
  稀有 action family 分层指标和 P95 性能门，并用实验 A 的最佳 optimizer 配方做同预算
  RL 对照。若测试 actor-canonical 视角，应进入 residual 表示本身，不能破坏零残差边界。
- head 与 VRPO 分开消融；否则无法区分表示增益和 Q-boosting 增益。

### 实验 C：MC / GAE / VRPO 信用分配对照

目标：判断当前 terminal Monte Carlo advantage 的方差是否可由 temporal bootstrap 或
policy-averaged Q trace 实际转化为强度提升。

- 三臂共享同一 actor、初始化、entropy、数据量和对手分布：当前 MC；actor-relative GAE
  诊断；centralized-Q + Expected SARSA(`lambda`) 的 Q-boosting。
- critic 的完整 state 只允许出现在训练端；导出 actor 不得出现 hidden-world 字段。Q、
  bootstrap 和 payoff 必须固定玩家视角，不能按相邻 decision 是否换人机械翻符号。
- 先用短轨迹和双方连续行动 fixture 验证 trace，再以至少 3 seeds、1M--2M decisions
  比较 advantage 方差、Q calibration 和实验 0 的 frozen cross-play matrix。
- VRPO 是 2026 v1 预印本；复现失败不能反推论文错误，成功也必须经过独立 roots 和
  两个座位确认后才扩大。

### 条件实验 D：PSRO/league-lite

仅当实验 0 显示循环、遗忘或 exploiter 集中优势时进行：限制 8--16 个冻结策略，补齐
payoff matrix，用 empirical-Nash/PFSP 类权重训练 PPO approximate response，并保留现有
uniform-history 同预算控制组。每轮 best response 本身是一场完整 RL 训练，因此不得在
没有 population 诊断的情况下先投入两代以上。

### 后续实验：ESCHER、R-NaD 与 early public-belief GT-CFR

ESCHER 先在一个 information-closed fixture 上对照 oracle-Q 与 learned-Q，并测固定
sampler coverage、regret variance、compact buffer bytes/sample 和 exact exploitability；
不直接启动完整游戏。R-NaD 再在四个 information-closed fixtures 上以 exact
exploitability 复现；成功只授权完整游戏 smoke。ReBeL/GT-CFR 则从全新、更早 public
boundary 开始，以 learned leaf counterfactual values 截断搜索。v41 已否定继续逐
decision 前移 late terminal operator；后续 root 也不得根据 v34--v41 的效果结果事后筛选。

## 路线优先级汇总

| 路线 | 双人零和不完全信息理论适配 | 复用现有工程 | 建议角色 |
| --- | --- | --- | --- |
| checkpoint cross-play / approximate BR | 评测框架 | 高 | 立即诊断 |
| tuned PPO / MMD | 中；深度版主要是实证 | 高 | 下一主实验 |
| action-conditioned PG head | 算法中性 | 中高 | 下一表示实验 |
| VRPO / Q-boosting | 高度针对 IIG；目前为预印本 | 中 | 下一信用分配实验 |
| PPO + PSRO/league-lite | 高 | 中高 | 有循环证据后再做 |
| PPO + actor-relative GAE | 中；仍含未来动作噪声 | 高 | 仅作诊断对照 |
| NFSP | 高 | 中低 | average-policy/单网化备选 |
| CFR/MCCFR/Deep CFR | 高 | 完整游戏低、subgame 高 | subgame 标尺与 teacher |
| ESCHER | 高；保证依赖 fixed sampler 与 history-Q | 完整游戏低、subgame 中 | post-VRPO closed-subgame 研究 |
| ReBeL / Student of Games | 高 | 低 | 长期 search 架构 |
| RLSearch | 部分；无本项目所需 Nash 保证 | 中 | 局部 teacher 研究 |
| MuZero / 普通 MCTS | 原样低 | 中 | 不建议作主线 |
| ISMCTS | 启发式适配 | 已大量投入 | baseline/teacher，不再只扩 budget |
| R-NaD | 高 | 低 | closed-subgame 研究原型 |

最小决策建议是：**v41 到此关闭 late-OneStep terminal teacher；先完成实验 0，review 后
完成 A 的 regularization 基准，再单独完成 B 的动作 head；A/B 有稳定结果后再做 C；只有
cross-play 证明 population 问题才做 D。** 这样遵守“一张 AI 规格完成并评审后再开始下一张”
的仓库门，每一步都回答一个独立问题，也不会在
Selection、Validation、Test 上为方法选择付出数据泄漏代价。
