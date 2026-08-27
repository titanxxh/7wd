# 完整扩展观测封闭搜索自博弈范式

- 状态：Issue #39 研究结论
- 研究日期：2026-08-27
- 规则边界：**始终为基础游戏 + Pantheon + Agora**；纯基础游戏训练、课程或验收均不在候选集合内
- 证据边界：原始论文、作者官方实现、仓库当前 C++/OpenSpiel 合同与既有公开 Development/性能报告；未读取 Validation/Test 或其他封存 root

## 结论

首要假设是 **canonical-belief neural IS-PUCT Expert Iteration**：每次决策只以行动玩家的 `InformationStateString`、对应 tensor 和 legal mask 为根输入；从该信息状态确定性地产生最多 16 个兼容世界；在以 `(actor, InformationStateString(actor))` 为键的信息集树中，用 Transformer 的 masked policy/value 引导 PUCT；chance 严格按引擎公开的概率分布采样；根 visit 全向量是 policy 标签，而每局合法终局的真实回报是唯一 value 标签。

最小对照是 **prior-only self-play**：使用相同的新 Transformer 初始 checkpoint、完整扩展初始分布、示范 Policy 锚、随机种子、完整终局和 learner 日程，但不建树；直接按冻结 masked policy 行动，并把完整 masked policy 分布作为 policy 自蒸馏目标。它不是另一位启发式教师，也不期望自行改进 policy；它只回答“搜索产生的 target 是否比同一网络本身多出有效信息”。OneStep 只保留为外部实用基线，绝不进入 target、rollout、warm-start 或对照训练。

这是一个**可证伪的工程假设，不是均衡求解声明**。信息集 MCTS 的 determinization 仍可能产生 strategy fusion 和 non-locality；观测封闭只能证明策略没有读取裁判隐藏真相，不能证明 16 个世界是精确后验，也不能证明收敛到 Nash。若下文任一算法 Kill 门失败，应停止这条路线，而不是把“确定性”误写成“sound”。

## ZeusAI 中可继承与不可继承的部分

[ZeusAI 论文](https://arxiv.org/abs/2406.00741)明确把原游戏描述为没有隐藏信息。其约 92M 参数 Transformer 同时输出当前玩家价值与合法动作 policy；训练搜索最多 1,000 simulations，实战最多 5,000；先以 35,000 局规则策略终局训练 value，随后约每 3,000 局用最近约 100,000 局重训，累计约 420,000 局自博弈。policy 学根 visit 分布，value 学完整终局的 `+1/0/-1`。这些是本方案继承的“搜索作为 policy improvement、终局作为 policy evaluation”骨架。

不能继承的是普通 state-keyed MCTS 和 ZeusAI 的 chance afterstate child cap。完整扩展引擎被声明为 sequential、explicit stochastic、imperfect-information、zero-sum、terminal-reward 游戏（[`seven_wonders_duel.cc`](../../../cpp/game/seven_wonders_duel.cc)）；同一行动玩家观测可能对应不同裁判真相，普通 MCTS 会泄漏隐藏状态。Pantheon/Agora 的 chance scope 最多有 25 个 outcome，不能因访问次数截断支持集后把已有 child 当作完整 chance 分布（[`seven_wonders_duel.h`](../../../cpp/game/seven_wonders_duel.h)）。

## 决策相关候选比较

| 范式 | 私有信息与 chance 的处理 | 可用 policy target | value target | 当前仓库/官方实现 | 本轮判断 |
| --- | --- | --- | --- | --- | --- |
| ZeusAI / ordinary AlphaZero MCTS | 完全信息 state tree；chance afterstate 有渐增 child cap | 根 visit 分布 | 合法终局 | 论文算法；不适配私有信息 | **直接排除**：会让隐藏真相进入搜索键，且 chance cap 不是完整扩展 chance 合同 |
| Neural IS-PUCT / ISMCTS-style ExIt | 根从行动玩家信息状态重采样；树节点按 actor + infoset 合并；引擎概率采样 chance | 全部合法根动作的 visit 向量 | 合法终局；leaf value 只服务搜索 | 仓库已有 belief、search、batch inference seams；固定版 OpenSpiel 也有 [`is_mcts`](https://github.com/google-deepmind/open_spiel/blob/6a1458e8a7d52b1f38265fc7ed85cfb1a3dbc85f/open_spiel/algorithms/is_mcts.cc) | **首要假设**：唯一同时贴合现有引擎、目标来源和 12 小时预算的候选；但不是 sound solver |
| ExIt-OOS | OOS 在 infoset/public-state 上做带重要性权重的终局采样；平均策略收敛 | OOS average strategy | [ExIt-OOS](https://arxiv.org/abs/1808.10120)只训练 policy，没有 value head | 固定版 OpenSpiel 有 [`oos`](https://github.com/google-deepmind/open_spiel/blob/6a1458e8a7d52b1f38265fc7ed85cfb1a3dbc85f/open_spiel/algorithms/oos.cc) | **不作首轮主线**：每次迭代从初始状态走向终局，targeting 可能 miss；论文 10k simulations 证据只来自小型 Leduc/Goofspiel/Liar's Dice。保留为封闭子博弈诊断 |
| Student of Games / GT-CFR | 在 public belief state 上维护双方 information-state range；增长树 CFR | 根 public state 中所有 infoset 的平均策略 | 终局 TD(1) **以及**搜索 query 的 counterfactual values | [论文及补充材料](https://pmc.ncbi.nlm.nih.gov/articles/PMC10651118/)；无可直接复用的 7WD 官方实现 | **本轮排除**：需要尚不存在的 public-belief/range 与 re-solving；不满足“value 只来自合法终局”；不完全信息复杂度为 `O(kT²)` network calls，论文使用与数千 TPUv4 actors 同量级资源 |
| ReBeL | public belief state + depth-limited CFR subgame solving | 可选 subgame policy | solved counterfactual value vector | [论文](https://arxiv.org/abs/2007.13544)；[官方仓库](https://github.com/facebookresearch/rebel/tree/7960a42750f3407ea9eb2c3333d4c2a7961f6df4)只公开 Liar's Dice 实现 | **本轮排除**：标签语义、状态表示和递归 solve 都与当前合同不同，不能在 12 小时票内当作“替换搜索器” |

OOS 比 determinization MCTS 更接近博弈论目标，但不是本任务的最小改动。原始 [Online Outcome Sampling 论文](https://www.ifaamas.org/Proceedings/aamas2015/aamas/p27.pdf)和固定版官方实现都以终局 sampled history 更新 regret；官方实现还明确记录 target miss 后的 uniform continuation，并未实现原论文的 target compensation。ExIt-OOS 用神经 policy 做 rollout、用 OOS average strategy 做 KL target，未提供“神经 value 作截断叶子、但 learner value 仍只取终局”的验证合同。把这一新算法、长轨迹成本和新 value 语义一起塞进 12 小时首票，无法分辨失败层。

GT-CFR 与 ReBeL 的拒绝不是否定其理论质量。Student of Games 以 public belief state 和 counterfactual value-and-policy network 获得全局一致性，搜索输出根 public state 下**所有** information states 的策略；其补充材料也显示 Scotland Yard 与 heads-up no-limit poker 的 TD(1) target 概率为 0，主要 value 标签来自递归 solve。ReBeL 同样以 public belief state 的 counterfactual values 训练。这两条路线都不能诚实地被改名为本任务所要求的“终局 actor value”。

## 为什么当前 C++ seam 足以检验首要假设

当前引擎已经给出 18,134 维 information-state tensor、4,512 个全局 action、最多 512 个玩家 transition 和最多 25 个 chance outcome（[`seven_wonders_duel.h`](../../../cpp/game/seven_wonders_duel.h)）。[`DuelBeliefSampler`](../../../cpp/bots/duel_belief.cc)在行动玩家决策点：

1. 固定行动玩家的 information tensor 与 legal actions；
2. 兼容世界不超过 16 时全部枚举，超过时确定性地产生最多 16 个唯一 world；
3. 按 world id 排序，对返回集合赋 uniform weight；
4. 拒绝任何改变行动玩家、legal actions 或 information tensor 的 world；
5. 通过 `ResampleFromInfostate` 接到 OpenSpiel ISMCTS 接口。

因此它已经是合格的 **observation-closed proposal**，但 `uniform-over-returned-worlds` 不是 policy-conditioned Bayesian posterior。报告和 manifest 必须保留这个名字与限制；大信息域不得声称“枚举完整 belief”。

[`FrozenPolicyBundle`](../../../cpp/ai/frozen_policy_bundle.cc)也已证明所需机制可落地：搜索键是 `(player, InformationStateString(player))`，根 proposal 最多 16 worlds，chance 通过 descriptor/probability 和独立确定性随机 lane 采样，神经网络只读取行动玩家 tensor/legal mask，并能输出完整根动作 trace。现有 [`TARGET_CONTRACT`](../../../tools/ai/neural_search/bundle.py)已区分根 visit policy 与 complete-terminal actor value。[`SampledBeliefSubgame`](../../../cpp/ai/sampled_belief_subgame.cc)则可以把已证明封闭的有限 worlds 包成根 chance subgame，供 exact exploitability/OOS 诊断。

这些只证明 seam 可复用，不授权继承旧 `da_is_exit_v1` 权重、Dense ResMLP、OneStep/heuristic 教师或历史搜索结果。旧完整游戏 ISMCTS V1 的一次性 Holdout 只有 `0.40625`（[`2026-07-21-04c-information-set-uct-search.md`](../../specs/ai-training/2026-07-21-04c-information-set-uct-search.md)），后续曾出现 Development 强度过门但性能失败的 profile，例如 `0.578125`、P95 约 `174 ms`（[`R8`](../../specs/ai-training/2026-07-22-04c-r8-bounded-greedy-head-performance-recovery.md)）。新假设成立的必要条件正是：新 Transformer 的 prior/value 和新自博弈 target 能产生旧启发式恢复没有产生的稳定改进。

完整游戏 Deep CFR 不重新进入候选。仓库 ADR 记录，一次结构 probe 在 20 秒内展开约 220 万节点仍未完成一次完整遍历，原 dense contract 每百万样本约 88.6 GiB；它只获准用于四个封闭子博弈（[`ADR-0001`](../../adr/0001-limit-deep-cfr-to-closed-subgames.md)）。

## 首要假设的冻结合同

### 1. 状态、belief 与搜索键

- 每一局必须从基础游戏 + Pantheon + Agora 的正式标准初始状态开始，双方整局使用同一冻结 generation；不允许 base-only curriculum、中间状态 curriculum 或跨 generation 对局。
- 每个策略请求只接收行动玩家规范化后的 information tensor、legal mask、公开规则/schema hash 与 decision index；不得接收 serialized referee state、隐藏 material placement、真实 hidden-world id 或 opponent 私有历史。
- 根 belief 完全由 `(rules contract, actor, InformationStateString(actor))` 决定。小域完整枚举；大域使用固定最多 16 个确定性 unique worlds 和 uniform proposal。`belief_hash`、world ids、权重和采样版本进入 trajectory manifest。
- 树节点只以 `(actor, InformationStateString(actor))` 合并；若同键出现不同 legal set，整局为 Invalid。该键在单次根搜索中共享统计，但不把某个 determinization 的隐藏 id 写入 key 或网络输入。

### 2. PUCT、chance 与动作

- Transformer 给每个合法动作 masked prior，并给当前 actor 一个 `[-1,1]` leaf value；PUCT backup 在节点 actor 视角取值。搜索 leaf value 只用于规划，不进入 learner 标签。
- 根 policy target 在逻辑上必须是 4,512 维全局 action-registry 向量；每个当前合法动作都有显式 entry，非法动作严格为 0。磁盘可用 `legal mask + 全部 legal entries` 无损稀疏编码，但不得省略零 visit 的合法动作。每个未被“根战术证明”严格证明为即时必败的合法动作先获得至少一次 visit，再按 PUCT 分配余额；被严格证明排除的动作保留为 `0` visit 并携带 proof trace。证明失败只能是 `unresolved`，不能调用 OneStep/Greedy 补值。
- chance 节点只使用引擎 `ChanceOutcomes()` 的完整 action/probability 列表和语义 descriptor；每次抽样使用与 belief、网络、对局 action sampling 分离的确定性随机 lane。不得使用 ZeusAI afterstate child cap、top-k chance 或从裁判未来 chance tape 偷看 outcome。
- 训练行动按温度化根 visit 分布采样；评测行动使用冻结 deterministic argmax/tie-break。温度日程、simulation 档、选择深度、batch/worker 数和 tie-break 都写入 search contract，12 小时运行期间不得修改。

simulation 数不在这张研究票里拍脑袋定死。后续 prototype 只可在公开 Development 语料上比较一个预注册小梯子（建议 `64/128/256`），选出满足下文 teacher-improvement 与吞吐门的**最小**档；没有档位同时过门即 Kill，不得打开封存 root 后降档补救。

### 3. 自博弈与 generation 原子性

- 一局的每个玩家决策都必须完成同一冻结搜索合同并保存完整 legal-root target，最终到达引擎合法终局后才原子提交 trajectory。
- 中止、超时、非法 action、缺根 target、非有限输出、跨 generation、worker fallback 或未到终局的 episode 全部丢弃，不得将已有前缀用于训练。
- learner 只消费密封 manifest 指向的完整 trajectory；模型、rules/schema、belief、RNG、search、target、demo partition 与 source generation hash 全部参与 generation identity。
- 新 Transformer 从头初始化；若使用 BGA 示范，只能在冻结 train partition 上提供合法专家动作 policy warm-start/持续 Policy 锚。BGA outcome、Elo、隐藏补全或回放结果不得成为 value、belief 或搜索标签。

## Target provenance

| 训练量 | 唯一允许来源 | 明确禁止 |
| --- | --- | --- |
| 自博弈 policy | 当前决策冻结根搜索对**全部合法动作**的 visit counts，归一化后写入 4,512 维 masked vector | 选中动作 one-hot、root Q、leaf value、OneStep/Greedy action、裁判隐藏 world、缺失合法动作的稀疏 target |
| prior-only 对照 policy | 同一冻结网络在当前 actor information state 上的完整 masked policy 分布 | OneStep、搜索 visit、真实隐藏 state 的 oracle policy |
| 示范 policy | 已验证 BGA train partition 的唯一合法 canonical expert action；只作 policy warm-start/锚 | 回放胜负 value、Elo value、示范 belief、held-out 混入训练 |
| primary 与 control 的 value | 只有完整、合法、同 generation 自博弈的引擎 terminal return；每个样本转换为当时 actor 视角 | search Q、Transformer leaf estimate、heuristic score、截断 bootstrap、BGA outcome、未完成 episode |
| chance/belief | 不是监督标签；只作为版本化搜索 proposal 与 trajectory provenance | 把 sampled world id 当 belief label，或声称 16-world uniform 是精确 posterior |

OpenSpiel 固定版本的 [AlphaZero Torch actor/learner](https://github.com/google-deepmind/open_spiel/blob/6a1458e8a7d52b1f38265fc7ed85cfb1a3dbc85f/open_spiel/algorithms/alpha_zero_torch/alpha_zero.cc)同样把根 policy 随 trajectory 保存，并在终局后把 game return 赋给各状态；这与 ZeusAI 的 target 来源一致。这里的关键收紧是：private-information root search 不能改变 learner 的终局 value provenance。

## INVALID 与 Kill gates

`Invalid` 表示实验合同或基础设施没有被执行，修复后按原合同从头重跑；`Kill/NO-GO` 表示合同被正确执行但首要假设未提供足够证据，停止 12 小时放大。二者不得合并。

### Contract INVALID（任何一项立即作废）

1. **规则集**：出现任一纯基础游戏样本、禁用 Pantheon/Agora 的初始状态、非正式中间起点，或不能到达五类合法终局的完整扩展流程。
2. **观测封闭**：对已构造的双方座位、各私有 action family 的 hidden-state twins，只要 `(actor, InformationStateString, legal actions)` 相同，belief hash/world ids/weights、完整 prior、完整 visit target、selected action 与非计时 search trace 必须逐字相同；任一差异即隐藏泄漏 Invalid。
3. **target 完整性**：policy vector 缺任一合法动作、非法动作有质量、总和不为 1、非有限；value 不是同 generation 合法终局的 actor return；chance 节点被误写为玩家训练样本；任一项即 Invalid。
4. **随机与复现**：相同 bundle、root、seat、decision history 的两次运行必须得到相同 chance/belief/search/action/trajectory hash；CPU eager、TorchScript 与 C++ route 的 masked logits/value 超约定误差或 argmax 不一致即 Invalid。
5. **运行完整性**：OOM、GPU owner 重启、推理 fallback、actor 崩溃、队列丢请求、越过资源隔离或读取封存评测 root 均为 Invalid，不计入算法输赢。

### Algorithm Kill / NO-GO（有效运行后的硬停止）

1. **封闭子博弈 sanity**：在现有四个枚举封闭 fixture 上，以同一冻结网络逐 information state 求 primary 与 prior-only strategy。最高冻结预算相对 control 必须在至少 3/4 fixture 将 exploitability 降低至少 10%（相对值），且任一 fixture 不得恶化超过 `0.05` 绝对值；否则 Kill。该诊断不被称作完整游戏策略。
2. **搜索即刻改进**：训练前，在预注册的 256 个公开 Development roots 上做双座位 paired `primary search vs same raw network`。必须 paired score `>=0.55`、paired 95% CI 下界 `>0.50`，且两个座位 point estimate 都 `>0.50`；否则 root visit 不是合格教师，Kill。只允许从 `64/128/256` 中选择满足门的最小预算，不能读取 sealed roots 后调参。
3. **端到端吞吐**：空闲单台 DGX Spark 上的 30 分钟完整 pipeline pilot（actors、batched inference、learner、一次 checkpoint/manifest）必须持续 `>=0.10` 个有效完整游戏/秒、零 Invalid，并在计入 4/8/12 小时趋势评测和封存开销后仍投影 `>=4,096` 局有效 trajectory；否则本轮 12 小时假设 Kill。
4. **12 小时强度趋势**：预先冻结 g0、4h、8h、12h checkpoint 与互不重叠的公开 Development root 分区。8h 和 12h 对 g0、prior-only control 的 paired point estimate 都必须 `>0.50`，两个座位都不得低于 `0.50`；12h 对二者的 paired 95% CI 下界还必须 `>0.50`。任一比较失败即停止放大；loss、value MSE 或示范 top-1 不能替代对局门。
5. **预算不反常**：在同一冻结 network/root 上，获选预算相对 64-simulation 档的 paired score 不得低于 `0.50`，四个 fixture 的 exploitability 也不得多出 `>0.01` 绝对退化；若更高预算系统性更差，视为 determinization/backup 偏差而 Kill，不把它解释成采样噪声后继续加预算。

这些门只判定“是否值得在当前合同上继续”；最终 OneStep 严格优胜、fresh Validation、Test 和发布性能仍由后续封存链决定。本研究没有授权打开那些数据。

## 单台 DGX Spark 的 12 小时可行性

结论是 **有工程可行性，尚无速度证明**。

- 纯 C++ 引擎并非主要瓶颈：既有完整扩展 stress 复跑 100,000 局耗时 229.07 秒，约 437 局/秒（[`greedy-onestep validation report`](../../specs/ai-training/2026-07-17-greedy-onestep-validation-report.md)）。
- 旧 neural-search 自博弈在 16 actors 下实测 `0.14298–0.14809 games/s`，learner 每代只用约 6 秒，主要成本在 C++ 搜索（[`rapid-v2 report`](../../reports/ai-training/2026-08-04-rapid-v2-fast-feedback.md)）；另一份 end-to-end collection 实测 `0.149675 games/s`、batch 16、queue P95 `2.087 ms`（[`rapid-v27 report`](../../reports/ai-training/2026-08-05-rapid-v27-current-parent-on-policy-value-no-go.md)）。按该范围，12 小时约可产生 6,177–6,466 局；硬下限 `0.10` 则是 4,320 局，给 4,096 局目标留下约 5% checkpoint/eval 余量。
- 新 Transformer 可能比旧模型慢，以上只能证明现有并行搜索/批推理架构曾达到数量级，不能把历史吞吐当成本轮 PASS。prototype 必须实测 legal-action candidate head、batch size 与 `64/128/256` 搜索梯子后冻结最小合格档。
- ZeusAI 的约 420,000 局和 Student of Games 的大规模 TPU 资源都不可能在首个 12 小时窗口复制。因此 12 小时门只要求**可重复强度趋势**，不是论文级最终强度或 Nash 结论。
- OOS 每个 iteration 需要从初始状态走到终局，ExIt-OOS 的 10k-simulation 证据来自小型游戏；GT-CFR 在不完全信息下是 `O(kT²)` public-state/network-call 量级。两者都没有当前 7WD 单机吞吐证据，所以不能替代上述可测主假设。

## 后续票与雾区

1. **直接后继 prototype**：实现并验证 primary/control 的 observation-closure twins、full legal target、chance/replay parity、`64/128/256` teacher-improvement 和 30 分钟吞吐；只在全部 Contract gate 通过后才允许 12 小时训练票。
2. **belief proposal 敏感性雾区**：16-world uniform proposal 不是 posterior。若 primary 过 teacher gate 但在 seat/fixture 上不稳，单独研究 `8/16/32` cap sensitivity 或 policy-conditioned range；它会改变 belief contract，不能在 12 小时运行中热修。
3. **OOS 非阻塞诊断**：固定版 OpenSpiel OOS 只在四个已证明封闭子博弈上与 neural IS-PUCT 比 exploitability、target miss 与 simulations/second；结果不能晋级完整游戏。
4. **public-belief solver 远期雾区**：只有 primary 有效 Kill 且能先定义完整扩展 public observation、双方 ranges、counterfactual-value schema 与 safe re-solving，才另开 GT-CFR/ReBeL feasibility；不得沿用本报告的 scalar terminal-value checkpoint。

## 一手来源

- Alessandro Peluso et al., [*ZeusAI: Learning to Play 7 Wonders Duel without Human Data*](https://arxiv.org/abs/2406.00741), 2024.
- Peter I. Cowling, Edward J. Powley, Daniel Whitehouse, [*Information Set Monte Carlo Tree Search*](https://eprints.whiterose.ac.uk/id/eprint/75048/1/CowlingPowleyWhitehouse2012.pdf), IEEE TCIAIG, 2012.
- Viliam Lisý et al., [*Online Monte Carlo Counterfactual Regret Minimization for Search in Imperfect Information Games*](https://www.ifaamas.org/Proceedings/aamas2015/aamas/p27.pdf), AAMAS, 2015.
- Johannes Heinrich, David Silver, [*Deep Reinforcement Learning from Self-Play in Imperfect-Information Games* / ExIt-OOS manuscript](https://arxiv.org/abs/1808.10120), 2018.
- Martin Schmid et al., [*Student of Games: A unified learning algorithm for both perfect and imperfect information games*](https://pmc.ncbi.nlm.nih.gov/articles/PMC10651118/), Science Advances, 2023.
- Noam Brown et al., [*Combining Deep Reinforcement Learning and Search for Imperfect-Information Games*](https://arxiv.org/abs/2007.13544), NeurIPS, 2020; [author implementation](https://github.com/facebookresearch/rebel/tree/7960a42750f3407ea9eb2c3333d4c2a7961f6df4).
- Google DeepMind, [OpenSpiel pinned ISMCTS](https://github.com/google-deepmind/open_spiel/blob/6a1458e8a7d52b1f38265fc7ed85cfb1a3dbc85f/open_spiel/algorithms/is_mcts.h), [OOS](https://github.com/google-deepmind/open_spiel/blob/6a1458e8a7d52b1f38265fc7ed85cfb1a3dbc85f/open_spiel/algorithms/oos.h), [external-sampling MCCFR](https://github.com/google-deepmind/open_spiel/blob/6a1458e8a7d52b1f38265fc7ed85cfb1a3dbc85f/open_spiel/algorithms/external_sampling_mccfr.h), and [AlphaZero Torch](https://github.com/google-deepmind/open_spiel/blob/6a1458e8a7d52b1f38265fc7ed85cfb1a3dbc85f/open_spiel/algorithms/alpha_zero_torch/alpha_zero.cc), revision `6a1458e8a7d52b1f38265fc7ed85cfb1a3dbc85f` pinned by this repository.
