# 示范加自博弈的信息集学习范式

- 日期：2026-08-03
- 对应决策票：[选择示范加自博弈的信息集学习范式](https://github.com/titanxxh/7wd/issues/28)
- 调研范围：原始论文、官方/上游实现和本仓库一手证据；外部源检索至 2026-08-03

## 决策

首轮采用**示范锚定的信息集 Expert Iteration**（下文简称 `DA-IS-ExIt`）：

1. 只用经过引擎重建、合法动作和信息边界验证的 canonical 示范，以 masked behavior cloning 初始化 policy；原始 replay 是来源证据，不直接进训练。
2. 把现有 observation-closed ISMCTS 改造为搜索专家：network policy 提供合法动作先验，actor-relative value 评估叶子，搜索访问分布成为 policy 目标，完整自博弈终局成为 value 目标。
3. 训练期不断以神经网络引导搜索、以搜索反过来蒸馏网络；每个 batch 保留小比例冻结示范样本作 policy 锚，但 value 不从“高分对局的胜者”直接外推，主要从完整自博弈回报学习。
4. 发布物仍是冻结预算的**神经网络引导信息集搜索策略**，不是纯网络一步策略。

这是面向“12 小时内看到完整游戏强度趋势”的工程决策，**不声称收敛到 Nash equilibrium**。Expert Iteration 原论文把搜索规划和网络泛化分开，并让两者递归互相改进；这个结构与目标搜索策略直接一致。但原论文的 Hex 是完美信息 MDP，因此本决策只借用其 policy-improvement 循环，信息不完全性必须由本项目的 canonical belief 和信息状态约束承担。[原始 Expert Iteration 论文](https://arxiv.org/abs/1705.08439)

## 为什么这条路线最适合当前条件

### 示范数据的作用正好，但不把它当上限

当前盘点有 1,704 份原始双视角 replay；已有可信基线是 267 局、31,528 个 canonical 专家决策。数量足以产生比随机更有意义的 policy prior，但不足以单独支撑长时域 value 学习或覆盖全部 4,512 动作域。Expert Iteration 的 Hex 实验同样先做 imitation，然后让搜索产生更强的新目标；它还报告 value 网络在大量搜索位置后才带来显著改善。[原始 Expert Iteration 论文，在线数据聚合与 policy/value 实验](https://ar5iv.labs.arxiv.org/html/1705.08439#S6)

将人类示范仅作启动先验、再用自博弈和搜索超越示范，也有 AlphaGo 的一手先例：其 policy 先从专家对局学习，后续由自博弈和搜索改进。这是架构类比，不是对 Duel 样本效率的直接证明。[Google DeepMind 的 AlphaGo 方法说明](https://deepmind.google/research/alphago/)

### 每个搜索根都能产生比纯 on-policy RL 更密的决策目标

Masked PPO 每个访问状态主要产生一个已采样动作和稀疏终局回报；搜索专家则可对同一根的多个合法动作分配访问和价值，再蒸馏为分布目标。“在本游戏上它将更省样本”是基于这个目标密度和现有引擎吞吐的工程推断，需由 12 小时试验验证；不应由 loss 下降替代对局证据。Expert Iteration 原论文的在线版也报告搜索与网络互相改进，并在它的 Hex 实验中比 REINFORCE 更快学到强策略。[原始 Expert Iteration 论文，实验结果](https://ar5iv.labs.arxiv.org/html/1705.08439#S6)

本仓库已经有适合这个循环的高价值 seam：完整 OpenSpiel 游戏、`InformationStateTensor`、4,512 动作合法 mask、canonical belief sampler、ISMCTS 和固定双座评测。[信息状态与动作域](../../../cpp/game/seven_wonders_duel.h) [canonical belief sampler](../../../cpp/bots/duel_belief.cc) [ISMCTS 实现](../../../cpp/bots/duel_bots.cc) [评测 runner](../../../cpp/evaluation/duel_evaluation_runner.cc)

### 训练物与发布物同构

最终策略也要在每步搜索，因此用搜索产生训练目标避免了“训练一个纯 policy，发布时再临时套一个搜索”的目标错位。神经网络在这里有两个可直接验收的任务：把预算集中在有希望的动作上，并在终局外给出可替换手写 heuristic 的 actor-relative value。

## 搜索闭合性和准确声明

`DA-IS-ExIt` 的搜索专家必须满足以下不可放宽的边界：

- 根策略输入只来自行动玩家的 `InformationStateTensor` 和 legal mask；不得将裁判隐藏状态作为网络输入。
- 搜索根的 hidden worlds 只由 canonical belief sampler 根据该玩家信息生成；相同 information state、合法动作和冻结随机合同必须得到相同 belief 和策略输出。
- 搜索树按玩家 information state 聚合统计，而不是为每个裁判世界构造独立 perfect-information 树。这是 ISMCTS 相对普通 determinization 的核心结构。[原始 ISMCTS 论文](https://doi.org/10.1109/TCIAIG.2012.2200894)
- 训练和评测的每次动作都要走同一信息边界；不允许训练 actor 借用 full state 而发布 actor 只看 observation。

同时必须正确命名现有能力：`DuelBeliefSampler` 在兼容世界超过 16 时只产生 16 个确定性均匀权重世界。它是观测封闭的工程 belief，不是枚举完整公共信息状态，也不是根据双方策略计算的精确 posterior/range。[现有 sampler 的 16-world 上限与权重](../../../cpp/bots/duel_belief.h) [具体枚举/采样逻辑](../../../cpp/bots/duel_belief.cc)

所以，这条路线的验收语言是“在封存双座位对局中变强，且完整游戏观测封闭”，不是“全局低 exploitability”或“精确 belief”。

## 候选范式比较

| 范式 | 与示范和目标搜索的契合 | 信息不完全性 | 单 GB10 / 12h 工程风险 | 决定 |
| --- | --- | --- | --- | --- |
| `DA-IS-ExIt` | BC prior 可立即消费 canonical 示范；搜索目标与发布物同构 | 使用现有 observation-closed belief/ISMCTS；是近似搜索，无 Nash 保证 | 低到中；主要工作是神经 prior/value 和数据回路 | **首轮选用** |
| ReBeL | 自博弈搜索和 policy/value 学习同构；示范可初始化 policy，但不是原生核心 | 在 public belief state 上做 CFR-D/FP，两人零和下有理论保证 | 高；需新建公共状态、策略条件 range 和 counterfactual-value 管线 | 首轮排除 |
| Student of Games / GT-CFR | 最接近长时域不完全信息的理论化终局；训练与测试都可搜索 | 公共树 GT-CFR、safe continual re-solving 和 counterfactual value-and-policy network，理论上 sound | 很高；需枚举每个 public state 的 information states，原实验为大规模分布式系统 | 保留为长期北极星，不作首轮 |
| NFSP | 可把示范灌入 average-policy 网络，但会改变原始 reservoir/虚拟对战语义 | DQN 近似 best response，SL 网络近似历史平均策略；是无搜索 model-free 路线 | 实现可用，但长时域、4,512 动作和稀疏回报的样本风险高；与最终搜索物错位 | 排除 |
| 完整游戏 Deep CFR | 不自然消费示范；不产生目标发布搜索器 | 理论上针对不完全信息，但全局 traversal/sample 负担已被本仓库否决 | 很高；既有 2.2M-node 探针未完成一次全局 traversal | 按 ADR 保持排除 |
| 纯 PPO / 其他无搜索 on-policy RL | 示范 warm-start 可行，但不利用每步搜索改进 | 只要输入封闭就不泄漏，但自我对战无 equilibrium 保证 | 本仓库 50M 决策已只得到对 `one_step:v1` 0.1055 的固定评测得分 | 不再作主路 |

### ReBeL：理论契合，但现有 belief 不是它需要的 PBS

ReBeL 把状态提升为 public belief state：公共观测加上由双方策略诱导的信息状态分布，并在 depth-limited subgame 中用 CFR-D 或 FP 搜索。论文在两人零和条件下给出收敛保证，但也明确指出，value/policy 输入大小随 public state 中 infostate 数量线性增长，在公共知识少的游戏中不可处理。[原始 ReBeL 论文，PBS 和限制](https://ar5iv.labs.arxiv.org/html/2007.13544)

论文的 Liar's Dice 设置使用单 GPU、60 CPU 数据线程、25.6M 训练样本，训练和测试搜索均为 1,024 迭代。官方仓库当前标记为 archived，只公开 Liar's Dice 实现，README 还说 CPU 生成“pretty slow”并建议多 GPU 生成。[论文实验配置](https://ar5iv.labs.arxiv.org/html/2007.13544#A5) [官方 ReBeL 仓库](https://github.com/facebookresearch/rebel) [README，固定提交](https://github.com/facebookresearch/rebel/blob/7960a42750f3407ea9eb2c3333d4c2a7961f6df4/README.md)

因此 ReBeL 不是“把当前 16 个 worlds 丢给网络”就能得到的升级；它需要一个新的公共观测/range/counterfactual-value 模块。这个决策应在 `DA-IS-ExIt` 产生强度信号后再单独建票，不应阻塞首个 12 小时闭环。

### Student of Games：长期理论方向，不是单机快速试验

Student of Games 用 GT-CFR 逐步扩展 public tree，在每个决策搜索，并用 safe continual re-solving 保持前后搜索一致；它的训练同时产生主线 policy 目标和递归子搜索 counterfactual value 目标。[原始 Student of Games 论文，训练段](https://ar5iv.labs.arxiv.org/html/2112.03178#Sx4.SSx5)

它对本项目的问题也同样直接：论文明确说必须枚举每个 public state 中的 information states，并把这列为可能难以承受的限制；GT-CFR 在不完全信息下的搜索复杂度为 `O(kT²)` public-state visits/network calls。其挑战域实验使用与 3,500 个 TPUv4 actor 类似的 TPU 资源，不能被解读为单 GB10 在 12 小时可复制的证据。[搜索复杂度](https://ar5iv.labs.arxiv.org/html/2112.03178#Sx4.SSx3.SSSx1) [训练资源](https://ar5iv.labs.arxiv.org/html/2112.03178#Sx2.SSx3.SSSx2) [论文自述的 information-state 枚举限制](https://ar5iv.labs.arxiv.org/html/2112.03178#Sx3)

SoG 还强调，普通 determinization/ISMCTS 类搜索不保证随计算增加收敛到最优策略。这是本推荐必须保留的失败边界：如果 `DA-IS-ExIt` 有强度趋势，它仍只是实用搜索路线；如果未来目标改成全局低 exploitability，就应升级公共 belief/range 基础设施并重新选择 GT-CFR/ReBeL，不能将 ISMCTS 结果重新命名为 sound search。

### NFSP：上游有实现，但与搜索目标错位

NFSP 用一个 RL/Q 网络近似对历史平均对手的 best response，另一个 SL 网络通过 reservoir 学习自己过往 best-response 行为的平均策略，并通过 anticipatory parameter 在两种模式间按 episode 切换。[原始 NFSP 论文](https://arxiv.org/abs/1603.01121) [当前 OpenSpiel PyTorch NFSP 实现，固定上游提交](https://github.com/google-deepmind/open_spiel/blob/112b77704631fc2ce7ad8e4581f6ca09798ce15a/open_spiel/python/pytorch/nfsp.py)

这个循环不包含测试时搜索，而当前发布目标明确需要搜索。原论文的 Limit Hold'em 实验只有 3 种语义动作，使用 30M SL reservoir，学习曲线延伸到约 35M iterations；这不支持它能在 4,512-action、长时域 Duel 上 12 小时出强度信号。将专家 replay 直接填入 NFSP 的平均策略 reservoir 还会改变“自己历史 best responses 的平均”语义，需要新的理论和对照，不是零成本示范利用。

OpenSpiel 上游目前同时列出 ISMCTS、NFSP 和 Deep CFR，但将 ISMCTS 标为“implemented but lightly tested”；上游有算法不等于它已适配本项目的 belief 和强度目标。[当前 OpenSpiel 算法目录，固定上游提交](https://github.com/google-deepmind/open_spiel/blob/112b77704631fc2ce7ad8e4581f6ca09798ce15a/docs/algorithms.md)

## 12 小时快速有效性试验如何落在这个范式上

这不是完整训练日程，而是决定这个范式值不值得放大的最小闭环：

1. **0–1h：管线和吞吐门禁。** 只使用现有 canonical 示范基线，验证 GB10 训练、C++ 自博弈、batched inference、legal mask 和搜索世界封闭；未转换的原始 replay 不阻塞开始。
2. **1–2h：policy-only 示范 warm-start。** 训练 masked policy prior，冻结一个 `t=2h` 网络。监看 loss/accuracy 只用于排查管线，不是 go/no-go。
3. **2–8h：在线搜索改进。** 自博弈每个真实决策根用冻结的小搜索预算产生 legal-action 分布，终局产生 actor-relative value；GPU 持续更新 policy/value，示范 policy batch 作固定比例锚点。冻结 `t=4h` 和 `t=8h` checkpoint。
4. **8–12h：只读强度趋势。** 用预注册 Development roots 做固定双座位配对，比较 `t=2h/4h/8h/12h` 的同预算搜索策略，并对比 `one_step:v1`。必须报告对局分数、双座位、置信区间和搜索吞吐；不用 replay held-out 或 loss 作强度结论。

首轮只用一个固定 seed 完成快速反馈。只有搜索策略的配对强度随 checkpoint 呈稳定同向改善，才进入 48–72 小时放大和两个附加 seed 的统计复现。如果只有 BC accuracy/value loss 改善，或搜索后的对局强度无有序趋势，就是 no-go。

## 明确排除项

- **不用普通 AlphaZero/MCTS 直接搜裁判状态。** AlphaZero 是完美信息路线；在 Duel 上必须先经过 canonical belief 并按 information state 聚合。Student of Games 也明确指出普通 MCTS 对不完全信息不 sound。[原始 Student of Games 论文](https://ar5iv.labs.arxiv.org/html/2112.03178#Sx1.SSx1.SSSx1)
- **不把 raw replay 、损坏 replay 或无法通过训练轨迹等价的世界强行纳入。** 首轮的快速性不能靠降低数据可信性换取。
- **不用示范胜负直接训一个唯一 value 真值。** 高分玩家筛选和两个玩家都强的条件会使它成为有偏轨迹标签；示范主要锚 policy，value 用自博弈完整回报和搜索目标学习。
- **不在首轮实现 ReBeL 或 GT-CFR 的简化仿品并沿用其理论名称。** 没有 policy-conditioned public ranges、counterfactual values 和 safe re-solving，就不是 ReBeL/SoG。
- **不重启纯 PPO、NFSP 或完整游戏 Deep CFR 作为主线对照。** 它们都不产生当前目标的发布搜索器；纯 PPO 和完整游戏 Deep CFR 还已有本仓库负证据。[50M PPO 报告](../../specs/ai-training/2026-07-16-04a-training-report.md) [Deep CFR ADR](../../adr/0001-limit-deep-cfr-to-closed-subgames.md)
- **不以单个最终 checkpoint 对 `one_step:v1` 的偶然胜负作快速试验结论。** 问题是训练链是否产生有序强度趋势，因此必须比较时间序列 checkpoint 并保持配对双座位协议。

## 对既有 Deep CFR ADR 的影响

[“Limit Deep CFR to closed subgames”](../../adr/0001-limit-deep-cfr-to-closed-subgames.md) **保持 accepted，不需要 supersede，与本决策正交**。

原因是：

- 该 ADR 决定的是 Deep CFR 只在已证明信息集封闭的小型子游戏中作非阻塞诊断，并不是对所有全局自博弈或所有 CFR-family search 的永久禁令。
- `DA-IS-ExIt` 不训练 Deep CFR advantage/average-policy 网络，不执行全局 CFR traversal，也不用 exact exploitability 宣称完整游戏成功。
- 如果未来决定实现 SoG/GT-CFR 或 ReBeL，应另建 ADR 说明 public belief/range、子游戏分解和计算边界；那时可以引用本 ADR 的负证据，但仍不必将“Deep CFR 只限封闭子游戏”本身撤销。

## 结论

现在不应在 ReBeL、SoG 和 NFSP 之间选一个论文名字照搬；应选择一个与已有数据和发布物同构的学习循环。`DA-IS-ExIt` 是目前唯一同时满足以下四点的候选：

- 立即消费现有 canonical 高水平示范；
- 直接复用可信 OpenSpiel 引擎、belief sampler、ISMCTS 和评测 runner；
- 训练时产生与最终神经引导搜索同构的 policy/value 目标；
- 能把第一个决策压缩成 12 小时内可被对局强度证伪的闭环。

它的成功条件是完整游戏强度趋势，不是理论均衡；它的失败也很有信息量：如果经过示范 prior 和神经叶值后，搜索仍无法在冻结预算下呈现强度上升，下一步就不是盲目增加训练时长，而是单独投资 public-belief/range 基础设施，再重新评估 GT-CFR/ReBeL。
