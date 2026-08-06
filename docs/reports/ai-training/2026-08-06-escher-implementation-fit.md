# ESCHER 对 Seven Wonders Duel 的实现适配与优先级调研

日期：2026-08-06

结论状态：实现前调研；本轮没有训练、评估、生成新 root 或修改任何模型

决策对象：ESCHER 是否应进入当前 `T0 → T1 regularized DenseResMlp PPO → VRPO`
路线，以及它更适合完整游戏还是封闭子博弈

## 执行结论

ESCHER 值得保留为**封闭子博弈上的研究/诊断分支**，但现在不应取代或插入
`T0 → T1 regularized DenseResMlp PPO → VRPO` 主路线。完整游戏实现只应在前三项已有
结果、且证据明确指向策略循环或反事实 regret 问题之后，再开一个有严格内存和采样
覆盖门禁的条件式 prototype。

核心判断如下：

| 问题 | 结论 |
|---|---|
| 训练是否必须展开完整 game tree | **否。**论文算法每次只采样一条轨迹，并在到达的更新方信息集上估计所有 legal action 的 history-Q；不递归展开其后完整子树。 |
| 是否仍需要规则模型 | 论文写作中的“model-free”不等于只靠既有日志。论文形式的 `q(h,a)` 可直接按 history/action 推断；作者与 OpenSpiel 代码则实现为 `V(child(h,a))`，需要一步 `clone/child`。现有 C++/OpenSpiel 引擎能够提供这一步生成能力。 |
| 能否直接复用现有 PPO trajectory | **不能直接复用。**现有 `Decision` 没有全信息 history、全 legal-action regret target、当前策略向量或 iteration weight；更重要的是 PPO 轨迹不是“更新方固定行为、对手当前策略”的 regret 采样分布。`GameTrajectory.transcript` 可用于重放重建状态，但不能修正采样分布。 |
| 完整游戏是否原则上可做 | 可以，但当前固定均匀采样的深层覆盖、三类长期 replay、history-Q 正确性、显式 chance 和计算成本均未解决；不能把“可运行”当成“值得训练”。 |
| 当前最合适的落点 | 四个 information-closed subgames：可验证 no-importance-sampling regret、balanced/uniform coverage、history-Q 误差和 exact exploitability。 |
| 相对优先级 | `T0` 第一；`T1 regularized DenseResMlp PPO` 第二；VRPO 第三；ESCHER 第四，且先限于封闭子博弈。 |

这不是因为 ESCHER 没有理论价值。它最有吸引力的性质正是：regret estimator 不含轨迹
reach importance weight，tabular/oracle-value 情形有高概率 regret bound，并明确输出平均
策略。问题在于这些保证依赖固定全支撑采样和准确 history value；在本游戏的长时域、
大信息向量和大动作注册表下，工程代价与近年的实证排序都不支持现在改线。

## 检索边界与固定版本

本报告只采用论文、作者代码、OpenSpiel 官方代码和固定 IIG-RL-Benchmark 论文/代码等
第一方来源；所有“未见”结论只限于下列固定 revision，不外推到其他分支或私有实验：

| 来源 | 固定版本 | 用途 |
|---|---|---|
| [ESCHER 论文](https://arxiv.org/abs/2206.04122) | arXiv v2，2022-10-11；ICLR 2023 | 算法、定理、deep 实验和限制 |
| [作者仓库](https://github.com/Sandholm-Lab/ESCHER/tree/e694eaaa251952696aaf36ef1c790887c8324750) | `e694eaaa251952696aaf36ef1c790887c8324750`，2022-07-13 | 原作者公开 TensorFlow/Ray 实现 |
| [OpenSpiel](https://github.com/google-deepmind/open_spiel/tree/112b77704631fc2ce7ad8e4581f6ca09798ce15a) | `112b77704631fc2ce7ad8e4581f6ca09798ce15a`；ESCHER 于 merge `9154295b7381f53b16721c9d685db30f0f0858b3` 引入 | 官方 PyTorch 参考实现与测试 |
| [IIG-RL-Benchmark 论文](https://arxiv.org/html/2502.08938v4) | arXiv v4，2026-05-27 | 五个 IIG、7,000 runs 的独立实证 |
| [IIG-RL-Benchmark 代码](https://github.com/nathanlct/IIG-RL-Benchmark/tree/591d35dadf243df846534c9df9f77759f7441814) | `591d35dadf243df846534c9df9f77759f7441814` | 固定 runner、配置与 best hyperparameters |

### 许可边界

- ESCHER 论文在 arXiv 上使用其页面所示论文分发许可；这不是代码许可。
- 作者仓库的固定 revision 根目录内未见 `LICENSE`/`COPYING`；但
  [`ESCHER.py`](https://github.com/Sandholm-Lab/ESCHER/blob/e694eaaa251952696aaf36ef1c790887c8324750/ESCHER.py#L1-L14)
  和
  [`parallelized_ESCHER.py`](https://github.com/Sandholm-Lab/ESCHER/blob/e694eaaa251952696aaf36ef1c790887c8324750/parallelized_ESCHER.py#L1-L14)
  各自有 Apache-2.0 文件头。可复用范围应按文件头处理，不能把整个仓库描述为已有
  根级 MIT 或 Apache 许可。
- OpenSpiel 根级和
  [`pytorch/escher.py`](https://github.com/google-deepmind/open_spiel/blob/112b77704631fc2ce7ad8e4581f6ca09798ce15a/open_spiel/python/pytorch/escher.py#L1-L13)
  均为 Apache-2.0，是更清楚的参考代码来源。
- 固定 IIG-RL-Benchmark revision 根目录内未见根级许可证；其
  [`escher_parallel.py`](https://github.com/nathanlct/IIG-RL-Benchmark/blob/591d35dadf243df846534c9df9f77759f7441814/algorithms/escher/escher_parallel.py#L1-L14)
  有 Apache-2.0 文件头。论文页面为 CC BY 4.0。若日后移植，只引用明确带许可的文件，
  不复制整个 benchmark 仓库。

以上是代码来源选择，不是法律意见。

## 论文算法：不能省略的合同

### 固定采样不是普通 self-play exploration

更新玩家为 `i` 时，ESCHER 的联合采样策略是：

```text
tilde_pi_i(s, a) = b_i(s, a)       if current_player == i
                 = pi_-i(s, a)     otherwise
```

其中 `b_i` 必须：

1. 在所有 iteration 中保持不变；
2. 对每个 legal action 给出正概率；
3. 论文实验使用 legal-action uniform，作为 balanced policy 的近似；
4. chance 仍按游戏的 chance distribution 采样。

因此它不是 PPO 的 entropy bonus，也不是每轮随 actor 改变的 epsilon-greedy。若更新方
行为策略随训练变化，论文证明中 information-set reach weight 的“时间不变”条件即被
破坏。

在采到的真实 history `h = z[s]` 上，对每个 legal action 计算：

```text
r_hat_i(pi, s, a | z)
  = q_i(pi, h, a) - sum_a' pi_i(s, a') q_i(pi, h, a')
```

regret target 本身**没有**除以当前轨迹 reach probability。其期望是：

```text
E[r_hat_i(pi, s, a)] = w(s) r_i^c(pi, s, a)
```

`w(s)` 是更新玩家在固定行为策略下到达信息集 `s` 的概率。故更准确的表述是：估计器
对 counterfactual regret **无偏到一个时间不变、正的 information-set scale**；只有
balanced sampling 令各信息集同概率到达时，才是论文所说的 perfectly unbiased。

这个区别对 Seven Wonders Duel 很重要：若一个晚局信息集之前经历很多更新方决策，
均匀行为下的 `w(s)` 是多项 legal-action 概率的乘积。游戏历史上观测过最多 90 个
legal actions；长路径的 `min_s w(s)` 可能极小。论文定理的常数恰好与
`1 / min_s w(s)` 成正比，所以“没有 importance sampling 爆炸”不代表“没有深层覆盖
问题”。这是由论文公式和本仓库动作/时域合同作出的风险推断，不是本轮实测结果。

### history-Q 是全信息量，不是 actor information state

论文的 `q_i(pi, h, a)` 条件是完整 history/world state `h` 和动作 `a`，目标是此后按
当前 joint policy 继续时玩家 `i` 的期望 utility。actor/regret/average-policy 网络才
以玩家信息集 `s` 为输入。

这条边界不能模糊：若同一 actor information state 对应多个 hidden world，使用
`Q(I,a)` 会先把世界混合，再拿它充当到访真实 history 的 action value，论文中固定
`w(s)` 的推导不再原样成立。对本仓库而言：

- actor 合同是 18,134 维 information-state tensor、4,512 全局动作；见
  [`tools/ai/ppo/model.py`](../../../tools/ai/ppo/model.py)；
- 完整状态已有 version 11 的 `Serialize/DeserializeState`，见
  [`seven_wonders_duel.h`](../../../cpp/game/seven_wonders_duel.h) 和
  [`seven_wonders_duel.cc`](../../../cpp/game/seven_wonders_duel.cc)，但当前没有为 neural
  history-Q 冻结的 referee/full-history tensor schema；
- “拼接两位玩家的 information-state tensors”只有在证明它对 relevant full histories
  足够区分后才可接受，不能因维度匹配就视为证明。

论文用当前 joint policy 的 Monte Carlo terminal utility 训练 history value，并为覆盖
加入 `0.01 × uniform` 后重新归一化。价值数据的探索修正可以使用 action ratio；“no
importance sampling”特指 regret estimator 不使用 trajectory-reach correction。官方
OpenSpiel 实现正是把这两件事分开的。

### 三类网络与三类数据不可合并成现有 actor-critic

| 逻辑组件 | 输入 | target / 输出 | 生命周期 |
|---|---|---|---|
| 玩家 `i` 的 regret network `R_i` | 玩家 `i` 的 information state | 4,512 动作的累计 regret，带 legal mask | 每位玩家一套；论文每 iteration 重置并从累计 regret reservoir 重训；当前策略由 regret matching 得出 |
| history value `q_i(h,a)` | 全信息 history 与 action；公开实现也可写成 `V_i(child(h,a))` | 当前 joint policy 下 terminal utility | 独立 current-policy 数据；论文每 iteration 重训 |
| average-policy network | 玩家 information state | 跨所有 iteration 的平均策略 | 从长期 reservoir 训练；它才是最终 equilibrium candidate |

对应三类数据：

1. **regret memory**：`(information_state, all-action instantaneous regret,
   legal mask, iteration)`，按玩家分开；
2. **history-value memory**：`(full_history, action, terminal return)`，与 regret
   采集分开；
3. **average-policy memory**：`(information_state, current policy/action,
   iteration)`，跨迭代做 reservoir sampling/加权。

论文明确把“两次独立更新”“训练平均策略需要保存历史数据”“价值函数另用一批数据”列为
限制。最终应导出 average-policy network，而不是最后一次 regret-matched policy；若只
训练/导出最后 actor，就不再是论文的 ESCHER 交付物。

## 理论和实证能支持到哪里

### 能支持

- 在有限时域、perfect-recall extensive-form game 中，固定全支撑行为策略、tabular
  regret matching、oracle history value 和有界 utility 条件下，每位玩家有高概率
  `O(sqrt(T) polylog(1/p))` regret bound；常数依赖游戏、动作数、信息集数和
  `1 / min_s w(s)`。
- 两人零和时，两个 no-regret learner 的**平均策略**给出近似 Nash equilibrium。
- 论文附录允许 history value 存在一致的绝对误差上界 `epsilon`；它带来与信息集数和
  `epsilon` 线性相关的附加 regret 项。
- oracle/tabular 实验中，ESCHER 在 Leduc、Battleship、Liar's Dice 上保持竞争力，
  regret estimator 方差比 OS-MCCFR/DREAM 小多个数量级。

### 不能支持

- 附录的 `|delta(h,a)| <= epsilon` 是假设，不是神经网络自动满足的一致误差保证；不能
  从训练 loss 直接宣布 deep ESCHER 有 tabular convergence guarantee。
- deep 大游戏实验主要是 Phantom Tic-Tac-Toe、Dark Hex 4/5 和 Dark Chess。因无法
  计算 exact exploitability，论文使用 head-to-head 和 random opponent；Dark Chess
  超过 90% 的对局优势不能证明接近 equilibrium，且论文说明该实验只输入 current
  observation，不能期待强策略。
- 论文 deep 超参数已经很重：每 iteration 各 1,000 次 regret/value traversals、
  regret/value batch 2,048、各 5,000 training steps，以及 10,000 average-policy
  steps；这些数字不能直接外推到本游戏。

### 2026 IIG benchmark：有价值，但存在实现归因问题

[IIG-RL-Benchmark v4](https://arxiv.org/html/2502.08938v4) 在五个可精确算
exploitability 的大型 IIG 上，对 7 个算法执行 7,000 runs。每个 game/algorithm 先以
3 seeds 搜 50 个配置、每个 10M steps，再用 10 个 fresh seeds 复验前五个配置；共同
使用 3×512 MLP 和 Adam。该实验中 ESCHER “uniformly noncompetitive”，未超过
MMD/PPO/PPG。论文同时明确限制：只有五个游戏、四个较同质；结果依赖所调参数、搜索
方式和 10M budget，不能代表算法在所有游戏的最优表现。

更重要的是，固定代码 revision 存在一个必须隔离的实现事实：

- 作者代码的
  [`importance_sampling` 默认值为 `True`](https://github.com/Sandholm-Lab/ESCHER/blob/e694eaaa251952696aaf36ef1c790887c8324750/parallelized_ESCHER.py#L467-L468)，
  打开时 regret 分支重新乘 `1 / sample_reach` 的截断权重；
- IIG fork 保留
  [`importance_sampling=True`](https://github.com/nathanlct/IIG-RL-Benchmark/blob/591d35dadf243df846534c9df9f77759f7441814/algorithms/escher/escher_parallel.py#L540-L541)；
- 其固定
  [`RunEscherParallel`](https://github.com/nathanlct/IIG-RL-Benchmark/blob/591d35dadf243df846534c9df9f77759f7441814/algorithms/escher/run_escher_parallel.py#L82-L116)
  没有传入 `importance_sampling=False`。

因此，在所审计 revision 上，benchmark 的公开默认路径并不是论文定义的 no-IS regret
estimator。该结果仍证明“这个公开 ESCHER 工程路径在该预算下不具优势”，也加强优先做
简单 PG 的工程判断；但不能把它当作对**忠实 no-IS ESCHER**的干净反证。报告的优先级
结论并不依赖把这项 benchmark 过度解释为算法定论。

## 官方 OpenSpiel 实现审计

OpenSpiel 在 2026-03 引入了官方 PyTorch
[`escher.py`](https://github.com/google-deepmind/open_spiel/blob/112b77704631fc2ce7ad8e4581f6ca09798ce15a/open_spiel/python/pytorch/escher.py)。它比作者仓库
更适合作为 Apache-2.0 skeleton，而且 regret 采样确实采用更新方 legal-uniform、对手
当前 regret-matched policy，regret target 不做 reach importance weighting。不过它是
“参考实现”，不是可直接指向完整 Seven Wonders Duel 的 trainer：

1. OpenSpiel 的[算法表](https://github.com/google-deepmind/open_spiel/blob/112b77704631fc2ce7ad8e4581f6ca09798ce15a/docs/algorithms.md#L55)
   把 ESCHER 标为 lightly tested；固定
   [`escher_test.py`](https://github.com/google-deepmind/open_spiel/blob/112b77704631fc2ce7ad8e4581f6ca09798ce15a/open_spiel/python/pytorch/escher_test.py#L28-L52)
   只在 Kuhn/Leduc 各跑 2 iterations、2 traversals 的 smoke。
2. `_state_history` 只是拼接所有玩家的 information-state tensor；本游戏必须先证明该
   拼接对需要区分的 full histories 足够，或另建 versioned full-history observer。
3. regret 计算扫描整个 4,512 mask，并对每个 legal action 建一个 `child` 后运行 value
   network。本游戏历史冻结数据观测到最多 90 个 legal actions，故不是整树遍历，但每个
   到访决策可能产生最多 90 次额外 child-Q inference。
4. 价值采集跳过 chance node，而 regret 路径可能在玩家动作的 immediate child 是
   chance node 时直接查询其 `V(child)`。本游戏明确是 explicit stochastic；实现前必须
   选择并测试“chance-node value”“按 chance expectation 展开一层”或论文式
   action-conditioned `Q(h,a)`，不能沿用未经验证的默认行为。
5. `TrainConfig.device` 只把网络移动到 device；采集和训练 batch tensor 没有对应
   `.to(device)`。在该 revision 上，非 CPU device 很可能触发 device mismatch；在补上
   transfer 与测试之前，应把官方路径视为 CPU-only reference。
6. exact `nash_conv` 路径先把 callable policy tabularize，需要遍历游戏；完整游戏必须
   关闭。训练采样本身不需要该路径。

### 默认 buffer 在本游戏上的逻辑容量

官方 `Config` 为 value、regret、average-policy 各设 `1e6` capacity，且
`ReservoirBuffer.init` 立即按 prototype dtype 建 `np.empty` dense arrays。prototype
是 `dtype=float`，即当前 NumPy 路径上的 float64。代入本仓库 18,134 信息维、4,512
动作，并按官方 `history = concat(I_0, I_1)` 的 36,268 维计算：

| buffer | 每条 dense doubles | 数量 | 逻辑字节 |
|---|---:|---:|---:|
| average policy | `18,134 + 4,512 + 1` | 1,000,000 | 181.176 GB |
| 两位玩家 regret | `18,134 + 4,512 regret + 4,512 mask + 1` | 2×1,000,000 | 434.544 GB |
| 两位玩家 value | `36,268 + action + value` | 2×1,000,000 | 580.320 GB |
| **合计** |  |  | **1,196.040 GB = 1,113.899 GiB = 1.088 TiB** |

这是数组 payload 的逻辑容量，未含 allocator、Python、模型和 batch；`np.empty` 在支持
overcommit 的系统上不代表创建时就有等量 RSS，但缓冲被填充后会触达这些页面。即使把
容量降十倍，dense float64 设计仍约 119.6 GB，不能作为本游戏默认值。

可行实现必须改为仓库自己的紧凑合同，例如 information/full-history 的整数编码、ragged
legal action IDs、只存 legal regret/policy 值、按玩家/iteration 分片和容量审计。这样做
已经是一个新的训练系统，不再是“导入 OpenSpiel Agent 即可”。

### 网络和算力下界示意

若沿用 IIG 的 3×512 MLP，以 18,134 输入/4,512 输出构造两个 regret nets 加一个
average-policy net，每个约 12.125M 参数；若再按 OpenSpiel 拼接 history 构造两个
36,268→3×512→1 value nets，每个约 19.096M，总计约 **74.57M 参数**。float32 权重约
298 MB；参数、梯度和 Adam 两个 moment 合计约 1.19 GB，尚未包含 activations、batch
和 buffers。这一计算只是架构量级推断；正确 full-history schema 可能改变 value 输入
维度。

计算开销还包括：

- 每位更新玩家分别做 value collection、regret collection 和网络重训；
- 每个到访更新方决策对所有 legal action 做 Q inference；
- 跨迭代维护 average-policy reservoir 并单独训练最终网络；
- 若照论文 hyperparameters，每 iteration 有数千条完整游戏和数万 gradient batches。

相较之下，当前 DenseResMlp 路线复用单一 actor-critic、现有 rollout/update/bundle seam，
且 legal set 最多 90 使正则化或 action expectation 可只在 ragged legal set 上计算。

## 与当前仓库的具体适配

### 可以复用

- C++ `seven_wonders_duel` 已声明 sequential、explicit stochastic、imperfect information、
  zero-sum、terminal reward、2 players；这些与 ESCHER 的基本博弈设定相容，见
  [`kGameType`](../../../cpp/game/seven_wonders_duel.cc)。
- OpenSpiel `new_initial_state`、`legal_actions`、`chance_outcomes`、`clone/child`、
  terminal returns 和固定 seed 基础设施。
- 现有 4,512 action registry、strict legal mask 和 18,134 actor information-state
  preprocessing。
- `GameTrajectory.transcript` 可用于调试时重放和核对 full state；它不替代新采样器。
- 已有四个 information-closed subgame 和 exact exploitability 路径，符合既有
  [ADR-0001](../../adr/0001-limit-deep-cfr-to-closed-subgames.md) 的风险边界。

### 必须新增或重做

1. **versioned full-history/referee tensor**：证明 hidden-world 区分、序列化 round-trip、
   两玩家视角隔离和 chance boundary；不能把 private/full tensor暴露给 actor。
2. **paper-faithful collector**：更新方使用冻结全支撑 `b_i`，对手使用当前
   regret-matched policy，chance 使用真实概率；固定 seed 下可复现。
3. **all-action history-Q contract**：优先考虑 `Q(h, legal_action)` 批量推断，避免公开
   代码逐 action clone/inference；若采用 `V(child)`，必须处理 chance child。
4. **三类 ragged/compact memories**：regret、current-policy history value、跨迭代
   average policy；各自有 schema/hash/capacity/eviction 报告。
5. **两玩家 regret matching 与 average-policy export**：bundle 必须明确导出平均策略，
   不能误导出 last iterate。
6. **证明/实测分离的诊断**：记录 `min/quantiles of observed b_i reach`、history-Q
   heldout error、legal-action Q consistency、regret estimator variance 和 buffer RSS；
   不用一条 head-to-head 胜率替代 exploitability。

现有 [`Decision`](../../../tools/ai/ppo/rollout.py) 只存 acting-player information state、
legal actions、采样 action、old log-prob/value、元数据和 terminal return。它可以继续服务
PPO，但不足以成为 ESCHER 样本。旧 transcript 即便重放出 full state，也是在旧 joint
policy 分布下，不能充当固定更新方行为的 regret reservoir。

## 为什么排在 T0、T1 regularized PPO、VRPO 之后

| 顺序 | 原因 |
|---|---|
| **1. T0** | 先用已冻结评估合同确认问题究竟是策略循环、更新过大、价值方差还是表征/对手分布；没有这个分解，直接切 CFR-family 会把病因和算法变更混在一起。 |
| **2. regularized DenseResMlp PPO** | 最大程度复用现有 actor、rollout、optimizer、bundle 和 legal mask；IIG benchmark 在其特定五游戏/10M budget 内也把 tuned PPO/MMD/PPG 排在公开 ESCHER 路径之前。先检验 entropy/KL/update-control 是更小且证据更强的改动。 |
| **3. VRPO** | 直接针对随机未来动作带来的 policy-gradient 方差；即使需要更丰富的 action/history value，它仍保留当前 policy-gradient 数据流，不需要两套 regret nets、长期平均策略和三个 reservoir。它产生的 full-state/action-Q seam 以后还能被 ESCHER 复用。 |
| **4. ESCHER** | 新增固定行为采样、history-Q、两玩家 regret matching、三类 buffer、平均策略导出和新的评估解释；完整游戏还有 `min w(s)` 覆盖、chance child 和 TB 级默认 buffer 风险。 |

即使完全搁置 IIG runner 的 importance-sampling 归因问题，上述实现差异和论文自己的限制
也足以支持这个排序。ESCHER 的理论优势主要落在 tabular/oracle-value/average-policy
合同上；我们当前最需要先回答的是现有 PG 路线经过正确正则化和方差处理后是否仍失败。

## 推荐的封闭子博弈路线

ESCHER 不应被永久排除。最小可信路线是：

1. 只在一个既有 information-closed subgame 上做 tabular/oracle-Q 对照；验证固定
   uniform/balanced behavior、无 regret importance weight、平均策略和 exact
   exploitability。
2. 在同一子博弈加入 neural history-Q，报告 oracle-Q 与 learned-Q 的逐 legal-action
   误差，以及附录 `epsilon` 假设是否近似可信。
3. 比较 uniform 与可精确计算的 balanced behavior，测 `w(s)`、coverage 和 estimator
   variance；balanced policy 的树遍历只留在小闭合子博弈。
4. 实测 compact buffer bytes/sample、峰值 RSS、每千次 decision 的 child-Q 次数和耗时，
   再冻结一个完整游戏 cost model。
5. 只有当 `T0 → T1 regularized PPO → VRPO` 仍未解决目标问题、子博弈 ESCHER 通过 exact
   gates、且完整游戏一轮 cost pilot 满足预算时，才写独立 full-game spec。

此路线不需要新的 evaluation roots；子博弈 exact exploitability 与完整游戏保留的
Validation/Test roots 应继续隔离。完整游戏也不应尝试 exact `nash_conv`、exact balanced
policy 或整树 enumeration。

## 最终决策

**现在不启动完整游戏 ESCHER。**将其登记为 `post-VRPO / closed-subgame research`：

- 训练算法本身不要求完整 game tree；
- 现有 OpenSpiel 引擎可以复用，OpenSpiel Apache-2.0 ESCHER 可作 skeleton；
- 当前 PPO trajectory、actor-critic 和 buffer 合同不能直接复用；
- 官方实现默认 dense buffers 在本游戏上为 1,196.040 GB / 1,113.899 GiB，且 history、
  chance、GPU 与测试覆盖都不满足直接完整游戏训练；
- 论文理论对固定采样与 history-Q 很有价值，但 deep 实证不是 exploitability 证明；
- 固定 IIG runner 还存在 `importance_sampling=True` 的归因污染，故既不把其结果当作
  忠实 ESCHER 的否定，也不忽略它对简单 regularized PG 优先级的工程证据。

下一阶段仍按 `T0 → T1 regularized DenseResMlp PPO → VRPO`。ESCHER 的下一份允许工作产物
应是封闭子博弈 implementation spec，而不是完整游戏训练 run。
