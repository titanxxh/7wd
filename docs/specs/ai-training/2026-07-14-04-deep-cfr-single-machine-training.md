# 阶段 4B：单机 Deep CFR 均衡与鲁棒性训练

## 路线位置

前置：[External-Sampling MCCFR 与信息集验证](2026-07-14-03-mccfr-information-set-validation.md)

第一方案：[单机 Masked PPO 主训练方案](2026-07-15-04a-masked-ppo-single-machine-training.md)

后续：[AI 强度评测与交付](2026-07-14-05-agent-evaluation.md)

## 目标

在一台机器上训练出可重复、可恢复、可评测的完整 Duel + Pantheon + Agora Deep CFR checkpoint。规则遍历使用前三阶段已验证的 C++ OpenSpiel 游戏，PHP 不进入训练进程。

Deep CFR 是 Masked PPO 之后的第二训练方案，不负责提供第一个可玩 checkpoint。它主要回答两个问题：CFR 目标是否能降低阶段三封闭公共子博弈中的可利用度，以及它是否能在历史策略 cross-play 中提供比策略梯度更鲁棒的混合策略。完整游戏无法计算精确 exploitability，因此不能仅凭算法名称声称达到均衡。

Deep CFR 用神经网络近似 CFR 的 advantage 和平均策略，从而避免为完整博弈树保存 tabular information set。[Deep CFR 论文](https://proceedings.mlr.press/v97/brown19b)

“完整 Duel + Pantheon + Agora”始终是两个扩展同时启用的唯一训练配置，不存在按模式拆分的训练或 checkpoint。

## 完成前提

以下条件必须同时满足：

- 阶段二的 PHP/C++ 固定轨迹和扩展 seed 差分零失败；
- 阶段二报告 `16/16 wonder contracts`、`10/10 cross-contracts` 且 hash 匹配；
- 阶段三 information-set、perfect-recall 和 MCCFR 门槛全部通过；
- C++ Release benchmark 达到阶段一门槛；
- information-state schema 和 action schema 已冻结为版本 1；
- schema hash、OpenSpiel commit 和 C++ engine commit 可写入 checkpoint；
- 阶段 4A 已生成可由阶段五 runner 加载的 Masked PPO Baseline，作为跨算法比较基线。

任一前提失败时不得通过增加训练步数掩盖。

## 实现基线

首个正确性基线直接使用固定 OpenSpiel 提交中的 PyTorch `DeepCFRSolver`。上游实现已经提供：

- 每位玩家一个 advantage network；
- 一个平均策略 network；
- advantage 和 strategy reservoir buffers；
- chance/opponent sampling；
- regret matching；
- PyTorch CPU/CUDA device；
- 固定 NumPy/PyTorch seed。

本项目只增加完整游戏必须具备、上游 runner 未提供的能力：

- legal-action mask；
- checkpoint/resume；
- 固定顺序的多进程 traversal；
- memory-mapped reservoir；
- 训练与评测 seed 隔离；
- schema/engine/version metadata；
- 结构化指标与失败恢复。

不重新实现 Deep CFR 数学公式。

## 模型输入与动作

### Information-state tensor

模型只能读取阶段一 `InformationStateTensor(player)`，其中包含：

- 当前玩家可见的公开局面；
- 当前玩家的私有知识与 perfect-recall 事件历史；
- 当前规则阶段及版本化 padding。

完整 `DuelState`、chance tape、对手私牌、未公开牌序和 PHP snapshot 都不能进入样本。

### 动作 mask

网络输出宽度等于全局 action registry 的 `NumDistinctActions()`，legal-action mask 使用同一组上下文无关 Action ID。非法 Action ID：

- 不参与 advantage loss；
- policy softmax 前被设为负无穷；
- 不进入 reservoir 的目标概率；
- 推理时概率严格为零。

合法 Action ID 上的策略概率和与 1 的误差不超过 `1e-6`。

## 初始网络与优化参数

第一条 scaling curve 固定使用 OpenSpiel PyTorch 基线参数，避免先做超参数搜索：

| 参数 | 值 |
| --- | --- |
| Policy hidden layers | `[256, 256]` |
| Advantage hidden layers | `[128, 128]` |
| Optimizer | Adam：`betas=(0.9, 0.999)`、`eps=1e-8`、`weight_decay=0`、`amsgrad=false`、`foreach=false`、`fused=false` |
| Learning rate | `1e-4` |
| Loss reduction | MSE mean |
| Gradient clipping | 无 |
| Advantage networks | 玩家 0、玩家 1 各一份 |
| Strategy network | 双方共享一份 |
| Advantage reinitialize | 每个 CFR iteration 重新初始化 |
| Traversals / iteration / player | `5000` |
| Advantage batch size | `2048` |
| Advantage train steps / iteration / player | `750` |
| Strategy batch size | `2048` |
| Strategy train steps / milestone | `5000` |
| Reservoir sampling | uniform reservoir |
| Master seed | `20260714` |
| Device | CPU 默认；CUDA 仅在明确检测并锁定版本时启用 |

第一轮不得同时修改网络宽度、learning rate、buffer 大小和 traversal 数。只有 scaling curve 显示模型 loss 不下降或评测平台期时，才允许一次改变一个参数，并保留对照运行。

一次完整 CFR iteration 固定先为玩家 0 执行 5000 次 traversal 并训练其 advantage network，再为玩家 1 执行同样流程，因此每个 iteration 恰好包含 10,000 次 traversal。每次 advantage 更新从对应 reservoir 确定性采样 2048 条，共执行 750 个 optimizer step；进入训练前不足 2048 条时直接失败，不缩小 batch 或跳过更新。worker 样本先按任务 ID、节点访问序号排序，再由单 learner 以 float32 前向/反向和 mean reduction 更新。

所有 tuple seed 派生都使用[阶段五定义的 SplitMix64 v1](2026-07-14-05-agent-evaluation.md#随机样本隔离)：`x = splitmix64(master_seed XOR stream_tag)`，再按 tuple 字段顺序重复执行 `x = splitmix64(x XOR field)`。`stream_tag` 是 chance traversal、opponent sampling、reservoir replacement、advantage batch、strategy batch 等版本化 64 位枚举，不能复用；其 registry hash、iteration、player、step 和 sample stream 写入 manifest。

## 样本结构

Advantage 样本：

```text
information_state
legal_action_mask
iteration
sampled_advantages
player
```

Strategy 样本：

```text
information_state
legal_action_mask
iteration
strategy_probabilities
player
```

样本记录 schema version 和 tensor hash，不记录完整规则状态。

## Reservoir 与内存

参考主机内存为 62 GiB，训练进程的硬上限为 48 GiB RSS。reservoir 使用 memory-mapped arrays，避免 checkpoint 时复制整块内存。

- advantage：每位玩家独立 reservoir；
- strategy：双方共享 reservoir；
- 默认总容量为 1,000,000 samples，按三类 reservoir 的实际字节数分配；
- 当 1,000,000 samples 会超过 40 GiB 时，按字节预算等比例降低容量并记录最终值；
- 采样序号单调递增，reservoir replacement 使用 master seed 派生的独立随机流；
- active mmap 只作为可重建缓存，checkpoint 不直接信任会被后续原地修改的 active 文件；
- 每次实际 insert/replace 先向 append-only WAL 写入 reservoir ID、stream 序号、slot、完整 sample 和 checksum，再修改 mmap；
- checkpoint 先 fsync 并封口当前 WAL segment，再原子提交引用“不可变 base generation + 有序 WAL segment 前缀”的 metadata；
- restore 从该不可变前缀重建新的 mmap，并核对 reservoir hash、写入计数和 replacement RNG state；
- compaction 可生成新的不可变 base，但只有没有任何保留 checkpoint 引用时才能删除旧 base/WAL；因此后续训练和写入失败都不能改变上一个 checkpoint。

容量变化属于运行配置，必须写入 checkpoint 和评测报告。

## 单机并行

训练使用同步 iteration：

1. learner 冻结当前 advantage network；
2. traversal worker 接收相同权重；
3. 每个任务由 `(iteration, player, traversal_index)` 唯一标识；
4. worker seed 由 master seed 和任务标识确定；
5. worker 只返回 advantage/strategy samples 与统计；
6. learner 按任务标识排序后写入 reservoir；
7. learner 完成本 iteration 的网络训练并保存 checkpoint。

默认 worker 数为 16，保留其余 CPU 给 learner、内存映射和评测。`--workers 1` 与 `--workers 16` 必须产生相同的任务 ID 集合和样本 multiset；浮点归约顺序不同不要求网络参数 bitwise 相同。

worker 不共享可变 `DuelState`，每条 traversal 使用独立 clone。

## 随机性

测试和训练都可复现，但用途不同：

- 单元与回归测试使用少量固定 seed；
- 训练从 master seed 派生大量 chance sampler seed；
- traversal 和权重拟合禁止使用第五阶段的 Validation/Test seed；Validation 只用于里程碑比较、checkpoint 选择和 Stretch gate，Test 始终封存；
- 座位和 player network 都由 traversal 轮次自然覆盖；
- 不允许把所有训练局固定到 seed 1。

PyTorch 开启 deterministic algorithms；CPU 线程数、worker 数和依赖版本写入 run manifest。

## Checkpoint

每个 checkpoint 包含：

- 两个 advantage network；
- strategy network 的训练 state dict 和只读 TorchScript export；
- optimizer state；
- CFR iteration 和已完成 traversal 数；
- 三个 reservoir 的路径、写入计数和 replacement RNG state；
- NumPy、PyTorch 和任务 seed 状态；
- 完整训练配置；
- information schema version/hash、完整 game action registry version/hash，以及 generated action hash；
- C++ engine commit；
- OpenSpiel commit；
- chance scope registry version 与 hash；
- Python 依赖 lock hash；
- 最近一次阶段二规则差分结果 hash；
- wonder-contract 版本、`16/16 + 10/10` 报告 hash 和官方规则裁决版本。

checkpoint 在每个 iteration 结束时保存；累计每 100,000 traversals 额外保留一个里程碑 checkpoint。写入使用临时目录加原子 rename，失败时上一个 checkpoint 保持可加载。

训练启动和每次 resume 都先运行奇迹 P0 门禁的快速集。wonder-contract hash、material hash 或 C++ handler hash 与 checkpoint 不一致时拒绝继续；必须重新完成阶段二/三验证，再由人工决定旧样本能否迁移，不能静默复用。

每个可评测里程碑导出 TorchScript 后，在 10,000 个固定 Validation information-state/mask 上与 Python state dict 推理逐项比较。这些样本按阶段 4B 小赛的 root seed、座位、decision index 顺序截取；不足 10,000 时继续使用 Validation `[30064, 30255]`，绝不读取 Test。合法动作概率最大绝对误差不超过 `1e-6`，argmax Action ID 零差异；未通过时不得进入阶段五。

## Scaling curve

按固定配置依次执行：

| 级别 | 累计 traversals | 用途 |
| --- | ---: | --- |
| Smoke | `10^4`（1 iteration） | 数据、mask、loss、checkpoint 往返 |
| Baseline | `10^6`（100 iterations） | 首个可评测策略 |
| Candidate | `10^7`（1000 iterations） | 本阶段正式候选 |
| Stretch | `10^8`（10000 iterations） | 只有 `10^6 -> 10^7` 的 held-out 指标继续改善时执行 |

每个级别都从上一级 checkpoint 继续，不重新开始训练。每个里程碑保留独立不可变副本。

每个里程碑的可评测 strategy network 使用同一固定拟合协议：冻结当时的 strategy reservoir，以 `splitmix64(master seed XOR cumulative_traversals)` 初始化一张新 policy network，再按 `(master seed, cumulative_traversals, optimizer_step)` 顺序派生确定性 sample stream，batch size 固定为 2048，执行恰好 5000 个 optimizer step。reservoir 不足 2048 条时该里程碑失败。该网络不沿用上一里程碑的 policy 权重，防止较晚 checkpoint 额外继承拟合步数；advantage network、reservoir 和 traversal 状态仍从训练 checkpoint 正常续跑。拟合协议和 optimizer state 写入里程碑 manifest。

参考主机的时间门槛：

- `10^4` smoke 在 15 分钟内完成；
- `10^6` baseline 在 24 小时内完成；
- `10^7` candidate 在 7 天内完成；
- resume 后的首个 iteration 不重复或跳过 traversal。

若 `10^6` 超过 24 小时，先分析 traversal、inference、reservoir 和 learner 四类耗时；不能直接降低规则精度或 information-state 历史。

## 训练指标

每个 iteration 记录：

- 每位玩家 traversal 数；
- visited nodes/s 和 completed traversals/s；
- chance、当前玩家和对手节点比例；
- advantage/strategy reservoir 大小与 replacement 次数；
- advantage loss、strategy loss；
- 非法动作概率总量；
- action entropy；
- peak RSS；
- checkpoint 时间。

loss 只用于诊断，不能单独作为强度或收敛证明。

每 10 个 iterations 及每个里程碑，使用第五阶段 deterministic schedule 和 sampled-policy 协议，在 Validation root seed `[30000, 30063]` 上对 `uniform_random` 和阶段 4A Masked PPO Baseline 分别运行双座位 `64 × 2 = 128` 局。该固定小赛只生成曲线和故障信号，不代替第五阶段发布统计。

## 确定性检查

使用专用的 `2 × 10^4`、两 iteration 确定性配置运行三种流程：

1. 1 worker 连续完成两个 iterations；
2. 16 worker 连续完成两个 iterations；
3. 16 worker 完成第一个 iteration 并提交 checkpoint，随后从该边界 resume 完成第二个 iteration。

流程 2 与 3 必须 bitwise 得到相同：

- 样本任务序列；
- reservoir 内容 hash；
- 网络参数 hash；
- optimizer state hash；
- 结构化指标。

流程 1 与 2 必须具有相同任务 ID 集合和样本 multiset；里程碑 action probability 的最大绝对误差不超过 `1e-6`，loss 与评测指标在预先固定的 `1e-6` 绝对容差内。该检查固定 CPU thread 数；跨编译器或不同 CPU 同样只要求数值容差，不要求 hash 相同。

## 验收标准

- `10^4`、`10^6`、`10^7` 三个预算全部生成可加载 checkpoint；
- 两 iteration 确定性夹具的同 worker 数 resume 结果 bitwise 相同；1/16 worker 的任务和样本等价且数值达到容差；
- 训练过程无 NaN、Inf、非法动作采样或规则断言；
- legal-action 概率和始终为 1；
- 峰值 RSS 不超过 48 GiB；
- `10^6` 和 `10^7` 达到时间门槛；
- `10^7` candidate 的 traversal 和权重拟合未使用 Validation/Test；可在固定 Validation 上选择 checkpoint，但未接触 Test；
- 阶段二和阶段三的规则、隐私与信息集测试继续全部通过；
- 奇迹 P0 门禁保持 `16/16 + 10/10`，训练日志中没有任何 wonder contract assertion；
- candidate 交给第五阶段统一决定是否晋级，不能仅凭训练 loss 发布；
- candidate 必须与 Masked PPO candidate 进入同一份跨算法报告；头对头胜率、阶段三子博弈 exploitability 和资源成本分别报告，不能只选对本算法有利的单项指标。

## Stretch gate

使用第五阶段 Validation 的 256 个 root seed、双座位 schedule 和同一 bootstrap 协议，直接进行 `10^7` candidate 对 `10^6` baseline 的配对对局。只有 paired mean score 相比 0.5 至少提高 2 个百分点，且该改善的 95% confidence interval 下界高于 0，才执行 `10^8`。若未达到，先检查表示、网络容量和对手评测，不盲目增加十倍计算。

## 非目标

- 不做超参数大搜索；
- 不修改阶段 4A Masked PPO，不实现 ReBeL、Student of Games、R-NaD 或 AlphaZero；
- 不计算完整游戏精确 exploitability；
- 不做多机或云端训练；
- 不接入 BGA 线上对局或浏览器 UI；
- 不把 PHP 规则调用放进 traversal。

## 参考资料

- [Deep Counterfactual Regret Minimization](https://proceedings.mlr.press/v97/brown19b)
- [OpenSpiel PyTorch Deep CFR](https://github.com/google-deepmind/open_spiel/tree/6a1458e8a7d52b1f38265fc7ed85cfb1a3dbc85f/open_spiel/python/pytorch)
- [OpenSpiel algorithms 列表](https://github.com/google-deepmind/open_spiel/blob/6a1458e8a7d52b1f38265fc7ed85cfb1a3dbc85f/docs/algorithms.md)
