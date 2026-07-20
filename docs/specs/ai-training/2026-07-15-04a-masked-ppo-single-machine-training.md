# 阶段 4A：单机 Masked PPO 主训练方案

## 路线位置

前置：[External-Sampling MCCFR 与信息集验证](2026-07-14-03-mccfr-information-set-validation.md)

平行诊断：[封闭子博弈 Deep CFR](2026-07-14-04-deep-cfr-single-machine-training.md)

后续：[AI 强度评测与交付](2026-07-14-05-agent-evaluation.md)

## 目标

在一台机器上训练出第一个可重复、可恢复、可评测的完整 Duel + Pantheon + Agora 策略 checkpoint。Masked PPO 是首个训练方案，因为它只依赖已经验证的 information state、合法动作 mask、自博弈轨迹和终局回报；它不需要显式信念采样器或搜索树。

本方案只建立强度基线，不声称收敛到纳什均衡。阶段 4B Deep CFR 只在受限公共子博弈中诊断 neural CFR 的可利用度，不是完整游戏对手或发布候选。

完整游戏始终同时启用 Pantheon 与 Agora。训练、历史策略池和评测均不得使用 `base_only`、`one_age`、`reduced_deck` 或其他删减规则配置。

## 完成前提

- 阶段二的 PHP/C++ 固定轨迹、扩展 seed 差分和 `16/16 wonder contracts + 10/10 cross-contracts` 全部通过；
- 阶段三 information-set、perfect-recall、legal-action consistency 和 MCCFR 子博弈门槛全部通过；
- information-state schema 和完整 action registry 冻结为版本 1；
- C++ engine、OpenSpiel commit、schema hash 和 material hash 可写入 checkpoint；
- 阶段五的 deterministic chance schedule、Validation/Test 隔离和双座位 runner 已固定。

任一规则或信息边界前提失败时，不得通过奖励塑形或增加训练步数掩盖。

## 最小实现

直接使用 `pyspiel` 驱动 C++ 游戏，并使用项目已经需要的 PyTorch 实现一个共享 actor-critic。第一版不引入 Gym、PettingZoo、RLlib、信念采样器、MCTS 或新的训练框架。

### 输入

策略只能读取当前行动玩家的 `InformationStateTensor(player)`。它包含该玩家当前可见的公共状态、私有知识和 perfect-recall 历史。以下内容不得进入模型或训练样本：

- 完整 `DuelState`；
- chance tape 或未来 chance schedule；
- 对手私有阴谋、私有选择和未公开查看结果；
- 未揭示材料的真实 ID 与牌序；
- PHP snapshot、调试字段或随机种子。

### 网络

第一版固定为一个双方共享的 MLP：

```text
InformationStateTensor
→ signed_log1p_v1
→ Linear 256 → ReLU
→ Linear 256 → ReLU
├── Policy head: NumDistinctActions logits
└── Value head: tanh scalar
```

`signed_log1p_v1(x) = sign(x) * log(1 + abs(x))` 是固定、无参数的逐元素预处理，并写入 checkpoint contract。它不读取 tensor 之外的信息。首轮 Smoke 证明原始整数张量会让随机初始化策略饱和，因此不得省略或在 resume 时静默切换该版本。

不增加 Transformer、RNN、多动作头或按 phase 拆分的网络。只有固定 Validation 显示共享 MLP 明确平台且输入/训练无异常时，才为结构变化另写对照配置。

Value 表示从当前样本所属玩家视角观察的最终回报，范围为 `[-1, 1]`。

### 合法动作 mask

每次决策直接使用 `LegalActions()` 生成全局 Action ID mask：

1. 至少存在一个合法动作，否则立即失败；
2. 非法动作 logit 在 softmax 前设为负无穷；
3. 只在合法动作上计算概率与 entropy；
4. 训练和正式评测都从 mask 后的混合策略采样，不用 argmax 替代；
5. 非法动作概率必须严格为零，合法动作概率和与 1 的误差不超过 `1e-6`。

同一个 information state 出现不同 legal mask 时立即失败并回到阶段三。

## 自博弈轨迹

每个 PPO update 开始时冻结一份 current policy。actor 只使用该快照完成整局，不能在半局中途切换权重。

每条 current-policy 决策记录：

```text
information_state
legal_action_mask
action
old_log_probability
old_value
acting_player
phase
age
policy_id
game_id
decision_index
```

终局后，把 `Returns()[acting_player]` 写为该决策的 `target_return`。第一版直接使用完整对局 Monte Carlo advantage：

```text
advantage = target_return - old_value
```

每个 batch 内标准化 advantage。奖励只使用终局的胜 `+1`、负 `-1`、平 `0`；不增加金币、军事、科学、政治或分数 reward shaping，也不实现 GAE。只有 Monte Carlo 方差被实测为主要瓶颈时，才单独比较 GAE。

current policy 与自己对局时，双方决策都进入 batch。current policy 与历史 checkpoint 对局时，只记录 current policy 所在座位的决策，历史策略动作不参与 PPO loss。座位按 game ID 固定交替。

chance node 使用独立于 policy sampling 的随机流；actor 不能读取未来 outcome。

## PPO 更新

令 `r = exp(new_log_probability - old_log_probability)`，策略损失使用标准 clipped surrogate：

```text
policy_loss = -mean(min(r * advantage,
                        clip(r, 1 - epsilon, 1 + epsilon) * advantage))
value_loss = mean((value - target_return)^2)
loss = policy_loss + value_coefficient * value_loss
       - entropy_coefficient * legal_action_entropy
```

首条 scaling curve 固定以下参数，不先做超参数搜索：

| 参数 | 值 |
| --- | ---: |
| Hidden layers | `[256, 256]` |
| Optimizer | Adam |
| Learning rate | `3e-4` |
| PPO clip `epsilon` | `0.2` |
| Value coefficient | `0.5` |
| Entropy coefficient | `0.01` |
| Optimizer epochs / batch | `4` |
| Minibatch size | `1024`，最后一个不足时保留 |
| Max gradient norm | `0.5` |
| Complete games / update | `256` |
| Master seed | `20260714` |
| Device | CPU 默认；CUDA 仅在锁定版本后启用 |
| Torch CPU threads | `16` |

每个 update 使用完整对局，不截断 episode。出现 NaN、Inf、空合法动作集、非法动作采样或规则断言时，本次 update 失败且不得写 checkpoint。

## 有界历史策略池

历史策略池只用于降低纯自博弈对最新策略的过拟合，不实现联赛、PSRO 或复杂 matchmaking。

- 池为空时，全部对局使用 current-policy self-play；
- 池非空时，game ID 每五局中的四局使用 current-policy self-play，一局使用 current policy 对历史策略；
- 历史对手从池中按独立固定随机流均匀选择；
- 池最多保留 8 个不可变策略：`previous_champion` 加最近 7 个阶段五已评测 milestone；
- 新 milestone 入池时删除最旧的非 champion；
- 训练 manifest 保存每局双方 `policy_id`、座位和选择概率。

Greedy、OneStep 和人工策略不进入训练池；它们可以进入阶段五对手矩阵，但不能让 PPO 更新变成未记录的混合训练分布。阶段 4B Deep CFR 不产生完整游戏策略，因此不进入训练池或对手矩阵。

## 并行与确定性

actor task 由 `(update, game_index)` 唯一标识，所有 seed 使用阶段五的 SplitMix64 v1 从 master seed、stream tag 和 task ID 派生。worker 返回完整对局后，learner 按 task ID 排序再组成 batch。

正确性基线先支持 `--workers 1`。只有吞吐不足时才增加多进程 actor；多 worker 必须保持相同 task 集、对局 transcript 和样本 multiset，不共享可变 `DuelState`。

相同 worker 数下，下列两种流程必须在同一机器上得到相同 checkpoint hash：

1. 连续完成两个 update；
2. 完成第一个 update、保存并 resume，再完成第二个 update。

## Checkpoint

每个 checkpoint 包含：

- policy/value 网络与 TorchScript policy export；
- optimizer state；
- update、完整对局数和 current-policy 决策数；
- Python、PyTorch、chance、policy sampling 和历史池 RNG state；
- 历史策略池 manifest 与所有被引用策略的内容 hash；
- PPO 参数和 actor 配置；
- information/action/material/wonder-contract schema version 与 hash；
- C++ engine、OpenSpiel 和依赖 lock commit/hash；
- 最近一次阶段二、三门禁报告 hash。

写入使用临时目录和原子 rename。resume 时任一 schema、规则或池内策略 hash 不匹配都必须拒绝加载。

TorchScript export 在固定的 10,000 个 Validation information-state/mask 上与 Python policy 比较：合法动作概率最大绝对误差不超过 `1e-6`，采样输入顺序和 Action ID 完全一致。

## Scaling curve

| 级别 | 累计 current-policy 决策 | 用途 |
| --- | ---: | --- |
| Smoke | `10^4` | mask、轨迹、loss、checkpoint/resume |
| Baseline | `10^6` | 第一个阶段五可评测 checkpoint |
| Candidate | `10^7` | 第一训练方案的正式候选 |
| Stretch | `5 × 10^7` | 只有 Candidate 仍在改善时执行 |

每累计 `10^6` 个 current-policy 决策保存一个不可变 milestone。每个 milestone 只在 Validation 上比较，不读取 Test。

Stretch 只有在 Candidate 对 Baseline 的阶段五双座位 Validation paired score 提高至少 2 个百分点，且 95% confidence interval 下界高于 0 时执行。

## 指标

每个 update 记录：

- 完整对局数、current-policy 决策数和 decisions/s；
- self-play/history 对局数及每个 opponent policy ID；
- policy loss、value loss、entropy、approximate KL 和 clip fraction；
- value prediction 与终局回报的 MSE；
- 非法动作概率总量；
- 按 phase、age、胜利类型和座位统计的样本数；
- 历史池 cross-play 胜率；
- peak RSS 和 checkpoint 时间。

稀有 phase 使用定向接口 fixture 保证模型能够合法处理，并在自然完整对局中单独报告频次；第一版不写死人为 minibatch 配额，也不通过关闭规则提高频次。

loss 只用于诊断，不代表策略强度或均衡性。

## 验收标准

- Smoke、Baseline 和 Candidate 均生成可加载、可 resume 的 checkpoint；
- 同 worker 数的两-update resume 检查得到相同 checkpoint hash；
- 全程无非法动作、NaN、Inf、空合法动作集、规则断言或信息泄漏；
- TorchScript 与 Python policy 数值等价；
- 阶段二、三全部门禁保持通过；
- Candidate 使用阶段五的统一协议评测，不能仅凭训练 loss 或对自身胜率发布；
- 训练报告包含历史策略 cross-play、双方座位、全部 phase 和五种终局统计。

## 非目标

- 不实现 BeliefSampler、IS-MCTS、ReBeL、Student of Games、R-NaD、AlphaZero 或 Expert Iteration；
- 不为第一版实现行为克隆、Greedy/OneStep 教师或手写 reward shaping；
- 不做多机训练、自动超参数搜索或无界策略联赛；
- 不声称 Masked PPO 达到纳什均衡；
- 不接入 BGA 在线桌或浏览器 UI。

如果后续已经有严格通过信息边界和可利用度审计的教师策略，可以另做行为克隆 warm start 对照；它不能替代从随机初始化得到的 PPO 基线。

## 参考资料

- [Proximal Policy Optimization Algorithms](https://arxiv.org/abs/1707.06347)
- [A Closer Look at Invalid Action Masking in Policy Gradient Algorithms](https://arxiv.org/abs/2006.14171)
