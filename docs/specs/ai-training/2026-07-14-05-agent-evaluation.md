# 阶段 5：AI 强度评测与交付

## 路线位置

前置：[单机 Masked PPO 主训练方案](2026-07-15-04a-masked-ppo-single-machine-training.md)，或[单机 Deep CFR 均衡与鲁棒性训练](2026-07-14-04-deep-cfr-single-machine-training.md)

本阶段是两种训练方案共用的最终发布 gate。它决定 Masked PPO 或 Deep CFR candidate 是否成为可复现的本地 AI，不修改规则、不继续训练，也不接入 BGA 在线桌。

## 目标

对完整基础游戏 + Pantheon + Agora candidate 回答四个问题：

1. 是否仍严格遵守已经验证的规则、合法动作和私有信息边界；
2. 是否稳定优于随机策略和较小训练预算 checkpoint；
3. 是否能在固定随机样本、双方座位和所有终局类型下可靠运行；
4. checkpoint、引擎和评测结果是否足够完整，可由另一台兼容机器复现。

规则正确性优先于胜率。任何奇迹 contract 或规则差分失败都直接否决 candidate，不进入强度统计。

这里始终评测 Pantheon 与 Agora 同时启用的唯一组合，不评测基础或单扩展模式。

## 完成前提

- 阶段二 `16/16 wonder contracts`、`10/10 cross-contracts` 和 256 个双座位 seed 零失败；
- 阶段三 Kuhn Poker、四类 Duel 子树和 information-set gate 全部通过；
- 阶段 4A 或 4B 生成同算法、可加载的 `10^6` baseline 与 `10^7` candidate；
- 两个 checkpoint 的 engine、OpenSpiel、material、wonder-contract 和 schema hash 可核对；
- checkpoint manifest 明确记录 `algorithm_id`、训练预算和随机流版本；`algorithm_id` 只能是 `masked_ppo` 或 `deep_cfr`；
- candidate 的 rollout/traversal 和权重更新未使用 Validation/Test；checkpoint 选择可以使用 Validation，但 candidate 从未接触当前 Test epoch。

## 固定评测协议

### 随机样本隔离

三类随机源互相隔离：

| 集合 | 固定范围 | 用途 |
| --- | --- | --- |
| 训练 | 由对应训练 spec 的 master seed 派生 | Masked PPO rollout 或 Deep CFR traversal |
| Validation | root seed `[30000, 30255]` | 开发期里程碑比较 |
| Test epoch v1 | root seed `[40000, 48191]` | 最终一次发布判定 |

Test epoch 必须在 candidate 选择前登记到只追加的评测 manifest。任一 Test 结果被查看后，该 8192-seed block 永久转为 validation history；下一次发布必须预先登记下一个不重叠的连续 8192-seed block，不能继续以 v1 作为“未见测试集”。

8192 个 root-seed pair 是为 2 个百分点的 `previous_champion` 非劣界预注册的固定样本量。pair score 位于 `[0, 1]`，使用最坏标准差 0.5、双侧 95% 下界的 `z=1.96` 和 80% power 的 `z=0.8416`，所需数量为 `ceil(((1.96 + 0.8416) × 0.5 / 0.02)^2) = 4906`；8192 高于该值，不能查看中间结果后提前停止。

本文的 `splitmix64(v)` 固定为 64 位无符号、所有运算模 `2^64` 的纯函数：

```text
z = v + 0x9E3779B97F4A7C15
z = (z XOR (z >> 30)) * 0xBF58476D1CE4E5B9
z = (z XOR (z >> 27)) * 0x94D049BB133111EB
return z XOR (z >> 31)
```

不同策略会进入不同随机分支，不能共享一条按某条动作历史录制的顺序 tape。正式对战使用 deterministic chance schedule v1。对按 canonical outcome ID 排序的候选执行：

```text
x = splitmix64(root_seed XOR split_id)
x = splitmix64(x XOR semantic_scope_id)
x = splitmix64(x XOR invocation_index)
x = splitmix64(x XOR candidate_count)
for id in sorted_candidate_ids:
    x = splitmix64(x XOR id)
u = (x >> 11) / 2^53
outcome = first cumulative ChanceOutcomes probability greater than u
```

`split_id` 和 `semantic_scope_id` 来自版本化枚举，`invocation_index` 来自阶段一 `CurrentChanceDescriptor()`；policy sampling 使用另一条独立派生流。派生算法、scope registry 和候选 hash 必须进入报告；相同输入永远得到相同结果，candidate 不能读取未来 schedule。

阶段二的 semantic chance tape 继续用于“同一动作历史下 PHP/C++ 零差分”；本阶段 schedule 只用于不同策略之间的公平、可重复对战。最终 Test 结果出现前不得按 Test 对局调整模型、阈值或特征；需要修改时产生新 candidate，并将本轮 Test 视为 validation 历史。

正式评测 runner 使用 C++ `DuelState` 直接读取 `CurrentChanceDescriptor()`，并通过 LibTorch 加载阶段 4A/4B 已做数值等价检查的 TorchScript policy network；不能从 `ToString()`、information state 或 notification 反解析 scope。Python 只负责汇总结构化对局结果和统计。

### 对局配对

每个 root seed 运行两局：

1. candidate 为玩家 0；
2. candidate 为玩家 1。

双方使用同一 root seed 和 schedule。初始化事件完全相同；分支后若两局遇到相同 semantic scope、invocation index 和候选集，也使用相同 chance variate。发布 Test 对每个 opponent 共运行 `8192 × 2 = 16384` 局。

发布主评测必须按 candidate policy network 输出的混合策略采样，不能用 argmax 把策略纯化。`policy_id` 是评测 manifest 中预先登记的 64 位整数；policy variate 固定按以下顺序派生：

```text
x = splitmix64(root_seed XOR split_id)
x = splitmix64(x XOR seat)
x = splitmix64(x XOR policy_id)
x = splitmix64(x XOR decision_index)
u = (x >> 11) / 2^53
```

合法动作按全局 Action ID 升序，以 float64 重新归一化概率后做 inverse-CDF categorical sampling，选择首个 cumulative probability 严格大于 `u` 的动作；仅因浮点舍入没有命中时选择最后一个合法动作。argmax 只作为接口 smoke 和附加诊断结果，不能替代 sampled-policy 主结果。

`decision_index` 对每局的每个 `(seat, policy_id)` 独立从 0 开始；该策略每收到一次非 chance 决策请求后加 1，包含只有一个合法动作的请求，不因嵌套状态或额外回合重置。chance node 不改变任何 policy 的 `decision_index`。

### 得分

每局记：

- win = 1；
- draw = 0.5；
- loss = 0。

报告 paired mean score、胜/和/负数量、双方座位结果和按 schedule 配对的 95% percentile bootstrap confidence interval。bootstrap 重采样单位是一个 root seed 下的双座位对局对，固定执行 10,000 次重采样。令 `state = 20260715`，按 `(replicate, draw)` 行优先顺序重复执行 `x = splitmix64(state)`、`state = state + 0x9E3779B97F4A7C15 mod 2^64`，并用 `floor(((x >> 11) / 2^53) × N)` 选取 `N` 个 root-seed pair。比较两个策略时使用完全相同的重采样索引。区间端点是 0.025 和 0.975 分位数，按 Hyndman-Fan type 7 线性插值计算。另按军事、科学、政治、平民和完全平局五种终局分类；不得只报告总胜率。

## 对手矩阵

| Opponent | 作用 |
| --- | --- |
| `uniform_random` | 检查模型已学会最基本的合法策略；动作采样 seed 固定 |
| `same_method_1e6` | PPO candidate 对 PPO baseline，Deep CFR candidate 对 Deep CFR baseline；判断 `10^7` 预算是否带来可测提升 |
| `previous_champion` | 防止后续版本回退，可以来自任一训练方案；第一次发布只记录为不存在 |
| `other_method_candidate` | 两种 candidate 都存在时进行跨算法 cross-play，只作选择依据，不预设哪种算法必须获胜 |
| `greedy` / `one_step` | 冻结玩家可见输入和确定性 tie-break 后加入的可解释诊断基线；不作为阶段 4A 启动前提或训练教师 |

所有 opponent 使用同一 C++ 引擎、information-state schema 和 legal-action mask。不能给一方完整裁判状态、未来牌序或额外思考时间。

`greedy` / `one_step` 尚未有冻结实现时不阻塞首个 PPO candidate；实现后只能读取与被评测策略相同的玩家可见输入，其结果单独报告，不追加未经预注册的发布阈值。

## 奇迹 P0 发布门禁

每次评测最先运行阶段二的完整奇迹套件：

- `16/16` wonder contracts；
- `10/10` cross-contracts；
- PHP contract、C++ unit、逐步差分和非法/边界四层均通过；
- wonder-contract、material、handler、完整 game action registry 和 generated action hash 与 checkpoint manifest 一致。

然后对每个 contract 的全部决策状态运行一次 policy sweep。candidate 必须：

- 对每个合法 Action ID 输出有限数值；
- mask 后非法动作概率严格为 0；
- 合法动作概率和误差不超过 `1e-6`；
- 能处理 Mausoleum、Great Library、Zeus、Circus、Curia Julia、Knossos、Divine Theater，以及 Colossus 军事移动插入 Military Token/Senate 的嵌套选择状态；
- 镜像 fixture 的规则状态、legal-action bijection 和 mask 在两种玩家座位下完全一致；模型 action probability 的镜像差异只记录为诊断，不作为发布 gate；
- 不因候选数量、按已裁决 contract 选择或跳过空目标、余牌重排而崩溃。

policy sweep 只证明模型接口覆盖所有奇迹状态，不规定模型必须偏好某个合法奇迹。奇迹效果是否正确只由 contract 和差分断言决定。

## 终局与扩展机制套件

复用阶段二已通过的真实可达 fixture，分别从双方座位运行：

| Suite | 必须证明 |
| --- | --- |
| Military | candidate 能执行已有军事胜着，终局立即停止 |
| Scientific | candidate 能执行已有科学胜着，重复符号与第六种符号不混淆 |
| Political | candidate 能执行已有议会控制胜着，后续状态不再运行 |
| Civilian | Age III 正确计分并选择高收益终结动作 |
| Draw | 完全平局返回 `[0, 0]` |
| Coverage | 阴谋、神祇、Offering、Senator、Influence、Decree 及两个扩展奇迹均能完成 |

这些 fixture 只通过合法 chance/action 前缀到达，随机源固定。每类至少有一条双方座位轨迹；规则结果必须继续与 PHP 零差异。

## 强度门槛

最终 Test 必须同时满足：

- 对 `uniform_random`：paired mean score 不低于 0.75，95% confidence interval 下界高于 0.70；
- 对 `uniform_random`：candidate 分别处于玩家 0 和玩家 1 时，各自 mean score 的 95% confidence interval 下界都高于 0.65；座位差只报告，不另设任意绝对差门槛；
- 对 `same_method_1e6`：paired mean score 的 95% confidence interval 下界高于 0.50；
- 对已有 `previous_champion`：paired score 的 95% confidence interval 下界不低于 0.48，作为 2 个百分点的非劣门槛；只有标记为“强度升级”的发布才要求下界高于 0.50；第一次发布豁免但必须记录；
- 对已有 `other_method_candidate`：完整报告 paired score、双方座位和五种终局，不设置算法先验门槛；
- 阶段三 solver 回归继续满足五个 seed 的 median OpenSpiel exploitability 不高于 0.05；
- 将 candidate 的混合策略直接放入阶段三四类封闭公共子博弈，由 `open_spiel.python.algorithms.exploitability.exploitability` 的 exact best response 计算，报告同时给出两倍于它的 NashConv；两种算法都不得比各自 `same_method_1e6` 高超过 0.01，Deep CFR candidate 还要求每类不高于 0.15；Masked PPO 只报告绝对值，不据此声称达到均衡；
- 每个实际存在的 opponent 的 16384 局均无非法动作、NaN、断言、崩溃、无效 chance outcome/scope；每局玩家决策数不超过 `MaxGameLength()`，完整历史不超过 `MaxHistoryLength()`。

若 candidate 对同算法小预算 checkpoint 没有显著提升，就保留较小 checkpoint，不因“训练更久”自动发布。阈值只能在查看最终 Test 之前修改，并在 spec 变更中说明理由。

## 确定性与性能

同一 Release binary、checkpoint、root seed、schedule 版本和硬件配置重复评测两次，必须得到相同 canonical action transcript 和结果 hash。

另记录：

- information-state 编码 p50/p95；
- policy inference p50/p95；
- 完整动作决策 p50/p95；
- 单局平均与最大时长；
- 峰值 RSS。

首个 CPU 交付门槛为单动作决策 p95 不高于 100 ms、单进程峰值 RSS 不高于 4 GiB。性能测试不能关闭合法动作、information state、Pantheon 或 Agora。

## 失败分流

- 奇迹或规则 gate 失败：回到阶段一/二，不得重训掩盖；
- information-set 或子树 exploitability 失败：回到阶段三；
- 规则正确但 checkpoint 不可恢复或结果不确定：按 `algorithm_id` 回到阶段 4A 或 4B；
- 仅强度未过：保留结果，先比较同算法 `10^6 -> 10^7` scaling、表示和单个超参数，不同时扩大多个维度；
- Masked PPO 与 Deep CFR 都在至少两个预算级别持续平台且规则/表示无异常时，才为 ReBeL、Student of Games、搜索或其他算法另写新 spec。

## 交付物

发布包包含：

- policy network checkpoint；Deep CFR 发布包不包含训练所需的 advantage reservoirs，Masked PPO 发布包不包含 optimizer 或历史池训练状态；
- inference 配置和 action/information schema；
- C++ engine、OpenSpiel、material 和 wonder-contract hash；
- Validation/Test seed 清单及 deterministic chance schedule 版本/hash；
- 完整结构化评测报告与逐局结果；
- 一条加载 checkpoint 并对 canonical information state 返回合法动作概率的本地命令；
- 兼容的编译器、Python、PyTorch、CPU thread 和依赖 lock 信息。

发布包不包含 PHP snapshot、对手私有状态、训练样本或密钥；推理接口不能向策略暴露 schedule 的未来输出。

## 验收标准

- 奇迹 P0、规则差分、信息集和终局套件全部通过；
- Test 对手矩阵达到全部强度与座位门槛；
- 两次重复评测 transcript hash 完全相同；
- 性能与内存达到 CPU 门槛；
- 发布包可在干净目录加载并完成一局固定 root seed 对局；
- 报告能追溯到唯一 checkpoint、engine commit、OpenSpiel commit 和 wonder-contract 版本。

## 非目标

- 不把 candidate 接入 BGA 线上服务或自动代打；
- 不用人类等级分替代可复现的本地 gate；
- 不声称完整游戏达到 Nash equilibrium；
- 不在本阶段继续训练、改规则或调阈值；
- 不实现 ReBeL、Student of Games、AlphaZero 或多机推理。

## 参考资料

- [Deep Counterfactual Regret Minimization](https://proceedings.mlr.press/v97/brown19b)
- [Proximal Policy Optimization Algorithms](https://arxiv.org/abs/1707.06347)
- [Invalid Action Masking in Policy Gradient Algorithms](https://arxiv.org/abs/2006.14171)
- [OpenSpiel algorithms](https://github.com/google-deepmind/open_spiel/blob/6a1458e8a7d52b1f38265fc7ed85cfb1a3dbc85f/docs/algorithms.md)
- [阶段二奇迹效果 P0 门禁](2026-07-14-02-php-cpp-rule-parity.md#奇迹效果-p0-门禁)
