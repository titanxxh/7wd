# 阶段 4B：封闭子博弈 Deep CFR 诊断

> 状态：待实施。本规格执行 [ADR-0001](../../adr/0001-limit-deep-cfr-to-closed-subgames.md)；它不是完整游戏训练方案，也不阻塞后续完整游戏 AI 工作。

## Problem Statement

用户需要验证 Deep CFR 是否能在真实 Duel 规则与信息集上稳定工作，但原规格把它直接扩展成完整游戏训练方案，无法在当前单机资源和 upstream 实现边界内兑现。

原规格把 upstream Python Deep CFR 直接扩展到完整游戏，并预设 `10^4` 至 `10^8` 次 traversal、百万样本 reservoir、多进程、mmap、WAL 和完整 checkpoint。当前实现与 PPO 实测表明这些承诺不成立：

- 固定 seed 的无网络结构探针在 20 秒内展开约 220 万节点，仍未完成一次完整游戏 traversal；
- `18134` 维 information state、`4512` 维目标和 legal mask 的 dense sample 约占 92.9 KiB，100 万样本约占 88.6 GiB；
- upstream `DeepCFRSolver` 的平均策略对全部动作做 softmax，没有本项目要求的严格 legal mask；
- upstream Python 模块还需要当前依赖锁没有包含的 `dm-tree`、Abseil Python 等包；
- 50M PPO 虽优于 10M PPO，但对 GreedyBot 和 OneStepBot 的固定 Validation 分数仅为 `0.123046875` 和 `0.10546875`，说明小型 Deep CFR 诊断不能代替完整游戏强度路线。

因此本阶段只回答一个问题：在已知可精确求解的真实 Duel 子博弈上，本地 neural CFR 实现能否稳定复现阶段三的收敛方向。

用户还需要在运行其他 CPU benchmark 时立即暂停训练，并在 benchmark 结束后原地恢复；CPU-only 暂停不能伪装成持久 checkpoint，内存敏感 benchmark 也需要一个可释放内存的 cell 边界停止方式。

## Solution

把阶段 4B 收窄为非阻塞的封闭子博弈鲁棒性实验：复用阶段三四个条件子博弈与完整 C++ 规则，用本地最小 Deep CFR 适配训练独立策略，并以 native exact exploitability 对五个固定 seeds 验收。运行先 smoke、再校准并冻结单一 candidate 配置，最后顺序执行 `4×5` 矩阵。

训练协调器提供进程组级 `pause`、`resume`、`status` 和 `stop-after-cell` 控制。CPU-only benchmark 使用 OS 暂停让训练立即停止调度；内存敏感 benchmark 在当前 cell 原子提交后退出。两种方式都保留固定 seed、矩阵恢复和证据边界。

### 证明边界

四个 fixture 继续使用完整基础规则、Pantheon 与 Agora，但只覆盖各自声明的条件根分布：

| Fixture | 根世界 | 节点 | 信息集 |
| --- | ---: | ---: | ---: |
| `age_three_hidden_building` | 4 | 2,509 | 841 |
| `private_conspiracy` | 11 | 14,719 | 1,291 |
| `pantheon_private_selection` | 2 | 2,675 | 274 |
| `agora_senate_endgame` | 11 | 683 | 7 |

结果只证明这些 fixture 内的算法鲁棒性，不证明完整游戏全部公共历史的信息集封闭，也不产生完整游戏策略。

### 完成前提

- 阶段二差分、`16/16` wonder contracts 和 `10/10` cross-contracts 继续通过；
- 阶段三四个 fixture 的来源、条件根、信息集封闭和 tabular MCCFR 门禁继续通过；
- Clang 17 Release 构建可生成 `pyspiel`，且 `.venv` 能按项目约定的 `PYTHONPATH` 导入它；
- information-state schema、action registry、material、wonder-contract 和 OpenSpiel commit hash 可核对；
- PPO 的 `signed_log1p_v1` 预处理实现及版本常量保持可复用。

完整阶段二、三门禁在 candidate 矩阵前后各运行一次，不在每个 fixture/seed cell 中重复。

## User Stories

1. 作为项目维护者，我希望阶段 4B 明确是非阻塞诊断，从而不会把小型子博弈模型误当成完整游戏 AI。
2. 作为 AI 研究者，我希望实验使用真实基础规则、Pantheon 与 Agora，从而结论不依赖删减规则。
3. 作为规则维护者，我希望子博弈继续委托唯一 C++ 规则引擎，从而 Python 不会产生第二套规则实现。
4. 作为 AI 研究者，我希望四个阶段三 fixture 全部进入实验，从而同时覆盖暗牌、私有阴谋、Pantheon 私有选择和 Agora 议会终局。
5. 作为 AI 研究者，我希望每个 fixture 使用五个固定 seeds 独立训练，从而可以观察神经拟合的稳定性。
6. 作为 solver 开发者，我希望第一版保持 upstream Deep CFR 的算法语义，从而实现偏差不会被错误归因给算法。
7. 作为模型开发者，我希望复用已验证的 `signed_log1p_v1`，从而避免 PPO 已暴露的原始整数输入饱和。
8. 作为模型开发者，我希望 legal mask 同时约束 loss、目标分布、softmax 和推理，从而非法动作概率始终为零。
9. 作为评审者，我希望每个策略在合法动作上的概率和可验证，从而 exact evaluation 不接受损坏策略。
10. 作为依赖维护者，我希望复用现有 NumPy、PyTorch 和 `pyspiel`，从而不为一个诊断实验扩大 Python 依赖面。
11. 作为训练操作员，我希望所有运行固定在 CPU `0-23` 且最多使用 24 个 Torch 线程，从而不占用整台机器。
12. 作为训练操作员，我希望训练进程 RSS 不超过 40 GiB，从而无 swap 主机仍保留安全余量。
13. 作为 benchmark 操作员，我希望发送 `pause` 后训练立即停止消耗 CPU，从而 CPU benchmark 不受干扰。
14. 作为 benchmark 操作员，我希望发送 `resume` 后训练从同一指令继续，从而不浪费当前 cell 的计算。
15. 作为内存 benchmark 操作员，我希望请求 `stop-after-cell`，从而训练能在安全边界退出并释放内存与 cache。
16. 作为操作员，我希望查询明确的控制状态，从而能区分运行、暂停、边界停止、空闲和过期记录。
17. 作为主机用户，我希望控制命令拒绝 stale PID 或复用 PID，从而不会暂停无关进程。
18. 作为 AI 研究者，我希望暂停时间不进入吞吐和训练时间门槛，从而 benchmark 让渡不会扭曲性能结论。
19. 作为评审者，我希望带 pause/resume 的运行与连续运行产生相同模型和算法指标 hash，从而暂停不改变训练语义。
20. 作为训练操作员，我希望机器重启或进程终止后只重跑未提交的当前 cell，从而已完成证据不会丢失。
21. 作为维护者，我希望每个 cell 通过临时目录和原子提交完成，从而半写产物不会被当作成功。
22. 作为维护者，我希望协调器重启后验证并跳过已完成 cell，从而矩阵可以按 cell 边界恢复。
23. 作为 solver 开发者，我希望先在 Kuhn Poker 上验证 Deep CFR 管线，从而 Duel 失败可以与算法实现错误分流。
24. 作为训练操作员，我希望先用最大 fixture 校准吞吐、样本和内存，从而 candidate 预算来自实测。
25. 作为评审者，我希望校准后冻结一套配置供全部 20 个 cell 使用，从而结果可比较且不存在逐 fixture 调参。
26. 作为评审者，我希望门槛失败时保留结果而不是自动增加预算，从而诊断结论不会被事后调整污染。
27. 作为 evaluator 开发者，我希望穷举每个可达 information set，从而 exact exploitability 使用完整策略。
28. 作为 evaluator 开发者，我希望缺失 information set 时直接失败，从而 uniform fallback 不会掩盖模型缺口。
29. 作为 AI 研究者，我希望结果同时报告 uniform 与 tabular MCCFR 参考值，从而 neural CFR 有同作用域基线。
30. 作为评审者，我希望每个 fixture 达到 median exploitability `<=0.05` 且较 uniform 下降至少 80%，从而“诊断通过”有预注册含义。
31. 作为规则维护者，我希望矩阵前后继续运行 `16/16 + 10/10` 奇迹门禁，从而算法工作不能掩盖规则回退。
32. 作为发布负责人，我希望阶段 4B 不读取 Validation/Test roots、不导出完整游戏策略，从而它不能误入阶段五。
33. 作为发布负责人，我希望 OneStepBot 继续作为完整游戏实用基线，从而小型 Deep CFR 结果不会降低发布标准。
34. 作为测试维护者，我希望通过诊断 game 到完整 cell 结果以及控制 CLI 到进程状态两个高层 seam 验证行为，从而测试不绑定内部实现。
35. 作为项目维护者，我希望分别记录 execution status 与 diagnostic status，从而“实验执行完”不会被误报成“算法通过”。

## Implementation Decisions

### 子博弈入口

复用既有 `DuelSubgame` 与四个 fixture builder，注册名为 `seven_wonders_duel_subgame` 的显式诊断 game，并通过 `fixture` 参数选择条件子博弈。

factory 只选择既有四个 fixture，后续状态转移仍委托 C++ `DuelState`。它不增加规则开关，不把 fixture 或规则复制到 Python，也不成为生产游戏入口。

### Solver

仓库内实现一个基于固定 upstream Deep CFR 算法的最小 Python/PyTorch 适配层。规则遍历继续通过 C++ `pyspiel`；不修改 FetchContent 源码，不 import upstream `open_spiel.python.pytorch.deep_cfr`，不新增 `dm-tree`、Abseil Python、SciPy 或 ML Collections。

每个 fixture/seed 独立创建：

- 玩家 0、玩家 1 各一个 advantage network；
- 一个双方共享的平均 strategy network；
- 两个 advantage reservoirs 和一个 strategy reservoir。

四个 fixture 不共享网络或 reservoir。阶段 4B 不实现 C++ Deep CFR；只有校准证明 Python traversal 是瓶颈时，才另写决策记录重新评估。

### 模型与动作合同

固定第一版配置：

| 项目 | 值 |
| --- | --- |
| Information preprocessing | 直接复用 `signed_log1p_v1` |
| Advantage hidden layers | `[128, 128]` |
| Strategy hidden layers | `[256, 256]` |
| Optimizer | Adam |
| Learning rate | `1e-4` |
| Loss | legal actions 上的 MSE mean |
| Advantage networks | 每位玩家一份 |
| Strategy network | 双方共享 |
| Device | CPU |

其余算法语义保持 Deep CFR 基线：external-sampling traversal、regret matching、按 iteration 加权的 strategy sample，以及每个 CFR iteration 重新初始化并拟合对应 advantage network。

网络输出宽度等于 `NumDistinctActions()`。对每个样本：

- 只能读取行动玩家的 `InformationStateTensor(player)`；
- 非法 Action ID 不参与 advantage 或 strategy loss；
- 非法 Action ID 不进入目标分布；
- policy softmax 前把非法 logits 设为负无穷；
- 推理时非法动作概率严格为零；
- 合法动作概率和与 1 的误差不超过 `1e-6`。

不得读取完整裁判状态、chance tape、对手私有信息、未来牌序或 PHP snapshot。

### Reservoir 与资源

第一版使用进程内 deterministic uniform reservoir 和普通 dense arrays。容量由校准结果一次性冻结；不预设 100 万样本，不实现压缩、mmap、WAL 或跨进程共享。

- 单进程峰值 RSS 硬上限为 `40 GiB`；
- 所有 smoke、校准、训练和评测命令使用 `taskset -c 0-23`；
- Torch CPU 线程数最多为 `24`；
- fixture/seed cell 顺序执行，不并发训练；
- PyTorch 开启 deterministic algorithms，并把 affinity、线程数和依赖版本写入 manifest。

若校准预计超过内存上限，缩小并重新冻结 reservoir 容量；不得降低规则、information state 或 legal mask 精度。

### 随机性与确定性

正式 solver seeds 固定为 `11`、`23`、`37`、`53`、`71`。

每个 cell 使用其 solver seed，通过阶段五定义的 SplitMix64 v1 为网络初始化、chance/opponent sampling、reservoir replacement、advantage batch 和 strategy batch 派生互不复用的随机流。阶段五 Validation/Test roots 完全不进入本阶段。

`private_conspiracy/seed-11` 作为代表性重放 cell。相同源码、配置、构建、affinity 和线程数下重复运行，必须得到相同的 policy hash、算法指标 hash 和 exact evaluation 结果。算法指标 hash 只包含任务/样本序列、reservoir、loss 和评测值，不包含时间戳、wall time、吞吐、RSS 或暂停记录。单进程实现不保留无意义的 1/16 worker 等价测试。

### 暂停与资源让渡

协调器把自身和 active cell 放入独立进程组。控制 CLI 以 run root 定位运行，并提供无需 HTTP 服务的 `pause`、`resume`、`stop-after-cell` 和 `status` 动作。

`pause` 对已验证的训练进程组发送 `SIGSTOP`，使协调器、Torch 线程和 active cell 立即停止调度；`resume` 发送 `SIGCONT`，从同一指令继续。二者不保存 checkpoint，不改变 RNG、reservoir、optimizer 或模型状态，重复请求必须幂等。

控制文件使用临时文件加原子 rename，至少记录 run ID、进程组 leader PID、Linux start time、PGID、状态、暂停开始时间、累计暂停时间和 `stop-after-cell` 请求。`status` 只返回 `running`、`paused`、`stop_after_cell`、`idle` 或 `stale`。控制命令在发信号前必须核对进程仍属于当前用户、PID start time 和 run ID 均匹配；记录过期或 PID 已复用时拒绝发信号，不能影响无关进程。

暂停期间：

- 训练进程组 CPU 消耗为零，但已分配 RSS、文件句柄和 page cache 保留；
- 总报告同时记录 elapsed wall time、paused wall time 和 active wall time；
- 吞吐与时间门槛只使用 active wall time；
- 机器重启、OOM 或进程被终止仍会丢失当前 cell，并按矩阵级恢复语义从该 cell 重新开始。

CPU-only benchmark 使用 `pause/resume`。内存或 cache 敏感的 benchmark 使用 `stop-after-cell`：协调器完成当前 cell 的原子提交后退出并释放内存，下一次启动继续跳过已完成 cell。若请求时已经暂停，必须先 `resume` 才能推进到 cell 边界。

### 运行计划

#### 1. Smoke

- 在 Kuhn Poker 上验证本地 solver、mask 和 exact exploitability 管线；
- 在一个 Duel fixture 上完成最小 iteration；
- 验证 loss 有限、reservoir 可读、非法概率为零、结果可原子写入。

Kuhn 使用五个固定 seeds，median exploitability 必须不高于 `0.02`。

#### 2. 单 fixture 校准

使用最大的 `private_conspiracy/seed-11` 测量：

- visited nodes/s 和 completed traversals/s；
- 每次 traversal 产生的 advantage/strategy sample 数；
- 网络拟合时间；
- 每样本实际字节数和 peak RSS；
- exact evaluation 时间。

校准后只冻结一套 candidate 配置：iterations、traversals per player、batch size、train steps 和三个 reservoir 容量。配置及 hash 必须在启动完整矩阵前写入校准结果；后续 20 个 cell 不得各自调参。

#### 3. Candidate 矩阵

按固定 fixture 顺序和 seed 顺序执行 `4 × 5 = 20` 个独立 cell。每个 cell 在临时目录完成后原子 rename；协调器重启时验证 manifest 后跳过已完成 cell。每个 cell 提交后检查 `stop-after-cell` 请求，存在时先写入停止状态再正常退出。

第一版不保存单个 cell 内部的 optimizer/reservoir checkpoint。若校准显示一个 cell 超过两小时，暂停矩阵并先更新本规格，再决定是否增加 cell 内 checkpoint。没有 Baseline、Stretch 或自动追加预算。

### Exact evaluation

对每个完成的 cell，穷举其缓存树的全部玩家信息集：

1. 验证同一 information-state key 的 legal Action ID 和顺序完全一致；
2. 用最终 strategy network 计算严格 masked 概率；
3. 构造 `pyspiel.exploitability` 和 `pyspiel.nash_conv` 接受的完整 policy mapping；
4. 若任一可达信息集缺失、重复冲突或概率不合法，直接失败，不使用 uniform fallback；
5. 同时报告 Stage 3 uniform 和 tabular MCCFR 参考值。

两人零和条件下继续验证 `NashConv = 2 × exploitability`。

每个 fixture 的五个 seed 必须同时满足：

- median exploitability `<= 0.05`；
- median exploitability 不高于该 fixture uniform 值的 20%，即相对下降至少 80%。

tabular MCCFR 数值只作为同作用域参考；Deep CFR 不需要追平其接近零的绝对值。PPO 对战、完整游戏胜率和训练 loss 都不是本阶段验收证据。

### 产物与指标

每个 cell 在忽略目录保存：

- 最终 advantage/strategy state dict；
- 冻结配置、seed、随机流版本和依赖信息；
- schema、action、engine、OpenSpiel、material 和 wonder-contract hash；
- 完整 information-set policy mapping 及 hash；
- traversal/sample/reservoir 计数；
- advantage/strategy loss、entropy 和非法概率；
- 吞吐、elapsed/paused/active wall time、暂停次数和 peak RSS；
- exploitability、NashConv 及 Stage 3 参考值。

仓库只提交实现、测试、冻结后的配置和一份阶段 4B 验收报告；不提交大型模型、reservoir 或失败 artifact。不导出 TorchScript，不调用完整游戏 C++ 对局 runner。

## Testing Decisions

测试优先验证外部可观察行为，并尽量落在最高层 seam，而不是绑定 solver 内部方法调用。两个核心 seam 是：诊断 game factory → 完整原子 cell → 完整 policy mapping → native exact exploitability；控制 CLI → 进程组状态 → 恢复后的确定性结果。测试实现沿用阶段三 `DuelSubgame`/MCCFR 测试以及阶段 4A checkpoint、编排和 parity 测试的既有模式。

至少覆盖：

- `signed_log1p_v1` 复用且版本一致；
- legal mask 作用于 loss、softmax、reservoir target 和推理；
- deterministic reservoir replacement 与 batch sampling；
- 四个 factory 参数加载到既有 fixture，未知参数失败；
- Kuhn 五 seed sanity；
- 完整 information-set policy mapping 零缺失、零冲突；
- native exploitability/NashConv 关系；
- cell 原子提交、损坏拒绝和矩阵级跳过恢复；
- `pause/resume/status` 的进程组状态、幂等性和 stale PID/PGID 拒绝；
- 暂停观察窗口内 `/proc` CPU ticks 不增长，resume 后进度继续；
- 相同固定 seed 的连续运行与中途 pause/resume 运行产生相同 policy 和算法指标 hash，运行时间与暂停字段不参与比较；
- `stop-after-cell` 只在原子提交后退出，重启后不重复已完成 cell；
- 代表性 cell 固定 seed 精确重放。

最终再次运行阶段二、阶段三和生成物全量门禁。`16/16 + 10/10` 证明底层规则仍可用于实验；四个子博弈本身不触发全部奇迹，报告不得把继承门禁表述为 Deep CFR 训练覆盖。

## Out of Scope

- 不生成完整游戏 Deep CFR policy；
- 不进入阶段五或读取 Validation/Test roots；
- 不做 PPO、GreedyBot、OneStepBot cross-play；
- 不实现多进程、多机、mmap、WAL 或 C++ Deep CFR；
- 不增加 HTTP 控制服务或把 OS 暂停冒充为 checkpoint；
- 不做超参数搜索、Stretch 或部署；
- 不把 PHP 放进 traversal；
- 不声称完整游戏或四个条件根之外达到 Nash equilibrium。

## Further Notes

### 完成与失败语义

阶段记录两个独立状态：

- `execution_status`：smoke、校准和 20 个 cell 是否完整执行；
- `diagnostic_status`：四个 fixture 是否达到 exploitability 门槛。

冻结预算未达到门槛时，记录“实验完成、诊断未通过”，保留失败证据，不自动扩大预算、搜索超参数或改模型。无论诊断通过与否，阶段 4B 都不阻塞完整游戏 AI 路线。

### 验收标准

- 诊断 factory 复用既有 C++ fixture，Python 没有规则副本；
- Kuhn median exploitability `<= 0.02`；
- 单一冻结配置完成 20 个 cell，无 NaN、Inf、非法动作或规则断言；
- 四个 fixture 均达到 `<= 0.05` 和相对 uniform 下降至少 80%；
- `private_conspiracy/seed-11` 精确重放 hash 一致；
- pause 后训练进程组停止消耗 CPU，resume 后结果不变，stop-after-cell 可释放内存并继续矩阵；
- peak RSS `<= 40 GiB`，CPU affinity 为 `0-23`，Torch threads `<= 24`；
- 阶段二、三、奇迹和生成物门禁继续通过；
- 报告明确条件根边界、命令、seed、配置、hash、耗时和失败状态。

### 后续完整游戏路线

[阶段 4A 报告](2026-07-16-04a-training-report.md)已经证明 50M PPO 尚未达到 OneStepBot 实用基线。阶段 4B 不处理这个强度缺口。搜索、蒸馏、PPO 重构或其他完整游戏方法必须另立规格并单独评审，不能藏在本诊断的“优化”中。

### 路线位置

- 前置阶段：[阶段 3：MCCFR 信息集正确性验证](2026-07-14-03-mccfr-information-set-validation.md)；
- 并行完整游戏路线：[阶段 4A：Masked PPO 单机训练](2026-07-15-04a-masked-ppo-single-machine-training.md)；
- 阶段 4B 不进入阶段 5，不与 PPO 做候选 cross-play，也不消耗 Validation/Test roots。

### 参考资料

- [Deep Counterfactual Regret Minimization](https://proceedings.mlr.press/v97/brown19b)
- [Pinned OpenSpiel PyTorch Deep CFR](https://github.com/google-deepmind/open_spiel/blob/6a1458e8a7d52b1f38265fc7ed85cfb1a3dbc85f/open_spiel/python/pytorch/deep_cfr.py)
- [阶段 3 验收报告](../../reports/ai-training/2026-07-15-stage3-validation.md)
