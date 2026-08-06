# 完整规则 GreedyBot 与 OneStepBot 设计

## 路线位置

本设计为完整 Duel + Pantheon + Agora 增加两个不训练神经网络的原生
C++ 对手：

- `GreedyBot`：枚举根节点全部合法动作，在条件化 belief 世界中完成己方
  控制期并按模块化启发式评分；
- `OneStepBot`：在上述根动作之后，再结算一次有界的对手 Greedy 控制期。

两者复用真实 C++ 规则引擎，并进入阶段五对手矩阵。阶段 4A 的 Masked PPO
checkpoint 不重训、不修改。

## 目标与非目标

目标：

1. Bot 的公开输入只有当前玩家的信息状态，不能使用正式评测的未来 chance
   schedule、root seed 或对手不可见信息。
2. 所有玩家动作、嵌套选择、chance 和额外回合都由真实引擎执行。
3. 评分拆成终局、威胁、经济、军事、科学、政治、Pantheon、阴谋、奇迹、
   节奏、牌阵访问和胜利点模块。
4. 用固定 Validation roots 和双座位协议比较 uniform、Greedy、OneStep 与
   冻结 PPO。

首版不接入浏览器 UI，不提供训练、MCTS、运行时调权或第二套规则实现。

## 信息边界

### 条件化确定化

`DuelBeliefSampler` 接收一个已经通过 `ValidateData()`、可由规则轨迹到达的
裁判状态。它固定 viewer 可见的完整状态和指定夹具边界之外的状态，只在同一
材料结构组内置换 viewer 未知的材料身份、位置及私有事件重建结果。

因此这里证明的是：

- 对同一个 `InformationStateString(viewer)`，采样结果、顺序、权重和 hash
  确定；
- 指定条件边界内的反事实状态不会改变 viewer 的 belief 或 Bot 行为；
- 每个合成世界保持 viewer 的 information tensor、合法动作和引擎 invariant。

这里不声称：

- 从纯 JSON 信息状态重建全局所有兼容历史；
- 枚举全局信息集的全部隐藏世界；
- 给出精确贝叶斯后验或基于对手行为的概率。

当前条件边界版本为 `conditional-root-v1`，夹具要求
`fixed_outside_axis=true`。证明覆盖五条隐藏轴：

- 未揭示建筑；
- 未揭示法令；
- 对手私有阴谋；
- 对手私有神祇候选；
- 未来神祇牌堆顺序。

### 世界构造与权重

未知材料按 `MaterialKind`、建筑年代、神祇类型等结构组归类；组内相同
placement 多重集被规范枚举或由独立 `BeliefWord` 流确定化置换。

- 兼容排列数不超过 16 时完整枚举；
- 大于 16 时返回 16 个不重复的确定性样本；
- 当前确定化集合内使用均匀权重；
- `WorldId` 对完整合成状态序列化使用
  `duel-belief-world-v3` 域分离；
- `BeliefHash` 使用 `duel-conditioned-determinization-v2` 域分离。

同一信息状态必须得到相同 world ID、序列化状态、权重和 belief hash。没有
世界、世界重复、权重非法或信息状态/合法动作不等价都立即失败；不得回退到
真实 `Clone()` 作为 belief。

## 评分模块

`DuelHeuristic` 是唯一评分 seam：

```cpp
struct EvaluationBreakdown {
  double terminal;
  double immediate_threat;
  double economy;
  double military;
  double science;
  double politics;
  double pantheon;
  double conspiracy;
  double wonders;
  double tempo;
  double card_access;
  double victory_points;

  double Total() const;
};
```

`TacticalRank` 的顺序为：

```text
terminal_loss < allows_forced_win < safe
              < blocks_forced_win < immediate_win
```

先比较 rank，再比较 `Total()`，最后选择最小全局 Action ID。普通模块不能
覆盖确定的即时胜负。军事、科学、政治和民事四种终局分别识别；部分 belief
世界成立的胜负只进入加权评分，不能冒充全局保证。

普通模块复用规则层的生产、支付、可用建筑、科学符号、议院控制和完整计分
函数。当前固定最大缩放量以实现为准：经济 40、军事主体 75、科学 90、政治
90、Pantheon 45、阴谋 45、奇迹 55、节奏 12、胜利点 30；牌阵访问按可见
候选牌质量计算，不承诺独立硬上限。任何非有限值均为实现错误。

policy canonical bytes 固定包含启发式版本、belief/world 版本，以及 state、
action、material、wonder contract hash。改动这些语义必须产生新 policy
hash 并重跑 Validation。

## 搜索语义

### 控制期

候选动作后的解析不是单次 `ApplyAction()`：

1. 应用玩家动作；
2. chance 使用独立 `PlanningChanceWord` 流；
3. 处理支付、进度标记、阴谋、神祇和议院等嵌套选择；
4. 处理奇迹、神祇等产生的额外回合；
5. 在终局或首次交权时停止。

规划流只依赖 knowledge hash、动作、world ID、深度和 invocation index，
不读取正式评测 root seed 或 future schedule。

### GreedyBot

根节点使用最多 16 个条件化 belief 世界并枚举全部合法动作：

```text
G(a | I) = sum_w weight(w) *
           Evaluate(ResolveOwnControlPeriod(w, a))
```

根动作的即时胜负与对手下一控制期威胁按全部已采样正权重世界聚合。这是
sample-consistent 保证，不是对未枚举全局历史的证明。

为避免同一控制期内多个自由选择造成指数展开，根动作之后的后续自由选择使用
当前节点的单个 canonical world 做 Greedy 续步；强制动作和 chance 仍继续
结算到交权或终局。该语义属于 policy contract：
`continuation=canonical-node-greedy-v1`。

### OneStepBot

OneStep 在根信息集使用最多 16 个世界并评估全部合法动作。己方控制期完成后，
状态按对手 `KnowledgeHash` 分组；每个唯一对手信息状态使用：

- 一个 canonical belief world；
- Greedy 模块化评分；
- 不递归计算二阶对手即时威胁；
- 完整结算对手控制期。

从根玩家视角聚合根状态和回应后状态：

```text
Q(a | I) = sum_w weight(w) *
           (V(after_own_period) + V(after_opponent_period))
```

这是固定、可复现的有界一步前瞻，不等价于对手完整 16-world GreedyBot。
精确嵌套方案在 16-root 试验中为 OneStep vs Greedy `17/0/15`、score
`53.125%`、决策 P95 `152.2 ms`；当前有界方案试验为 `21/0/11`、score
`65.625%`、双座位 `62.5%/68.75%`、决策 P95 `17.27 ms`。这些只是设计
选择证据，不替代 256-root 正式 Validation。

## Policy 与报告

runner 接受：

- `uniform`；
- `greedy:v1`；
- `one_step:v1`；
- TorchScript checkpoint 路径。

当前 policy hash：

- GreedyBot v1：`a35b785804e78525`；
- OneStepBot v1：`770259415840d80e`。

`StepVerbose()` 记录动作、policy hash、knowledge hash、belief hash、
TacticalRank 和完整 breakdown。OneStep 另外声明：

```text
response_policy=canonical_world_greedy_rollout_v1
response_belief_worlds=1
response_second_order_threats=false
```

正式聚合继续由 `duel_evaluation_runner` 和
`tools/ai/evaluate_agent.py` 完成，canonical result hash 排除 timing。

## 测试与证据边界

### Belief

- 四类 conditioned fixture、五条隐藏轴的反事实等价；
- 2、16 和大于 16 个排列的枚举/采样基数；
- 公开信息改变会改变 knowledge/belief hash；
- Validation roots `30000..30015` 的完整固定轨迹；
- 每个世界的 information state、tensor、合法动作、唯一 ID 和权重。

### Bot

- 两个座位的军事、科学、政治、民事即时胜利；
- 两个座位的军事、科学、政治阻断，以及允许失败、draw 和非法节点；
- 真实一步 trap：OneStep 与 Greedy 选择不同动作，且完整对手 Greedy
  控制期后 OneStep 价值更高；
- 五条隐藏轴上 Greedy/OneStep 的 verbose 行为等价；
- 41/41 generated action family、16/16 可建奇迹的 policy sweep；
- 4/4 结构可达内部支付动作：coin、clay、glass、papyrus。

wood/stone 内部支付动作在当前材料与费用结构下不可达，由静态结构证明，不
构造非法 fixture 伪装为 6/6。

奇迹效果本身由 W01–W16 定向规则测试和 10 个 cross-wonder contract 状态
裁决；Bot sweep 只证明所有奇迹动作可被 policy 合法、有限地评价并交给真实
引擎结算。

## 固定 Validation 矩阵

只使用 roots `[30000, 30255]`，每个 root 交换双方座位，共 256 对、512 局：

| Candidate | Opponent | 验收 |
| --- | --- | --- |
| GreedyBot v1 | uniform | score `>= 0.60`，95% 下界 `> 0.55` |
| OneStepBot v1 | GreedyBot v1 | score `>= 0.55`，95% 下界 `> 0.50` |
| PPO Candidate | GreedyBot v1 | 完整报告，不预设输赢 |
| PPO Candidate | OneStepBot v1 | 完整报告，不预设输赢 |

前两组 Candidate 的 seat 0 和 seat 1 score 均须 `> 0.50`。四组报告
W/D/L、双方座位、五种终局、双方决策时延、单局时长和峰值 RSS，并在独立
输出中完整复跑，要求 canonical result hash 一致。不得读取 Test roots。

## 性能门槛

- GreedyBot 与 OneStepBot 单动作 P95 均不高于 `100 ms`；
- 单进程峰值 RSS 低于 `4 GiB`；
- 性能数据只能在无其他 CPU 密集门禁时作为验收证据。

## 完成定义

1. Belief、启发式、Greedy、OneStep、runner 和 Python 聚焦测试通过；
2. W01–W16、10 个 cross-wonder contract、完整规则和信息集门禁通过；
3. 固定 Validation 四组首跑和完整复跑完成，前两组满足强度、座位与性能门槛；
4. local、Python、generator 和全部启用的 Clang 17 CTest 通过；
5. 报告只记录本次 fresh 结果，并明确 enabled、disabled 和静态不可达项；
6. Test roots、浏览器 UI 和 PPO 权重未修改。
