# AI Training

This context defines the policy-training and evaluation boundaries for the complete Duel + Pantheon + Agora ruleset.

## Language

**完整游戏策略**:
能够从正式初始状态覆盖完整基础游戏、Pantheon 与 Agora，走到任一合法终局，并满足完整游戏观测封闭的可评测策略；只有这类策略可以申请进入阶段五。
_Avoid_: 完整规则策略、全局策略、条件完整游戏候选

**完整游戏观测封闭**:
任意两个行动玩家及 `InformationStateString` 相同的可达裁判决策状态，必须产生相同合法动作、规范 belief 分布和策略输出；它证明不依赖裁判隐藏状态，不表示枚举全部兼容历史或得到精确后验。
_Avoid_: 全局信息集枚举、精确 belief、条件夹具封闭

**规则可见性门禁**:
在观测封闭证明之前，按官方规则逐字段证明每个玩家视图只包含该玩家可见或可由公开状态推导的信息；私有反事实对非持有者必须不可区分，公开披露后双方视图必须同步变化。
_Avoid_: 信息串存在即正确、BGA UI 可见即规则可见

**策略选择深度**:
从搜索根开始，玩家在至少两个合法动作中选择并应用动作的累计次数；单动作玩家节点、chance 和内部自动结算不计数，actor 是否变化与是否处于额外回合不改变定义。
_Avoid_: 玩家节点深度、回合深度、transition 深度

**根战术证明**:
在根动作后的单个控制期内，对全部正权重 belief world 和全部正概率 chance outcome，以信息集一致策略证明根玩家必胜或必败；无法完成证明时为 `unresolved`，不能用 Greedy 续步代替证明。
_Avoid_: TacticalRank、Greedy 门禁、安全动作

**冻结搜索预算**:
在读取 Validation 前，只用预注册开发 roots、固定性能语料和一次 Holdout，从有限编译期档位中确定搜索预算；Holdout 失败即停止，不回退档位或继续调参。
_Avoid_: Validation 调参、动态预算、任意 CLI 搜索参数

**确定性内建策略**:
编译进 C++ runner、从玩家可见状态直接返回唯一合法动作的发布候选；它以完整 policy contract SHA256 和 exact binary 标识，不伪造 checkpoint、动作概率或 policy sampling。
_Avoid_: one-hot 网络、无 checkpoint 模型、采样搜索策略

**封闭子博弈鲁棒性实验**:
只在阶段三已枚举并证明信息集封闭的公共子博弈中训练和评测的算法实验；其结果不是完整游戏策略。
_Avoid_: Deep CFR candidate、完整游戏 Deep CFR

**非阻塞诊断实验**:
提供算法证据，但不作为继续完整游戏 AI 路线或进入阶段五的前置门禁。
_Avoid_: 训练阶段、发布门禁

**诊断通过**:
封闭子博弈实验达到预注册的 exploitability 与复现门槛；不表示模型可从正式初始状态完成游戏，也不表示可以发布。
_Avoid_: AI 完成、候选晋级

**实用基线**:
冻结实现、玩家可见输入和 deterministic tie-break 的 OneStepBot；完整游戏发布候选必须在固定双座位协议下达到相对它的 2 个百分点非劣门槛。
_Avoid_: 训练教师、Deep CFR baseline
