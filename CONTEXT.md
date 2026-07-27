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

**BGA 高水平玩家示范语料**:
双方赛前 Elo 严格大于 1800、同时启用基础游戏、Pantheon 与 Agora、且以民事、军事、科学、政治或平局规则终局结束的 BGA 双视角私有回放；原始回放只作来源证据，转换后的 canonical 样本才能进入训练。
_Avoid_: 高分对局、认输局、专家完整状态、PPO replay

**示范划分组**:
同一无序玩家对阵的全部来源对局，以及每局的所有视角、兼容隐藏世界和派生决策样本；训练集与 held-out 集只能按该单位整体划分。
_Avoid_: 单桌随机划分、单视角划分、决策行随机划分

**已消费监督 held-out**:
已经参与行为克隆选模或 go/no-go 且结果已被读取的固定示范划分组；它只能保留为历史证据，训练方案据此修改后不能再次承担候选验收。
_Avoid_: 可复用 held-out、二次 held-out、调参集

**恢复监督 held-out**:
前一路线 no-go 后，在新语料版本中从此前未进入训练、选模或诊断的示范划分组预先冻结的评估集合；恢复训练合同和预算冻结前必须保持未读。
_Avoid_: 重置 held-out、换 seed held-out、复用旧 held-out

**训练轨迹等价**:
一局 BGA 双视角回放的全部兼容隐藏世界，在每个专家决策产生相同的行动玩家 information-state tensor、legal-action mask 和唯一 canonical action ID，并到达同一规则终局；不要求 chance tape 或隐藏世界唯一。
_Avoid_: 精确回放、唯一隐藏世界、随机补全

**专家 Policy+Value warm-start**:
先从冻结示范训练分区学习专家合法动作分布，再以冻结策略的完整游戏自博弈回报学习行动玩家价值，并只向 Masked PPO 交接模型权重的初始化；两阶段训练状态都不进入 PPO，拟合指标也不构成强度结论。
_Avoid_: Joint BC、赢家模仿、PPO resume、BC 发布候选

**冻结 Policy 独立 Value 适配**:
保持专家 Policy 的决策函数不变，让与 Policy 解耦的 Value 表征只从该 Policy 的完整游戏自博弈回报学习；Value 拟合指标不构成策略强度结论。
_Avoid_: 共享表征解冻、Joint Policy+Value、新 Policy、PPO resume

**OneStep 严格优胜候选**:
在封存的 8192-root 双座位 Test 中，对 `one_step:v1` 的 paired 95% CI 下界严格大于 0.50，且两个座位 point estimate 均严格大于 0.50 的完整游戏策略。
_Avoid_: OneStep 非劣候选、Validation 胜者、总分胜者
