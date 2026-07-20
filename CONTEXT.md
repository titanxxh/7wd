# AI Training

This context defines the policy-training and evaluation boundaries for the complete Duel + Pantheon + Agora ruleset.

## Language

**完整游戏策略**:
能够从正式初始状态覆盖完整基础游戏、Pantheon 与 Agora，并走到任一合法终局的可评测策略。
_Avoid_: 完整规则策略、全局策略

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
