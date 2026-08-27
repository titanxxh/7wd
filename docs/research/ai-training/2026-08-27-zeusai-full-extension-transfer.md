# ZeusAI 机制向完整扩展迁移的事实边界

日期：2026-08-27

研究票：[提炼 ZeusAI 可迁移到完整扩展的训练机制](https://github.com/titanxxh/7wd/issues/38)

## 结论

ZeusAI 最值得迁移的不是 `92M`、`1k/5k simulations` 或 `420k games` 这些数值，
而是一个闭环：**组件化 policy/value 网络在搜索中提供 prior 与 leaf value，搜索根的
visit 分布监督 policy，再用较新的自博弈窗口更新下一代**；论文还明确以完整终局结果
训练初始 value head，但没有公开后续各代的 value loss。
论文证明这个闭环在**无隐藏信息的基础版**可以达到很强的水平，但没有证明普通 MCTS
能处理 Pantheon + Agora 的私有信息；作者 FAQ 甚至把信息不对称列为当前方法可能超出
能力范围的情形。因此，本项目只能迁移学习闭环，不能迁移 ZeusAI 的搜索语义。

完整扩展主线应当是：从零初始化新的 Transformer；BGA 完整扩展示范只给 policy
warm-start/锚与监测；随后由**完整游戏观测封闭**的搜索自博弈产生 legal visit policy
target，并且只由完整扩展合法终局产生 actor-relative value target。普通裁判状态 MCTS、
纯基础版实验、旧模型权重、OneStep teacher、ZeusAI 的固定规模数字都不进入主线。

本报告使用四种裁决：

- **ADOPT**：机制语义可以原样保留，但实现仍需本项目合同化；
- **ADAPT**：原则有依据，但必须针对完整扩展重新设计和验证；
- **REJECT**：不符合本地图边界，或直接迁移会产生错误语义；
- **UNKNOWN**：ZeusAI 一手资料没有披露，不能用惯例补全。

## ZeusAI 真正公开了什么

唯一公开技术论文是 2024 年 CoG 的短文。作者写明这里只是 technical overview，细节因
篇幅省略，完整描述留待后续论文；截至本报告日期，作者主页仍只写“full paper 已投稿”，
FAQ 则明确源码不会公开。因此下面没有把 AlphaZero 常见实现细节冒充 ZeusAI 事实。
来源：[ZeusAI 论文，III 节](https://cris.unibo.it/retrieve/handle/11585/980338/313abd29-c9e2-487f-ac8b-14467448f42f/7_Wonders_Duel_arxiv.pdf)、
[作者主页](https://sites.google.com/view/zeus-ai/zeusai-home)、
[作者 FAQ](https://sites.google.com/view/zeus-ai/faq)。

| 机制 | 一手资料明确支持的事实 | 证据边界 |
|---|---|---|
| 游戏假设 | 论文把所用基础版描述为无隐藏信息但有随机事件；FAQ 称它是双人、信息对称、动作空间和组件数相对小的游戏。 | 没有 Pantheon/Agora 实验，也没有不完全信息结论。 |
| 模型 | Transformer Encoder；最终模型 12 层、12 heads、`d_model=768`、FFN `3072`，约 92M 参数。组件与位置分别学习 embedding，另有金币和军事轨等状态 token。 | 没有 token 序列、排序、padding、pooling、归一化、参数共享或精确 head 定义。 |
| 输出 | 当前玩家视角的 `[-1,+1]` value，以及所有合法动作上的 policy 分布。 | 没有动作编码、legal mask 实现、policy loss/value loss 权重或校准方法。 |
| 搜索 | policy/value 引导 MCTS；动作后需要随机事件的节点称 afterstate。每个 afterstate 最多保留 11 个 child；非训练对局会随 visits 增加该上限，达到上限时从已有 child 随机继续。 | 没有 selection 公式、backup、leaf 条件、chance 概率处理、child 去重/重采样、tree reuse 或并行语义。 |
| 训练行动 | 自博弈每步最多 1,000 simulations，按根 visit 数比例随机选动作。 | 没有 temperature、root noise、开局/残局 schedule 或“最多”的提前终止条件。 |
| 非训练行动 | 最多 5,000 simulations，确定性选择 visits 最大的动作。 | 这是 ZeusAI 部署方式，不是本项目 CPU 预算证据。 |
| 冷启动 | 先用三种简单规则策略生成约 35k 局；它们偏向不弃牌、随机建绿色或红色牌。value head 用所有状态的最终 `+1/0/-1` 训练。 | 没有说明 policy 是否同时训练、训练轮数或为何该规模足够。 |
| 自博弈更新 | 后续由 ZeusAI 自博弈；约每 3k 局重训一次，使用最近约 100k 局；policy head 预测根合法动作的 visit 分布；累计约 420k 局。 | 论文没有明确写出后续 value target、总 loss、优化器、batch、epochs、generation staleness 或 checkpoint 选择。不能仅凭“AlphaZero-like”补写。 |
| 稀疏目标 | 科学胜利约到累计 100k 局才被发现，作者归因于多样科学符号带来的稀疏奖励。 | 这是基础版单次训练观察，不给出完整扩展的最低对局量。 |

以上模型、搜索、冷启动和训练数字均来自
[论文 III-A 至 III-C](https://arxiv.org/abs/2406.00741)；科学胜利观察来自论文 IV-A。
ZeusAI 的总体思路继承 AlphaZero 的 self-play/search/policy-value 循环，但
[AlphaZero 原论文](https://discovery.ucl.ac.uk/id/eprint/10069050/)只覆盖确定性、
完全信息游戏，不能填补上表的不完全信息空白。

## ZeusAI 没有公开、而本项目必须先冻结的内容

下列内容全部是 **UNKNOWN**，不是“默认采用 AlphaZero 常见值”：

1. 原始组件/token/action serialization，序列顺序、集合不变性、actor canonicalization；
2. legal action 的表示与打分方式，以及 92M 参数中 policy/value head 的精确结构；
3. optimizer、learning-rate schedule、batch、epochs、loss 权重、regularization、mixed precision；
4. MCTS 的 selection 公式、探索常数、root noise、temperature、value backup 视角和 extra-turn 处理；
5. afterstate child 如何首次产生、是否按真实概率加权、重复结果如何合并、访问增量函数；
6. 后续自博弈是否持续以终局结果训练 value，以及旧/新 generation 数据如何加权；
7. actor/learner 并发、网络 batching、tree reuse、随机流、checkpoint/resume 和失败原子性；
8. 训练硬件、总 wall time、吞吐、峰值内存、推理延迟和跨设备数值合同；
9. 训练过程的固定对手、独立 root、双座位置信区间或模型选择协议；
10. 私有信息的 belief、public state、策略一致性或泄漏测试——因为论文所用游戏没有该问题。

这意味着 `12x12x768`、`11 chance children`、`1000/5000 simulations`、`3k/100k`
窗口和 `420k games` 都不能成为默认合同；它们最多是需要重新测量的候选量级。

## 完整扩展改变了问题的哪些轴

### 1. 随机 afterstate 与私有 belief 是两种不同的不确定性

ZeusAI 只需要处理从已知状态出发、所有玩家都尚不知道结果的随机 continuation。完整扩展
还存在玩家之间知识不同的隐藏世界：Pantheon 在 Age I 让玩家从两张 Divinity 中私下选择
一张面朝下放入 Pantheon、另一张面朝下放回牌堆；Agora 让玩家私看两张 Conspiracy，
留一张面朝下，并秘密决定另一张回到牌堆顶或底。来源：
[Pantheon 官方规则，第 7 页](https://cdn.svc.asmodee.net/production-rprod/storage/downloads/games/7wonders-duel-pantheon/en/7dpa-rules-en-1624535175WPszB.pdf)、
[Agora 官方规则，第 10 页](https://cdn.svc.asmodee.net/production-rprod/storage/downloads/games/7wonders-duel-agora/en/7dag-rules-en-1624535505VDrdL.pdf)。

因此搜索必须明确分成两层：

| 层 | 条件分布 | 必须保持的合同 |
|---|---|---|
| belief world | 给定行动玩家可见历史后，裁判隐藏状态的规范分布 | 同一 `(actor, InformationStateString)` 必须得到相同合法动作、belief 和策略；不能在同一信息集按真实隐藏状态选择不同动作。 |
| chance continuation | 在某一 compatible world 中，显式 chance node 的真实 outcome 分布 | 只从 `ChanceOutcomes()` 的正概率结果推进，随机流与 descriptor/version 绑定；chance 不得被当作玩家动作或新的信息。 |

普通 determinization 把同一信息集的不同 state 分开决策会产生 strategy fusion；
[ISMCTS 原论文](https://eprints.whiterose.ac.uk/id/eprint/75048/1/CowlingPowleyWhitehouse2012.pdf)
正是通过以 information set 而非 state 建树来缓解这个问题。更强的 ReBeL 与 Student of
Games 则把搜索边界放在 public belief state，并明确指出 AlphaZero 型方法不能直接处理
不完全信息。来源：[ReBeL 原论文/Meta 发布页](https://ai.meta.com/research/publications/combining-deep-reinforcement-learning-and-search-for-imperfect-information-games/)、
[Student of Games 原论文](https://www.science.org/doi/10.1126/sciadv.adg3256)。
这只证明“必须改搜索语义”，不替本项目选择具体算法；具体选择属于
[选择完整扩展的观测封闭搜索自博弈范式](https://github.com/titanxxh/7wd/issues/39)。

仓库引擎已经把本游戏声明为 sequential、explicit stochastic、imperfect-information、
zero-sum、terminal-reward 游戏，并将 chance 独立于玩家动作；当前版本有 31 个 chance
scope、单节点最多 25 个 outcome，而不是 ZeusAI 基础版所依据的 11。
见 [`seven_wonders_duel.cc`](../../../cpp/game/seven_wonders_duel.cc#L103-L117) 与
[`seven_wonders_duel.h`](../../../cpp/game/seven_wonders_duel.h#L21-L60)。

当前 `DuelBeliefSampler` 可以生成最多 16 个 world，并逐 world 断言行动玩家的
information tensor 与合法动作不变；但超出可枚举范围时它构造固定样本，最后统一赋等权，
所以“现有 16 worlds”本身不等于已证明的精确 posterior，更不能直接冻结为新训练搜索。
见 [`duel_belief.cc`](../../../cpp/bots/duel_belief.cc#L363-L502) 与
[`duel_belief.h`](../../../cpp/bots/duel_belief.h#L14-L30)。仓库正式定义也明确：
完整游戏观测封闭不声称枚举全部兼容历史或得到精确后验。
见 [`CONTEXT.md`](../../../CONTEXT.md#L7-L21)。

### 2. value 仍可标量化，但必须按 actor 而不是按 ply 取视角

Agora 新增 Political Supremacy：控制全部六个 Senate chambers 会立即胜利；与 Pantheon
组合时，一回合还可能先触发 Conspiracy，再选择结构牌或激活 Pantheon card。
来源：[Agora 官方规则，第 11–12 页](https://cdn.svc.asmodee.net/production-rprod/storage/downloads/games/7wonders-duel-agora/en/7dag-rules-en-1624535505VDrdL.pdf)。

本仓库仍是双人零和 `-1/0/+1` 终局 utility，并显式区分 Military、Scientific、Political、
Civilian 与 Draw；所以 ZeusAI 的单标量终局 value **可以保留**。但奇迹、神祇、法令和
阴谋都可能产生连续同玩家行动，backup/target 不能假定每个 player node 都换手、也不能
机械地逐 ply 翻转符号。应在每个决策保存行动玩家，并把最终结果转换成该行动玩家视角。
见 [`TerminalReason`](../../../cpp/game/seven_wonders_duel.h#L408-L423)、
[`ApplyImmediateTerminal`](../../../cpp/game/seven_wonders_duel.cc#L725-L783) 与
[`Returns`](../../../cpp/game/seven_wonders_duel.cc#L7071-L7079)，连续行动状态见
[`PendingTurn`](../../../cpp/game/seven_wonders_duel.h#L458-L481)。

### 3. policy 是巨大 registry 上的小型动态合法集合

当前外部合同是 18,134 维行动玩家 information-state tensor、4,512 个全局 Action ID；
合法动作是该 registry 的动态升序子集。动作包括普通建造/弃牌/奇迹，也包括激活神祇、
准备或触发阴谋、元老院影响力以及多种嵌套选择。registry 与 schema 都是版本化合同。
见 [`seven_wonders_duel.h`](../../../cpp/game/seven_wonders_duel.h#L21-L60)、
[`duel_state_test.cc`](../../../cpp/tests/duel_state_test.cc#L125-L149) 与
[`LegalActions`](../../../cpp/game/seven_wonders_duel.cc#L6887-L7026)。

ZeusAI 只说输出“合法动作分布”，没有公开动作 token 或 dense head。因此可以迁移 legal
policy 目标，不能据此选择 `4512` dense logits、合法 candidate tokens 或混合 head；该决定
属于[选择完整扩展的组件 Transformer policy-value 表征](https://github.com/titanxxh/7wd/issues/40)。

### 4. 稀疏胜利路径会比 ZeusAI 更严重

ZeusAI 约到 100k 局才发现基础版 scientific victory。完整扩展又加入 Political，并使
Divinity、Conspiracy、Decree 与即时胜利路线相互作用。快速试验必须按五种终局、双方座位、
年龄和 action family 报告自然覆盖，但不能因此引入基础版/时代/胜利类型 curriculum，
也不能用手工 shaping 代替终局强度。覆盖是诊断，双座位完整对局强度才是 Go/No-Go。
仓库对完整游戏策略、快速有效性试验和 OneStep 严格优胜的正式定义见
[`CONTEXT.md`](../../../CONTEXT.md#L7-L12) 与
[`CONTEXT.md`](../../../CONTEXT.md#L99-L108)。

## Adopt / Adapt / Reject / Unknown 决策表

| ZeusAI 经验或候选机制 | 裁决 | 完整扩展路线中的含义 |
|---|---|---|
| 组件身份 + 位置 embedding 的 Transformer Encoder | **ADAPT** | 保留非棋盘式组件建模的归纳偏置；输入必须只来自行动玩家可见信息，并加入 Pantheon、Agora、历史与 actor-relative 语义。精确 tokenization/规模由表征研究和原型决定。 |
| `12 layers / 12 heads / 768 / 3072 / ~92M` | **UNKNOWN** | 只是 ZeusAI 最终模型，不是单台 DGX Spark 12 小时门或 CPU 500 ms 的可行规模；只可作为规模梯上界候选。 |
| policy + scalar value 双头接口 | **ADOPT** | policy 只覆盖当前 legal actions；value 是行动玩家视角的最终 `-1/0/+1`。所有 schema、mask 和 perspective 必须进 manifest。 |
| 不显式编码卡牌成本与效果、全部从自博弈学 | **UNKNOWN** | ZeusAI 基础版成功不证明完整扩展在本预算下也能从 material ID 学出全部交互；既不强制加入手工特征，也不把“无规则特征”冻结为美德。 |
| 普通真实状态 MCTS | **REJECT** | 会读取裁判隐藏状态并允许 strategy fusion，不满足完整游戏观测封闭。 |
| policy/value 引导的搜索策略迭代 | **ADAPT** | 改为 observation-closed 的 information-set/public-belief search；搜索必须为同一 information state 生成唯一 legal visit target。具体算法由搜索研究决定。 |
| afterstate 分支限宽 | **ADAPT** | 保留“有界 chance 工作量”的原则；按本项目 31 scope、最多 25 outcome、真实概率和信息披露语义重新冻结，禁止照抄 11。 |
| 训练按 visits 抽样，评测取 visits argmax | **ADAPT** | 保留训练探索/确定性评测的分离；temperature、noise、tie-break、随机流和搜索预算必须预注册。 |
| `1000` 训练 / `5000` 非训练 simulations | **REJECT** 作为常数 | 先通过接口原型测完整扩展的 inference batching、world/chance branching 和 games/hour；训练搜索与 CPU 发布搜索是两个合同。 |
| 35k 三种基础版规则策略做 value 冷启动 | **REJECT** | 禁止纯基础版和红/绿单路线 teacher；新模型从随机初始化，BGA 只做完整扩展 policy warm-start/锚，value 只能来自完整扩展合法自博弈终局。value 冷启动细节留给训练闭环票。 |
| BGA/人类数据完全不用 | **REJECT** 作为约束 | 本项目已有获准的完整扩展示范；只允许专家合法动作 policy 监督、遗忘监测和独立诊断，绝不提供 value、belief、搜索 target 或强度证据。 |
| 根 visit 分布监督 policy | **ADOPT** | 每个 target 必须记录 generation、root information key、sorted legal IDs、search contract、visits 和完整轨迹 provenance；不保存 referee-state-dependent policy。 |
| 完整终局监督 value | **ADOPT** | 只接受到达合法五类终局的完整扩展 self-play game；中断局、跨 generation 局和 search leaf value 都不是终局 target。 |
| 每约 3k 局重训、最近约 100k 局窗口 | **ADAPT** | 采用“冻结 generation + 有界近窗”的原则；用实测 decisions/bytes/games/hour 冻结 generation 与窗口，并保留不可变训练混合 manifest。 |
| 总计约 420k 自博弈局 | **REJECT** 作为预算 | 不能从基础版外推。12 小时先验证强度趋势，通过后再按实测吞吐为三个 seed 等额冻结放大预算。 |
| 旧 PPO/Rapid/`g4`/T1 权重 | **REJECT** | 只作对手、历史基线和失败证据；新 Transformer 不 strict-load 旧权重。 |
| 纯基础版预训练、课程、消融或诊断 | **REJECT** | 从研究到原型、训练和评测始终是基础游戏 + Pantheon + Agora。 |
| ZeusAI 源码或未公开 full-paper 细节 | **UNKNOWN** | 不等待、不逆向、不猜测；未来若作者公开新一手资料，另开版本化研究修订。 |

## 第一条可证伪训练假设

### H-Z1：观测封闭搜索 target 在等墙钟下带来完整游戏强度增量

> 从同一个冻结的、全新随机初始化并完成允许的**完整扩展 policy-only warm-start** 的
> Transformer checkpoint 出发，在单台 DGX Spark 上各运行一个冻结 12 小时 arm：
> **Search arm** 只用观测封闭搜索根 visits 训练 policy、只用完整合法自博弈终局训练
> actor-relative value；**Policy-only control** 使用相同模型、示范锚、优化器、终局
> value、checkpoint schedule 与墙钟，但自博弈动作直接来自 masked network policy。
> 在预注册且只属于 Development 的双座位 roots 上，Search arm 的终点 checkpoint
> 相对共同起点必须满足 paired 95% CI 下界 `>0.50`、两个座位 point estimate 均
> `>0.50`；同时 Search arm 相对 Policy-only control 的 paired delta 95% CI 下界必须
> `>0`。否则该首要机制为 **No-Go**，不能因 loss、visit entropy 或单座位改善放大训练。

这条假设检验的是“搜索增强闭环是否值得付出计算成本”，不是在 12 小时内击败 OneStep。
OneStep 对局必须报告为锚，但本门只允许进入之后的三 seed 等额复现；最终成功仍由封存
Test 上的 OneStep 严格优胜判定。

以下任一情况使运行成为 **Invalid**，而不是算法 No-Go：actor 或 search 读取不可见字段；
同一 information state 出现不同 legal set/belief/policy target；chance probability 或
descriptor 漂移；任一训练局未到合法终局；target 混入 BGA value、search leaf value、
OneStep teacher 或旧模型；generation/manifest/hash 不一致；运行时/GPU 所有权、数值或
checkpoint 原子性门失败。

### H-Z1 冻结前仍必须由后续票给出的事实

1. **搜索合同**：public/information key、belief 生成与更新、opponent policy、chance
   expansion、backup、visit target、训练行动 temperature 和最小 no-search control；
2. **表征合同**：actor-visible component/history tokens、合法 action scorer、value
   perspective、模型规模梯、batching 和导出 seam；
3. **共同起点**：BGA 示范分组、policy-only loss/停止点、恢复 held-out、value 的
   完整扩展自博弈 bootstrap；不得读取旧权重或从 BGA 结果训练 value；
4. **预算合同**：一次 search decision、完整局、GPU batch 和 learner update 的实测吞吐，
   据此冻结 simulations/worlds/depth，而不是从 ZeusAI 抄 `1000`；
5. **代际合同**：generation 的 actor snapshot、完整局单位、近窗、target provenance、
   staleness、随机流、checkpoint/resume 和失败后的原子提交；
6. **评测合同**：未读 Development roots、双座位配对、checkpoint 查看时点、CI 算法、
   对起点/control/OneStep 的固定矩阵，以及禁止根据中途结果换根或延时；
7. **覆盖诊断**：五类终局、双方座位、age、action family、legal-count、belief/chance
   scope 与搜索 target entropy；这些不替代强度门，也不授权 curriculum/shaping；
8. **资源隔离**：clean source、pinned image、唯一 GPU owner、CPU/GPU 数值合同和新的
   artifact root；旧 T1 parity failure 只能提醒门禁，不能沿用旧阈值或 artifact。

若接口原型显示 Search arm 在可接受模拟数下无法于 12 小时产生足量完整局，H-Z1 应在
训练前以**不可行**关闭或重画资源边界，不能先降 world support、偷看隐藏状态或删减扩展
来制造吞吐。

## 对后续 Wayfinder 的约束与新暴露的雾区

- [选择完整扩展的观测封闭搜索自博弈范式](https://github.com/titanxxh/7wd/issues/39)
  必须回答 belief 与 chance 两层分离、同 information-state 策略一致和 target provenance；
  “给普通 MCTS 一批 determinizations”不满足本报告边界。
- [选择完整扩展的组件 Transformer policy-value 表征](https://github.com/titanxxh/7wd/issues/40)
  应把 `92M` 仅视为参考上界，并在 dense 4512 head 与 legal-candidate scorer 间留下可原型化
  接口，不预先承诺 ZeusAI 未公开的 action encoding。
- [原型化 Transformer 与观测封闭搜索的最小接口](https://github.com/titanxxh/7wd/issues/42)
  至少要用一个私有选择、一个公开披露、一个多 outcome chance、一个连续同 actor 分支和
  一个 Political terminal 贯通 actor input → batched inference → search target。
- [冻结 ZeusAI 启发的完整扩展训练闭环](https://github.com/titanxxh/7wd/issues/43)
  需要显式决定 value 冷启动和后续 value loss；ZeusAI 论文只明确了最初 35k 局的 value
  训练，不能作为后续自博弈 value 实现说明。
- 在 12 小时规格变得可 ticket 时，应把“罕见终局发现/覆盖哨兵”和“等墙钟 search vs
  policy-only control”写入同一快速有效性票；现在它们仍依赖搜索与吞吐原型，不另行预切票。

## 固定一手来源

- Paolini et al., [Learning to Play 7 Wonders Duel Without Human Supervision](https://arxiv.org/abs/2406.00741)，CoG 2024，DOI `10.1109/CoG60054.2024.10645555`。
- ZeusAI 作者，[官方主页](https://sites.google.com/view/zeus-ai/zeusai-home)；[FAQ](https://sites.google.com/view/zeus-ai/faq)。
- Silver et al., [A general reinforcement learning algorithm that masters chess, shogi, and Go through self-play](https://discovery.ucl.ac.uk/id/eprint/10069050/)，Science 2018。
- Vaswani et al., [Attention Is All You Need](https://arxiv.org/abs/1706.03762)，NeurIPS 2017。
- Cowling et al., [Information Set Monte Carlo Tree Search](https://eprints.whiterose.ac.uk/id/eprint/75048/1/CowlingPowleyWhitehouse2012.pdf)，IEEE TCIAIG 2012。
- Brown et al., [Combining Deep Reinforcement Learning and Search for Imperfect-Information Games (ReBeL)](https://arxiv.org/abs/2007.13544)，NeurIPS 2020。
- Schmid et al., [Student of Games](https://www.science.org/doi/10.1126/sciadv.adg3256)，Science Advances 2023。
- Repos Production，[Pantheon 官方规则](https://cdn.svc.asmodee.net/production-rprod/storage/downloads/games/7wonders-duel-pantheon/en/7dpa-rules-en-1624535175WPszB.pdf)；[Agora 官方规则](https://cdn.svc.asmodee.net/production-rprod/storage/downloads/games/7wonders-duel-agora/en/7dag-rules-en-1624535505VDrdL.pdf)。
