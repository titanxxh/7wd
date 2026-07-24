# AI Training

This context defines the policy-training and evaluation boundaries for the complete Duel + Pantheon + Agora ruleset.

## Language

**完整游戏策略**:
能够从正式初始状态覆盖完整基础游戏、Pantheon 与 Agora，走到任一合法终局，并满足完整游戏观测封闭的可评测策略；只有这类策略可以申请进入阶段五。
_Avoid_: 完整规则策略、全局策略、条件完整游戏候选

**完整游戏观测封闭**:
任意两个行动玩家及 `InformationStateString` 相同的可达裁判决策状态，必须产生相同合法动作、规范 belief 分布和策略输出；它证明不依赖裁判隐藏状态，不表示枚举全部兼容历史或得到精确后验。
_Avoid_: 全局信息集枚举、精确 belief、条件夹具封闭

**行动玩家规范输入**:
在不改变信息集内容、合法动作或公开相对关系的前提下，将策略输入中的行动玩家表示为 self、另一方表示为 opponent 的等价视图；它只消除绝对玩家编号，不交换真实游戏状态或评测座位。
_Avoid_: 玩家换座、schema 迁移、座位路由、隐藏状态规范化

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

**迁移快照示范语料**:
逐局原始来源文件已不可恢复、且不再从 BGA 重新抓取，但 consolidated 双视角回放已作为不可变迁移快照冻结，并通过内部完整性与完整游戏轨迹重建后获准只作专家动作 policy 监督与正则的示范语料；它不具有逐局原始来源证明，不能提供 value 标签，也不能承担模型选择或强度验收。
_Avoid_: 原始 provenance 完整语料、依赖重新抓取证明的语料、回放结果 value 目标、未经验证的迁移 replay、正式评测集

**示范 Policy 锚**:
在示范 warm-start 结束后仍持续混入策略学习、只以专家合法动作约束 policy 的迁移快照示范样本；它用于限制自博弈策略遗忘，不提供 value、belief 或完整游戏强度证据。
_Avoid_: replay value、训练教师、示范强度集、一次性 BC 数据

**自博弈搜索轨迹**:
同一冻结策略 generation 的每个决策都完成冻结搜索合同、且最终到达合法终局后形成的训练单位，其中根搜索 visit 分布提供 policy 目标，终局真实回报提供各决策行动玩家视角的 value 目标；任一中途失败、未完成或跨 generation 对局都不构成训练轨迹。
_Avoid_: 单步搜索样本、未完成 episode、混合版本对局、search value 标签

**训练混合合同**:
唯一标识某个 checkpoint 所消费的示范划分与采样规则、自博弈 generation 窗口与权重、训练目标来源及相关规则和策略合同哈希的不可变数据合同；缺少其精确 manifest 的 checkpoint 不可复现。
_Avoid_: 可变 replay buffer 配置、仅记录数据目录、checkpoint 附注

**共同起点 `g0`**:
新 Transformer 依次完成冻结示范的 policy-only warm-start 和完整扩展 prior-only 合法完整局 value bootstrap 后一次封存的 checkpoint；搜索臂与机制对照臂只能从同一字节和同一运行合同分叉，不包含 BGA value、OneStep teacher、旧权重或搜索 target。
_Avoid_: policy-only 起点、搜索臂 parent、旧模型 warm-start、PPO resume

**机制归因双臂**:
从同一 `g0` 出发、除搜索及其根 visit policy target 外保持模型、数据、优化、终局 value、随机流、checkpoint 与评测日程相同的等墙钟搜索臂和 prior-only 对照臂；它只回答搜索机制是否带来净收益。
_Avoid_: 搜索单臂、只与起点比较、等局数对照、OneStep 对照训练臂

**Soft Prior 对照目标**:
prior-only 对照臂在生成决策时由冻结 source bundle 输出的完整合法动作概率分布；它作为原策略自蒸馏 target，用于隔离搜索 visit target 的净作用，不是采样动作 one-hot 或外部教师标签。
_Avoid_: 行为动作标签、OneStep target、搜索对照 target、policy-gradient return

**密封同步 generation**:
一批只由同一冻结 generation bundle 生成合法完整局、并在轨迹与 manifest 原子封存后才允许 learner 消费的数据代；下一 bundle 只能在前一代数据、checkpoint 与 manifest 全部持久化后发布。
_Avoid_: 盘中换权重、跨代对局、持续异步 actor、bounded-staleness generation

**均衡近代窗口**:
只包含固定数量最近密封代、先均匀选择 generation 再在代内均匀选择决策的自博弈训练集合；退出活跃窗口只停止训练消费，不删除历史证据。
_Avoid_: 无界 replay、按总行数混采、prioritized replay、删除旧代

**原子训练恢复边界**:
可在合同不变时恢复的最小已校验单位，只包括原子封存的完整游戏、generation manifest 和 learner checkpoint；临时前缀、未完成局或哈希不一致状态不属于可恢复训练证据。
_Avoid_: 部分轨迹续训、跨合同 resume、人工选择 checkpoint、损坏数据补用

**域分离训练随机流**:
从同一训练 seed 按阶段、代、游戏、决策、simulation 和用途派生的独立确定性随机域；环境 chance 可在机制双臂间配对，而搜索、belief、动作与 learner 的随机消耗不能移动彼此的流。
_Avoid_: 全局 RNG、worker 顺序 RNG、搜索消费环境随机数、跨臂共用可变状态

**无额外根噪声训练策略**:
以冻结策略或搜索产生的完整合法动作分布本身作为训练行动的随机策略，不再叠加 root noise 或 uniform exploration；评测使用同一分布的确定性 argmax。
_Avoid_: Dirichlet root noise、epsilon exploration、Age 退火、训练时 argmax

**不可重分析顺序晋升**:
每代密封的 policy/value target 永久保持其 source generation 语义，下一 checkpoint 通过合同完整性门后顺序成为新 source；代际之间没有 parent arena、EMA、回选或新网络 reanalysis。
_Avoid_: best generation、arena promotion、target refresh、checkpoint rollback、EMA actor

**等墙钟工作包**:
在正式机制双臂运行前按独立吞吐证据冻结、由整数完整局和 learner update 组成的每臂工作量，使 Search 与 Control 消耗相同 active wall-clock 预算但允许样本量不同。
_Avoid_: 等局数冒充等预算、到点截断、空转补时、运行中调整工作量

**Teacher/吞吐数值资格状态机**:
只让 fresh、idle-host、资源独占且与 exact 数值输入绑定的完整流水线证据依次经过 `UNMEASURED → MEASURED → ELIGIBLE → READY → FROZEN`；证据缺失或 loaded/example 测量保持 `BLOCKED`，合同明确失败为 `INVALID`，完整有效执行后 teacher 或吞吐门失败才是 `NO-GO`。任何数值输入变化都使旧证据重新成为 `MISSING`。
_Avoid_: loaded benchmark、示例数值冻结、缺失即失败、Invalid 算作 No-Go、改参数复用旧吞吐

**分阶段数值冻结合同**:
把模型、优化器、value 适配、搜索校准、teacher、代规模、吞吐、资源和恢复选择组织成有向阶段图；每一阶段只读取预注册 Development 域并原子封存证据，上游 identity 或选值变化会使全部依赖后继重新成为 `MISSING`，不能跨 `g0`、runtime 或 search profile 拼接结果。
_Avoid_: 一次性大 sweep、跨阶段借结果、改上游只补测下游、把选择规则已冻结写成数值已测得

**额外 PUCT simulation 预算**:
每个未被 tactical proof 排除的合法根动作先获得一次 mandatory coverage rollout，再执行冻结的 `64/128/256` discretionary simulations；proof-excluded 合法动作仍保留零 visit entry，训练 target 以 mandatory coverage 和 discretionary visits 的总和归一化。
_Avoid_: 把 `64/128/256` 当总 visit 数、从预算中扣 mandatory coverage、删除 proof-excluded 合法项、按总预算而非总 visits 归一化

**独占维护窗口**:
为正式 Search/Control pair 预留约 25 小时的连续维护时段，每个 12 小时 arm 顺序执行并在开始前重新通过 idle/exclusive admission；除唯一预注册 resume 外不得中断，结束后还必须按 sealed snapshot 恢复服务并通过健康门。
_Avoid_: 两臂交错、临时停他人服务、跳过二次准入、训练结束但不恢复原服务

**示范划分组**:
同一无序玩家对阵的全部来源对局，以及每局的所有视角、兼容隐藏世界和派生决策样本；训练集与 held-out 集只能按该单位整体划分。
_Avoid_: 单桌随机划分、单视角划分、决策行随机划分

**已消费监督 held-out**:
已经参与行为克隆选模或 go/no-go 且结果已被读取的固定示范划分组；它只能保留为历史证据，训练方案据此修改后不能再次承担候选验收。
_Avoid_: 可复用 held-out、二次 held-out、调参集

**示范遗忘监测集**:
在路线训练前按示范划分组从同一 policy-only canonical corpus 一次冻结、且与示范训练分区零组泄漏的独立集合；它只在全部训练合同冻结后的预注册快照报告专家 policy 遗忘，永远不更新权重、不选模型、不调参，也不参与 Go/No-Go、搜索目标或完整游戏强度结论。
_Avoid_: 恢复监督 held-out、重置 held-out、验证集、示范强度集、可调监测集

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

**快速有效性试验**:
在短时冻结资源预算内验证训练链是否产生可重复的完整游戏强度上升趋势，用来决定是否放大训练；它不是最终候选验收，也不能用监督拟合指标代替对局强度证据。
_Avoid_: 完整训练、最终验收、loss 下降即有效

**跨 seed 复现门禁**:
在完全相同的冻结运行时、数据、模型、搜索、训练和评测合同下，只改变训练随机种子与自博弈轨迹，要求三个有效运行中至少两个独立满足快速有效性试验 Go，且剩余运行对起点与 OneStep 均不退化，才允许进入放大训练；结果以训练 seed 为独立单位报告，不把不同 seed 的 root 合并成虚假的大样本置信区间。基础设施故障属于 Invalid，修复后以原 seed 从头重跑，不计作 No-Go。
_Avoid_: 单 seed 偶然成功、跨 seed root 池化、把 Invalid 算作 No-Go、改变合同后仍称复现

**合格 seed 等额放大**:
只把独立通过快速有效性试验 Go 的训练 seed 从原 t11 checkpoint 继续到同一冻结 generation 上限，所有合格 seed 获得相同自博弈局数和 learner update 数；不按快速结果挑选单一赢家，也不向领先 seed 追加预算。当前上限为总计 96 generations、24,576 局自博弈和 6,144 次自博弈 learner update，generation 数是硬预算，墙钟时间只用于排期。
_Avoid_: 最佳 seed 追投、不同 seed 不等预算、按墙钟截断 generation、续训未 Go seed

**同代完整局放大**:
放大训练中的每局都从基础游戏加 Pantheon 和 Agora 的标准完整初始状态开始，双方固定使用同一 generation bundle；本轮不加入历史 checkpoint、OneStep 或弱 bot 对手，不按时代、奇迹、卡牌、胜利类型或中间状态组织 curriculum。跨代稳定性只由冻结的示范 Policy 锚和最近四代训练缓冲承担；若路线平台或退化，league/curriculum 必须作为新合同重新验证，不能在本轮中途启用。
_Avoid_: 历史对手 league、规则子集课程、中间局面课程、同局混用 generation、平台后临时改分布

**冻结训练搜索预算**:
新路线只在预注册 Development 设计域和 fresh idle-host 完整流水线证据上完整测量额外 `64/128/256` PUCT 小梯；它们位于每个 retained legal root action 的 mandatory coverage 之后。机械选择同时通过 teacher-improvement、预算非退化与吞吐门的最小 discretionary simulation 档；其余 search 数值与该档一起进入唯一 numerical manifest，冻结后从快速有效性试验到任何后继等额放大都不得按 loss、趋势评测或训练 seed 调整。发布推理预算属于独立合同，不由训练预算自动决定。
_Avoid_: 把小梯当总 visit 数、搜索预算 curriculum、自适应 simulation、按 seed 追投、把发布预算等同训练预算

**终点 checkpoint 候选**:
只有完成合格 seed 等额放大的 generation 96 checkpoint 才能进入最终选模；generation 22 至 95 的 checkpoint 只承担恢复、诊断和趋势报告，不得因中途峰值或后续 Validation 结果改列为候选。所有终点冻结后只选一个候选；若其 Validation 失败，不得回退到第二名或更早 checkpoint。
_Avoid_: 中途峰值选模、提前停止、Validation 后补位、不同训练预算候选

**发布搜索合同**:
把冻结网络 artifact 与唯一的 CPU 推理搜索 profile 共同绑定为可评测、可交付的完整策略。当前 `release-search-v1` 使用 16 个隐藏世界、256 次 PUCT simulation、最大选择深度 8、`c_puct=1.5`、每个合法根动作 256 次 tactical proof transition、本地 TorchScript 引导和确定性 argmax；若它不满足发布性能门槛，本轮 No-Go，不得降预算或回退策略。
_Avoid_: 多档发布预算选优、运行时预算开关、性能失败后降档、网络 artifact 单独作为候选

**终点 Selection**:
在所有 generation 96 终点及其发布搜索合同冻结后，使用一次性根域 `[60000,60511]` 与 OneStep 进行 512-root 双座位对战。候选必须达到 paired score 至少 0.55、paired 95% CI 下界严格大于 0.50、两个座位 point estimate 均严格大于 0.50 且无运行异常；多个合格者依次按 CI 下界、最弱座位、paired mean 和较小训练 seed 机械选出唯一候选。该根域打开后永久成为选模历史。
_Avoid_: 查看单局后选模、重复使用 Selection、人工改排序、无人合格仍打开 Validation

**唯一候选 fresh Validation**:
终点 Selection 选出唯一完整策略后，使用此前未读的 `[60512,61535]` 进行 1024-root 双座位验收，完整对手矩阵为 OneStep、同 seed t11、Greedy 和 Uniform。两个全新输出目录必须在不改变策略的情况下完成相同协议，逐局 canonical result hash 完全一致；OneStep 和 t11 还需达到 paired score 至少 0.55，四个对手均要求 paired 95% CI 下界严格大于 0.50 且两个座位 point estimate 均严格大于 0.50。失败后不得换候选或修改策略。
_Avoid_: Validation 选模、首轮后调参、失败后补位、只比较总分、复用旧 Validation

**Test epoch v1 发布判定**:
在终点 Selection 前以只追加协议冻结 `[40000,48191]`，唯一候选对 OneStep、同 seed t11、Greedy 和 Uniform 各执行 8192-root 双座位对战，并从全新目录确定性复跑；两次完整矩阵结束前不得查看中间结果。OneStep 必须满足严格优胜定义，t11 与 Greedy 的 paired 95% CI 下界和两个座位 point estimate 均严格大于 0.50，Uniform 的 paired CI 下界严格大于 0.70 且两个座位各自 CI 下界严格大于 0.65。打开后该 epoch 无论成败永久转为历史。
_Avoid_: Test 调参、提前查看、早停、失败后复用 Test、只跑有利对手

**神经搜索候选绑定**:
以 `neural_search_deterministic` 类型把 generation 96 模型字节、TorchScript artifact、`FrozenPolicyBundle`、发布搜索合同、C++ runner binary、引擎与全部 schema/contract、训练数据和运行 manifest、Selection/正确性/性能/Validation 证据以及预注册 Test 协议共同绑定为唯一候选；`policy_id` 由完整 bundle hash 的前 16 个十六进制字符按无符号 64 位大端解析。绑定后任一组成变化都需要新的候选和未打开 Test epoch。
_Avoid_: 只绑定 checkpoint、覆盖登记记录、评测后换 runner、旧 PPO kind、纯内建策略 kind

**统一神经搜索 runner**:
现有 `duel_evaluation_runner` 通过与旧 `--policy` 互斥的 `--policy-bundle PATH` 加载 canonical manifest 和 TorchScript artifact，在输出 ready 前验证全部 hash、shape、schema 与发布搜索合同；同一 binary 和 JSON-lines 协议同时承担评测、benchmark、SSH demo 与浏览器 UI。每局固定一个 bundle，本地发布不依赖 Python、CUDA、RPC 或网络服务，任何加载、logit、mask 或搜索错误都显式失败且不得回退 OneStep。
_Avoid_: 第二套推理服务、热替换模型、Python sidecar、远程 GPU 服务、静默 fallback

**神经搜索 CPU 性能门禁**:
唯一候选在空闲 DGX Spark 上以 Torch intra-op/inter-op `1/1` 和 16 个固定 C++ 搜索 worker，对冻结的 125-state 完整扩展语料执行五个全新进程的历史重建加决策 benchmark；每轮 P95 不高于 500 ms、任一请求低于 5 s、peak RSS 低于 4 GiB且动作与 trace hash 一致。另以三个全新进程验证启动、bundle 校验、模型加载和首次完整请求均不高于 1 s；失败不得降搜索预算或换模型。
_Avoid_: loaded benchmark、自动线程数、只测网络 forward、平均延迟代替 P95、性能失败后降档

**Selection 前完整正确性门禁**:
统一神经搜索 runner 与发布 bundle 格式冻结后、任何终点 Selection root 打开前执行的一次性昂贵验收：10,000-case eager/TorchScript/C++ parity、information-set closure 双跑、双方视角与 41 类动作、W01–W16、10 个 cross-wonder contracts、五类终局、全扩展流程、PHP/C++ 差分、非法动作原子性、100,000 局 stress、generator/Python/local/browser smoke、全部 enabled Clang 17 CTest 和 `pyspiel` 加载均须通过。之后改变模型导出、搜索、规则、runner 或 contract 会使证据失效。
_Avoid_: 单个绿灯替代全门禁、Selection 后修 runner、loaded benchmark 并行、跳过扩展覆盖、系统 Python PPO

**神经搜索 UI 发布项**:
只有 candidate binding 对应的 Test 全部 Go 后，`neural-search:champion-v1` 才能在本地 UI 标记为已发布并成为新对局默认 AI；OneStep、Greedy、Uniform 和旧 PPO 保留作比较。保存对局固定 exact policy ID/hash，缺少原 bundle 时显式阻止恢复；重试只能以同一 bundle、历史和 decision index 执行。发布前必须用真实 C++ worker 完成双方座位完整对局以及 refresh、recovery、失败重试、迟到响应、原子 revision、支付与全扩展 browser/server 门禁。
_Avoid_: Test 前标记发布、存档自动升级、失败后换 AI、只测 mock worker、浏览器接触隐藏状态

**不可变神经搜索发布包**:
以 bundle hash 命名的只读目录完整保存 runner、bundle、canonical release manifest、文件校验和、candidate binding、全部验收报告和本地复现命令；Test Go 且 UI 门禁通过后才原子激活。回滚显式停用该 bundle 并把新对局默认策略切回 OneStep，既不删除证据也不替进行中对局换策略；仅展示层修复可在重跑 UI 门禁后复用候选，任何请求语义、规则、模型、搜索、bundle、runner 或 contract 变化都需要新候选和新 Test epoch。
_Avoid_: 覆盖发布目录、静默 fallback、删除失败证据、策略变化复用 Test、未验收即激活

**封存评测链**:
从多 seed 复现、等额放大、终点冻结、完整正确性门禁、Test 协议预注册、终点 Selection、唯一候选性能/UI 门禁、fresh Validation、candidate binding 到 Test 和发布的单向顺序；每步先生成不可变证据并停在 review checkpoint，No-Go 立即停止，Invalid 只按原合同重跑当前步，后续根域不得提前读取。
_Avoid_: 跳级验收、失败补位、提前打开根域、中途换合同、未封存报告继续

**神经网络引导信息集搜索策略**:
只依赖行动玩家可见信息，以神经网络提供先验或局面估值，并在每次行动时执行固定资源预算、可复现的信息集搜索的完整游戏策略；训练搜索可以使用更大预算，但不改变发布策略的冻结推理合同。
_Avoid_: 纯网络单步策略、裁判隐藏状态搜索、无限预算搜索
