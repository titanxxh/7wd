# 本地 UI 人机对战 PRD

Status: completed

## Problem Statement

现有本地 UI 可以通过 PHP runtime 启动和操作完整的基础游戏、Pantheon 与 Agora 对局，但仍把两个座位都当作人工操作方。玩家无法从已实现的 AI 中选择对手，也无法让 AI 在自己的回合自动决策。现有 AI、PHP 规则状态与浏览器存档分别存在于不同运行时；如果直接拼接，会产生规则复制、隐藏信息泄漏、随机事件漂移、刷新后无法恢复、重复提交或 Decree 支付只完成一半等问题。

玩家需要一个可恢复、可解释且不会静默改变策略的人机模式：新局随机分配座位，浏览器始终保持人类视角，AI 自动完成连续回合；刷新、重试和 worker 故障都不能改变已经确定的动作或损坏对局。

## Solution

在现有本地页面中加入“选择 AI 对手”的新对局流程，首版提供 Uniform、50M PPO、Greedy v1 和 One-step v1，默认选择 Greedy v1。每局随机分配人类座位，并在整个存档生命周期内保持该分配。

PHP snapshot 继续作为唯一权威游戏状态。浏览器用一个带版本的 AI 对局 envelope 原子保存 snapshot、策略身份、人类座位、root seed、AI 决策序号和 canonical action history。现有 C++ evaluation runner 增加常驻 JSONL 决策模式，每次根据 chance tape 与 canonical history 重建 OpenSpiel state，只返回一个确定的 canonical action；PHP 在唯一的动作提交边界再次验证并应用该动作。

AI 回合自动循环并锁定人类输入，页面沿用现有标题栏显示思考、连续回合和失败状态。失败时保留对局，玩家可对同一决策重试或确认新建对局；不允许静默降级到其他策略。

## User Stories

1. 作为本地玩家，我希望新建一局人机对战，从而无需同时操作两个座位。
2. 作为本地玩家，我希望从 Uniform、50M PPO、Greedy v1 和 One-step v1 中选择对手，从而体验仓库中已经实现的不同策略。
3. 作为首次进入该模式的玩家，我希望 Greedy v1 默认被选中，从而可以直接开始一局稳定可用的对战。
4. 作为玩家，我希望 AI 选项只描述真实策略行为而不标注未经验证的难度，从而不会被误导。
5. 作为选择 PPO 的玩家，我希望模型不可用时该选项被禁用并显示具体原因，从而知道如何修复环境。
6. 作为玩家，我希望其他三个内置策略不因 PPO 文件缺失而受影响，从而仍能开始对局。
7. 作为玩家，我希望每局随机分配人类座位，从而避免固定先手带来的偏差。
8. 作为玩家，我希望开局后明确看到抽到的座位及 AI 所在座位，从而理解当前身份。
9. 作为玩家，我希望座位结果随存档保持，从而刷新、重试或连续行动时不会换座。
10. 作为玩家，我希望浏览器始终显示人类座位能看到的信息，从而不会在 AI 回合暴露对手私有信息。
11. 作为玩家，我希望人类回合继续使用现有桌面、标题和操作区，从而不必学习另一套游戏界面。
12. 作为玩家，我希望 AI 回合显示策略名称和当前决策序号，从而知道页面正在正常推进。
13. 作为玩家，我希望 AI 思考时桌面输入被锁定，从而不会提交不属于人类的动作。
14. 作为玩家，我希望 AI 动作自动执行，从而不需要手动点击“下一步”。
15. 作为玩家，我希望 AI 自动完成额外回合和连续选择，从而对局不会停在仍属于 AI 的状态。
16. 作为玩家，我希望 AI 交棒或终局后自动停止决策循环，从而可以立即继续操作或查看结果。
17. 作为玩家，我希望 Decree 5–8 付款时只看到当前规则允许的资源符号，从而不会选择非法支付。
18. 作为玩家，我希望 Decree 建造与支付符号作为一次提交完成，从而不会留下无法恢复的半完成状态。
19. 作为玩家，我希望刷新页面后恢复同一 AI、座位、seed、历史和局面，从而可以继续未完成的对局。
20. 作为玩家，我希望在 AI 正在思考时刷新也能从最后一次已提交状态恢复，从而不会丢失或重复动作。
21. 作为玩家，我希望相同存档、策略、seed 和决策序号总是得到同一动作，从而重试不会重掷结果。
22. 作为玩家，我希望 AI 失败时仍能看到当前桌面和明确错误，从而确认对局没有被清空。
23. 作为玩家，我希望可以“重试同一决策”，从而在 worker 临时故障后继续原局。
24. 作为玩家，我希望重试不推进 revision、历史或决策序号，从而不会跳过或复制动作。
25. 作为玩家，我希望 AI 失败时不会自动改用 Uniform，从而实际对手始终是我选择的策略。
26. 作为玩家，我希望新建对局前必须确认，从而不会误删当前可恢复对局。
27. 作为玩家，我希望在新对局完成策略验证和初始化前保留旧局，从而启动失败时仍可返回。
28. 作为遇到损坏或不兼容存档的玩家，我希望原始数据保持不变并看到明确提示，从而可以自行决定是否新建。
29. 作为使用旧本地模式的玩家，我希望旧 snapshot 不被错误迁移成人机存档，从而不会得到缺少策略和历史的伪恢复状态。
30. 作为玩家，我希望人机模式支持基础游戏、Pantheon 和 Agora 的完整组合，从而功能范围与项目支持规则一致。
31. 作为玩家，我希望所有胜利方式和正常终局都能正确呈现，从而可以完整打完一局。
32. 作为开发者，我希望 PHP snapshot 是唯一权威状态，从而不需要同步两份可变规则状态。
33. 作为开发者，我希望 chance tape 和 canonical action history 能完整重建 AI 状态，从而 worker 重启后无需服务端存档。
34. 作为开发者，我希望 worker 不接收 PHP snapshot，从而策略只能基于其座位允许的信息决策。
35. 作为开发者，我希望每次 AI 动作都在 PHP 动作边界再次验证，从而 C++ 与 PHP 规则不一致时不会污染存档。
36. 作为开发者，我希望 registry 版本、hash、actor 和 replay cursor 不匹配时请求失败，从而合同漂移能够立即暴露。
37. 作为开发者，我希望 AI worker 启动时加载一次策略并处理多条请求，从而避免每步重复加载模型。
38. 作为开发者，我希望服务端只缓存可重启的 worker 而不保存游戏 session，从而浏览器存档仍可独立恢复。
39. 作为开发者，我希望 worker 退出、超时或返回非法 JSON 时得到统一的结构化错误，从而 UI 可以安全暂停并重试。
40. 作为开发者，我希望过期标签页和迟到响应无法覆盖较新的 revision，从而并发浏览器不会回滚对局。
41. 作为开发者，我希望生产决策链只依赖现有 Node、PHP 和 C++ 组件，从而不需要在本地 UI 运行 Python 服务。
42. 作为维护者，我希望最终证据包含双座位、四策略、隐藏信息、故障恢复和性能结果，从而能够审查功能是否真正完成。
43. 作为键盘或辅助技术用户，我希望思考、失败和支付状态可被播报，且焦点不会进入锁定桌面，从而人机流程可访问。
44. 作为本地开发者，我希望明确完整 snapshot 可在开发者工具中查看，从而不会把首版本地模式误认为具备反作弊能力。

## Implementation Decisions

- 规则范围固定为基础游戏加 Pantheon 和 Agora，不提供规则组合开关。
- AI 目录固定为 `uniform`、`ppo-50m`、`greedy:v1` 和 `one_step:v1`；默认选择 `greedy:v1`，界面不声明难度等级。
- 50M PPO 的策略合同固定为 policy ID `1113273750196487997` 和 SHA256 `8b0103133257cd30774f1bd6cd6202018067aa2c892d83d56624a7a3d058f809`。文件缺失、无法加载或 hash 不匹配时禁用 PPO，不影响内置策略。
- 人类座位在新对局成功初始化时随机生成一次，AI 座位始终由另一座位推导。存档、刷新、重试和后续 revision 都不得重新抽签。
- PHP snapshot 是唯一权威游戏状态和浏览器渲染来源。semantic chance tape 保留在 snapshot 内，canonical action history 只记录已提交的玩家决策。
- OpenSpiel state 始终由初始状态、chance tape 与 canonical history 临时重建。worker 可以常驻加载策略，但不得把游戏状态缓存成第二份真相。
- 决策请求必须包含 request ID、action/chance registry 合同、root seed、AI 座位、该座位的 decision index、chance tape 与 canonical history；不得包含 PHP snapshot。
- worker 成功时只返回一个 action ID、canonical action、策略元数据和 replay 计数。返回动作必须属于重建状态的 legal set，并由 PHP 在提交前再次验证。
- 决策必须由 root seed、策略身份、AI 座位和 decision index 确定。相同基线的重试除 request ID 外保持字节等价输入，不得重新采样。
- worker 使用现有 evaluation runner 的 JSONL serve 模式并在进程启动时加载一次策略。内置 bot 和 TorchScript 继续复用现有实现，不复制策略逻辑。
- 本地服务提供单一 AI action 端点，按精确策略合同惰性启动并复用 worker。单请求超时固定为 5 秒，服务端不持久化 session、snapshot 或幂等记录。
- 结构化策略错误保留为 `policy_failed`；进程退出、超时或非法 JSON 统一为 `worker_failed`。合同错误区分 `policy_unavailable`、`invalid_request`、`replay_mismatch` 和 `not_ai_turn`，不存在随机 fallback。
- 浏览器只使用 `sevenwondersduel.localAiSession.v1` 保存一个完整 envelope。它包含 schema/version、session ID、单调 revision、registry 合同、策略合同、人类座位、root seed、下一 AI decision index、canonical history 与 snapshot。
- `policyId` 以十进制字符串持久化，避免 JavaScript 安全整数截断；root seed 限制为 `1..2147483646`。AI 座位、终局、当前 actor、thinking、error 和 pending 状态均由已保存字段或当前请求推导，不重复持久化。
- 旧的 raw snapshot key 保留但忽略，不做不完整迁移。损坏、字段非法或合同不匹配的 envelope 不被覆盖，只允许用户显式新建对局。
- PHP runtime 的动作提交边界是人类与 AI 共用的唯一 mutation seam。只有 PHP 成功后，浏览器才构造下一完整 revision、重新检查 session ID/revision，并用一次存储写入替换 envelope。
- 存储成功后才分发 notifications 和重建 UI。写入失败、基线已变化、迟到或重复响应都不得更新内存、界面或存档。
- 普通成功的 AI 决策追加一个 canonical action 并推进一次 AI decision index。Decree 5–8 的建造与 `choose_payment_symbol` 在 PHP 中作为一个原子事务提交，一个 revision 追加两个 canonical actions，并推进两次 AI decision index。
- 浏览器视图始终固定为 `humanSeat + 1`，包括 AI 回合；不得为了复用现有流程切换到 active player 的私有视图。
- 新对局采用阻塞式选择对话框，复用现有标题栏、general actions、player boards 和桌面区域。启动前验证策略、生成 root seed、随机座位并完成 chance record bootstrap，全部成功后才写入 revision 0。
- AI 回合在标题栏显示策略和 decision index，桌面设置 busy 并锁定输入。每次成功提交后重新从 snapshot 推导 actor；只要仍是 AI 就继续，无固定连续步数上限。
- AI 失败时保留桌面并显示不可忽略的暂停面板，提供“重试同一决策”和带确认的新对局入口。刷新不恢复临时 thinking、error 或付款选择，而是从最后一个已提交 revision 推导后续动作。
- 完整 snapshot 保存在本地浏览器是首版接受的开发模式边界。UI 和 worker 输入必须维持人类信息视角，但不承诺抵御查看 localStorage 的本地用户。
- 生产决策链只使用 Node、PHP 和 C++ runner；Python 只用于生成、测试、差分和验收。
- 性能合同为：四种常驻策略在固定晚局全量 replay 加决策的 100 次样本中 P95 不超过 100 ms；PPO 新进程冷启动加首步不超过 1 秒；单 worker 峰值 RSS 低于 4 GiB。

## Testing Decisions

- 测试以外部行为为准：从存档与公开输入发起动作，断言响应、下一存档、可见 UI 和终局结果；不把私有 helper 调用顺序或 DOM 内部结构当作合同。
- 最高主测试缝是“真实 PHP runtime 加真实 C++ worker”的完整对局驱动器。四种 AI 分别以 AI seat 0 和 AI seat 1 跑到终局，共 8 局；每局不超过 240 个 canonical actions，非法动作、legal-set mismatch、replay mismatch、未处理错误和人类座位漂移必须均为零。
- worker 协议测试覆盖三个内置策略、TorchScript、相同输入的确定性、错误座位、registry/tape/history 漂移、策略加载失败和结构化错误。既有 C++ evaluation protocol 固定向量测试作为随机合同的先例。
- PHP 集成测试覆盖 canonical action 的合法提交、非法动作原子性、两种玩家视角和 Decree 建造加付款的一次事务。既有 local runtime 与 PHP private-isolation 测试作为提交边界和视角隔离的先例。
- 浏览器新增完整对局只覆盖 Greedy 的两个人类座位，并保留既有全扩展 browser flow；不构造四策略乘双方座位乘全部异常的浏览器笛卡尔积。
- session 测试使用固定随机源分别覆盖 human seat 0/1，并覆盖 revision 原子写入、刷新恢复、AI 连续回合、终局、存储失败、重复响应、迟到响应和多标签页冲突。
- Decree 测试必须证明付款前 snapshot/history/revision 不变，UI 只呈现 PHP legal symbol 子集，成功后一个 revision 同时追加 construction 与 payment 两个 canonical actions。
- worker 故障测试使用可控子进程覆盖 exit、5 秒超时、非法 JSON 和结构化 policy error；Retry 必须启动新 worker，并保持旧 snapshot、revision、history、seed 与 decision index 不变。
- 隐藏信息测试保留 PHP 双视角私有数据隔离，并断言 worker payload 不含 snapshot。Age III building、private conspiracy、Pantheon private selection 和 Agora senate 四组成对反事实世界，在相同 AI information state、legal set、seed 与 decision index 下，四种策略都必须返回相同动作。
- PPO 使用两级门禁：可移植测试覆盖 TorchScript 协议与 PPO 不可用 UI；本机最终验收必须验证固定 ID/SHA，并让真实 50M PPO 在双方座位各完成一局，缺失时失败而不是 skip。
- 性能测试只在其他 CPU 重任务空闲时串行运行。四种策略各执行 100 个固定晚局请求；PPO 冷启动使用三个 fresh process；报告 P50、P95、max 和 peak RSS。
- 完整回归继续保留 W01–W16、10 个 cross-wonder 合同、五类终局、全扩展流程、生成物检查、C++ 全套测试、Python AI 测试与 512 局双座位 PHP/C++ 差分。
- 最终验收报告记录实现 commit、环境、精确命令、registry/policy 合同、8 局结果与 canonical hashes、Greedy 双座位 Chromium 结果、性能分位数和峰值 RSS。报告只能引用本次 fresh 运行结果。

## Out of Scope

- 训练新 AI、PPO 微调、Deep CFR、ISMCTS 或策略强度改进。
- BGA 线上服务、联网多人模式或替换现有浏览器游戏界面。
- 对局中切换 AI；更换 AI 必须新建对局。
- 人类手动选座、固定先后手设置或座位平衡统计。
- 面向玩家的难度等级、胜率保证或 AI 强度验收门槛。
- 服务端持久化 session、跨设备同步或多标签页协同编辑。
- 本地反作弊或隐藏 localStorage 中的完整 snapshot。
- history checkpoint、持久化 C++ state 或服务端游戏状态缓存。
- 复制、打包或提交 PPO 权重。

## Further Notes

- 实现基线固定为 commit `4828985d4b0826837525f3fdaffe47eaac29e20c`，工作分支为 `feat/local-ui-ai-opponent`，位于 `.worktree/local-ui-ai-opponent`。
- 受测实现 commit 为 `7734e0e4aa2e87485637bf9ca34189d944b8b1ec`。
- 50M PPO 默认文件为 `artifacts/ppo/4a-main/checkpoints/update-002017/policy.ts`，允许通过 `PPO_POLICY_PATH` 覆盖；runner 允许通过 `DUEL_AI_RUNNER` 覆盖。
- 默认 PPO 文件已在 2026-07-22 重新核对，SHA256 与本 PRD 的策略合同一致；权重继续留在 ignored artifacts 中。
- 实现按四个可审查检查点推进：worker；session/server；A 方案 UI；完整验收与报告。每段完成后停止并验证，再进入下一段。
- 最终验收报告目标为 `docs/reports/ai-training/2026-07-22-local-ui-ai-opponent-validation.md`。
- 本 PRD 保存在本地仓库，未创建外部 issue。
