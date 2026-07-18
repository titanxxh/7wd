# GreedyBot 与 OneStepBot Implementation Plan

**Goal:** 在完整 Duel + Pantheon + Agora 规则环境中实现不读取正式未来随机流
的原生 C++ `GreedyBot` 与 `OneStepBot`，并用固定双座位 Validation 矩阵
比较 uniform、两种 Bot 和阶段 4A PPO Candidate。

**Architecture:** `DuelBeliefSampler` 从已验证的可达状态生成最多 16 个
条件化确定化世界；`DuelHeuristic` 输出模块化分值；两个 OpenSpiel Bot
复用真实 `DuelState` 执行完整控制期。现有 C++ runner 是唯一对局调度器，
Python 只负责策略描述、分批调用和统计汇总。

**Toolchain:** C++20、Clang 17、OpenSpiel `Bot`、Abseil、
nlohmann/json、CMake/CTest、Python 3.11 `unittest`、LibTorch。

## Global Constraints

- 只在当前主 worktree 实施。
- Pantheon 与 Agora 始终启用。
- 所有随机场景使用固定 seed；belief、planning chance、正式 chance 和
  policy sampling 使用独立流。
- Bot 不得读取正式 root seed、未来 chance schedule 或 Test roots。
- belief 是 `conditional-root-v1` 边界内的确定化，不声称全局信息集闭包或
  精确后验。
- 不修改阶段 4A PPO 权重、information-state schema 或 generated registry。
- 规则错误必须在规则层修复并增加回归测试，不能在启发式中绕过。
- 只在用户明确授权后提交。

## Task 1: 锁定确定性协议

**Files:** `cpp/evaluation/protocol.h`,
`cpp/tests/duel_evaluation_protocol_test.cc`

- [x] 增加并锁定 `StableBytesHash`、`BeliefWord` 和
  `PlanningChanceWord` 固定向量。
- [x] 四类随机 split ID 相互隔离。
- [x] 锁定 Greedy/OneStep policy hash：
  `a35b785804e78525` / `770259415840d80e`。
- [x] 聚焦协议测试通过。

## Task 2: 实现条件化 belief

**Files:** `cpp/bots/duel_belief.h/.cc`,
`cpp/game/seven_wonders_duel.h/.cc`,
`cpp/tests/duel_belief_test.cc`, `CMakeLists.txt`

- [x] `KnowledgeHash` 复用 canonical information state。
- [x] 固定 viewer 已知状态，并按材料结构组置换 viewer 未知 placement。
- [x] 排列数 `<=16` 时完整枚举，否则确定性选择 16 个不重复世界。
- [x] 合成对手可见历史，检查 information tensor、合法动作和 invariant。
- [x] `WorldId` 对完整合成状态序列化使用 v3 域，公开状态变化会改变
  belief hash。
- [x] 2、16、`>16` 三类基数与重复性测试通过。
- [x] 四类 conditioned fixture 的五条隐藏轴反事实等价测试通过。
- [x] roots `30000..30015` 完整固定轨迹 belief 测试通过。

证明边界：这些测试固定指定隐藏轴之外的裁判状态；它们不证明从纯信息状态
枚举全局所有兼容历史。

## Task 3: 实现模块化启发式

**Files:** `cpp/bots/duel_heuristic.h/.cc`,
`cpp/tests/duel_bot_test.cc`

- [x] 实现 12 个 `EvaluationBreakdown` 字段和有限性检查。
- [x] 评分复用规则层生产、支付、可选建筑、科学、议院和计分函数。
- [x] 固定 `TacticalRank` 优先级，普通评分不能覆盖即时胜负。
- [x] 交换玩家视角时所有字段反号，draw 保持对称。
- [x] 军事非线性、Minerva、科学对子、Pantheon 成本、奇迹价值和牌阵质量
  聚焦测试通过。

## Task 4: 实现 GreedyBot 控制期

**Files:** `cpp/bots/duel_bots.h/.cc`,
`cpp/tests/duel_bot_test.cc`, `CMakeLists.txt`

- [x] 根节点评估全部合法动作和最多 16 个 belief 世界。
- [x] chance 使用独立 planning stream。
- [x] 支付、私有选择、进度标记、阴谋、神祇、议院操作和额外回合结算到
  首次交权或终局。
- [x] 后续自由选择使用单 canonical world 的节点 Greedy 续步，避免控制期
  内指数展开。
- [x] 即时胜利、阻断、允许失败、同分最小 Action ID 和非法节点测试通过。
- [x] `StepVerbose()` 输出 policy、knowledge、belief、rank 和 breakdown。

保证边界：TacticalRank 的“全部世界”指当前最多 16 个条件化样本，不扩展为
未枚举全局历史的保证。

## Task 5: 实现有界 OneStepBot

**Files:** `cpp/bots/duel_bots.h/.cc`,
`cpp/tests/duel_bot_test.cc`

- [x] 根节点枚举全部合法动作和最多 16 个世界。
- [x] 对手状态按其自己的 `KnowledgeHash` 分组。
- [x] 每个唯一对手信息状态使用 1-world Greedy、关闭二阶威胁，并结算完整
  对手控制期。
- [x] verbose 明确记录 response policy、world 数和二阶威胁开关。
- [x] 真实 reachable trap 中 OneStep 与 Greedy 分歧，完整 Greedy 对手回应后
  OneStep 选择的价值更高。
- [x] 精确嵌套 16-world Greedy 方案已用固定 16-root 试验否决：强度和
  `100 ms` 门槛均更差。

## Task 6: 锁定规则与动作覆盖

**Files:** `cpp/tests/duel_bot_test.cc` 及既有规则测试

- [x] 41/41 generated action family 进入 Greedy/OneStep policy sweep。
- [x] 16/16 奇迹具有合法建造定位点并返回有限、合法 policy 结果。
- [x] 4/4 结构可达内部支付动作：coin、clay、glass、papyrus。
- [x] 静态证明 wood/stone 内部支付动作在当前材料/费用结构下不可达。
- [x] 两个座位的军事、科学、政治、民事即时胜利测试通过。
- [x] 两个座位的军事、科学、政治阻断测试通过。
- [x] 五条隐藏轴上 Greedy/OneStep verbose 等价。
- [x] fresh 运行 W01–W16 定向规则测试和 10 个 cross-wonder contract。
- [x] fresh 运行 PHP/C++ 规则差分和全扩展流程门禁。

奇迹效果由 W01–W16 和 cross-wonder 规则测试裁决；policy sweep 不替代规则
效果断言。

## Task 7: 接入 runner 和 Python 入口

**Files:** `cpp/evaluation/duel_evaluation_runner.cc`,
`tools/ai/ppo/evaluation.py`, `tools/ai/evaluate_agent.py`,
相关测试与 `CMakeLists.txt`

- [x] runner 支持 `uniform`、`greedy:v1`、`one_step:v1` 和 checkpoint。
- [x] 内建策略绑定自身 policy ID；文件策略要求显式 ID。
- [x] candidate/opponent 共用合法动作、双座位、终局、transcript 和 timing
  协议。
- [x] Python 支持通用 token-or-path、root 分批、进度和 ETA。
- [x] canonical result hash 排除 timing。
- [x] 最终代码 fresh 构建 runner，并完成每类 2-root smoke。

## Task 8: 固定 Validation 矩阵

只使用 roots `[30000,30255]`，每个 root 双座位，共 512 局：

| Candidate | Opponent | 门槛 |
| --- | --- | --- |
| Greedy v1 | uniform | score `>=0.60`，CI 下界 `>0.55`，双座位 `>0.50` |
| OneStep v1 | Greedy v1 | score `>=0.55`，CI 下界 `>0.50`，双座位 `>0.50` |
| frozen PPO | Greedy v1 | 只报告 |
| frozen PPO | OneStep v1 | 只报告 |

- [x] 运行 PPO preflight，核对 checkpoint、policy、schema 和报告 hash。
- [x] 四组首跑完成并保存 ignored `artifacts/bots/*.json`。
- [x] Greedy/OneStep 单决策 P95 `<=100 ms`，RSS `<4 GiB`。
- [x] 四组独立完整复跑，canonical result hash 与首跑一致。
- [x] 报告 W/D/L、paired/seat score 与 CI、五类终局、双方 timing、单局时长
  和 RSS。

固定 16-root pilot 只用于选择搜索语义，不计入正式验收。

## Task 9: 全量门禁

- [x] `.venv/bin/python -m unittest discover -s tools/ai/tests -p 'test_*.py'`
- [x] `.venv/bin/python tools/ai/generate.py --check`
- [x] `npm run check:local`
- [x] `npm run test:local`
- [x] 使用 Clang 17 fresh 配置并构建全部目标。
- [x] 全部 enabled CTest 通过，并单独报告 upstream disabled 数。
- [x] 运行昂贵的规则、差分、信息集和全扩展门禁。
- [x] `git diff --check` 通过，且无 artifacts、`.venv`、cache 或构建目录进入
  tracked changes。

## Task 10: 交付审计

- [x] 将设计每项完成定义映射到 fresh 命令、测试、policy hash 和报告字段。
- [x] 删除报告中的试验性或过期数字，只保留本次首跑/复跑证据。
- [x] 确认 Test roots、PPO 权重、浏览器 UI 和 generated registry 未修改。
- [x] 停在可审查的未提交状态；等待用户明确的 commit 指令。
