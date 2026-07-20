# 阶段 3B 实施计划：训练前证据加固

> 状态：已完成。前置规格见[阶段 3 MCCFR 与信息集验证](2026-07-14-03-mccfr-information-set-validation.md#验收后加固任务)，实测证据见[阶段 3 验收报告](../../reports/ai-training/2026-07-15-stage3-validation.md)。

**目标：** 完成阶段 3 规格中的 P0、P1、P2 加固门禁，并以可重放来源、有效信息集等价类、分支级奇迹证据和代表性性能样本证明阶段 4A 完整游戏训练与阶段 4B 子博弈诊断可以启动。

**约束：** 完整基础规则、Pantheon 与 Agora 始终启用；所有随机过程固定 seed；C++ 只使用 Clang 17；不把独立随机轨迹当作信息集封闭证明；不修改规则以满足测试或性能门槛。

## 任务 1：夹具来源与 reach probability（P0）

- [x] 在 `cpp/tests/duel_subgame_test.cc` 先加入失败测试，要求四类 `DuelSubgameFixture` 都包含版本化来源元数据、条件根说明和未归一化 reach weight。
- [x] 在 `cpp/testing/duel_subgame_fixtures.{h,cc}` 保存公共 player-action 前缀、结构化 chance tape、public-state hash、条件变量和各世界原始权重。
- [x] 从 `NewInitialStateWithChanceLedger()` 或既有 W06/W13/W16 contract 前缀重放每个世界，断言 `Serialize()` 逐字节一致。
- [x] 移除 Agora 终局的直接状态构造，以及为压缩子树而直接改金币的来源旁路；只保留合法 action/chance 前缀产生的状态。
- [x] 使用原始 chance outcome 概率计算条件根内的权重，再归一化；断言概率和误差 `<= 1e-12`。
- [x] 验证：`cmake --build /tmp/seven-wonders-duel-clang --target duel_subgame_test --parallel 4`，随后 `ctest --test-dir /tmp/seven-wonders-duel-clang -R '^duel_subgame_test$' --output-on-failure`。

## 任务 2：成对反事实信息集（P0）

- [x] 在 `cpp/tests/duel_subgame_test.cc` 先加入五类失败用例：未公开 Building、Decree、对手 Conspiracy、Pantheon 私有候选、未来牌序。
- [x] 每类由同一固定 seed 派生成对 chance tape，只替换目标隐藏 outcome；禁止直接改 `DuelState` 私有字段。
- [x] 隐藏时断言两个不同 `Serialize()` 状态具有相同 observation、information state、legal-action ID/顺序及 state-based policy 概率。
- [x] 沿共同合法 action 前缀推进到公开点，断言 information state 分叉并保存首个分叉见证。
- [x] 验证：重复运行 `duel_subgame_test` 两次，摘要和见证必须一致。

## 任务 3：条件子树穷举审计（P0）

- [x] 在 `cpp/tests/duel_subgame_test.cc` 先加入失败断言：四个缓存子树均输出非单例信息集数量、最大组大小和公开分叉见证。
- [x] 在 `cpp/testing/duel_subgame.{h,cc}` 按原始 information-state key 分组全部 player-decision 缓存节点。
- [x] 对每组逐项比较 legal-action ID、顺序、`CanonicalActionMeaning()`、information-state tensor 和 state-based policy 概率。
- [x] 将审计结论绑定到夹具的条件根描述，禁止在报告中扩展为全局所有公共历史封闭。
- [x] P0 门禁：任务 1–3 全部通过后，才允许开始阶段 4A 完整游戏训练或阶段 4B 子博弈诊断。

## 任务 4：奇迹分支证据账本（P1）

- [x] 先扩展 `tools/ai/tests/test_wonder_contracts.py`，令旧版汇总级 manifest 失败：每个 W01–W16 与 10 个 cross-contract 的必测分支必须声明规则来源、PHP 定向测试、C++ 定向测试和真实可达差分测试。
- [x] 审计 `modules/php/`、`local/*.test.mjs`、`cpp/tests/duel_wonders_*_test.cc`、`tools/ai/tests/test_rule_diff.py`，只登记确实存在并由测试入口执行的符号。
- [x] 对缺失分支先补定向失败测试，再修正 `tools/ai/wonder_contracts.json`；不得用文件存在或未执行的函数冒充证据。
- [x] 更新 `tools/ai/generate.py` 及生成物，使 `16/16 + 10/10` 仅在全部分支四类证据完整时成立；更新锁定 hash。
- [x] 验证：`python3 -m unittest tools/ai/tests/test_wonder_contracts.py tools/ai/tests/test_generation.py tools/ai/tests/test_rule_diff.py`，并运行相关 Node/PHP 与 C++ 奇迹测试。

## 任务 5：确定性与抽样报告（P1）

- [x] 在 `cpp/tests/duel_trajectory_test.cc` 先加入摘要字段断言，覆盖 information-state 总数、非单例组数、最大组大小、string/tensor 样本数和明确抽样规则。
- [x] 保留固定 seeds `[100000,199999]` 的 100,000 局压力测试，并明确其非单例数可能为零、不能替代任务 2–3。
- [x] 在 `cpp/tests/duel_mccfr_subgame_test.cc` 和阶段 3 报告中准确记录策略重放 seed；若只重放 seed 11，则只声明 seed 11。
- [x] 两次运行轨迹测试并比较机器可读摘要，保证固定 seed 下完全一致。

## 任务 6：代表性 benchmark 状态（P2）

- [x] 为 `cpp/benchmarks/duel_benchmark.cc` 增加可快速验证的样本清单门禁，先证明现有 `BuildSamples` 缺少复杂支付、W06、W13、W16、Senate/Influence、即时胜利类别。
- [x] 复用 `BuildSamples` 的固定轨迹样本，并追加由合法固定前缀产生的六类代表状态；每类至少一个样本，输出稳定类别计数。
- [x] 不增加盲目随机局数；热路径仍只测 `Clone()` + `ApplyAction()`。
- [x] 保持五轮、单线程 `>=100,000 ops/s`、p95 `<=10 us`、32 线程 `>=1,000,000 ops/s` 门槛。
- [x] 验证：先运行 `duel_benchmark --smoke`，最后运行完整 `duel_benchmark`。

## 任务 7：全量验收、复核与提交

- [x] 运行 `python3 tools/ai/generate.py --check`、Python/Node/PHP 全量规则门禁、Clang 17 Release 构建、全量 CTest、固定 seed PHP/C++ 差分、本地 smoke 和完整 benchmark。
- [x] 更新 `docs/reports/ai-training/2026-07-15-stage3-validation.md`，逐项记录 P0/P1/P2 命令、seed、计数、hash、性能五轮结果和条件根边界。
- [x] 复核每个规格条款与测试证据，运行 `git diff --check`，再按 P0、P1、P2、报告分成窄提交。

## 完成定义

- P0 三项均有失败先行的回归测试，四类条件子树可合法重放，五类反事实形成真实非单例信息集，穷举审计零冲突。
- P1 的 `16/16 + 10/10` 是分支级且可执行的四方证据；报告没有扩大 seed 或抽样结论。
- P2 六类代表状态全部进入同一性能样本集，完整五轮门槛通过。
- 全量门禁通过后，阶段 3 报告才可写明“满足进入阶段 4A 完整游戏训练与阶段 4B 子博弈诊断的前置条件”。
