# 阶段 3 实施计划：MCCFR 与信息集验证

> 状态：2026-07-16 已全部完成，结果见[阶段 3 验收报告](../../reports/ai-training/2026-07-15-stage3-validation.md)。

> 本计划执行既有阶段 3 规格；所有随机过程使用固定 seed，所有 C++ 目标只用 Clang 17，用户明确要求前不提交。

**目标：** 证明 Duel 的信息集表示满足不泄漏、合法动作一致和 perfect recall，并证明 OpenSpiel 原生 C++ External-Sampling MCCFR 能在真实可达的小型 Duel 子博弈上稳定收敛。

**架构：** 完整游戏继续由 `DuelState` 提供唯一规则实现。测试侧新增根 chance 分布包装器 `DuelSubgame`，每个 outcome 恢复一条由固定合法轨迹或阶段二 contract 前缀产生、且与公共知识兼容的序列化状态；后续状态转移完全委托 `DuelState`。CFR、MCCFR、expected return 与 exploitability 均调用固定 OpenSpiel 提交的 C++ 实现，不引入 Python 数值依赖。

## 任务 1：构建与 Kuhn 工具链门禁

- 修改 `cpp/cmake/OpenSpiel.cmake` 和 `cpp/tests/cmake/build_type_persistence.cmake`，验证 `CMAKE_BUILD_TYPE=Release` 会同步到 OpenSpiel 的 `BUILD_TYPE`，并在二次配置后保持。
- 新增 `cpp/tests/duel_mccfr_kuhn_test.cc`，使用 seeds `11,23,37,53,71` 各运行 200,000 轮。
- 校验 value 与 `-1/18` 的误差、median exploitability、NashConv，以及相同 seed 的 solver serialization 完全一致。
- 验证：`cmake --build /tmp/seven-wonders-duel-clang --target duel_mccfr_kuhn_test --parallel && ctest --test-dir /tmp/seven-wonders-duel-clang -R 'cmake_build_type_persistence|duel_mccfr_kuhn_test' --output-on-failure`。

## 任务 2：完整游戏信息集审计

- 扩展 `cpp/tests/duel_trajectory_test.cc`，在 seeds `[100000,199999]` 的 100,000 条轨迹中记录每位玩家的 information-state、tensor、可见事件摘要和合法动作表。
- 同 key 必须得到相同 tensor、可见历史和动作表；chance descriptor 必须连续、无重复、概率和为 1，抽取后不得残留已抽材料。
- 冲突诊断输出玩家、两个状态 hash、历史、首个差异、tensor offset 和两侧动作表。
- 验证：单独运行 `duel_trajectory_test`，随后重复运行并比较输出摘要。

## 任务 3：信息集封闭子博弈

- 新增 `cpp/testing/duel_subgame.{h,cc}`：根节点仅负责按归一化概率选择兼容世界，普通节点委托反序列化后的 `DuelState`。
- 新增 `cpp/testing/duel_subgame_fixtures.{h,cc}`，从固定合法轨迹或阶段二已验证 contract 前缀枚举隐藏 chance 世界。
- 新增 `cpp/tests/duel_subgame_test.cc`，校验 reachability、根 outcome 不进入 observation、information-set closure、节点数不超过 1,000,000。

## 任务 4：四类真实子树与奇迹夹具

- 构造 Age III 暗牌、私有阴谋、Pantheon 私有选择、Agora 议会终局四类夹具。
- 必须覆盖 W06 Great Library、W13 Curia Julia、W16 Divine Theater；复用阶段 2 已通过的奇迹前缀和 contract hash。
- 对隐藏前/公开后分别断言 observation、information state、tensor 与合法动作的等价或分叉。

## 任务 5：Duel CFR/MCCFR 收敛门禁

- 新增 `cpp/tests/duel_mccfr_subgame_test.cc`，每个夹具运行 uniform、CFR 200,000 轮，以及五个 seed 各 500,000 轮 External-Sampling MCCFR。
- 校验 median exploitability `<=0.05`、相对 uniform 下降至少 80%、与 CFR value 差 `<=0.02`、相同 seed 策略序列化一致。
- solver 输出固定 checkpoint、seed、value、exploitability、NashConv 和策略 hash。

## 任务 6：全量验收与报告

- 运行生成器校验、Node/Python 规则测试、Clang 17 Release 构建、全量 CTest、PHP/C++ 固定 seed 差分和本地 smoke。
- 更新阶段 3 规格状态并新增 `docs/reports/ai-training/2026-07-15-stage3-validation.md`，记录命令、耗时、hash、子树规模和全部门槛结果。
