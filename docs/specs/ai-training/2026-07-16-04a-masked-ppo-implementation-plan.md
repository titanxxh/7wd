# 阶段 4A：Masked PPO 实施计划

> 实施时遵循测试先行：每个行为先写失败测试，再写最小实现。主规范为 [阶段 4A：单机 Masked PPO 主训练方案](2026-07-15-04a-masked-ppo-single-machine-training.md)。

## 成功标准

- 在完整 Duel + Pantheon + Agora 游戏上完成 Smoke `10^4`、Baseline `10^6`、Candidate `10^7` current-policy decisions；
- 三个级别均留下可加载、可恢复、原子写入的 checkpoint 与机器可读报告；
- 固定 seed 下连续两次 update 与保存后恢复得到相同 checkpoint hash；
- 全程非法动作概率为零，无空合法动作、NaN、Inf、规则断言或不完整对局；
- Python 与 TorchScript 在 10,000 个 Validation state/mask 上误差不超过 `1e-6`；
- Candidate 按阶段五 SplitMix64 v1、Validation 隔离和双座位协议完成评测；
- 阶段二、三与仓库全量门禁保持通过。

## 文件边界

- `requirements-ai.txt`：仅声明固定 CPU PyTorch 与其无警告张量互操作所需的 NumPy；
- `requirements-ai.lock`：Python 3.11/x86_64 的完整传递依赖锁；
- `tools/ai/ppo/contract.py`：配置、SplitMix64 v1、版本/hash 预检；
- `tools/ai/ppo/model.py`：共享 actor-critic、合法动作分布、TorchScript export；
- `tools/ai/ppo/rollout.py`：pyspiel 完整对局、trajectory 与历史策略对局；
- `tools/ai/ppo/learner.py`：batch、PPO loss/update 与指标；
- `tools/ai/ppo/checkpoint.py`：原子 checkpoint、恢复和内容 hash；
- `cpp/evaluation/duel_evaluation_runner.cc`：直接读取 `CurrentChanceDescriptor()` 的阶段五 C++/LibTorch Validation runner；
- `cpp/tests/duel_evaluation_protocol_test.cc`：chance、policy sampling 与双座位协议固定向量；
- `tools/ai/ppo/evaluation.py`：调用 C++ runner 并汇总 Validation 结果；
- `tools/ai/train_ppo.py`、`tools/ai/evaluate_ppo.py`：薄 CLI；
- `tools/ai/tests/test_ppo_*.py`：对应行为测试；
- `artifacts/ppo/`：忽略的 checkpoint、轨迹摘要和运行报告；
- `docs/specs/ai-training/2026-07-16-04a-training-report.md`：最终可复核证据。

## 任务 1：锁定环境与预检契约（4A-0）

**修改：** `.gitignore`、`AGENTS.md`、`requirements-ai.txt`、`requirements-ai.lock`、`tools/ai/ppo/__init__.py`、`tools/ai/ppo/contract.py`、`tools/ai/tests/test_ppo_contract.py`

1. 测试缺失/错误 Python、PyTorch、pyspiel、schema hash 时预检明确失败，正确元数据通过；验证 SplitMix64 v1 固定向量和互相隔离的 chance/policy/pool 流。
2. 运行测试并确认因模块缺失失败：
   `python3 -m unittest tools.ai.tests.test_ppo_contract`
3. 创建 `.venv`，安装 `torch==2.9.0+cpu`，写入并复建 `requirements-ai.lock`。
4. 实现最小契约模块，生成 `artifacts/ppo/preflight.json`，其中包含 Python/PyTorch/pyspiel、Clang、CPU、schema、engine/OpenSpiel revision 和门禁报告 hash。
5. 运行该测试、预检 CLI 和既有 Python 门禁。

## 任务 2：模型与合法动作 mask（4A-1）

**修改：** `tools/ai/ppo/model.py`、`tools/ai/tests/test_ppo_model.py`

1. 先测试固定 `[256, 256]` 网络形状、value 范围、至少一个合法动作、非法概率严格为零、合法和误差 `<=1e-6`、entropy 只覆盖合法动作，以及相同 information state 对应不同 mask 时失败。
2. 确认测试因实现缺失失败。
3. 实现 `SharedActorCritic`、`MaskedPolicy` 和 batch 内 information-state/mask 一致性检查，不增加其他网络结构。
4. 运行模型测试，并以 pyspiel 的真实初始状态做一次前向与合法采样。

## 任务 3：确定性完整对局采集（4A-2）

**修改：** `tools/ai/ppo/rollout.py`、`tools/ai/tests/test_ppo_rollout.py`

1. 先测试完整终局、双方样本、acting-player return、独立 chance/policy RNG、固定 game ID 座位交替、同 seed transcript 相同、不同 seed transcript 不同、历史对局只保留 current-policy 样本。
2. 确认测试因 rollout API 缺失失败。
3. 直接用构建产物中的 `pyspiel.so` 实现单 worker actor；每个 `(update, game_index)` 只返回完整对局，learner 前按 task ID 排序。
4. 采集固定 seed 的完整游戏 fixture，断言 Pantheon 与 Agora 均启用，并统计 phase、age、胜利类型和座位。
5. 运行 rollout 测试及 C++ 完整流程测试。

## 任务 4：PPO 更新与失败原子性（4A-3）

**修改：** `tools/ai/ppo/learner.py`、`tools/ai/train_ppo.py`、`tools/ai/tests/test_ppo_learner.py`

1. 先测试 Monte Carlo advantage、batch 标准化、clipped surrogate、value loss、合法 entropy、4 epochs、尾 minibatch、gradient clipping，以及 NaN/Inf/非法动作时 optimizer 与计数器均不变化。
2. 确认测试因 learner 缺失失败。
3. 实现固定超参数的 Adam learner；一次 update 只接收完整 batch，全部校验通过后才修改状态。
4. 用固定 seed 运行 `10^4` decisions Smoke，输出 JSONL 指标并验证所有计数与数值有限。

## 任务 5：Checkpoint、恢复与 TorchScript（4A-4）

**修改：** `tools/ai/ppo/checkpoint.py`、`tools/ai/ppo/model.py`、`tools/ai/tests/test_ppo_checkpoint.py`

1. 先测试临时目录原子 rename、完整 manifest、schema/规则/pool hash 不匹配拒绝、损坏 checkpoint 拒绝、TorchScript 数值/动作顺序等价。
2. 确认测试因 checkpoint API 缺失失败。
3. 保存网络、optimizer、全部 RNG、计数器、配置和依赖 hash；以规范化 manifest 加文件内容 hash 生成 checkpoint ID。
4. 对固定小批量执行“连续两 update”与“update 1 后保存/恢复再 update 2”，断言最终 checkpoint hash 相同。
5. 在固定 10,000 个 Validation state/mask 上验证 TorchScript 最大误差 `<=1e-6`。

## 任务 6：历史池、指标与 Baseline（4A-5）

**修改：** `tools/ai/ppo/rollout.py`、`tools/ai/ppo/checkpoint.py`、`tools/ai/tests/test_ppo_history_pool.py`

1. 先测试空池全 self-play、非空池严格 `4:1`、独立 RNG 均匀选手、座位交替、`previous_champion + 最近 7 个 milestone` 淘汰规则和引用 hash 校验。
2. 确认测试失败后实现有界 pool manifest，不引入 league/PSRO/matchmaker。
3. 从干净 seed 运行累计 `10^6` decisions Baseline，保存不可变 milestone、cross-play 和完整指标。
4. 恢复 Baseline 并完成一次额外 update，验证恢复与指标连续性。

## 任务 7：Validation 评测与 Candidate（4A-6）

**修改：** `CMakeLists.txt`、`cpp/evaluation/duel_evaluation_runner.cc`、`cpp/tests/duel_evaluation_protocol_test.cc`、`tools/ai/ppo/evaluation.py`、`tools/ai/evaluate_ppo.py`、`tools/ai/tests/test_ppo_evaluation.py`

1. 先测试 Validation/Test seed 域隔离、semantic chance schedule、每个 schedule 双座位、混合策略采样、五种终局、paired score 与 95% confidence interval 的固定向量。
2. 确认测试失败后实现最小 C++/LibTorch Validation runner：C++ 直接读取 `CurrentChanceDescriptor()` 并加载 TorchScript，Python 只负责启动 runner 和汇总结构化结果。
3. 从 Baseline 恢复，训练到累计 `10^7` decisions Candidate，每 `10^6` 保存 milestone。
4. 对 Baseline、Candidate 和池内策略运行双座位 Validation，保存逐局 schedule ID、座位、policy ID、结果与聚合报告；不得读取 Test。
5. 只有规范门槛满足时才记录 Stretch 建议，不在本计划自动执行 `5x10^7`。

## 任务 8：最终门禁与报告

**修改：** `docs/specs/ai-training/2026-07-16-04a-training-report.md`

1. 汇总环境、训练曲线、checkpoint hash、resume hash、TorchScript parity、历史 cross-play、双方座位、全部 phase 和五种终局证据。
2. 运行：

   ```bash
   npm run check:local
   npm run test:local
   python3 tools/ai/generate.py --check
   python3 -m unittest discover -s tools/ai/tests -p 'test_*.py'
   CC=clang-17 CXX=clang++-17 cmake -S . -B /tmp/seven-wonders-duel-clang -DCMAKE_BUILD_TYPE=Release
   cmake --build /tmp/seven-wonders-duel-clang --parallel
   ctest --test-dir /tmp/seven-wonders-duel-clang --output-on-failure
   ```

3. 逐条映射主规范验收标准到报告中的文件、命令和 hash；检查 `git diff --check` 与工作树，确保没有 checkpoint、`.venv`、缓存或未授权资产进入版本控制。

## 明确边界

4A 实现阶段五协议所必需的最小 C++/LibTorch Validation runner，以验证候选强度、semantic chance schedule 和数据隔离。Test epoch 发布判定、完整对手矩阵性能门槛与交付包仍属于阶段五，在 4A Candidate 冻结后实施。
