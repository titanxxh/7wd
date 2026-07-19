# 阶段 4A：PPO Stretch 调度实施计划

> **For agentic workers:** REQUIRED SUB-SKILL: Use
> `superpowers:executing-plans` inline. Steps use checkbox syntax for tracking.

**Goal:** 复用现有 PPO CLI，把已评测 10M checkpoint 安全、可恢复地训练到
50M，并在每个百万决策点完成 parity、固定 Validation 和中间 checkpoint
清理。

**Architecture:** 一个标准库 Python 薄调度器以 checkpoint manifest 和报告为
事实来源，用原子 JSON 记录跨阶段状态。训练及评测仍由冻结 4A
`train_ppo.py`、`evaluate_ppo.py` 执行。

**Tech Stack:** Python 3.11 标准库、现有 PyTorch/pyspiel 环境、`unittest`。

## Global Constraints

- 只使用主 worktree，不创建 worktree，不自动提交。
- 规则集始终为 base + Pantheon + Agora。
- 训练随机流和 Validation roots `30000..30255` 保持固定；绝不读取 Test。
- 仅 Clang 17 Release 冻结构建可恢复 10M checkpoint。
- 不修改 PPO、checkpoint、历史池或评测算法，不增加依赖。
- 训练和评测固定 CPU `0-15`；任何后续并行度不得超过 `24`。

---

### Task 1：Checkpoint 规划与安全清理

**Files:**

- Create: `tools/ai/run_ppo_stretch.py`
- Create: `tools/ai/tests/test_ppo_stretch.py`

**Interfaces:**

- `checkpoint_records(output: Path) -> list[CheckpointRecord]`
- `next_target(decisions: int) -> int`
- `prune_segment(output: Path, start_update: int, final: CheckpointRecord,
  protected: set[Path]) -> list[str]`

- [x] **Step 1: 写失败测试**

测试临时 checkpoint manifest 的排序、`10,005,276 -> 11,000,000`、
`49,990,000 -> 50,000,000`，以及清理仅删除
`start_update < update < final.update` 且不在 protected 中的目录。

- [x] **Step 2: 验证测试因模块缺失失败**

```bash
.venv/bin/python -m unittest tools.ai.tests.test_ppo_stretch
```

Expected: `ModuleNotFoundError: tools.ai.run_ppo_stretch`。

- [x] **Step 3: 写最小实现**

使用 `dataclasses.dataclass(frozen=True)` 表示：

```python
class CheckpointRecord:
    path: Path
    update: int
    decisions: int
    checkpoint_id: str
    manifest: dict
```

读取完整 `manifest.json`；任何目录名、update、决策数或 checkpoint ID
不合法都抛出 `StretchError`。清理由 `shutil.rmtree` 完成并返回相对路径。

- [x] **Step 4: 验证 focused test 通过**

```bash
.venv/bin/python -m unittest tools.ai.tests.test_ppo_stretch
```

Expected: 全部通过。

### Task 2：原子状态与可恢复阶段机

**Files:**

- Modify: `tools/ai/run_ppo_stretch.py`
- Modify: `tools/ai/tests/test_ppo_stretch.py`

**Interfaces:**

- `load_or_initialize_state(...) -> dict`
- `validate_parity(checkpoint: CheckpointRecord, report: Path) -> None`
- `history_contains(checkpoint: CheckpointRecord, checkpoint_id: str) -> bool`
- `run_stretch(training_root: Path, build_dir: Path, output: Path,
  initial_checkpoint: Path, initial_validation_report: Path) -> None`

- [x] **Step 1: 写失败测试**

覆盖原子状态重载、配置不匹配拒绝、parity checkpoint ID/10,000 cases/
误差/非法概率校验，以及历史池已含上一 milestone 时不重复加入。

- [x] **Step 2: 验证测试按预期失败**

```bash
.venv/bin/python -m unittest tools.ai.tests.test_ppo_stretch
```

Expected: 新接口缺失或断言失败。

- [x] **Step 3: 实现最小阶段机**

状态阶段固定为 `training`、`parity`、`validation`、`pruning`、
`complete`、`failed`。每次变更以 `tempfile.NamedTemporaryFile` 加
`os.replace` 原子写入 `artifacts/ppo/4a-main/stretch-state.json`。

训练命令只在恢复 checkpoint 的历史池尚未包含上一已评测 milestone 时附加：

```text
--add-evaluated-milestone CHECKPOINT VALIDATION_REPORT
```

评测命令固定为：

```text
evaluate_ppo.py --mode parity --state-count 10000
evaluate_ppo.py --mode validation --root-count 256 --opponent uniform
```

Validation 报告通过现有 `evaluated_history_policy` 再校验。任一 subprocess
非零退出时记录 `failed` 和命令，不清理 checkpoint。

- [x] **Step 4: 验证 focused test 与现有 PPO 单测**

```bash
.venv/bin/python -m unittest \
  tools.ai.tests.test_ppo_stretch \
  tools.ai.tests.test_ppo_checkpoint \
  tools.ai.tests.test_ppo_history_pool \
  tools.ai.tests.test_ppo_evaluation
```

Expected: 全部通过。

### Task 3：接管真实 Stretch

**Files:**

- Modify: `docs/specs/ai-training/2026-07-18-04a-stretch-orchestration-design.md`
- Runtime: ignored `artifacts/ppo/4a-main/`

- [x] **Step 1: 等待现有 11M 训练进程正常退出**

确认最新 manifest 的 `current_policy_decisions >= 11,000,000`，且
`metrics.jsonl` 最后一条 checkpoint ID 与之相同。

- [x] **Step 2: 启动调度器接管**

```bash
setsid --fork .venv/bin/python -m tools.ai.run_ppo_stretch \
  --training-root /tmp/seven-wonders-duel-ppo-4a-frozen-src \
  --build-dir /tmp/seven-wonders-duel-ppo-4a-frozen-build \
  --output artifacts/ppo/4a-main \
  --initial-checkpoint artifacts/ppo/4a-main/checkpoints/update-000397 \
  --initial-validation-report \
    artifacts/ppo/4a-main/milestone-10m-vs-uniform-validation.json
```

stdout/stderr 追加到 ignored `stretch.log`。

- [x] **Step 3: 验证 11M 接管门槛**

确认 `milestone-11m-parity.json` 为 10,000 cases 且误差/非法概率为零；
`milestone-11m-vs-uniform-validation.json` 为 roots `30000..30255`、
256 pairs/512 games；仅保留 11M final checkpoint，398 到 final-1 已删除。

- [x] **Step 4: 允许调度器继续到 50M**

逐百万检查状态、磁盘、metrics 数值有限、历史对局严格 205/51。50M
checkpoint 与两份报告完成后状态必须为 `complete`。

### Task 4：最终 Validation、报告与门禁

**Files:**

- Modify: `docs/specs/ai-training/2026-07-16-04a-training-report.md`

- [x] **Step 1: 运行 50M 最终矩阵**

在固定 256 roots、双座位下运行 50M vs 10M、GreedyBot、OneStepBot；每个
命令使用 `--root-batch-size` 保留详细进度并避免峰值内存叠加。

- [x] **Step 2: 固定复跑**

复跑三组矩阵并断言各自 `canonical_result_sha256` 完全一致；检查四种胜利
方式和 draw 统计、双方座位及报告 policy hash。

- [x] **Step 3: 更新训练报告**

记录 11M–50M checkpoint/report hash、训练计数、历史池、清理计数、最终
矩阵、命令和时间。只有 50M 对 10M 的 paired 95% CI 下界高于 `0.5` 才标记
为新 champion，否则保留 10M。

- [x] **Step 4: 运行最终门禁**

```bash
python3 tools/ai/generate.py --check
.venv/bin/python -m unittest discover -s tools/ai/tests -p 'test_*.py'
cmake --build /tmp/seven-wonders-duel-clang --parallel
ctest --test-dir /tmp/seven-wonders-duel-clang --output-on-failure
git diff --check
```

Expected: 所有启用门禁通过，artifacts 仍被忽略。
