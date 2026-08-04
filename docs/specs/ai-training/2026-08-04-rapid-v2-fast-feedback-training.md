# Rapid v2：DGX Spark 快速有效性训练契约

状态：正式运行完成，`NO-GO`（2026-08-04）。验收证据见
[Rapid v2 DGX Spark 快速有效性训练报告](../../reports/ai-training/2026-08-04-rapid-v2-fast-feedback.md)。

## 目标

Rapid v2 用现有对局数据和现有 DGX Spark 基础设施，在 5 小时 15 分钟内给出首个可执行的 `GO`、`NO-GO` 或 `INVALID` 结论。它完全替代旧的 12 小时、21 generation 调度；小样本 Rapid 只负责快速判断训练是否产生一致信号，不代替后续 Selection、Validation、Test 和发布门。

## 不可变输入与隔离

- 直接复用 `rapid-da-is-exit-v1/demonstration-split-v1` 和 `demonstration-train-index-v1` 的冻结哈希；不重新抓取、不重新划分，也不读取 heldout sample payload。
- 保持 base game + Pantheon + Agora、模型结构、belief proposal、search、RNG、target、每 generation 256 局和 64 learner updates 不变。
- 新运行只写入 `artifacts/ai-training/rapid-da-is-exit-v2/seed-20260803-v1`，不能续写任何 v1 运行根。
- Rapid 期间不得读取 `test-v1`；只有 Rapid `GO` 才能授权后续独立的交叉种子、Selection 和 Validation。Test 仍只在最终候选冻结后读取一次。

## 为什么缩短

旧运行在当前机器上测得 actor 吞吐为 0.149576 games/s；4-worker OneStep 对局评估为 0.088015 roots/s，神经网络对神经网络约为其 2.02 倍成本。旧 128-root trend 实际耗时 1454.3 秒，已经超过 15 分钟窗口。因此 v2 不靠增加 worker 掩盖 CPU/search 瓶颈，而是缩小 Rapid 的私有根域和训练代数，并把统计强度留给后续正式门。

正式 strength evaluation 固定为 3 workers，并继续对双方强制 decision P95 `<=500 ms` 和 peak RSS `<4 GiB`。2026-08-04 的 4-worker g2 vs g0 诊断在相同确定性根上得到双方 P95 `505.28/510.71 ms`；3-worker 复测保持 paired score `0.453125` 不变，把 P95 降至 `393.82/391.74 ms`，耗时 837.8 秒。该修正只消除同机并发争用，不放宽资源门或强度判定。

## 冻结调度

| 分钟 | 阶段 | 冻结产物或截止条件 |
| ---: | --- | --- |
| 0–30 | preflight、precision、compile、actor sweep、resume | `run-manifest.json`；超过 30 分钟为 `INVALID` |
| 30–40 | warm-start、CPU/GPU parity、冻结 g0 | generation 0 bundle |
| 40–50 | g0 vs OneStep trend，32 roots 双座 | 首个训练前基线 |
| 50–120 | generation 1–2 | 512 个 self-play games、128 updates |
| 120–125 | drain 并冻结 g2 | generation 2 bundle |
| 125–150 | g2 vs g0、g2 vs OneStep，32 roots 双座 | 趋势点和唯一 early No-Go 门 |
| 150–220 | generation 3–4 | 累计 1024 games、256 updates |
| 220–225 | drain 并冻结 g4 | generation 4 bundle |
| 225–250 | g4 vs g0、g4 vs OneStep，32 roots 双座 | 最终趋势点 |
| 250–310 | 只读 confirmation，64 roots 双座 | g4 vs g0、g0/g4 各自 vs OneStep |
| 310–315 | 密封报告 | 5:15 后不能生成有效终态报告 |

按实测容量，g0 trend 预计 6.1 分钟；每个 g2/g4 双比较矩阵预计 18.2 分钟；两个 generation 预计至少 61.1 分钟；三项 confirmation 预计 48.5 分钟。各窗口分别保留约 3.9、6.8、8.9 和 11.5 分钟余量。

## 根域和判定

- `rapid-trend`：`[50000, 50032)`，每个根交换座位，共 64 局。
- `rapid-confirmation`：`[50128, 50192)`，每个根交换座位，共 128 局；g4 冻结后才允许 armed，一旦中断不能续读。
- g2 early `NO-GO`：g2 vs g0 的 paired mean `<= 0.45`，g2 相对 g0 的 OneStep paired delta `<= -0.05`，且两个座位 delta 都小于 0。
- 最终 direct gate：confirmation 的 g4 vs g0 paired mean `>= 0.55`、95% CI 下界严格大于 `0.50`，且两个座位均严格大于 `0.50`。
- 最终 OneStep gate：g4 相对 g0 的 paired delta `>= +0.03`，两个座位 delta 均 `>= -0.01`。
- 最终 trend gate：g0→g2 和 g2→g4 两段都严格上升，总增量 `>= +0.03`，任一相邻变化不得小于 `-0.03`。
- 三个最终 gate 全过才是 `GO`；契约完整但任一 gate 未过是 `NO-GO`；根域、身份、时限、hash、资源或 read-once 违约都是 `INVALID`。

Rapid `GO` 的含义只是“值得继续投入正式评估”，不是“模型已经可以发布”。

## 需求到证据清单

| 需求 | 代码证据 | 新鲜验证 |
| --- | --- | --- |
| v2 身份、4 generations、5:15 截止 | `tools/ai/neural_search/rapid.py`、`run_manifest.py` | `test_neural_search_run_manifest.py` |
| g0/g2/g4 调度、3-worker 资源合同和机械 verdict | `tools/ai/neural_search/orchestrator.py`、`rapid.py` | `test_neural_search_rapid.py` |
| Python/C++ 根域一致 | `tools/ai/ppo/evaluation.py`、`cpp/evaluation/protocol.h` | `test_neural_search_bundle.py`、`duel_evaluation_protocol_test` |
| v2 新根且不覆盖旧运行 | `run_neural_search_first_hour.sh`、`continue_neural_search_rapid.sh` | shell syntax 与 clean-root guard |
| Test 在 Rapid 中保持关闭 | run manifest 的 `test_v1.read_during_rapid=false` | scheduler 测试不出现 `test-v1` |

正式运行前必须在干净 worktree 上完成 Python 聚焦/完整 AI 测试、生成材料检查、Clang 17 C++ 构建和相应 CTest。报告只能由该提交上的新运行结果生成。
