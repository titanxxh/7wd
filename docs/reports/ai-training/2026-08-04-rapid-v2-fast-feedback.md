# Rapid v2 DGX Spark 快速有效性训练报告

日期：2026-08-04  
规格：[Rapid v2：DGX Spark 快速有效性训练契约](../../specs/ai-training/2026-08-04-rapid-v2-fast-feedback-training.md)

## 最终裁决

- 正式裁决为 **`NO-GO`**：运行合同完整，但 `direct`、
  `one_step_delta` 和 `trend` 三个预注册强度门全部失败。
- 运行从 `2026-08-04T04:50:50Z` 到 `10:00:50Z`，耗时
  `18,600.084s`（5 小时 10 分），早于 5 小时 15 分硬截止。
- 共完成 1,024 局自博弈、256 次 learner update、三个趋势点和三项
  独立 confirmation；没有事后改根、追加 generation 或按中途分数调参。
- 运行有效，不是基础设施 `INVALID`：31/31 项启用的项目 CTest 通过，
  283 项上游 OpenSpiel 测试按设计 Disabled；parity、resume、hash、P95、
  RSS 和 read-once confirmation 合同均通过。
- Rapid 期间 `test-v1.read_during_rapid=false`，没有读取 Test roots。
  `NO-GO` 候选不进入 Selection、Validation 或 Test。

密封终态报告的 canonical SHA256 为
`6e4c23ae6b8001358069e5feabffc563ebbabb06718359aec654c2301927e757`，
文件 SHA256 为
`e26f45680204315aea432842c25d7b3be4f925b70d13dd13aae24a97c6d58049`。

## 强度结果

趋势域固定为 32 个根、每根交换座位，共 64 局：

| 比较 | 配对胜率 | 95% CI | 候选先手位 | 候选后手位 | 候选/对手 P95 |
| --- | ---: | --- | ---: | ---: | ---: |
| g0 vs OneStep | 43.7500% | 32.8125%–54.6875% | 40.6250% | 46.8750% | 363.42 / 169.34 ms |
| g2 vs OneStep | 31.2500% | 18.7500%–45.3125% | 40.6250% | 21.8750% | 360.65 / 145.09 ms |
| g4 vs OneStep | 42.1875% | 29.6875%–54.6875% | 50.0000% | 34.3750% | 368.28 / 136.21 ms |
| g2 vs g0 | 46.8750% | 34.3750%–59.3750% | 59.3750% | 34.3750% | 392.44 / 392.12 ms |
| g4 vs g0 | 43.7500% | 32.8125%–56.2500% | 43.7500% | 43.7500% | 390.82 / 396.25 ms |

confirmation 使用此前未读的 64 个根、每根交换座位，共 128 局：

| 比较 | 配对胜率 | 95% CI | 候选先手位 | 候选后手位 | 候选/对手 P95 |
| --- | ---: | --- | ---: | ---: | ---: |
| g4 vs g0 | 44.5313% | 35.9375%–53.1250% | 53.1250% | 35.9375% | 394.62 / 385.01 ms |
| g0 vs OneStep | 35.9375% | 28.1250%–44.5313% | 37.5000% | 34.3750% | 360.57 / 182.15 ms |
| g4 vs OneStep | 38.2813% | 29.6875%–46.8750% | 39.0625% | 37.5000% | 363.15 / 149.87 ms |

资源门没有掩盖强度失败。所有正式比较的双方决策 P95 均小于
`500 ms`；单项最大 peak RSS 为 `649,848 KiB`，小于 `4 GiB`。

## 三个门为什么失败

| 门 | 预注册要求 | 实测 | 裁决 |
| --- | --- | --- | --- |
| Direct | g4 vs g0 `>=55%`，CI 下界 `>50%`，两个座位均 `>50%` | 44.53%，CI 下界 35.94%，座位 53.13% / 35.94% | 失败 |
| OneStep delta | g4-g0 `>=+3pp`，两个座位均 `>=-1pp` | 总体 `+2.34pp`，座位 `+1.56pp / +3.13pp` | 失败 |
| Trend | g0→g2、g2→g4 均严格上升，总增量 `>=+3pp` | `43.75% → 31.25% → 42.19%`，变化 `-12.50pp / +10.94pp`，总计 `-1.56pp` | 失败 |

g4 在 OneStep 上相对 g2 有恢复，confirmation 中也比 g0 高
`2.34pp`，但幅度不足；同时 g4 对 g0 在两个独立根域分别只有
`43.75%` 和 `44.53%`。因此不能把局部回升表述为训练有效。

## 先手优势的现有数据估计

用户补充“游戏先手有优势”后，对**实际进入训练的 1,519 局审计语料**
进行了只读聚合。起手方取原始 capture
`replay.initial_states["1"].startPlayerId`，胜者取 `result.winner_id`，Elo
取冻结的 `games.csv`；匿名 game ID 使用审计合同和本地私有 HMAC salt
匹配，salt 与玩家身份均未输出。

| 样本 | 局数 | 先手胜局 | 先手胜率 | Wilson 95% CI |
| --- | ---: | ---: | ---: | --- |
| 全部审计准入局 | 1,519 | 851 | 56.024% | 53.515%–58.502% |
| 双方 Elo 差 `<=25` | 327 | 181 | 55.352% | 49.932%–60.647% |
| 双方 Elo 差 `<=50` | 624 | 346 | 55.449% | 51.527%–59.303% |
| 双方 Elo 差 `<=100` | 1,078 | 604 | 56.030% | 53.050%–58.966% |

按 BGA 400-Elo logistic 斜率把每局 Elo 差作为固定 offset 后，拟合的
等 Elo 先手胜率为 **56.739%**（普通模型 95% CI
54.153%–59.289%），约等价于 **+47.1 Elo**。未做玩家重复对局的 cluster
修正，因此它是当前训练与诊断使用的工作基线，不应表述成精确的因果常数。

正式强度评估对每个相同根交换双方座位再取配对均值，所以固定先手优势
不会让某个候选凭空过门；分座位数字仍保留用于诊断。confirmation 的
g4 vs g0 为 53.13% / 35.94%，说明单座位结果确会被先手效应显著影响，
但配对后候选仍只有 44.53%。

四代同策略自博弈中的物理先手胜率为：

| Generation | 先手胜局 / 局数 | 先手胜率 | Wilson 95% CI |
| ---: | ---: | ---: | --- |
| 1 | 124 / 256 | 48.438% | 42.384%–54.537% |
| 2 | 118 / 256 | 46.094% | 40.090%–52.213% |
| 3 | 149 / 256 | 58.203% | 52.084%–64.080% |
| 4 | 128 / 256 | 50.000% | 43.921%–56.079% |
| 合计 | 519 / 1,024 | 50.684% | 47.625%–53.737% |

代际波动远大于预期的稳定先手基线，后续训练健康度必须同时记录
“配对强度”和“按起手方分层”，不能把任一单座位胜率当成模型进步。

## 训练与系统证据

16 actors 在正式训练中的吞吐为 `0.14298–0.14809 games/s`，每代 256 局
耗时 28 分 49 秒到 29 分 50 秒；每代 64 次 learner update 只耗时
5.62–6.87 秒。队列等待 P95 约 2.09 ms，说明自博弈的主要成本在 C++
搜索，而不是 GPU learner 或推理队列。

| Generation | 末次 total loss | demo policy | self-play policy | value | gN bundle SHA256 |
| ---: | ---: | ---: | ---: | ---: | --- |
| 1 | 1.94648 | 1.04115 | 1.08567 | 0.87194 | `d0f721e015987b391f15ada23ad92e680e94ce073c5c07b81c26ca84d2156426` |
| 2 | 1.88580 | 1.05973 | 1.08344 | 0.80829 | `e0067320f9bd0426206d2858455861f3989d38fb2a8cea2d4b5f48c655ddf908` |
| 3 | 1.82701 | 1.01306 | 1.06825 | 0.77255 | `04ac26c21e88416a835d18d8c4245a160631b426581f8f1d1cd11090d4e360aa` |
| 4 | 1.77164 | 1.07618 | 1.09526 | 0.68115 | `a8a214fd72e1b584c4777daf9f237db74c00109f8f5234707e2226bd95e88454` |

loss 单调下降但实战强度不升，证明当前 loss 不是可靠的早停代理。一个需要
独立消融验证、而非直接当作事实的机制解释是：共享 trunk 上的终局 value
loss 和占 75% 的自博弈 visit-policy 目标，在初始 value 尚无可靠信号时
共同把 BC 起点拉向自举噪声。下一阶段应先复用本次已经生成的冻结自博弈
shard，做秒级 learner 配方消融并在全新 Development 根上快速筛选；在确认
更新方向前，不再直接投入另一个 5 小时流式训练。

## 运行合同与关键 Hash

| 合同 | 值 |
| --- | --- |
| Source commit | `384954602c49cf88acb2da19206113282c3f8aae` |
| Run manifest | `22d1c40224f0ba8fbeba50e31c391ba776ab9662a34fd4c996b93158fa5972ee` |
| Milestone comparison | `9d8e1b6d6290e829cee8f3a84c1ea4d6a1d8deb6624e383caa7136d7b57d2556` |
| Warm g0 bundle | `41be5a08402cdf405d767783c6a3d121e88610ecbbfa5d937db8c601f0d0a776` |
| DGX image | `sha256:5eaae3d547b5b7fcb2e3bffb47eb51b320ca3f4ea639cec9fead199c3444fa13` |
| Runtime lock | `e94f8992d088f15115c07c27a201ee328416a81baa45a8db09a499bfd3376e13` |
| Evaluation runner | `bb2bbb9cb4a7bdf4b05a4e7601d991f72e62737fb278093825c3ddbafe6b7260` |

preflight 选择 16 actors；precision 为 `float32_tf32`。CPU/GPU guide parity
的最大浮点差 `1.72247e-5`，离散 trace 完全一致；resume smoke 的 model、
optimizer、progress 和最终 metric 均逐项相等。

正式命令：

```bash
DUEL_RAPID_RUN_ROOT=$PWD/artifacts/ai-training/rapid-da-is-exit-v2/seed-20260803-v3 \
  tools/ai/continue_neural_search_rapid.sh
sha256sum \
  artifacts/ai-training/rapid-da-is-exit-v2/seed-20260803-v3/rapid-report.json
```

## 出口

本次 g4 不得进入 Selection、Validation 或 Test，也不得复用已经读取的
`rapid-trend`/`rapid-confirmation` 根做超参数选择。下一票应是独立的
离线 learner 消融：固定 g0、demonstration split 和本次 generation-1
self-play shard，只改变更新配方，使用全新 Development 根，目标在约一小时
内回答“哪种更新不会破坏 BC 起点”。只有消融得到跨座位正信号后，才重新
授权新的流式自博弈 Rapid。
