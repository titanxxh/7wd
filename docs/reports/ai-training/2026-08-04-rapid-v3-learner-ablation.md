# Rapid v3 Learner 快速消融报告

日期：2026-08-04
规格：[Rapid v3：冻结自博弈 shard 的 Learner 快速消融](../../specs/ai-training/2026-08-04-rapid-v3-learner-ablation.md)

## 最终裁决

- v2 正式裁决为 **`NO-GO`**：`demo-heavy` 通过 direct 门，但未通过
  OneStep 配对增量门；因此不授权新的流式自博弈、Selection、Validation
  或 Test。
- 运行从 `2026-08-04T10:30:35Z` 到 `11:26:46Z`，耗时
  `3,371.300s`（56 分 11 秒），早于 65 分钟硬截止。
- 四档都从同一 g0 和同一 generation-1 self-play shard 做 64 updates；
  `current` 的 model、optimizer 和 progress 精确复现 v2 g1。
- v2 全程没有读取 replay heldout、Rapid v2 比赛 payload、v1 比赛 payload、
  Selection、Validation 或 Test roots。

密封终态报告的 canonical SHA256 为
`0d23797127c05c301476a84ab686cceb69fdb5a5a22c0a402ef51a4ae607577a`，
文件 SHA256 为
`f847fb14e1d3c96b94643528210366a8dfc68b57e92ebca161da15f035fa3384`。

## v1 `INVALID` 与计量修正

源提交 `231245235df1665d9278d04d04f717338bffbf35` 上的 v1 在 current
screen 完成后报告 RSS 超限。四档训练的最终 high-water RSS 为
`5,177,492 KiB`，随后 16 个 runner shard 逐个报告完全相同的值，证明
同进程编排让 runner 的 `ru_maxrss` 继承了训练历史，而不是评估真的使用
5 GiB。v1 terminal report SHA256 为
`2bc9f82769824ca8526e606c1c0b0ba01118597319cd60dd2c74bb1a4f1639ad`。

v2 每档训练改在独立子进程内完成并退出，低水位主进程只启动 runner。
隔离预检中主进程 peak RSS 为 `456,356 KiB`；正式 runner peak RSS 为
`602,940–639,920 KiB`。v1 已读 screen 根永久停用，v2 改用全新根域。

## Screen

screen 使用 `[50512, 50528)` 的 16 roots，每根交换座位，共 32 局。四档
都完整密封后才读取分数并机械选择：

| Profile | 配对胜率 | 候选先手位 | 候选后手位 | Peak RSS | 候选/对手 P95 | 结果 |
| --- | ---: | ---: | ---: | ---: | ---: | --- |
| `current` | 43.750% | 50.000% | 37.500% | 639,920 KiB | 376.93 / 385.60 ms | 控制 |
| `no-value` | 50.000% | 62.500% | 37.500% | 635,512 KiB | 382.12 / 390.84 ms | 后手门失败 |
| `demo-heavy` | **56.250%** | 50.000% | 62.500% | 627,852 KiB | 388.02 / 372.47 ms | **入选** |
| `demo-heavy-no-value` | 37.500% | 50.000% | 25.000% | 636,168 KiB | 387.18 / 373.63 ms | 未入围 |

`demo-heavy` 保留 value loss，只把 demonstration/self-play policy 权重从
25/75 改为 75/25。两个移除 value 的 profile 都出现明显后手弱项，所以
“value shared trunk 必然是主要破坏源”的原假设没有得到支持。

## Confirmation

confirmation 使用此前未读的 `[50640, 50672)`，每项 32 roots、64 局：

| 比较 | 配对胜率 | 候选先手位 | 候选后手位 | Peak RSS | 候选/对手 P95 |
| --- | ---: | ---: | ---: | ---: | ---: |
| `demo-heavy` vs g0 | **59.375%** | 56.250% | 62.500% | 629,844 KiB | 389.24 / 382.27 ms |
| g0 vs OneStep | 40.625% | 34.375% | 46.875% | 609,680 KiB | 358.42 / 192.91 ms |
| `demo-heavy` vs OneStep | 34.375% | 37.500% | 31.250% | 602,940 KiB | 358.78 / 167.62 ms |

| 门 | 预注册要求 | 实测 | 裁决 |
| --- | --- | --- | --- |
| Direct | overall `>=51.5625%`，两座均 `>=46.875%` | 59.375%，56.250% / 62.500% | 通过 |
| OneStep delta | overall `>=0`，两座均 `>=-3.125pp` | `-6.250pp`，`+3.125pp / -15.625pp` | **失败** |

OneStep 的原始计数更直观：g0 在候选先手/后手位分别为 11/32、15/32；
`demo-heavy` 为 12/32、10/32。总体少 4 胜，其中后手少 5 胜。这个比较已在
相同根和相同座位内配对，所以不能用固定先手优势解释掉。

## 先手优势与解释边界

现有 1,519 局准入实战数据的先手胜率为 56.024%，等 Elo logistic 工作
估计为 56.739%（约 +47.1 Elo）。正式评估让候选与对手在每个相同根交换
座位，因此固定先手优势不会制造 59.375% 的 direct 增益。分座位数字仍是
必要诊断：本轮 direct 两座都通过，但 OneStep 退化集中在候选后手位。

每座只有 32 局，OneStep 的 -5 胜仍可能包含较大抽样波动；不过门限在读根
前已经冻结，所以本轮必须裁为 `NO-GO`。若要判断 `demo-heavy` 是否可继续，
只能在新的预注册根域做独立复现，不能向本轮事后追加根。

## Learner 证据

| Profile | 首次 total loss | 末次 total loss | 末次 demo policy | 末次 self-play policy | 末次 value |
| --- | ---: | ---: | ---: | ---: | ---: |
| `current` | 2.08987 | 1.94648 | 1.04115 | 1.08567 | 0.87194 |
| `no-value` | 1.08987 | 1.07207 | 1.04972 | 1.07952 | 1.00000 |
| `demo-heavy` | 2.00238 | 1.96774 | 1.02329 | 1.12478 | 0.91908 |
| `demo-heavy-no-value` | 1.00238 | 1.04966 | 1.02602 | 1.12058 | 1.00000 |

四档各自只需 6.35–6.91 秒、约 18,977–20,634 samples/s。GPU learner
不是反馈瓶颈；约 56 分钟总时长主要来自固定搜索评估。

## 合同与 Hash

| 合同 | 值 |
| --- | --- |
| Source commit | `ad83b92eaf32db8c080176a6e653113f77429d82` |
| Run manifest | `23118f9adaf4cdd9cccef6bd6a9274c1889f927b188f402eed2800cbb8eeb8e9` |
| Screen | `1b37bc70b18b6842685ffb4961116562250d46562a9ded941ed600bb78e75422` |
| Selected bundle | `3ad732c8cf99d34b718767719be15c86987c67f9e97e364a6fe8b694d88098e6` |
| Direct report | `48c6a775026ac8a780b3f667849e0e44d9b56e30077a61440a4f8acce7f759b2` |
| g0 OneStep report | `6aa1ade4b973734fe8b61d64bcdddecf6f3fee269159e551a7d2cb834047243d` |
| Selected OneStep report | `bf13e99418f0685f47e6995feae20ae1a1ecb4ea90e2af865eea7221a9b0f648` |
| Evaluation runner | `1f8ed64baca38851a89a5febf1ef4c980356b93a5d1e98df7c6447baaea84d70` |

正式命令：

```bash
docker run --rm --gpus all --ipc=host \
  --user 1000:1000 --env HOME=/tmp/duel-home \
  --env PYTHONPATH=/workspace/7wd \
  --mount type=bind,src=$PWD,dst=/workspace/7wd \
  --mount type=bind,src=/tmp/seven-wonders-duel-dgx,dst=/workspace/build,readonly \
  --workdir /workspace/7wd --entrypoint python \
  seven-wonders-duel-dgx:25.11-v1 \
  tools/ai/run_neural_search_learner_ablation.py \
  --runner /workspace/build/duel_evaluation_runner --workers 3
```

## 出口

本轮证明 75/25 policy 权重是四档中唯一值得继续验证的配方，但尚未证明它
能稳定提升绝对对手强度。下一张票应复用密封 `demo-heavy` bundle，在全新
64-root 双座域独立复现 direct 和 OneStep；只有后手 OneStep 退化消失且
direct 继续为正，才授权用 75/25 配方生成新的流式自博弈。
