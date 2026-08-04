# Rapid v4 Demo-heavy 独立强度复现报告

日期：2026-08-04  
规格：[Rapid v4：Demo-heavy 独立强度复现](../../specs/ai-training/2026-08-04-rapid-v4-demo-heavy-replication.md)

## 最终裁决

- 正式裁决为有效 **`NO-GO`**：75% demonstration / 25% self-play
  policy weight 的 `demo-heavy` 配方既未复现 direct 强度，也明显弱于
  OneStep。
- 运行从 `2026-08-04T11:35:54Z` 到 `12:28:38Z`，耗时
  `3,163.931s`（52 分 44 秒），早于 65 分钟硬截止。
- 本轮不训练、不重新抓取或转换 replay；只读取已密封的 g0 与
  Rapid v3 `demo-heavy` bundle。
- 不授权新的流式自博弈、跨 seed、Selection、Validation、Test 或发布。

终态报告 canonical SHA256 为
`1527991af37aaf62346cb527b76872a57f2f2997a3c0de9f63520aec5d706c7f`，
文件 SHA256 为
`8e31bdd50280025ad8529194474e9e8a115e8de865e4dfb96ce3587ec5d02069`。

## 独立 64-root 结果

`learner-replication-v1=[50800,50864)` 使用三项完全相同的 root
和座位；每项 64 roots，每根交换座位，共 128 局。

| 比较 | 配对胜率 | 候选先手位 | 候选后手位 | 计数（胜/和/负） | Peak RSS | 候选/对手 P95 |
| --- | ---: | ---: | ---: | --- | ---: | ---: |
| `demo-heavy` vs g0 | 52.34375% | 54.6875% | 50.0000% | 67/0/61 | 645,520 KiB | 399.66 / 387.68 ms |
| g0 vs OneStep | 46.8750% | 50.0000% | 43.7500% | 60/0/68 | 605,788 KiB | 357.45 / 166.35 ms |
| `demo-heavy` vs OneStep | 38.28125% | 39.0625% | 37.5000% | 49/0/79 | 609,452 KiB | 359.73 / 146.38 ms |

| 门 | 预注册要求 | 实测 | 裁决 |
| --- | --- | --- | --- |
| Direct | overall `>=55%`，两座严格 `>50%` | 52.34375%，54.6875% / 50.0000% | **失败** |
| OneStep delta | overall `>=0`，两座均 `>=-3.125pp` | `-8.59375pp`，`-10.9375pp / -6.2500pp` | **失败** |
| 资源 | 双方 P95 `<=500 ms`，RSS `<4 GiB` | 三项全部通过 | 通过 |

Rapid v3 在 32 roots 上观察到的 59.375% direct 没有在这个事前
冻结的新 64-root 域复现。新域中 direct 只比 g0 多 3 胜，候选
后手位恰为 50%；对 OneStep 则比 g0 少 11 胜，两座都退化。

## 先手优势与解释边界

现有 1,519 局准入实战数据的先手胜率为 56.024%，等 Elo
logistic 工作估计为 56.739%（约 +47.1 Elo）。先手优势确实存在，
但本轮每个 root 让候选和对手交换座位，并在相同 root/座位上
计算 `demo-heavy - g0` 的 OneStep 增量。因此固定先手优势不会制造
-8.59375pp 差值，也不能解释两座都为负的结果。

## 合同与隔离

| 合同 | 值 |
| --- | --- |
| Source commit | `a60de52c7a80f87c985512f7853d01321bd961e2` |
| Run manifest | `494a77ef8fd233fb57be241981d8ee13666e1af24102adc0b8c7e60a1aa49ce0` |
| Armed marker | `fb20f5896f686dc12ea51b69f940dcd316573df3db62b501da7291fd839cbedb` |
| Candidate bundle | `3ad732c8cf99d34b718767719be15c86987c67f9e97e364a6fe8b694d88098e6` |
| g0 bundle | `41be5a08402cdf405d767783c6a3d121e88610ecbbfa5d937db8c601f0d0a776` |
| Candidate vs g0 | `1c623c53195ebae04ba3fadbf2cd76db84e7da7c0e8669ddf043ffcb86a63cb7` |
| g0 vs OneStep | `04f0dacea58eebcba7254d9c9a2b06efe4eb5044ac75ed7fb874f75da634e24f` |
| Candidate vs OneStep | `86812b7cba23709adf77043025c9112cbf1616bc68f4ffd612e255e965ebc76f` |
| Evaluation runner | `d3f49b54c5c43536230f793aaf13a1e079f1aebe96277cec1d9049c5dae4982b` |

Run manifest 记录 replay heldout、Rapid v2/v3 比赛 payload、Selection、
Validation 和 Test 均未读取。根域 cardinality、策略/bundle/runner/
protocol hash、有限数值、read-once marker 和 65 分钟截止均通过。

正式命令：

```bash
docker run --rm --gpus all --ipc=host \
  --user 1000:1000 --env HOME=/tmp/duel-home \
  --env PYTHONPATH=/workspace/7wd \
  --mount type=bind,src=$PWD,dst=/workspace/7wd \
  --mount type=bind,src=/tmp/seven-wonders-duel-dgx,dst=/workspace/build,readonly \
  --workdir /workspace/7wd --entrypoint python \
  seven-wonders-duel-dgx:25.11-v1 \
  tools/ai/run_neural_search_replication.py \
  --runner /workspace/build/duel_evaluation_runner --workers 3
```

## 出口

75/25 权重只是小样本偶然受益的可能性已不能忽略，该路线停止。
下一张恢复票必须改变学习机制，不得再以 demonstration/self-play
的标量权重重跑；在写入新合同前，需先排除与旧 value-only、独立
value encoder 和已失败的 shrinkage 路线重复。
