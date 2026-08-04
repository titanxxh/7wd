# Rapid v5 v2 Outcome/KL 恢复报告

日期：2026-08-04  
规格：[Rapid v5 v2：2-worker 资源恢复](../../specs/ai-training/2026-08-04-rapid-v5-v2-resource-retry.md)

## 最终裁决

- v2 正式裁决为有效 **`NO-GO`**：`signed-kl2` 通过 OneStep
  保护门，但未通过 direct 门。
- 运行从 `2026-08-04T12:59:40Z` 到 `13:56:53Z`，耗时
  `3,433.077s`（57 分 13 秒），早于 65 分钟硬截止。
- 2-worker 恢复成功：全部评估双方 decision P95 均远低于
  500 ms，peak RSS 约 612–638 MiB。
- 本轮不重训练、不抓取 replay、不生成 self-play，只复用 v1
  密封的三份 bundle。

终态报告 canonical SHA256 为
`f25c75040c79ad25418598df83a07622b9a9db45226160ab7b0eba2dcf56aa3d`，
文件 SHA256 为
`342c3a749574aa516939c6f3cbbf991acc7b982174de27824caa8a62635249cc`。

## Screen

screen 使用 `[51200,51216)`，每档 16 roots、每根交换座位，
共 32 局：

| Profile | 配对胜率 | 候选先手位 | 候选后手位 | 胜/和/负 | 候选/g0 P95 | Peak RSS | 结果 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| `winner-kl1` | 50.000% | 62.500% | 37.500% | 16/0/16 | 295.58 / 293.19 ms | 637,256 KiB | 后手门失败 |
| `signed-kl1` | 50.000% | 62.500% | 37.500% | 16/0/16 | 303.65 / 292.79 ms | 634,640 KiB | 后手门失败 |
| `signed-kl2` | **68.750%** | 81.250% | 56.250% | 22/0/10 | 300.47 / 296.35 ms | 635,800 KiB | **入选** |

screen SHA256 为
`9c79b682e57d6ffe3660e430f32cea39a016c827276f76b927cf54ab26df9722`。
选档只在三项全部密封后执行。

## Confirmation

confirmation 使用新的 `[51328,51360)`，每项 32 roots / 64 局，
三项完全同根同座：

| 比较 | 配对胜率 | 候选先手位 | 候选后手位 | 胜/和/负 | 候选/对手 P95 | Peak RSS |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `signed-kl2` vs g0 | **48.4375%** | 46.875% | 50.000% | 31/0/33 | 367.33 / 373.14 ms | 637,976 KiB |
| g0 vs OneStep | 42.1875% | 40.625% | 43.750% | 27/0/37 | 356.84 / 146.01 ms | 616,772 KiB |
| `signed-kl2` vs OneStep | 42.1875% | 37.500% | 46.875% | 27/0/37 | 265.99 / 130.35 ms | 612,200 KiB |

| 门 | 预注册要求 | 实测 | 裁决 |
| --- | --- | --- | --- |
| Direct | overall `>=51.5625%`，两座均 `>=46.875%` | 48.4375%，46.875% / 50.000% | **失败** |
| OneStep delta | overall `>=0`，两座均 `>=-3.125pp` | `0pp`，`-3.125pp / +3.125pp` | 通过 |

`signed-kl2` 在 16-root screen 比 g0 多 6 胜，但在新 32-root
confirmation 反而少 2 胜。因此 screen 的 68.75% 不能解释为
可复现的强度提升。与 v3/v4 不同，强 g0 KL 保护确实把
OneStep 总体退化从 -6.25pp / -8.59pp 收窄到 0；但这只证明
“不忘”，没有证明“变强”。

## 先手优势与解释边界

现有准入实战数据的先手胜率为 56.024%。screen 中前两档的
62.5% / 37.5% 分座差说明小样本必须保留座位门。正式评估在每个
相同 root 交换座位，OneStep delta 还在相同 root/座位中二次配对，
因此固定先手优势无法制造 direct 或 OneStep 增量。

## 合同、Hash 与命令

| 合同 | 值 |
| --- | --- |
| Source commit | `0f71fb3` |
| Run manifest | `47729bc0e3e69e27b61038b882a4295d3af270df814a88cb73b9fddd94596697` |
| Screen armed | `42efc2bea430cc1862f913e7e1222c5f44fa609d0cc1018a01b9b214bb683670` |
| Confirmation armed | `90234e4622017939aa2e7cb0512088b00587f756ea578109e77061fdb23d20ec` |
| `winner-kl1` screen | `d37d8a53b676a66e5e0726c34fdff2b968f4ecce0131d03217d7959571a2b3b1` |
| `signed-kl1` screen | `991e4fb7cb1b737455258872798e722851ab71aa2d1fe5e061a7df52bbbf6523` |
| `signed-kl2` screen | `5efde806b36cc8fb71013b460175bbb89c4ca71dfd3c6b7f88dd4263402b983e` |
| Direct confirmation | `a0322ec6ab9a0fd85ac8583c18ac42ceeb6c4222f416479fb0cc8135442a8a10` |
| g0 vs OneStep | `449be536034e8c4725b217708e77b886b72fd2d242f7495df9d47697966d9e61` |
| Selected vs OneStep | `3cf63f16be395b4a2842efefb1f50a6a9e392bf4e2b98dfc6feff5c09d7a3277` |
| Evaluation runner | `1738a2c9a99f222cd7a7e5a40153d2e542699a491f576a627ea5502ec6d9b658` |

正式命令：

```bash
docker run --rm --gpus all --ipc=host \
  --user 1000:1000 --env HOME=/tmp/duel-home \
  --env PYTHONPATH=/workspace/7wd \
  --mount type=bind,src=$PWD,dst=/workspace/7wd \
  --mount type=bind,src=/tmp/seven-wonders-duel-dgx,dst=/workspace/build,readonly \
  --workdir /workspace/7wd --entrypoint python \
  seven-wonders-duel-dgx:25.11-v1 \
  tools/ai/run_neural_search_recovery.py \
  --runner /workspace/build/duel_evaluation_runner --workers 2 --retry-v2
```

run manifest 记录 v1 比赛 payload、replay heldout、Selection、Validation 和 Test
均未读取。

## 出口

同一 g1 shard 上的 64-update 轻量变体扫描停止，后续不得再用
16-root screen 的单次高分授权自博弈。下一张学习恢复票应保留
`signed-return + KL(pi_g0||pi_candidate)` 的不忘机制，但必须引入
尚未利用的现有轨迹多样性，并直接用至少 32-root 双座确认，
不再从同一 shard 做标量 loss 变体。
