# Rapid v19 Screen：性能 GO、outcome NO-GO

状态：Rapid v19 最终 `NO-GO`。Fresh Screen 的 16 个 roots、32 个同 root 双座位
games 全部完成；frozen candidate 与 parent 均通过 `500 ms` decision P95，RSS 也
合格，但总体及两个座位的 outcome 均低于预注册门槛。Confirmation、Replication、
Selection、Validation 与 Test 均未读取。

## Fresh 执行

- source commit：`e1af860638cb158f94f8b6d77fbf2c6787da88e8`，clean worktree；
- pinned image：`seven-wonders-duel-dgx:25.11-v1`；
- runner SHA256：
  `1aedba5dcd0af68fbec32c375e826e6f980d890390a8ce0bfe2828705e2077c8`；
- artifact root：
  `artifacts/ai-training/rapid-v19-strength/seed-20260805-v1/screen/`；
- run manifest SHA256：
  `36603deaeefa77498b74bbd3b5ce30b5f014bec3abb9e8fdee8430133adf0989`；
- armed marker SHA256：
  `8411f2adaaa594c1ac76aeed3f679a855b5c0600a4b089a29e5c7dfbfea36a12`；
- evaluation report SHA256：
  `db1a4e684b31b8b0b5e5ee2c35dbd24383700f9d88fe4a155e954d495c6ab01f`；
- terminal report SHA256：
  `68a4974da000abc5de6cb99e037c3b5398721a67554edaf5fbfe78dc60292015`。

执行命令：

```sh
docker run --rm --name 7wd-rapid-v19-screen-v1 \
  --user "$(id -u):$(id -g)" --ipc=host \
  -e PYTHONDONTWRITEBYTECODE=1 -e OMP_NUM_THREADS=1 -e MKL_NUM_THREADS=1 \
  -v /home/xxh/7wd:/workspace/7wd \
  -v /tmp/seven-wonders-duel-dgx-v6-retry:/workspace/build \
  -w /workspace/7wd seven-wonders-duel-dgx:25.11-v1 \
  python tools/ai/run_neural_search_frozen_screen.py \
  --runner /workspace/build/duel_evaluation_runner
```

## Outcome

| Gate | 实测 | 门槛 | 结果 |
|---|---:|---:|---|
| overall | `0.34375`（11–0–21） | `>=0.5625` | FAIL |
| candidate seat 0 | `0.375`（6–0–10） | `>=0.5` | FAIL |
| candidate seat 1 | `0.3125`（5–0–11） | `>=0.5` | FAIL |

每个 root 都以 candidate 交换 seat 0/1 各运行一局，实际键集合精确等于
`[54784,54800) × {0,1}`。因此约 `56.024%` 的历史先手优势没有被计作候选强度；
本次两个座位都失败，也不能由先后手偏差解释为 GO。

## 性能与资源

| Policy | mean decision | P50 | P95 | max | 门槛 |
|---|---:|---:|---:|---:|---:|
| frozen candidate | `239.538 ms` | `241.965 ms` | `309.864 ms` | `544.299 ms` | P95 `<=500 ms` |
| Rapid v6 parent | `198.867 ms` | `200.938 ms` | `269.255 ms` | `657.512 ms` | P95 `<=500 ms` |

Peak RSS 为 `605,656 KiB < 4 GiB`，零非法动作、NaN、crash、OOM、fallback 或
identity mismatch。总耗时 `453.673 s`，比 v18 Screen 的 `2,056.299 s` 缩短
`77.9%`；冻结解决了性能问题，但不能替代 fresh-root outcome gate。

## 裁决与下一边界

Rapid v19 bundle 不得进入 Confirmation、Replication 或 #33。不得复用本轮 roots、
增加样本挽救、修改阈值或以 v18 的 59.375% Screen 覆盖本次有效失败。Frozen
`policy.ts` 与 v7 logits/value bit-exact，但新 bundle hash 产生新的 policy ID，
而 neural search RNG 合同包含 policy ID；因此它不是完整搜索行为 identity-preserving
的部署替换。后续恢复若保留 v7 搜索行为 identity，应在 runtime 加载原 bundle 后
冻结执行图，并以新 runner、全新 root domain 和独立预注册重新验收。
