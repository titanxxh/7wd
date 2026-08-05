# Rapid v20 identity-preserving runtime freeze：20A GO

状态：`GO`。C++ runtime 对原 Rapid v18 v7 anchored bundle 的内存 module 应用
`torch::jit::freeze`，但磁盘 manifest、`policy.ts`、bundle hash、policy ID、search
contract 与 RNG identity 均保持不变；Rapid v6 dense parent 不转换。没有保存新模型、
训练、重抓 replay、生成 logical game 或读取任何 v20 strength root。

## Fresh 执行与 identity

- source commit：`0ae46cc42f2282ef79f4fdddd319c9f522893c2e`，clean worktree；
- runner SHA256：
  `35509ffb0a0de099ec0ea8edf48c4f16a3ea8c1f1c1add6937298799a189c611`；
- artifact root：
  `artifacts/ai-training/rapid-v20-runtime-freeze/seed-20260805-v1/`；
- formal report SHA256：
  `7d5611840cf3f176707d37a7b0bcee2400f2a956a061fdaa62a44a8c0f55d340`；
- runtime lock SHA256：
  `474603322dbac54c690525293ca0f582abec54566c730b9e00e2ba0b315641f7`。

执行命令：

```sh
docker run --rm --name 7wd-rapid-v20-formal-v1 \
  --user "$(id -u):$(id -g)" --ipc=host \
  -e PYTHONDONTWRITEBYTECODE=1 -e OMP_NUM_THREADS=1 -e MKL_NUM_THREADS=1 \
  -v /home/xxh/7wd:/workspace/7wd \
  -v /tmp/seven-wonders-duel-dgx-v6-retry:/workspace/build \
  -w /workspace/7wd seven-wonders-duel-dgx:25.11-v1 \
  python tools/ai/run_neural_search_runtime_freeze_formal.py \
  --runner /workspace/build/duel_evaluation_runner
```

Runner runtime contract 的结果：

| Policy | bundle SHA256 | policy ID | runtime transform |
|---|---|---:|---|
| v7 candidate | `575b9328…e583b1` | `6294786706653159703` | `torch-jit-freeze-v1` |
| Rapid v6 parent | `a5432019…95b31` | `11908397134659862977` | `none-v1` |

原 candidate `policy.ts` SHA256 仍为
`8daf54b72d2de6ba60e7393a95ab085e95eb5614281390a7ab9567f7c9fbb418`；
runtime transform metadata 不进入 bundle identity 或 RNG。

## Parity 与 CPU benchmark

Parity report SHA256：
`cd34dfe2da0c6f90f9fc14c65a547da76de071a4b67ff15b3c9d25a9c2d69c58`。
V7 control+audit 共 `8,192` 个状态的 legal logits、actor value、argmax 与 illegal
mask 全部 bit-exact，maximum absolute error 为 `0.0`。

Benchmark report SHA256：
`c051dcce9b264fe1d086fba7ca0f17c505e942e9cd03361e5dd5a958f29ede62`。
固定 256 个 BGA control 状态、CPU 单线程、各 8 次 warmup：

| Graph | mean | P50 | P95 | max |
|---|---:|---:|---:|---:|
| raw v7 | `39.299 ms` | `39.507 ms` | `39.967 ms` | `40.490 ms` |
| runtime-frozen | `2.882 ms` | `2.875 ms` | `2.914 ms` | `3.549 ms` |

P95 speedup 为 `13.715x`，通过 `<=4 ms` 与 `>=4x` 两个门。全部 512 个 ns
样本已封存。

## Runner、资源与出口

Runner report SHA256：
`4a44bbd8f99b66669299c1b1cffd5218f4dceb00803434d7c3b4ea172b2827a0`。
原 v7 bundle 的 `bundle-contract`、`bundle-search-contract`、
`bundle-route-parity` 全过；三组 v20 root-domain zero-count CLI gate 全过但没有生成
root game：

- Screen `[55168,55184)`；
- Confirmation `[55296,55328)`；
- Replication `[55424,55488)`。

总耗时 `40.785 s < 120 s`，process peak RSS `1,721,944 KiB < 8 GiB`。20A
只授权 v20 Screen；Confirmation、Replication、Selection、Validation 与 Test 仍未
读取。后续继续使用同 root 双座位及分座位门禁控制已知先手优势。
