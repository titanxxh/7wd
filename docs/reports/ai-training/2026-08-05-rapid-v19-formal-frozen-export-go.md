# Rapid v19 formal frozen export：19A GO

状态：`GO`。Rapid v18 v7 candidate 仅通过 `torch.jit.freeze` 导出为新 bundle；
没有训练、重抓 replay、生成 logical game、读取 v18 per-game payload，亦未读取任何
v19 Screen、Confirmation、Replication、Selection、Validation 或 Test root。

## Fresh 执行

- source commit：`2dd7841af0ef39ca3714a2494128efa49ecc3edb`，clean worktree；
- pinned image：`seven-wonders-duel-dgx:25.11-v1`；
- runner SHA256：
  `1aedba5dcd0af68fbec32c375e826e6f980d890390a8ce0bfe2828705e2077c8`；
- artifact root：
  `artifacts/ai-training/rapid-v19-frozen-export/seed-20260805-v1/`；
- command：

```sh
docker run --rm --name 7wd-rapid-v19-export-v1 \
  --user "$(id -u):$(id -g)" --ipc=host \
  -e PYTHONDONTWRITEBYTECODE=1 -e OMP_NUM_THREADS=1 -e MKL_NUM_THREADS=1 \
  -v /home/xxh/7wd:/workspace/7wd \
  -v /tmp/seven-wonders-duel-dgx-v6-retry:/workspace/build \
  -w /workspace/7wd seven-wonders-duel-dgx:25.11-v1 \
  python tools/ai/run_neural_search_frozen_export.py \
  --runner /workspace/build/duel_evaluation_runner
```

Formal report SHA256：
`2d7b9c51435802de5f9fede22e45a055d7136d6815a9e1fe81aefcd5b2080a25`；
export lock SHA256：
`284135694b0bd1b749f2a7fb877c6c03fd62e4b6adcadf29920316293a4c6c7e`。

## Frozen identity 与 parity

| Artifact | SHA256 / ID |
|---|---|
| original v7 bundle | `575b932892e9a1172104c4f3f0fb043f69e99b8aaf7ec1838e9317e451e583b1` |
| frozen bundle | `b3cebb60e14af064efa7bcf858e6c02df81f1e816c209b470f2cf3ed2e1cacea` |
| frozen `policy.ts` | `c05fd46ec5c21d7023df7f19cf4c514be3b026b5da46f04bc0297bc50f3c2159` |
| frozen policy ID | `12956499202762535012` |
| parity report | `e706edd2187a1c157bb48d3240cc0fa0e024779f55ed593d4a9ecf407b34fc56` |

Control 与 audit 共 `8,192` 个状态的 legal logits、actor value、argmax 与 illegal
mask 全部逐元素 bit-exact，maximum absolute error 为 `0.0`。Bundle 保持原
checkpoint、training mix、`anchored-structured-residual-v1` architecture 与
`release-search-v1` search contract；唯一转换是 `.eval()` 后
`torch.jit.freeze(module)`。

## CPU forward benchmark

Benchmark report SHA256：
`6d02aac283b994e3374538fc270d1e788dd209f6fe8506ce6a1c1ed12e8f6b65`。
固定 256 个 BGA control 状态、CPU 单线程、各 8 次 warmup 的结果：

| Graph | mean | P50 | P95 | max |
|---|---:|---:|---:|---:|
| original | `35.986 ms` | `36.156 ms` | `36.468 ms` | `36.870 ms` |
| frozen | `2.783 ms` | `2.778 ms` | `2.821 ms` | `2.918 ms` |

P95 speedup 为 `12.927x`，同时通过 frozen P95 `<=4 ms` 与 speedup `>=4x`。
全部 512 个原始 ns 样本保存在 benchmark report 中。

## Runner、资源与出口

Runner report SHA256：
`f7c5d770816eae2a150e86eb3545468a3c3b908a6a0ba9e7b96a2a6cd269699c`。
`bundle-contract`、`bundle-search-contract`、`bundle-route-parity` 全部 `ok=true`；
三组 v19 root domain 的 zero-count CLI gate 全过，但没有产生任何 root game：

- Screen `[54784,54800)`；
- Confirmation `[54912,54944)`；
- Replication `[55040,55104)`。

总耗时 `37.726 s < 120 s`，process peak RSS `1,785,476 KiB < 8 GiB`。19A
因此授权只读 v19 Screen。Frozen bundle 尚未取得 Confirmation、Replication 或
#33 资格；后续 outcome 继续使用同 root 双座位及分座位门禁，避免把约 `56.024%`
的既有先手优势当作候选强度。
