# Rapid v20 Screen：identity/performance GO、outcome NO-GO

状态：Rapid v20 最终 `NO-GO`。原 v7 candidate 的 bundle hash、policy ID 与 RNG
identity 均保持不变，C++ runtime freeze 通过性能门，但 16 个 fresh roots、32 个
同 root 双座位 games 的 overall 与两个 seat 均低于预注册 outcome 门槛。
Confirmation、Replication、Selection、Validation 与 Test 均未读取。

## Fresh 执行

- source commit：`f11b31a625e7cdfb8c1595ed59ff0693f2f8c051`，clean worktree；
- runner SHA256：
  `35509ffb0a0de099ec0ea8edf48c4f16a3ea8c1f1c1add6937298799a189c611`；
- candidate bundle / policy ID：
  `575b932892e9a1172104c4f3f0fb043f69e99b8aaf7ec1838e9317e451e583b1` /
  `6294786706653159703`；
- artifact root：
  `artifacts/ai-training/rapid-v20-strength/seed-20260805-v1/screen/`；
- run manifest SHA256：
  `a666bb419f988ea3a5b34f4405864a7d3f47e0fb2ca63c36b0bea4eca6818b9f`；
- armed marker SHA256：
  `061fb26cc6740a9c811ea950f8c748fd59136c535fc42d56fe8eb3dbccebe549`；
- evaluation report SHA256：
  `722c233458306276fad739555e4b9ac4c5e44d7ed5f9c8da9a4b760eeebf85c1`；
- terminal report SHA256：
  `fe82a91b2cd9656a91465e4f7ef3f9e590a56876ee8e3254cc431addbe6b70bc`。

## Outcome

| Gate | 实测 | 门槛 | 结果 |
|---|---:|---:|---|
| overall | `0.4375`（14–0–18） | `>=0.5625` | FAIL |
| candidate seat 0 | `0.4375`（7–0–9） | `>=0.5` | FAIL |
| candidate seat 1 | `0.4375`（7–0–9） | `>=0.5` | FAIL |

实际键集合精确等于 `[55168,55184) × {0,1}`，两个 seat 得分相同；已知先手优势
没有造成候选门槛误判。V18 与 v20 使用相同 candidate identity、不同 fresh roots，
两次 Screen 事后合计为 `33/64 = 0.515625`。该合计不是预注册 gate，不能用来挽救
v20，但说明 v18 的 `0.59375` 更像 16-root 小样本高波动，而非稳定 superiority。

## 性能与资源

| Policy | mean decision | P50 | P95 | max | 门槛 |
|---|---:|---:|---:|---:|---:|
| runtime-frozen candidate | `237.528 ms` | `239.325 ms` | `311.183 ms` | `819.985 ms` | P95 `<=500 ms` |
| Rapid v6 parent | `197.631 ms` | `201.135 ms` | `269.587 ms` | `725.417 ms` | P95 `<=500 ms` |

Peak RSS 为 `595,232 KiB < 4 GiB`，零非法动作、NaN、crash、OOM、fallback 或
identity mismatch。总耗时 `448.731 s`；runtime freeze 稳定解决性能，但未产生稳定
强度提升。

## 裁决

Rapid v20 不得进入 Confirmation、Replication 或 #33；不得追加或复用 root、修改
门槛或以 v18 单次 GO 覆盖本次失败。下一路线必须改善策略本身，而不是继续更换导出
identity 或只做性能工程。Development 可用于预注册的新训练/消融，下一 candidate
仍须使用全新 strength domains 与同 root 双座位门禁。
