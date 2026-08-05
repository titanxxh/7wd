# Rapid v18 strength v2：outcome GO、性能 NO-GO

状态：Rapid v18 strength 最终 `NO-GO`。Screen 的 16 个 fresh roots、32 个双座位
games 全部完成，outcome 超过预注册阈值；但 candidate decision P95 为
`2,028.779 ms`，超过 `<500 ms` 发布硬门。通用 strength report validator 在正式
Screen report 落盘前抛出性能错误，terminal artifact 记为 `INVALID`；这不授权重跑
已消费 roots，也不改变候选性能不合格的工程结论。Confirmation/Replication 均未
arm 或读取。

## 身份与终端

- strength source commit：`2b2d5b95260c8dd59b892df5eeaecd2ba2083611`；
- offline report SHA256：
  `840e5d119c2aea5b27d4ff8dee76a3d0a9bd1636487620b05bc5dd849d3bd926`；
- candidate bundle SHA256：
  `575b932892e9a1172104c4f3f0fb043f69e99b8aaf7ec1838e9317e451e583b1`；
- runner SHA256：
  `e7c36344c43db8f1423f5bbe49abf541f3c69b55e1f174f6b72f8e6212d7ee8c`；
- run manifest SHA256：
  `5d3b327e7dd873a29a1dc3f863677c81465b504238e1b2406d77dc858eb94775`；
- terminal report SHA256：
  `a5f19f24ca02904488f2503a6ab00871c5992bff19fc108f119ec75aa4c68f6c`；
- reconstructed Screen report SHA256：
  `7b8bf4653d8b15f14a02dd4d564a18b8d1292330a27a4a961e4d0b53e570a3f8`；
- elapsed：`2,056.299 s`；terminal reason：
  `strength report candidate exceeded the 500 ms decision P95`。

Artifact：`artifacts/ai-training/rapid-v18-strength/seed-20260805-v2/`。16 个
root shards 完整存在；`evaluations/screen/reconstructed-report.json` 只从这些 sealed
shards 合并，没有再次执行 runner。`confirmation/armed.json` 不存在。

## Screen 结果

| 指标 | 结果 | Gate |
|---|---:|---:|
| Overall paired mean score | 59.375% | >=56.25% |
| Candidate seat 0 | 56.25%（9-0-7） | >=50% |
| Candidate seat 1 | 62.50%（10-0-6） | >=50% |
| Candidate decision P95 | 2,028.779 ms | <=500 ms |
| Parent decision P95 | 353.314 ms | <=500 ms |
| Candidate decision mean | 1,772.489 ms | report-only |
| Peak RSS | 1,270,956 KiB | <4 GiB |

Outcome 三项全部通过，先手优势不能制造该结果：每个 root 都交换座位，两个绝对
candidate seat 也分别通过。性能不是边缘失败，candidate P95 是上限的约 `4.06x`；
因此不允许以 outcome GO 进入 Confirmation。

## 归因

Anchored policy 的 parent Dense forward 与 structured residual 都在每次 search
inference 执行。Structured residual 的 `_action_keys()` 只依赖冻结参数，却在
scripted module 的每次 forward 重做 4,512 个 action 的 embedding、argument 聚合与
MLP projection；一次 decision 有最多 257 次 inference，该固定成本被反复放大。

相同 `policy.ts` 的只读诊断：

- 随机 shape-correct 单状态、1 thread：parent `1.769 ms`，原 candidate
  `32.955 ms`，`torch.jit.freeze` candidate `2.659 ms`；
- 正式 8,192 control+audit 状态：freeze 后 logits/value 逐 bit 相同，maximum
  absolute error `0`；
- `torch.jit.optimize_for_inference` maximum error `2.861e-6`，不满足 bit-exact，
  明确淘汰；
- 256 个真实 BGA control 单状态、1 thread：原 candidate forward P50/P95
  `14.831/15.216 ms`，frozen 为 `2.759/2.928 ms`，P95 speedup `5.197x`，全部
  logits/value bit-exact。

归因结论是导出图未冻结，而不是训练、内存、非法动作或 first-player bias 失败。

## 出口

Rapid v18 bundle 不得发布、进入 #33 或读取 Confirmation/Replication。下一路线只
允许把同一 v7 TorchScript 做 `torch.jit.freeze`，不用
`optimize_for_inference`，并在正式 8,192-state bit-exact、真实 runner contract 与
全新 root 域重新资格。Frozen 文件会改变 bundle hash/policy ID，因此它是 Rapid
v19 新 candidate，不能把 v18 outcome 当作 v19 strength 证据。
