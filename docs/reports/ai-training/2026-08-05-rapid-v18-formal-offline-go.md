# Rapid v18 formal 18A：audit 与 bundle GO

历史说明：本报告记录 v6 离线 GO。其 runner 尚未注册 anchored strength 域，首次
18B 在零对局处 `INVALID`；正式 strength 输入已由
[v7 runner recovery GO](2026-08-05-rapid-v18-formal-v7-runner-recovery-go.md)
替代。v6 结果不再授权读取 strength root。

状态：18A `GO`。正式 v6 从零完成两次训练，内部 state/metrics 逐 bit 一致；
candidate lock 后首次读取的 audit 两轮精确一致并通过全部九个门。组合 TorchScript、
Python/C++ bundle validator、真实搜索和 8,192-state parity 全部通过。Fresh
screen/confirmation/replication、Selection、Validation、Test 均未读。

- source commit：`2325219469ee8d3073588de8f1a9dcb7952eead9`，clean worktree；
- pinned runner SHA256：
  `3ed7ae9b5d86d86e70988250bea1361f9209baf893877f914b51d6cc655fb749`；
- invocation：`a117c250ea284f648ab88c8c1859d862`，退出状态 `0`；
- report SHA256：
  `5ff5d3fdbed1aa2663ca5231f0c01e05101c43d683e340e650084cfc638d9b9a`；
- candidate lock SHA256：
  `b5f0e2e1fbd853c458dc081d3c5d00217157997718a257fa474122d7f92a5100`；
- audit report SHA256：
  `a63ccfba6cc4876817383102d282988bbd9de9bcf9582e50b51d349220c0f547`；
- artifact：`artifacts/ai-training/rapid-v18-formal/seed-20260805-v6/`；
- elapsed `280.76323607799713` 秒；process peak RSS `5,974,820 KiB`，
  cgroup peak `5,736,722,432` bytes；
- bundle SHA256：
  `a0b86780b440c9d4b55dfbd847606d0ea2d2a03a7f7e29e7c3f381bf8d38d633`；
  policy ID `11581120244260850132`；policy.ts SHA256
  `c39f971fed04f2145f09f9907ccad4b005cd9712fc71e177732f243bad9bdda4`。

## Formal reproduction

两次 run 排除时间/peak memory 后完全相同，selected 都是 update 64：

- model state `1402fc7fc1907fd3c49e9d828ba2283afb6d3d50d1721280654f14de45fc7cb7`；
- residual scale `-0.13169921934604645`；
- update 32/64 都通过全部 control 门；
- 相对 prototype 的行为等价门通过，formal 实际 state 只在 candidate lock 中冻结，
  没有拿跨进程 Inductor 参数 bytes 冒充稳定身份。

## Fresh audit

Audit 固定读取 2,048 BGA + 2,048 四代等额 preference samples。两次 candidate
metric 完全一致：

| 指标 | Frozen v6 | v18 | 改变 | 门 |
|---|---:|---:|---:|---|
| BGA NLL | 0.9966953 | 0.9972879 | +0.0005926 | <= +0.005 |
| BGA accuracy | 66.016% | 66.357% | +0.342pp | >= -0.25pp |
| Teacher pairwise loss | 1.0602777 | 1.0085249 | -4.881% | <= -2% |
| Pairwise accuracy | 47.672% | 48.772% | +1.100pp | >= +0.5pp |
| Teacher top-1 | 23.535% | 24.121% | +0.586pp | >= +0.25pp |

Teacher argmax changed `3.125%`；BGA/teacher KL
`0.0017402782 / 0.0018411037`。全部九个 audit gate 在两轮均为 true。

## Bundle 与 runner

Manifest schema v2、candidate kind `neural_search_deterministic`、architecture
`anchored-structured-residual-v1`、search `release-search-v1`。旧 Dense bundle
仍通过回归；未知 architecture 被 Python/C++ 同时拒绝。

CPU eager/TorchScript 在 control+audit 共 8,192 个冻结状态上 logits/value
逐 bit 相同，argmax/非法 mask 完全一致，最大绝对误差 `0`。同一 Clang 17 runner
的 `bundle-contract`、`bundle-search-contract`、`bundle-route-parity` 均 `ok=true`；
真实搜索使用 16 worlds、256 simulations、全部 root actions，parallel/sequential
decision 一致。

## 出口

18A GO 只允许相同 immutable bundle 打开一次预注册 screen；它还不是实战强度
或 #33 Rapid seed GO。约 `56.024%` 的先手优势继续由同 root 双座位和分座位门
消除。任何 strength 失败立即关闭 v18，不追加 root 或回到 audit 调参。
