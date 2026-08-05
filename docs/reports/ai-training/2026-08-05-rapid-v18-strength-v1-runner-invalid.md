# Rapid v18 strength v1：runner root registry INVALID

状态：基础设施 `INVALID`，不是强度 `NO-GO`。Screen 已先写 read-once armed
证据，但 runner 在启动第一个 root game 前拒绝 evaluation set；root shard 数为
`0`，因此 `[54400,54416)` 没有产生任何对局，Confirmation 与 Replication 均未
arm 或读取。

## 冻结证据

- strength source commit：`46ad691a6b4817c16a3dcfa17c68eda7e4e777f8`；
- runner SHA256：
  `3ed7ae9b5d86d86e70988250bea1361f9209baf893877f914b51d6cc655fb749`；
- offline report SHA256：
  `5ff5d3fdbed1aa2663ca5231f0c01e05101c43d683e340e650084cfc638d9b9a`；
- candidate bundle SHA256：
  `a0b86780b440c9d4b55dfbd847606d0ea2d2a03a7f7e29e7c3f381bf8d38d633`；
- run manifest SHA256：
  `6f656fd9eb518a94a04141f7f47864e4d7d770c74382068ad289be2a87f6f870`；
- terminal report SHA256：
  `20610e80478e9458320324cb717c9d8fdcad94c10549bda6f36f843bef58606b`；
- elapsed：`3.861469 s`；reason：
  `evaluation runner failed: unknown evaluation set`。

Artifact：
`artifacts/ai-training/rapid-v18-strength/seed-20260805-v1/`。目录只包含
run manifest、screen armed、evaluation scratch manifest 与 terminal report；
`evaluations/screen/scratch/roots/` 下文件数为 `0`，没有 screen report。

## 归因与回归

Python `ROOT_DOMAINS` 已包含 anchored Screen/Confirmation/Replication，但 C++
`EvaluationSet`、parser、反向名称与 root-domain switch 都停在 public-age router。
因此 Python root registry tests 通过，而真实 runner 返回 `unknown evaluation set`。

修复提交 `5401b53` 补齐三组 C++ 域，并把真实 runner CLI 的 zero-root domain
拒绝加入 `duel_evaluation_runner_contract_test`。修复后的最小复现稳定返回
`runner accepts learner-anchored-structured-v1-screen roots only`；fresh CTest：

- `duel_evaluation_protocol_test`：PASS；
- `duel_evaluation_runner_contract_test`：PASS；
- `duel_frozen_policy_bundle_contract_test`：PASS。

新 runner SHA256 为
`e7c36344c43db8f1423f5bbe49abf541f3c69b55e1f174f6b72f8e6212d7ee8c`。

## 恢复边界

旧 18A report 与 bundle 绑定旧 runner，不能在 strength 阶段静默替换。下一步从
clean commit 在全新
`artifacts/ai-training/rapid-v18-formal/seed-20260805-v7/` 完整重做两次训练、
candidate lock、fresh audit、bundle、8,192-state parity 与全部 runner gates；
formal report 还必须封存三组 C++ root-domain CLI 证据。只有新 18A `GO` 才能从
全新 strength v2 output 使用相同、仍未消费的 roots。不得改 recipe、数据、seed、
search、阈值或 root 域。
