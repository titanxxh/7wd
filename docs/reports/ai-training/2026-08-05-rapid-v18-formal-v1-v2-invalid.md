# Rapid v18 formal v1/v2：reproduction 前置门 INVALID

状态：两次均为基础设施 `INVALID`，不是 audit 或 strength `NO-GO`。两次都在
candidate lock 前停止；`candidate-lock.json`、`audit-report.json`、bundle 与全部
fresh strength root 均不存在。

## v1：跨进程 pretrain 行为漂移

- source commit：`417703a4eda4bd2acb34626c48e6461685fb85f0`；
- invocation：`5e92e290cebe46fa9a00398d9212636b`；
- elapsed：`109.79497488700144` 秒；
- failure SHA256：
  `a84662e4d1b38f4d58804da50603bebb8cc3292639fa0c2eb4e3a387d6b5a925`；
- artifact：`artifacts/ai-training/rapid-v18-formal/seed-20260805-v1/failure.json`。

第一 repetition 的 BGA NLL/accuracy 为 `1.4451730102 / 0.4541015625`，teacher
pairwise loss/accuracy/top-1 为 `0.8482570382 / 0.4704013615 / 0.2333984375`。
Pairwise accuracy 相对 reference 漂移约 `+0.0002218`，超过 pretrain 连续指标
`1e-4` 门，因此在 residual 与 candidate 前正确停止。同 source 原合同直接 v2
重跑，不修改容差。

## v2：双重复通过但 prototype exact 未定位

- source commit 同 v1；invocation：`ba9c32689697431d9491ff64d39e2fc4`；
- elapsed `253.97018835599738` 秒；failure SHA256
  `32b76400f90e8ee6871ee3d43031e4ab4d9a728c33dfac18ddb64778c5653af5`；
- artifact：`artifacts/ai-training/rapid-v18-formal/seed-20260805-v2/failure.json`；
- 两个 repetition 都完成 pretrain 与 64 residual updates；update 32/64 在两轮
  均显示 `passed=True`；
- 随后 `formal anchored reproduction differs`，在 candidate lock 前停止；
- 原 failure 仅保留 aggregate error，不能判定是 state hash、endpoint metric 或
  prototype view 的哪一字段不同。

因此不得据 v2 的 GO 日志打开 audit。v3 只在同一 reproduction 判定前写入两轮
pretrain/state/endpoint metric hashes 与 prototype 对照；原 exact 门不变。若仍失败，
诊断用于决定如何让跨脚本执行复现同一数学 recipe，不能事后改 candidate 门。
