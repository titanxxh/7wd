# Rapid v18 formal v3：跨进程 state 诊断 INVALID

状态：`INVALID`，停止于 candidate lock 前；audit、bundle、strength 均未读。

- source commit：`5be53df20833f548c6dd877767f128003dfa5ec2`；
- invocation：`dadc623b16da4be9bb2633fd66854643`；
- elapsed：`251.85764370299876` 秒；
- failure SHA256：
  `c49b3f0a928bedabf478dd92c62e8d0d7a978e93c29a5fa17820691df6ca07ed`；
- diagnostic SHA256：
  `33a01e9da5cc2c8fd3134d32128e56b3fbf16dd68bb15607babb952c56499909`；
- artifacts：`artifacts/ai-training/rapid-v18-formal/seed-20260805-v3/`。

两次 formal run 的 reproducible view 完全相同：pretrain state
`877a8a36…10eba`，selected update 64 state `ac6473f8…26575`，所有 endpoint
state/metrics 都逐字段一致。两轮 update 32/64 都通过全部 control gates。

与 prototype 比较时，所有 BGA accuracy、teacher top-1、argmax changed、sample
count、endpoint pass 和 selected update 完全相同。七个 endpoint 的最大偏差为：

- BGA NLL `<1.70e-6`；teacher pairwise loss `<4.96e-6`；
- weighted pairwise accuracy `<4.90e-6`；BGA/teacher KL `<1.71e-7`；
- residual scale `<1.72e-5`。

但 pretrain 与 endpoint state SHA 均不同，证明 `torch.compile` 跨独立进程的参数
bytes 不是可移植身份，即使同一进程两次训练逐 bit、离散行为和机械判定完全一致。
因此 v4 在任何 audit payload 读取前冻结行为等价合同：formal 内两轮仍逐 bit；
相对 prototype 连续 endpoint 指标 `<=1e-5`、scale `<=2e-5`，所有离散行为与门
完全相同。这个修复不修改训练 objective 或任何候选/audit/strength 阈值。
