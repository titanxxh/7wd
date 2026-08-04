# Rapid v11：固定半步的 OneStep 方向 NO-GO

## 结论

Rapid v11 精确重现并锁定 `alpha=0.5` 候选，fresh final-audit、16-root screen、
OneStep paired delta、性能和资源门均通过；但 32-root direct confirmation 总体
为 `0.484375`，低于 `0.515625` 门槛，seat 0 为 `0.40625`，也低于
`0.46875` 门槛，因此得到有效 `NO-GO`。seat 1 为 `0.5625`，通过座位门。

这张票证明半步解决了 v10 的分布校准冲突，并把 OneStep 学习信号泛化到全新
audit 和全新比赛 roots；它没有证明候选整体强于 g0。改进具有明确座位不对称：
对 OneStep 相对 g0 的 paired delta 为总体 `+0.0625`、seat 0 `-0.03125`、
seat 1 `+0.15625`。不得把通过 audit/OneStep 或 screen 解释为正式 GO。

## 正式身份与退出状态

- source commit：`8c7728585a86e1f50992697270c62b2185378c59`；
- profile：`one-step-halfstep-v1`，固定 `alpha=0.5`；
- pinned image：`seven-wonders-duel-dgx:25.11-v1`，image ID
  `sha256:5eaae3d547b5b7fcb2e3bffb47eb51b320ca3f4ea639cec9fead199c3444fa13`；
- evaluation runner SHA256：
  `80d2d5f8afd083b1ec61d6248abd8ca4c56a4994d9a77ec00847fb1c93bbcb62`；
- run manifest SHA256：
  `2f630bc6cf311e7c9d123f8bf1b6ee1ff698abac525a3bd8c3de4ea84c3d6f99`；
- terminal report SHA256：
  `a7104a27ff33858a1df27404d83d842980e6ec0ab563cc09fd41d0d293a1a9e6`；
- detached systemd invocation：`c60509203a1e47ea812383b4f024611d`，
  result `success`、exit status 0；
- 总耗时 2,271.722 秒（37.86 分钟），低于 65 分钟上限；无 OOM、invalid、
  NaN、非法动作、assert 或 crash。

## 固定候选与锁

正式运行直接复用 v10 的 split、sidecar 和 private index，未重新抓 replay、
重标 sidecar 或生成新逻辑对局。两次独立构造都使用相同首批样本：

- BGA 1,024 samples，reference batch SHA256
  `def5f81ade3802d4609e947c7e4f21f43504653c10db3d10ad5f5dd5186107c5`；
- teacher 1,024 samples，reference batch SHA256
  `2af6009a5cdb24606dc5e1fdb0f4803ee5140951a373c9056ab08afcb3af3714`。

完整一步 model SHA256 为
`58b39270d0600992ac7ab11ecd667b57f0fcd04c8586e699ff7527dd11a75036`，direction
optimizer SHA256 为
`2e104447d36ff9cc609343b4fb55e68a876582790df1b197e355c85f6a025b05`。两次半步
候选完全一致，model SHA256 为
`bdaa8a45a2f48e10d91eb103c8b6464c967a4dcb5958922bbb576ec82e6b0a72`；value
前后均为
`29a6d5c2a6c2c64b72e3f217db77f5b95962406903a42214445d0be3f53b2945`。

construction report SHA256 为
`4183037f4e055e9057c7587dabbaaeae70a5f9010a2b3044efdaa054fbe24d3b`，candidate
lock SHA256 为
`41ac46c72d8ec8653750496cce885cd016bcfb0324ea5fadff78c22493dec4e4`。lock 在
任何 audit probe 前写入。导出的 candidate bundle SHA256 为
`379e5110f1fef15de86e98b5ef74858ff290784328536360b6e23a13798972ec`。

## Fresh final-audit

两次 audit 完全一致，报告 SHA256 为
`5f5069c95010da94ea514a675dd18c39aae01c2a6355b6c054bf94b4018c8675`：

| partition | metric | g0 | candidate | delta |
| --- | --- | ---: | ---: | ---: |
| teacher | NLL | 2.422947 | 2.373829 | -0.049119 |
| teacher | accuracy | 23.923% | 24.949% | +1.026pp |
| teacher | KL / changed | 0 / 0 | 0.001765 / 3.846% | — |
| BGA | NLL | 1.113413 | 1.114559 | +0.001147 |
| BGA | accuracy | 59.985% | 60.327% | +0.342pp |
| BGA | KL / changed | 0 / 0 | 0.001666 / 3.296% | — |

teacher NLL/accuracy、BGA NLL/accuracy、两类 KL、changed 和 frozen value 九项
全部通过。该结果第一次在未参与 v10 control 的 3,900 teacher decisions 与
固定 4,096 BGA audit samples 上证明半步校准泛化。

## Fresh-root 结果

screen 报告 SHA256 为
`c319d4ca7ac9888e6cb70f99047857978a4252cb3713b8e420f2c9ce267a543b`：16 roots/
32 games 为 17-0-15，总体 `0.53125`，seat 0/1 为 `0.625/0.4375`，通过
`0.50/0.375` 门并正确 armed confirmation。

confirmation 结果：

| matchup | W-D-L | overall | seat 0 | seat 1 | report SHA256 |
| --- | ---: | ---: | ---: | ---: | --- |
| candidate vs g0 | 31-0-33 | 0.484375 | 0.40625 | 0.56250 | `f7f0277205160603fdc2f079d4f6fe12d88e24fca94a5edf37b981934dc85f31` |
| g0 vs OneStep | 19-0-45 | 0.296875 | 0.40625 | 0.18750 | `f0480fb80b8c5fa4f4e7e0b18d70210fd87d8f9d754ed830e96b196722ff3bf2` |
| candidate vs OneStep | 23-0-41 | 0.359375 | 0.37500 | 0.34375 | `1dd22c056ec2609549b19683d4f9df98e74957facc78d7c5e8b194a9601da129` |

candidate 相对 g0 的 OneStep paired delta 为总体 `+0.0625`，seat 0
`-0.03125`、seat 1 `+0.15625`，恰好通过总体 `>=0` 与双座 `>=-0.03125`。
direct 总体和 seat 0 失败，seat 1 通过，因此最终 direct gate 为 false、
OneStep gate 为 true。

四份比赛报告中 neural decision P95 最大为 292.724 ms，低于 500 ms；peak RSS
均为 2,501,004 KiB（约 2.39 GiB），低于 4 GiB。失败与性能或资源无关。

## 隔离与下一票

本轮未读取 v10 control 逐样本 payload、v10 未打开的 strength roots、BGA
supervised heldout、任何旧比赛 payload、Selection、Validation 或 Test。新的
screen/confirmation 均按 candidate lock 和 audit report armed 后只读一次。

半步方向不再调 `alpha`，也不允许复用本轮 roots。唯一新增的强度证据是：同一
半步候选在 seat 1 对 g0 为 `0.5625`，且对 OneStep 相对 g0 提高 `0.15625`；
seat 0 则分别为 `0.40625` 和 `-0.03125`。下一票只能把“座位不对称是否可由
预先冻结的 seat-conditioned policy 组合利用”作为单一变量，并必须使用全新
root domain 验证；在实现这种候选之前，先证明现有 observation/runtime 能无歧义
路由绝对座位。该方向失败则停止 OneStep 首步蒸馏路线，不再调缩放系数。
