# Rapid v28 成对终局优势策略更新：development

## 结论

这是使用已解盲 Rapid v27 Stage A update/control 的只读 development，不是离线
GO、独立 confirmation 或实战强度结论。结果支持一个新机制：同一 root 的两条
antithetic self-play 轨迹互作 leave-one-out baseline，只在两局赢家不同时更新
chosen action。它直接优化 policy，完全放弃 v26/v27 失败的 linear value fit。

64 个 v27 pairs 中 38 个两局赢家相反；update `[0,48)` 为 28/48，control
`[48,64)` 为 10/16。对 row `i` 的 actor `a`，冻结优势为：

```text
advantage(i) = 0.5 * (return(current_game, a) - return(other_game, a))
```

所以同 root 两局同胜者时全 pair 优势为 0；赢家相反时每行严格为 `-1/+1`。
这以另一条独立采样轨迹作 action-independent baseline，消除 root 难度、固定先手
方向和共同 chance schedule，而不是从 control 拟合 baseline。

十倍缩步后的固定 update 16 在 control 上得到：pair-macro gain
`+0.001561696`、decision-micro gain `+0.001501027`，actor 0/1 gain
`+0.001230771 / +0.001892620`；10 个非零 pair 中 9 个严格为正。同期 BGA
control NLL 从 parent `1.066746250` 降至 `1.065591842`，accuracy 从
`62.890625%` 升至 `63.085938%`；self-play KL `0.00120245`，argmax changed
`3.4127%`。这个 consumed control 只用于冻结 v28 配方，后续必须在全新 root 上
一次性确认。

## 输入与身份

- parent bundle semantic SHA256：
  `a5432019bfae41c11b3376f84aba35624bbd08f5e4161432443278608ee95b31`；
- parent model-state SHA256：
  `ec1b0a5ebb9e8e6466a166bdea9d8f662ab7304e68fc22b1225724587620b9f6`；
- v27 collection manifest semantic/file SHA256：
  `b424b8356ac77d39072681c997146e0717bd69804d225f62a2a6224b3a557fe5` /
  `1e18925739ebee29ff13452c115f3bb4e1f989a13a761a966a7f707fa17ba585`；
- demonstration corpus semantic/file SHA256：
  `d60bb46b0674ad125bb521558ed80093677e89bfc441e116fa32009306bdaed1` /
  `7041bfca31f7a49de433916f679f6db3d3125c9ebe2d241f7c39c4a84ef66b53`；
- BGA group split semantic/file SHA256：
  `dcea2713d9be42063f7b19990a6fd9a9f0cd286ebb9f93c01c6d6e7c285c25dd` /
  `1d26da4c5a2987296a4dd2e9d781c75b79f7d27a4c4e081173c2ed94d176dd31`；
- pinned image：`seven-wonders-duel-dgx:25.11-v1`，image ID
  `sha256:5eaae3d547b5b7fcb2e3bffb47eb51b320ca3f4ea639cec9fead199c3444fa13`。

只读取 v27 raw/shard 和既有 BGA update/control。没有重新抓 replay、生成额外对局、
读取 recovery heldout、strength、Selection、Validation 或 Test。

## 开发配方与结果

候选从 v6 parent 开始，value head 始终冻结零值。每个 update 固定 batch 512：
128 个 group-uniform BGA expert rows + 384 个从 update discordant pairs 按
pair/game/actor/row 等层抽样的 chosen-action rows。目标为：

```text
0.25 * expert CE
+ 0.75 * mean(-advantage * log pi(chosen_action))
+ 2.0 * KL(pi_parent || pi_candidate)
```

AdamW betas `0.9/0.95`、weight decay `1e-4`、gradient clip `0.5`，CUDA
FP32/TF32 deterministic。第一次 `1e-4` 运行显示完整 dense policy 一步就改变
约 6% control argmax；虽在 update 8 得到 macro gain `+0.004003`，BGA accuracy
已下降约 1.12pp，不能作为候选。该首步实测只用于把 learning rate 十倍降到
`1e-5`；不扫描 KL、loss weight、batch、模型或 target。

`1e-5` 的 endpoint 结果：

| Update | Macro gain | Micro gain | Actor 0 / 1 gain | Positive pairs | BGA NLL | BGA acc | Self-play KL / changed |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | `0.000108` | `0.000116` | `0.000146 / 0.000070` | 4 | `1.066298` | `63.0371%` | `0.000048 / 0.66%` |
| 2 | `0.000182` | `0.000204` | `0.000252 / 0.000113` | 5 | `1.066026` | `62.9883%` | `0.000115 / 1.01%` |
| 4 | `0.000370` | `0.000381` | `0.000369 / 0.000370` | 4 | `1.065928` | `62.9883%` | `0.000284 / 1.53%` |
| 8 | `0.000825` | `0.000795` | `0.000587 / 0.001063` | 7 | `1.066050` | `62.9883%` | `0.000652 / 2.38%` |
| 16 | `0.001562` | `0.001501` | `0.001231 / 0.001893` | 9 | `1.065592` | `63.0859%` | `0.001202 / 3.41%` |
| 32 | `0.001496` | `0.001446` | `0.000918 / 0.002074` | 7 | `1.065378` | `62.6953%` | `0.001831 / 4.42%` |
| 64 | `0.001227` | `0.000784` | `0.000427 / 0.002027` | 6 | `1.068353` | `62.8418%` | `0.002499 / 4.58%` |

按 peak macro gain、两个 actor 同向、9/10 discordant pairs 和 BGA 不退化，唯一
冻结 endpoint 为 update 16。开发脚本没有保存 state/candidate/artifact。两次启动
前错误分别发生在 import 与首个 backward 前，均没有 optimizer step；随后每个
有效开发运行从原 parent 重启并在约 2.5 秒内完成。

## 出口

下一步只允许按
[v28 预注册](../../specs/ai-training/2026-08-05-rapid-v28-paired-outcome-policy.md)
实现固定 update 16，并在候选逐 bit 锁定后，使用全新 token `29` 的 64-pair
current-parent corpus 做一次独立 audit。不得复用 v27 control 声称 confirmation，
不得扫描 learning rate、endpoint、KL、loss weight、advantage、winner filter 或
门槛。
