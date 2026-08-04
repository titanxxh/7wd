# Rapid v10：交叉分层的 OneStep 早停蒸馏 NO-GO

## 结论

Rapid v10 的 32-update trajectory 没有产生任何 eligible endpoint，因此在
endpoint-control 后得到有效 `NO-GO`。两次完整 trajectory 的逐 update metric、
eligible set 和空选择完全一致；final-audit 未读取、candidate bundle 未导出，
screen、confirmation、Selection、Validation 和 Test 均未打开。

第 1 个 update 已把 teacher-control NLL 从 2.460997 降到 2.361661，accuracy
从 22.987% 提高到 25.746%，同时 BGA-control accuracy 从 63.306% 提高到
63.574%。但 BGA NLL 从 1.047130 增至 1.055073，增量 0.007942，超过 control
上限 0.002；teacher argmax changed 8.698% 也略高于 8% 上限。第 2 步起 BGA
NLL、BGA/teacher KL、teacher argmax changed 或 BGA accuracy 的冲突更多，故
早停无法修复当前单步幅度。

## 正式身份与退出状态

- source commit：`ed1d333e0301a219cb1a5e76dc66776c0ca51981`；
- profile：`one-step-crossfit-kl4`；
- pinned image：`seven-wonders-duel-dgx:25.11-v1`，image ID
  `sha256:5eaae3d547b5b7fcb2e3bffb47eb51b320ca3f4ea639cec9fead199c3444fa13`；
- evaluation runner SHA256：
  `503fb01e6128ea11335f3ad00aaafe989f1529dff18f3b0872ac20ddf3bd3441`；
- run manifest SHA256：
  `6fd656aa9311c43bca658c70b1c564da9f5c6a2bb5f3954a07dccba4688f825c`；
- selection report SHA256：
  `4b760bbedf02fdfa7f92dbfc9c268f393c19316284ae42193f6c121b868abf7c`；
- terminal report SHA256：
  `9d63649f1efb48bce7254ddbb9d42cd3f2fe5037d705050e31d4c02428c782c9`；
- detached systemd invocation：`e6aabbd3e7c94608a8fefce219bc2007`，
  result `success`、exit status 0；
- formal relabel 至 terminal report 共 325.202 秒（5.42 分钟），无 OOM、
  invalid、NaN 或 crash。

## 三层数据与确定性

teacher pair split SHA256 为
`cfdecca19a762e713823626a7800c716982ee2ac4e76aa86f34908a4efc119ff`：
排除 Rapid v9 的 64 个 historical pairs 后，32/16/16 pairs 分别用于
update/control/audit，对应 7,920/4,024/3,900 decisions。BGA split SHA256 为
`fc7264c935e48f77d73ccd7361b7ba7e301a7e0f2ef0ead81f40ced0a13a3533`：
排除 64 个 historical groups 后，265/64/64 groups 分别用于
update/control/audit，对应 92,187/19,153/27,719 decisions。

正式运行对 64 pairs/128 games 重新执行完整重放并生成 15,844 个 OneStep
labels，用时 287.209 秒。sidecar manifest SHA256 为
`6c38780ac6c6e16a2cbd4ac8e3178714d8c351b4111f002474976b9b8d5f5b89`，
private index SHA256 为
`f5f89654963d2596315089cb04424f5ec83e6b7fdf7e080df550232cf70ff991`。
固定 2-pair 重标复跑报告 SHA256 为
`0adabc5475f7fc6d2cd63b4cc91395c03fd5a21831e3535b25d912119e6392c3`。
index 中 terminal 和 search-visit payload 均为 false。

两次 trajectory 都从精确 g0 和 fresh AdamW 开始，完整执行 32 updates、各处理
32,768 个 BGA 与 teacher samples。首跑含每步 control probe 用时 13.216 秒，
两次的完整 control trajectory 与 eligible set 均逐字节一致。每一步 value
gate 均通过，value state 保持
`29a6d5c2a6c2c64b72e3f217db77f5b95962406903a42214445d0be3f53b2945`。

## Endpoint-control 轨迹

| update | teacher NLL | teacher acc | BGA NLL | BGA acc | teacher/BGA KL | teacher changed | 主要失败门 |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| 0 | 2.460997 | 22.987% | 1.047130 | 63.306% | 0 / 0 | 0 | baseline |
| 1 | 2.361661 | 25.746% | 1.055073 | 63.574% | .007525 / .006144 | 8.698% | BGA NLL、changed |
| 2 | 2.305338 | 26.889% | 1.060266 | 63.110% | .013357 / .011281 | 12.003% | BGA NLL/acc、KL、changed |
| 8 | 2.249372 | 26.740% | 1.064984 | 62.671% | .014741 / .013863 | 11.581% | BGA NLL/acc、KL、changed |
| 16 | 2.202026 | 26.118% | 1.062652 | 62.866% | .016810 / .014943 | 11.879% | BGA NLL/acc、KL、changed |
| 24 | 2.164354 | 27.063% | 1.072439 | 62.622% | .019967 / .018183 | 12.251% | BGA NLL/acc、KL、changed |
| 32 | 2.148793 | 27.286% | 1.069193 | 62.427% | .020973 / .019071 | 12.898% | BGA NLL/acc、KL、changed |

teacher NLL 和 accuracy 从第 1 步起始终通过，但 BGA NLL 从第 1 步起始终
失败。空 eligible set 不是选模规则过严导致漏掉明显平衡点，而是当前完整 Adam
step 在第一次更新就跨过 BGA 概率校准边界。

## Historical-control 半步原型

Rapid v10 裁决后，只在已历史化的 endpoint-control 上重算第 1 个 update 的
方向，并对 g0 与完整一步之间的固定八分位插值做开发原型。该原型没有读取
final-audit 或任何比赛 root：

| alpha | teacher NLL | teacher acc | BGA NLL | BGA acc | teacher/BGA KL | changed | v10 control 门 |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| 0.125 | 2.448475 | 23.360% | 1.047210 | 63.354% | .000113 / .000093 | 1.218% | fail signal |
| 0.250 | 2.435977 | 23.583% | 1.047533 | 63.232% | .000454 / .000373 | 2.361% | pass |
| 0.375 | 2.423470 | 23.857% | 1.048129 | 63.330% | .001029 / .000844 | 3.479% | pass |
| 0.500 | 2.410992 | 24.155% | 1.048979 | 63.403% | .001846 / .001511 | 4.498% | pass |
| 0.625 | 2.398572 | 24.602% | 1.050111 | 63.452% | .002900 / .002371 | 5.517% | fail BGA NLL |
| 0.750 | 2.386222 | 24.851% | 1.051517 | 63.721% | .004195 / .003428 | 6.412% | fail BGA NLL |
| 0.875 | 2.373893 | 25.224% | 1.053174 | 63.525% | .005740 / .004687 | 7.530% | fail BGA NLL |
| 1.000 | 2.361661 | 25.746% | 1.055073 | 63.574% | .007525 / .006144 | 8.698% | fail BGA NLL/changed |

`alpha=0.5` 是通过 control 的最大 teacher-improvement 插值点。它独立重算两次
完全一致，model state SHA256 为
`bdaa8a45a2f48e10d91eb103c8b6464c967a4dcb5958922bbb576ec82e6b0a72`，
完整一步的 direction optimizer SHA256 为
`2e104447d36ff9cc609343b4fb55e68a876582790df1b197e355c85f6a025b05`。
这只授权预注册一个固定 half-step candidate，然后用仍未读的 final-audit 判断
插值是否泛化；它不构成 GO 或强度证据。

## 隔离与下一票

本轮没有重新抓 replay、生成新逻辑对局、读取 Rapid v9 sidecar/probe payload、
BGA supervised heldout、旧比赛 payload、Selection、Validation 或 Test。由于
没有 endpoint lock，final-audit 的 16 teacher pairs 和 64 BGA groups仍保持
未读；v10 screen `[52352,52368)` 和 confirmation `[52480,52512)` 也未读取。

下一票不得降低 v10 门槛或选择 update 1。唯一有证据支持的新变量是把同一首步
方向固定缩放为 `alpha=0.5`，在 candidate 身份冻结后直接打开 fresh final-audit；
audit 失败则该方向停止，不再调插值系数。
