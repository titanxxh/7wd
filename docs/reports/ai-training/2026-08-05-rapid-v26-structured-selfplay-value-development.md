# Rapid v26 结构化自博弈 leaf value：development

## 结论

这是只读 development，不是离线 GO 或强度结论。使用 Rapid v21 已公开的
g1–g4 `update/control` pair 边界后，actor-relative 1,335 维结构化表示首次把
现有自博弈 terminal return 稳定泛化到完整未参与拟合的 control games：

- raw ridge 的 pair-macro AUC 为 `0.720730`，zero-value 为 `0.5`；
- raw ridge 的 pair-macro MSE 为 `0.846661`，zero-value 为 `1.0`，最佳简单
  baseline 为 `0.999913`；
- 96 个 control pair 中 68 个 MSE 改善，10,000 次固定 seed pair bootstrap 的
  mean gain 95% 区间为 `[0.075337, 0.228067]`；
- actor 0/1 AUC 为 `0.730047 / 0.716535`，age 2/3 为
  `0.730718 / 0.833505`；
- 旧 Rapid v23 control 的全部 global、actor、starter、age、variance 门机械通过。

raw ridge 在 generation 1 的 MSE 为 `1.053942`，说明直接部署会对较旧行为策略的
早中局过度置信。只用 update pair 做 5-fold OOF calibration 后，四个 public-age
scale 固定为：

```text
age 0: 0.3216076005687452
age 1: 0.5759669532472198
age 2: 0.7086510092084071
age 3: 0.8067556175946755
```

该 calibration 将 generation 1 control MSE 修复到 `0.993594`，全部 control
仍为 AUC `0.719795`、MSE `0.848329`。70/96 个 pair 改善，bootstrap 95% 区间
为 `[0.094930, 0.207372]`。信号足够支持一次严格预注册、一次性 audit confirmation；
本报告没有读取 audit、任何 strength root、Selection、Validation 或 Test payload。

## 与已关闭路线的差异

[残局低噪声价值原型](2026-08-05-late-state-value-prototype.md) 已关闭在原始
18,134 维 dense information state 上继续训练 linear/MLP value 的路线；其最佳
aggregate control terminal AUC 约为 `0.56`，且存在 generation/actor 子组低于
`0.5`。本次没有继续调整 dense 模型的 loss、步数或容量，而是使用 Rapid v23
定义、明确排除 event history、绝对 seat 与终局字段的 actor-relative public-state
aggregate 表示。相同 terminal-return 监督下 AUC 提升到约 `0.72`，因此满足旧报告
要求的“改变信息表示并提供新的无-root泛化证据”。

## 冻结输入与隔离

- source commit：`c2b132bf49dffd6c801fd96daf690d7c587473c5`；
- pinned image：`seven-wonders-duel-dgx:25.11-v1`，image ID
  `sha256:5eaae3d547b5b7fcb2e3bffb47eb51b320ca3f4ea639cec9fead199c3444fa13`；
- feature contract SHA256：
  `3a018715931437fd6ea6c398f84c98b61bc8ab8c2bd433d73270a3238968c27e`；
- g1–g4 self-play semantic SHA256：
  `a6320892c03e11c6e0b53fbb3f0cd5b2d5ee9cb098c66c1a0b1f8827c4e540cb`、
  `60f3472843f0e18f07cc5705b1477560b9e74ad3ba12afd2ff8d81e030ab8694`、
  `fb7f0bc7b90a125286973962b6f271af07d92e5c11dbeb85e7fcf5266c18e24e`、
  `e9eb08c8c2f963ffc24df230f668f5137d62446399fb7e72950812cd82c2740e`；
- g1–g4 manifest file SHA256：
  `5de996ae8798ad3e6f08d8f46d44571e5f7e2ff3680a255b67d129676a877418`、
  `66636fd73883b0c1223db740010cb80b089bc3a9acf9340995efc218ebe474fe`、
  `963642970dfc97d382d9258c061e365eeca91045791ff1f178f81c7d3204fec0`、
  `479e7c0c5318d069c41fe77a7d23d50d355024ad144f974014b2290915e1e40c`；
- partition 沿用 Rapid v21：每代 pair `[0,80)` 为 update、`[80,104)` 为
  control、`[104,128)` 为仍未读取的 audit；
- update 为 320 pairs / 640 games / 78,621 rows，control 为
  96 / 192 / 23,881；
- 两次命令均用 `--network none`、只读 workspace mount、临时容器和固定 seed
  `20260805`，没有写 artifact 或重新抓取 replay，也没有生成新逻辑对局；
- GPU 上已有 vLLM/ComfyUI 未被停止或修改；development 作业与其安全共存。

每个 generation×pair 等权，pair 内两盘等权，每盘内所有 decision 等权。两个
seat-swap games 永远位于同一 partition 和 fold，因此不同对局长度与先手优势不会
通过行数或拆分泄漏伪造信号。

## Raw ridge

结构化 feature 只读 observation 前 1,236 维；不读 visible events、policy logits、
legal mask、选择动作、winner/terminal reason、绝对 seat、game ID、pair ID 或
generation ID。固定 ridge `lambda=0.1`，参数为 1,335 weights、1 bias，以及只从
update 得到的 1,335 mean/inverse-scale。

最终 update fit：

- parameter SHA256：
  `15ed7e3228f5872cb878c1a1b5820dcfc0fa6fb0b7bd957fc0e6d539a7f2c391`；
- 577 个 constant features；
- weight L2：`0.4367887231`；
- raw control prediction standard deviation：`0.452225`。

| View | MSE | AUC | Sign accuracy |
| --- | ---: | ---: | ---: |
| Pair-macro | `0.846661` | `0.720730` | `65.2498%` |
| Decision-micro | `0.846351` | `0.720825` | `65.1732%` |
| Zero pair-macro | `1.000000` | `0.500000` | `49.4934%` |
| Best simple pair-macro | `0.999913` | `0.500000` | — |

每代 control：

| Generation | Raw MSE | Raw AUC | Calibrated MSE | Calibrated AUC |
| --- | ---: | ---: | ---: | ---: |
| g1 | `1.053942` | `0.588556` | `0.993594` | `0.589361` |
| g2 | `0.863290` | `0.694772` | `0.864545` | `0.693622` |
| g3 | `0.705253` | `0.820137` | `0.747450` | `0.820366` |
| g4 | `0.764161` | `0.779495` | `0.787729` | `0.776163` |

## Update-only cross-fit calibration

fold 为 `pair_index mod 5`。每 fold 在其余 64 pair/generation 上拟合相同 ridge，
对留出的 16 pair/generation 产生 OOF prediction；同一 root 的两个 seat-swap games
和所有 decision 不拆分。四个 age scale 唯一由下式得到：

```text
alpha_age = clip(
  sum(update_weight * oof_prediction * terminal_return)
  / sum(update_weight * oof_prediction^2),
  0,
  1
)
```

OOF raw/calibrated MSE 为 `0.894859 / 0.876709`，AUC 为
`0.696496 / 0.697655`。calibration 不改变 age 内排序和 sign，只按 public age
收缩不确定值。control 的 age 0/1/2/3 prediction standard deviation 从
`0.0964/0.2593/0.4820/0.6412` 变为 `0.0310/0.1494/0.3415/0.5173`。

## 决策

冻结这一个 mechanism：全 g1–g4 update pair-macro ridge，加 update-only 5-fold
public-age calibration。下一步先提交预注册，再实现可重复 probe；正式运行从零拟合
两次并要求 bit-exact，只有 endpoint 冻结后才读取 `[104,128)` audit。不得扫描
ridge、fold、age scale、generation weight、target、feature 或门槛，也不得在离线
GO 前读取任何 strength root。
