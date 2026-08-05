# Rapid v32：antithetic trajectory-ranked leaf value

## 状态与问题

状态：**CLOSED / DEVELOPMENT NO-GO**。正式结果见
[Rapid v32 development NO-GO 报告](../../reports/ai-training/2026-08-05-rapid-v32-antithetic-ranked-leaf-value-no-go.md)。

Rapid v26 证明 1,335 维 actor-relative public-state 表示能从旧 g1–g4 自博弈中
泛化 terminal value，但把完整终局回报广播到每个状态后，g3 MSE 与 pair-bootstrap
稳健性门失败。Rapid v27 又证明，同一表示在少量 current-parent roots 上直接拟合
绝对回报不能泛化。Rapid v28 把 seat-swap return difference 直接广播给 chosen action，
在新的 token29 上方向反转；因此本票不再更新 policy，也不把同一终局标签独立贴给
每个 decision。

本票改变监督和 credit assignment：只在同一 root 的两条 seat-swap 轨迹产生不同
胜者时，把同 actor、同 public age、同归一化轨迹阶段的 public-state aggregate 做差，
学习“获胜轨迹状态应高于失败轨迹状态”的 pairwise rank。它只回答这个 value
机制是否在两个已消费开发分区上一致优于 v26；无论结果如何都不是 independent
audit、Rapid seed GO 或 strength 证据。

## 冻结输入与隔离

唯一 parent 仍为 v6：

- bundle：
  `artifacts/ai-training/rapid-v6-multigeneration-recovery/seed-20260803-v1/training/bundle`；
- bundle semantic SHA256：
  `a5432019bfae41c11b3376f84aba35624bbd08f5e4161432443278608ee95b31`；
- eager state semantic SHA256：
  `ec1b0a5ebb9e8e6466a166bdea9d8f662ab7304e68fc22b1225724587620b9f6`；
- frozen zero-value state SHA256：
  `29a6d5c2a6c2c64b72e3f217db77f5b95962406903a42214445d0be3f53b2945`。

只允许读取现有：

`artifacts/ai-training/rapid-da-is-exit-v2/seed-20260803-v3/generations/`

g1–g4 semantic SHA256 固定为：

- `a6320892c03e11c6e0b53fbb3f0cd5b2d5ee9cb098c66c1a0b1f8827c4e540cb`；
- `60f3472843f0e18f07cc5705b1477560b9e74ad3ba12afd2ff8d81e030ab8694`；
- `fb7f0bc7b90a125286973962b6f271af07d92e5c11dbeb85e7fcf5266c18e24e`；
- `e9eb08c8c2f963ffc24df230f668f5137d62446399fb7e72950812cd82c2740e`。

manifest file SHA256 固定为：

- `5de996ae8798ad3e6f08d8f46d44571e5f7e2ff3680a255b67d129676a877418`；
- `66636fd73883b0c1223db740010cb80b089bc3a9acf9340995efc218ebe474fe`；
- `963642970dfc97d382d9258c061e365eeca91045791ff1f178f81c7d3204fec0`；
- `479e7c0c5318d069c41fe77a7d23d50d355024ad144f974014b2290915e1e40c`。

沿用每代 `pair_index`：update `[0,80)`；development control A `[80,104)`；
development control B `[104,128)`。A 是旧 development control，B 已被 v26
读取，二者都明确标为 consumed development，不能提供 independent confirmation。
同 root 两盘、两个 actor 和一盘内全部 decision 永不拆分。

预注册前只完成一次不计算 prediction/模型指标的标签可用性审计。原提交
`3fa0f67` 的临时计数脚本错误地把 18,134 维 information-state 文件按 1,236 维
stride memmap；discordant-root 计数不受影响，但 age/phase contrast 计数无效。正式
extractor 在读取任何模型效果前发现并修正该完整性错误：update/A/B 分别有
`176/40/37` 个 discordant roots，按下述阶段合同形成 `5136/1201/1076` 个 common
contrasts；age 2+3 contrasts 分别为 `2517/609/524`。算法、权重、模型、baseline
和全部 GO 门均未改变。这些固定计数只证明配方可执行，不授权修改后续门槛。

禁止读取或生成 replay、新 self-play、旧 strength payload、recovery supervised
heldout、Screen、Confirmation、Replication、Selection、Validation 或 Test roots。
不得停止或修改 vLLM/ComfyUI。

## 固定表示、配对和权重

- 复用 `structured_outcome_value.py` 的 1,335 维
  `actor-relative-observation-aggregate-v1`；feature contract SHA256 为
  `3a018715931437fd6ea6c398f84c98b61bc8ab8c2bd433d73270a3238968c27e`；
- 只读 observation 前 1,236 维、actor 和 manifest/shard 中完整终局 return；禁止
  visible event history、legal mask、visits、policy logits、chosen action、terminal
  reason、绝对 seat、root seed、pair/generation ID 进入 feature；
- return 必须是 actor perspective `-1/+1`。同 root 两盘对同一 actor return 相同的
  concordant root 不产生 rank 样本，但仍进入无标签 standardizer 和最终 value 评估；
- 对每个 game×actor×public-age，按该 actor 在该 age 的 decision ordinal `j` 和总数
  `n` 定义 `phase=min(3, floor(4*j/n))`；phase 只构造训练/评测 contrast，不进入
  deployable feature；
- 对两盘都存在的 `(actor, age, phase)`，分别对该 stratum 的 structured feature
  求 float64 mean；令 `d = mean(winning game) - mean(losing game)`；不存在共同
  stratum 时不补值、不跨 age/actor 匹配；
- contrast 权重严格按 generation 等权、generation 内 discordant pair 等权、pair 内
  actor 等权、actor 内 common strata 等权。raw value 评估按 generation、pair、game、
  game 内 decision 依次等权。所有权重 float64 且精确归一化。

## 唯一训练与 calibration 合同

固定 image `seven-wonders-duel-dgx:25.11-v1`，image ID
`sha256:5eaae3d547b5b7fcb2e3bffb47eb51b320ca3f4ea639cec9fead199c3444fa13`，
seed `20260805`，CUDA FP32/TF32 deterministic runtime。不得暴露超参数 CLI。

1. feature batch `2,048`。standardizer 用 update 全部 320 pairs 的 raw states 和
   raw-value pair-macro weights，float64 mean/variance、std floor `1e-6`，standardized
   clip `[-8,8]`；contrast 在标准化后的 stratum mean 之间求差；
2. 唯一 rank objective：

```text
sum_i q_i * softplus(-d_i @ w) + 0.5 * 0.1 * ||w||^2
```

   `q_i` 为上述 contrast weight；从全零 weight 开始，固定 12 次无 line-search
   Newton/IRLS；每次以 CUDA float32 构造对称 Hessian，加 `0.1 I`，Cholesky 解完整
   Newton step。任何 Cholesky info 非零或 non-finite 为 INVALID；
3. calibration fold 固定为 `pair_index mod 5`。每 fold 对剩余每代 64 roots 从零重算
   standardizer 和 rank fit，对留出每代 16 roots 的 raw states 产生
   `tanh(standardized @ w)` OOF score；
4. 只在 OOF discordant roots 上按 raw-value pair-macro weights，对 public age `0..3`
   固定计算：

```text
alpha_age = clip(
  sum(weight * oof_score * terminal_return)
  / sum(weight * oof_score^2),
  0,
  1
)
```

   不拟合 intercept、temperature、generation/actor scale；最终 value 为
   `alpha_age * tanh(standardized @ w)`；
5. 最近机制 baseline 必须在同一次作业中按 v26 原合同从 update 重算：同一 1,335
   feature、ridge `0.1`、五折 OOF age scale。另报告 zero 与 v26 simple baselines；
6. 完整流程从空 CUDA state 重跑两次。standardizer、12-step parameters、五折/final
   weight、OOF/final predictions、age scale、全部 evaluation view 必须逐 bit 相同；
7. repetition 1 首个 2,048-row progress `<60 s`；双 repetition 加 A/B evaluation
   总计 `<360 s`。超时/OOM 不允许缩数据或放宽门槛。

不得扫描 regularization、Newton steps、fold、phase count、feature、generation/actor/
age weight、tanh、calibration、endpoint 或门槛。

## 固定 development views

control A、control B 分别报告，另报告两者按 partition 等权的 combined view：

- common-stratum contrast：weighted logistic loss、strict accuracy、tie fraction、
  signed margin；
- 每个 discordant pair×actor 将 common strata margin 先取均值后的 trajectory accuracy；
- actor 0/1、age 0/1、late age 2+3 和 g1/g2/g3/g4 contrast views；
- 全部 roots 的 raw-value pair-macro 与 decision-micro MSE、weighted AUC、sign
  accuracy、mean、standard deviation；
- candidate 相对重算 v26 baseline 的每-root contrast loss gain 和 raw-value MSE gain。

combined pair bootstrap 以 77 个 discordant roots 为单位，partition A/B 各先等权，
固定 NumPy PCG64 seed `20260805`、10,000 次、Hyndman-Fan type 7，报告 candidate
相对 v26 的 mean pair contrast-loss gain 95% interval。不得按 row bootstrap。

## Development GO gates

身份、重复性、输入、资源和时限必须全部通过，并同时满足：

1. A、B、combined 的 candidate common-stratum strict accuracy 各 `>=0.58`，且各自
   至少比 v26 高 `0.02`；三者 logistic loss 均严格低于 v26；
2. A、B 的 trajectory accuracy 各 `>=0.575`；combined actor 0/1 各 `>=0.56`；
3. combined age 0、age 1、late age 2+3 accuracy 各 `>=0.55`，且各自不低于 v26；
4. 八个 partition×generation contrast cells 中至少六个 accuracy 严格高于 v26，
   任一 cell 不得低于 v26 超过 `0.05`；每个 cell 必须至少有五个 discordant roots，
   否则本机制数据支持不足并判 NO-GO；
5. A、B 的 raw-value pair-macro 与 decision-micro MSE 各不得比 v26 高超过 `0.02`，
   weighted AUC 各不得比 v26 低超过 `0.02`；
6. A/B combined raw-value prediction standard deviation位于 `[0.10,0.60]`，四个
   alpha finite 且至少三个严格 `>0`；
7. 77-root bootstrap 的 candidate-v26 contrast-loss gain 95% CI 下界严格 `>0`。

任何有效模型门失败均为 development **NO-GO**。合同/身份/重复性/时限/数值失败为
**INVALID**，不能改配方续跑。

## 输出与唯一出口

唯一 output root：

`artifacts/ai-training/rapid-v32-antithetic-ranked-leaf-value/development-v1`

总是只写 mode `0600` 的 `report.json`，记录 source full commit/dirty check、image、
runtime、全部输入与数组/参数 hash、计数、views、gates、首 progress、总耗时、峰值
CUDA/RSS/cgroup、semantic/file SHA256 和 `selected=null`。development GO 也不得写
deployable parameter、TorchScript、bundle 或 runner candidate。

Development GO 只授权在新的票中预注册并采集全新 current-parent token，做一次
independent rank/value audit；通过后仍须另行完成 wrapper parity、value-enabled search
information gain、correctness/performance 和 fresh-root 同 root 双座 strength。完成这些
之前不得称为 Rapid seed，不得进入 #33 的 2×12h、generation 96、Selection、
Validation 或 Test。
