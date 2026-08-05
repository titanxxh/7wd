# Rapid v26：actor-relative structured self-play leaf value

## 状态与目标

状态：**NO-GO**。正式结果见
[Rapid v26 audit NO-GO 报告](../../reports/ai-training/2026-08-05-rapid-v26-structured-selfplay-leaf-value-no-go.md)。

[Rapid v26 development](../../reports/ai-training/2026-08-05-rapid-v26-structured-selfplay-value-development.md)
首次在完整 g1–g4 control games 上得到明显优于 zero/simple baseline 的自博弈
terminal-return 泛化信号。它改变的是已关闭 dense value 路线的信息表示，而不是
继续扫描旧路线的 loss、步数或容量。

本票只做一次无 strength root 的 audit confirmation。离线 NO-GO 立即关闭本机制；
离线 GO 只授权另行实现 TorchScript structured-value wrapper、policy-logit parity、
correctness/performance 与 fresh-root 双座位强度，不构成 #33 Rapid seed GO。

## 冻结身份

### Parent

- bundle：
  `artifacts/ai-training/rapid-v6-multigeneration-recovery/seed-20260803-v1/training/bundle`；
- bundle semantic SHA256：
  `a5432019bfae41c11b3376f84aba35624bbd08f5e4161432443278608ee95b31`；
- eager state semantic SHA256：
  `ec1b0a5ebb9e8e6466a166bdea9d8f662ab7304e68fc22b1225724587620b9f6`；
- frozen zero-value state SHA256：
  `29a6d5c2a6c2c64b72e3f217db77f5b95962406903a42214445d0be3f53b2945`。

正式离线 probe 不读取 parent logits；这些 hash 冻结后续 GO 才允许绑定的唯一 policy。

### 自博弈 corpus

只允许使用现有：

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

不得重新生成、自博弈补样或重新抓取 replay。

## Pair partition 与读取边界

沿用 Rapid v21 已冻结的每代 `pair_index` 边界；同 root 两个 seat-swap games
永不拆分：

| Partition | Pair index / generation | Pairs | Games | g1/g2/g3/g4 rows | Total rows |
| --- | --- | ---: | ---: | --- | ---: |
| update | `[0,80)` | 320 | 640 | 19,992 / 19,383 / 19,709 / 19,537 | 78,621 |
| development control | `[80,104)` | 96 | 192 | 6,211 / 5,945 / 5,808 / 5,917 | 23,881 |
| confirmation audit | `[104,128)` | 96 | 192 | 5,832 / 5,812 / 5,944 / 6,043 | 23,631 |

实现和正式作业可读取全部 manifest/hash/count 元数据。正式两次 repetition 只能 map
update payload；两次 endpoint 与 age scale bit-exact 后，才允许 repetition 1 的
唯一冻结 endpoint map audit information/actor/return。不得再用 control 选择 endpoint、
scale 或门槛；不得读取 recovery supervised heldout、任何旧 strength payload，或
Screen/Confirmation/Replication/Selection/Validation/Test roots。

## 固定表示与监督

- 复用 `structured_outcome_value.py` 的 1,335 维
  `actor-relative-observation-aggregate-v1`；
- feature contract SHA256：
  `3a018715931437fd6ea6c398f84c98b61bc8ab8c2bd433d73270a3238968c27e`；
- 只读 observation 前 1,236 维；禁止 visible event history、legal mask、visits、
  policy logits、选择动作、winner/terminal reason、绝对 seat、game/pair/generation ID；
- target 为现有 `terminal_return_for_actor`，只允许 `-1/+1`；
- age 从 public header field 6 读取，必须为 `0..3`；actor 必须与 header viewer/current
  actor identity 一致；
- 每个 generation×pair 等权，pair 内两盘等权，盘内每个 decision 等权；所有权重
  使用 float64 计算且各 partition 精确归一化。

## 唯一拟合合同

固定 image `seven-wonders-duel-dgx:25.11-v1`，image ID
`sha256:5eaae3d547b5b7fcb2e3bffb47eb51b320ca3f4ea639cec9fead199c3444fa13`，
seed `20260805`，`configure_fp32_tf32()` 的 CUDA TF32 deterministic runtime；
报告必须记录 matmul/conv precision。不得暴露任何超参数 CLI。

1. feature batch `2,048`；mean/variance 只用 update 和 pair-macro weights，以
   float64 累加；std floor `1e-6`，standardized clip `[-8,8]`；
2. ridge `lambda=0.1`；以 update weighted target mean 为 bias，用 CUDA float32
   Cholesky 解 1,335 weights；prediction clip 到 `[-1,1]`；
3. calibration fold 固定为 `pair_index mod 5`。每 fold 留出每代 16 pairs，在其余
   每代 64 pairs 上从零拟合相同 standardizer/ridge；同 pair 两盘与所有 rows 不拆分；
4. 拼接五折 OOF prediction 后，对 age `0..3` 分别唯一计算：

```text
alpha_age = clip(
  sum(update_weight * oof_prediction * terminal_return)
  / sum(update_weight * oof_prediction^2),
  0,
  1
)
```

5. 最终 value 为 `alpha_age * clip(ridge_prediction, -1, 1)`；不加第二个 bias、
   sigmoid/tanh、generation/actor scale 或人工阈值；
6. 全流程从空 CUDA state 重跑两次。两次 5-fold/final parameter bytes、OOF/final
   update prediction、四个 alpha 和完整可复现 view 必须逐 bit 相同；
7. 第一轮必须在 `60 s` 内输出首个 2,048-row feature progress；两轮加唯一 audit
   必须在 `360 s` 内完成。超时或 CUDA OOM 为 INVALID，不缩小数据或放宽门槛。

不得扫描 ridge、fold、feature、generation weight、target、clip、age scale、门槛或
只选部分 generation。不得把 development control 指标编码成运行时选择逻辑。

## Baseline 与 evaluation views

所有 simple baseline 仅在完整 update 上按相同 pair-macro weights 拟合，并原样应用
audit：`constant`、`actor`、`age_actor`、`starter`、`age_starter`。另报告固定 zero
输出。每个 view 报 MSE、sign accuracy、Mann–Whitney weighted AUC、mean、standard
deviation，以及 actor 0/1、age 0..3、starter-self/opponent 子组。

必须同时报告：

- pair-macro：上述 generation/pair/game/row 等权；
- decision-micro：audit 每 row 等权；
- per-generation pair-macro；
- 96 个 audit pair 各自相对全局 best-simple-MSE baseline 的 MSE gain。

pair bootstrap 固定 seed `20260805`、10,000 次、有放回抽 96 pairs，报告 mean gain
的 percentile `[2.5%,97.5%]`。若任一 AUC 子组缺正类或负类则 INVALID，不跳过。

## 一次性 audit GO gates

完整 23,631-row audit 必须同时满足：

1. 两次 update repetition bit-exact；Cholesky info 为 0，参数/scale/prediction 有限，
   feature/hash/row/weight/partition/runtime identity 全部通过；
2. pair-macro 和 decision-micro：candidate MSE 都至少比各自 best simple 低 `0.05`，
   AUC 都至少比各自 best simple 高 `0.10`；
3. pair-macro actor 0/1 与 starter-self/opponent：各自 MSE 不高于对应 best simple，
   AUC 各 `>=0.60`；
4. pair-macro age 2 AUC `>=0.65`，age 3 AUC `>=0.75`；
5. g1/g2/g3/g4 各自 pair-macro MSE 不高于该 generation 的 best simple，AUC
   各 `>=0.55`；
6. pair-macro prediction standard deviation 位于 `[0.15,0.50]`；
7. 96 pair 中至少 58 个 MSE gain 严格为正，pair-bootstrap mean gain 95% CI 下界
   严格大于 `0.02`。

任一有效门失败即 `NO-GO`，不得读取 strength roots、写 deployable bundle 或用 audit
调参。身份、重复性、输入、deadline 或数值合同失败为 `INVALID`，不能算强度结果。

## 输出与后续授权

唯一输出 root：

`artifacts/ai-training/rapid-v26-structured-selfplay-leaf-value/seed-20260805-v1`

总是只写 mode `0600` 的 `report.json`。GO 时另写一个 canonical little-endian
`structured_value.f32`，顺序固定为 final mean 1,335、inverse-scale 1,335、weight
1,335、bias 1、age scale 4，共 4,010 floats / 16,040 bytes；NO-GO/INVALID 不写。
报告记录 semantic/file SHA256、source full commit、dirty check、image/runtime、输入
semantic/file hash、所有参数/prediction hash、peak CUDA/RSS/cgroup、首 progress 与总
耗时、`audit_read_after_freeze`、逐门 verdict 和 `selected` 或 null。

离线 GO 后下一票仍必须先完成：

1. TorchScript wrapper 对 parent masked logits bit-exact；
2. Python/TorchScript structured feature/value 对完整 update/audit 与合成边界 fixture
   parity；
3. actor-relative、两座、terminal/forced action、information-set、determinism、bundle
   identity 与 C++ protocol correctness；
4. unloaded benchmark 下 P95 `<=500 ms`、RSS `<=4 GiB`；
5. 另行预注册的 fresh-root 双座位 Screen/Confirmation/Replication。

在这些门全部通过前，不得称为 Rapid seed，也不得进入 Selection、Validation 或 Test。
