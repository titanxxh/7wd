# Rapid v11：固定半步的 OneStep 方向

状态：正式运行完成，`NO-GO`（2026-08-05）。验收证据见
[Rapid v11 报告](../../reports/ai-training/2026-08-05-rapid-v11-fixed-half-step-distillation.md)。

## 决策

Rapid v10 的第 1 个完整 AdamW update 已证明 OneStep 方向能改善 teacher：
teacher-control NLL 改善 `0.099336`、accuracy 提高 `2.758pp`，BGA-control
accuracy也提高 `0.269pp`。但完整一步令 BGA-control NLL 增加 `0.007942`，
超过 `0.002` 上限，并令 teacher argmax changed 达到 `8.698%`，因此 v10
正确地得到 `NO-GO`。

v10 裁决后，只在已历史化的 endpoint-control 上进行的开发原型显示，沿同一
首步方向固定取 `alpha=0.5` 时，teacher NLL 改善 `0.050004`、accuracy 提高
`1.168pp`，BGA NLL 只增加 `0.001849`、accuracy 提高 `0.098pp`，teacher/BGA
KL 分别为 `0.001846/0.001511`，teacher argmax changed 为 `4.498%`。该点两次
独立重算完全一致。

本轮只检验这一个新变量：从精确 g0 出发重算 v10 的第 1 个 update 方向，并把
所有浮点 model state 固定插值为 `theta0 + 0.5 * (theta1 - theta0)`。`alpha`
不是可调参数，不做 sweep，不再使用 v10 control 选模。候选身份冻结后，直接
用 v10 从未读取的 final-audit 判断半步是否泛化。

## 冻结输入与身份

- parent checkpoint：
  `artifacts/ai-training/rapid-da-is-exit-v2/seed-20260803-v3/warm-start/checkpoint-000256`；
- checkpoint SHA256：
  `9052e1a05c639bd5ee9e2ede97ca5b18cdc13ccde2b35f181cbd3a54b3e74286`；
- g0 bundle SHA256：
  `41be5a08402cdf405d767783c6a3d121e88610ecbbfa5d937db8c601f0d0a776`；
- demonstration corpus：1,375 games、165,297 decisions、457 train groups，
  manifest SHA256
  `d60bb46b0674ad125bb521558ed80093677e89bfc441e116fa32009306bdaed1`；
- g0 generation-1：128 paired roots、256 games、32,035 decisions，manifest
  SHA256
  `a6320892c03e11c6e0b53fbb3f0cd5b2d5ee9cb098c66c1a0b1f8827c4e540cb`；
- teacher：`one_step:v1`，policy hash `770259415840d80e`；
- Rapid v10 terminal report SHA256：
  `9d63649f1efb48bce7254ddbb9d42cd3f2fe5037d705050e31d4c02428c782c9`；
- Rapid v10 run manifest SHA256：
  `6fd656aa9311c43bca658c70b1c564da9f5c6a2bb5f3954a07dccba4688f825c`；
- Rapid v10 selection report SHA256：
  `4b760bbedf02fdfa7f92dbfc9c268f393c19316284ae42193f6c121b868abf7c`；
- teacher pair split SHA256：
  `cfdecca19a762e713823626a7800c716982ee2ac4e76aa86f34908a4efc119ff`；
- BGA split SHA256：
  `fc7264c935e48f77d73ccd7361b7ba7e301a7e0f2ef0ead81f40ced0a13a3533`；
- sidecar manifest SHA256：
  `6c38780ac6c6e16a2cbd4ac8e3178714d8c351b4111f002474976b9b8d5f5b89`；
- private index SHA256：
  `f5f89654963d2596315089cb04424f5ec83e6b7fdf7e080df550232cf70ff991`；
- relabel parity report SHA256：
  `0adabc5475f7fc6d2cd63b4cc91395c03fd5a21831e3535b25d912119e6392c3`。

正式运行复用上述 v10 update/audit 分层、OneStep sidecar 和 private index；
必须先重新验证每个规范化身份。不得重新抓 replay、重标 sidecar、生成新逻辑
对局或改变 split。v10 control 已历史化，只能作为本规格冻结 `alpha=0.5` 的
开发依据，不作为 v11 资格证据。

## 固定候选构造

每次构造都精确从 g0 model state 和 fresh AdamW 开始，并保持 v10 配方：

| 项 | 冻结值 |
| --- | ---: |
| profile | `one-step-halfstep-v1` |
| full updates computed | `1` |
| interpolation alpha | `0.5` |
| learning rate | `1e-4` |
| betas / weight decay | `(0.9, 0.95)` / `1e-4` |
| total batch | 2,048 |
| BGA expert / teacher | 1,024 / 1,024 |
| policy loss | `0.5 * expert_CE + 0.5 * teacher_CE` |
| proximal loss | `4.0 * KL(g0 || candidate)` |
| gradient clip | `1.0` |
| trainable | 全部 policy path |
| frozen | value head |
| dtype/device | FP32 / CUDA，确定性算法 |

必须使用 v10 update partition、相同 sampler seed/counter 和精确的首批 BGA/
teacher samples，得到完整一步 `theta1`。随后对 model state 中每个浮点 tensor
执行 `theta_half = theta0 + 0.5 * (theta1 - theta0)`；非浮点 tensor 使用完整
一步值。value state 必须与 g0 逐字节相同。

从 g0 独立构造两次，首批 sample identity、完整一步 model/optimizer、半步
model/value identity 必须完全一致。半步 model state SHA256 必须为已预先观察到
的
`bdaa8a45a2f48e10d91eb103c8b6464c967a4dcb5958922bbb576ec82e6b0a72`，完整一步
optimizer state SHA256 必须为
`2e104447d36ff9cc609343b4fb55e68a876582790df1b197e355c85f6a025b05`，value state
SHA256 必须为
`29a6d5c2a6c2c64b72e3f217db77f5b95962406903a42214445d0be3f53b2945`。

上述 optimizer 只证明方向重算身份，不得与半步 model 组成 resumable training
checkpoint。两次构造一致后写入只追加 candidate lock；lock 必须包含全部输入、
batch、完整方向、半步 model/value 以及构造报告的规范化哈希。lock 写入前禁止
读取 audit。

## Fresh final-audit 资格门

candidate lock 写入后，才允许读取 v10 一直未打开的：

- 16 teacher-audit pairs/32 games/3,900 decisions；
- 64 BGA-audit groups/232 games/27,719 decisions，其中只从固定 stream 采样
  4,096 samples。

候选必须同时满足：

1. teacher-audit NLL 至少改善 `0.02`；
2. teacher-audit accuracy 至少改善 `1.0pp`；
3. BGA-audit NLL 增量不高于 `0.005`；
4. BGA-audit accuracy 下降不超过 `0.25pp`；
5. 两类 audit `KL(g0 || candidate)` 均不高于 `0.02`；
6. teacher-audit argmax changed 位于 `[0.01, 0.10]`；
7. value state SHA256 与 g0 相同，所有数值有限。

从 candidate lock 独立运行两次 audit，baseline/candidate/delta、全部布尔门和
报告哈希必须完全一致。任一门或复现失败立即 `NO-GO`，不得调 `alpha`、重新
构造候选、导出 bundle 或打开 strength root。

## Fresh-root 强度门

audit 通过后才把锁定 model 导出为普通 `dense-resmlp-v1` bundle，部署继续使用
g0 相同的 256-simulation `rapid-search-v1` wrapper。每个 root 都交换座位；现有
BGA 数据中约 `56.024%` 的先手胜率不能由总体得分掩盖。

### Screen

- domain：`learner-one-step-halfstep-v1-screen=[52608,52624)`；
- 16 roots/32 games，只比较 candidate vs g0；
- 总体 `>=0.50` 且两个座位均 `>=0.375` 才能 armed confirmation。

### Confirmation

- domain：`learner-one-step-halfstep-v1-confirmation=[52736,52768)`；
- 32 roots/64 games each，固定顺序 candidate-vs-g0、g0-vs-OneStep、
  candidate-vs-OneStep；
- direct：总体 `>=0.515625`，两个座位均 `>=0.46875`；
- OneStep paired delta：总体 `>=0`，两个座位均 `>=-0.03125`；
- 双方 decision P95 `<=500 ms`、peak RSS `<4 GiB`；
- 非法动作、NaN、assert、crash、domain/read-once/hash 违约均为 `INVALID`。

screen 只作灾难早停。有效 `GO` 必须同时通过固定候选构造、fresh audit、screen、
direct、OneStep delta、性能与资源门；它只授权全新 64-root domain 的一次独立
replication，不授权 correctness、Selection、Validation、Test 或发布。

## 顺序、资源与停止条件

1. 冻结并提交本规格；
2. 实现输入身份验证、固定半步构造、candidate lock、audit 和 protocol tests；
3. 在 pinned DGX image 运行 generator、focused Python、Clang 17 focused CTest、
   输入身份和 clean-worktree preflight；
4. 正式运行从输入验证开始计时，依次执行两次构造、candidate lock、两次 audit；
5. audit 通过才运行 screen，screen 通过才按固定顺序运行 confirmation；
6. 65 分钟仍无 terminal report 即 `INVALID` 并停止。

本轮禁止重新抓 replay、重标 sidecar、生成新逻辑对局、读取 v10 control 逐样本
payload、BGA supervised heldout、v10 未打开的比赛 roots、任何旧比赛 payload、
Selection、Validation 或 Test；也禁止在结果后改变 threshold、partition、
`alpha`、batch、loss 或 root 数。v10 screen/confirmation 永久留给 v10，不得因
其未读而挪作本轮使用。

## Required Evidence

- source commit、clean-worktree、image、runner、g0/checkpoint/corpus/self-play/
  Rapid v10/OneStep identities；
- v10 split、sidecar/index/parity 的规范化哈希与 update/audit partition 未变证明；
- 两次构造的首批 sample identity、完整一步 model/optimizer、半步 model/value
  identity、插值算法和 exact-reproduction 证明；
- audit 前写入的 candidate-lock SHA256，以及 audit 在 lock 后首次读取证明；
- 两次 final-audit 的 baseline/candidate/delta、资格布尔值与规范化哈希；
- screen/confirmation W-D-L、总体/双座、OneStep paired delta、P95、RSS 和报告
  hash；
- 总耗时、exit status、OOM/invalid 计数与 terminal 裁决；
- 明确证明所有被禁止的数据和根域均未读取。
