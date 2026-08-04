# Rapid v10：交叉分层的 OneStep 早停蒸馏

状态：正式运行完成，`NO-GO`（2026-08-05）。验收证据见
[Rapid v10 报告](../../reports/ai-training/2026-08-05-rapid-v10-cross-fitted-one-step-distillation.md)。

## 决策

Rapid v9 已证明冻结 `one_step:v1` label 是可学习的新信号：32 updates 后
teacher diagnostic NLL 改善 0.300402、accuracy 提高 3.638pp；但同一终点的
BGA NLL 退化 0.016778，teacher argmax changed 也达到 11.219%。本轮只检验
一个新变量：在完全独立的 endpoint-control 上机械选择唯一早期 checkpoint，
再用从未参与训练或选择的 final-audit 判断它是否真的保持 BGA 分布并学习
teacher。

本轮不修改 Rapid v9 的 optimizer、learning rate、batch composition、loss、
KL 权重、模型可训练范围或 32-update 上限。它不从 Rapid v9 已读 diagnostic
回看并挑 checkpoint，不复用 v9 model state，也不读取任何 strength、BGA
supervised heldout、Selection、Validation 或 Test。

## 冻结 parent 与数据身份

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
- Rapid v9 terminal report SHA256：
  `9066bfbe3c587456dab32ff723c07b762d075b295f179b6739b64f851b5bf93c`，
  pair split SHA256
  `f5bd6d9b94bbb9bcf732897bc3fe7aed98c6d2a0d9b66720f13a2f1b8c4a03e5`；
  只允许读取其冻结 aggregate、pair identity 和身份，不读取 sidecar label 或
  逐样本 probe。

### Teacher 三层 split

先按 Rapid v9 已冻结的
`SHA256("one-step-dagger-v1:collection:" + root_seed)` 规则排除其 64 个
historical pairs。对剩余、从未进入 v9 relabel/probe 的 64 pairs，按
`SHA256("one-step-crossfit-v1:partition:" + root_seed)` 排序：

1. 前 32 pairs/64 games/7,920 decisions 仅用于 update；
2. 接着 16 pairs/32 games/4,024 decisions 仅用于 endpoint-control；
3. 最后 16 pairs/32 games/3,900 decisions 仅用于 final-audit。

一个 root 的两个 seat-swap games 必须同组。正式运行对这 64 pairs 重新执行
原轨迹完整重放和 OneStep sidecar relabel；不生成新逻辑对局，不改 source
action/chance/terminal transcript。private index 仍禁止 terminal payload、winner、
return、search visits/value 和真实 hidden state。

### BGA 三层 split

先永久排除已被 Rapid v9/expert-proximal 使用过的 64 个
`expert-only-internal-group-v1` historical diagnostic groups。对剩余 393 groups
按 `SHA256("one-step-crossfit-v1:partition:" + group_id)` 排序：

1. 前 64 groups/160 games/19,153 decisions 仅用于 endpoint-control；
2. 接着 64 groups/232 games/27,719 decisions 仅用于 final-audit；
3. 其余 265 groups/764 games/92,187 decisions 仅用于 update。

control 与 audit 各用自己的固定 sampler stream 采 4,096 samples；update
sampler 不能访问另外两层。真正冻结的 64-group supervised heldout 继续关闭，
本轮结果只能称为 internal cross-fitted evidence。

## 训练上限与 endpoint-control

每次运行都精确从 g0 model state 和 fresh AdamW 开始，保持下列 Rapid v9 配方：

| 项 | 冻结值 |
| --- | ---: |
| profile | `one-step-crossfit-kl4` |
| maximum updates | 32 |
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

在 update 0 建立 control baseline；此后每个 update 完成后都在完全相同的
BGA control 4,096 samples 和全部 4,024 teacher-control decisions 上计算 NLL、
top-1 accuracy、合法动作 `KL(g0 || candidate)` 与 argmax changed。只有同时
满足以下条件的 update 才进入 eligible set：

1. teacher-control NLL 至少改善 `0.02`；
2. teacher-control accuracy 至少改善 `0.5pp`；
3. BGA-control NLL 增量不高于 `0.002`；
4. BGA-control accuracy 下降不超过 `0.1pp`；
5. 两类 control KL 均不高于 `0.01`；
6. teacher-control argmax changed 位于 `[0.01, 0.08]`；
7. value state 与 g0 逐字节相同，所有数值有限。

32 updates 完成后，在 eligible set 中按 teacher-control NLL 最低、BGA-control
NLL 最低、较早 update 的顺序机械选择唯一 endpoint。不得用 train loss、audit、
strength 或人工观察改选；无人 eligible 即有效 `NO-GO`。程序必须恢复被选
update 的精确 model/optimizer state，写入只追加 endpoint lock 后才允许构造
final-audit。

## Final-audit 资格门

endpoint lock 写入后，才允许读取全部 3,900 teacher-audit decisions 和固定
4,096 BGA-audit samples。候选必须同时满足：

1. teacher-audit NLL 至少改善 `0.02`；
2. teacher-audit accuracy 至少改善 `1.0pp`；
3. BGA-audit NLL 增量不高于 `0.005`；
4. BGA-audit accuracy 下降不超过 `0.25pp`；
5. 两类 audit KL 均不高于 `0.02`；
6. teacher-audit argmax changed 位于 `[0.01, 0.10]`；
7. value state SHA256 与 g0 相同。

完整 32-update trajectory、eligible set、selected update、restored state 和
final-audit 必须从 g0 独立执行两次，selected update、model/optimizer/value
hash、逐 update control metrics 和 audit metrics 均完全一致。任一 audit 或
复现门失败立即 `NO-GO`，不得导出 candidate 或打开 strength root。

## Fresh-root 强度门

资格通过后才把 endpoint 导出为普通 `dense-resmlp-v1` bundle，部署继续使用
g0 相同的 256-simulation `rapid-search-v1` wrapper。每个 root 交换座位，现有
BGA 约 56.024% 的先手胜率不能由总体分数掩盖。

### Screen

- domain：`learner-one-step-crossfit-v1-screen=[52352,52368)`；
- 16 roots/32 games，只比较 candidate vs g0；
- 总体 `>=0.50` 且两个座位均 `>=0.375` 才能 armed confirmation。

### Confirmation

- domain：`learner-one-step-crossfit-v1-confirmation=[52480,52512)`；
- 32 roots/64 games each，固定顺序 candidate-vs-g0、g0-vs-OneStep、
  candidate-vs-OneStep；
- direct：总体 `>=0.515625`，两个座位均 `>=0.46875`；
- OneStep paired delta：总体 `>=0`，两个座位均 `>=-0.03125`；
- 双方 decision P95 `<=500 ms`、peak RSS `<4 GiB`；
- 非法动作、NaN、assert、crash、domain/read-once/hash 违约均为 `INVALID`。

screen 只作灾难早停。有效 `GO` 必须同时通过 endpoint-control、final-audit、
screen、direct、OneStep delta、性能与资源门；它只授权全新 64-root domain 的
一次独立 replication，不授权 correctness、Selection、Validation、Test 或发布。

## 顺序、资源与停止条件

1. 冻结并提交本规格；
2. 实现三层 split、trajectory selector、endpoint lock、audit 和 protocol tests；
3. 在 pinned DGX image 运行 generator、focused Python、Clang 17 focused CTest、
   输入身份和 clean-worktree preflight；
4. 从 formal relabel 开始计时，依次运行两次 trajectory/selection、endpoint
   lock、两次 audit；失败立即停止；
5. audit 通过才运行 screen，screen 通过才按固定顺序运行 confirmation；
6. 65 分钟仍无 terminal report 即 `INVALID` 并停止。

本轮禁止重新抓 replay、生成新逻辑对局、读取 Rapid v9 逐样本 diagnostic、
BGA supervised heldout、任何旧比赛 payload、Selection、Validation 或 Test；
也禁止在结果后改变 threshold、partition、update 上限、loss 或 root 数。

## Required Evidence

- source commit、clean-worktree、image、runner、g0/checkpoint/corpus/self-play/
  Rapid v9/OneStep identities；
- historical exclusion、32/16/16 teacher pairs 与 265/64/64 BGA groups 的有序
  清单、计数、pair/group 不相交证明及 semantic hash；
- 128 局 source 重放、sidecar deterministic parity、private index payload
  exclusion 与全部 manifest SHA256；
- 两次完整 32-update control trajectory、eligible set、selected update、精确
  restored model/optimizer/value identity 和 endpoint-lock SHA256；
- 两次 final-audit 的 baseline/candidate/delta、资格布尔值与 semantic hash；
- screen/confirmation W-D-L、总体/双座、OneStep paired delta、P95、RSS 和报告
  hash；
- 总耗时、exit status、OOM/invalid 计数与 terminal 裁决；
- 明确证明所有被禁止的数据和根域均未读取。
