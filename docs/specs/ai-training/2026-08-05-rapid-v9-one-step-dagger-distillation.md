# Rapid v9：OneStep teacher DAgger 蒸馏

状态：正式运行完成，`NO-GO`（2026-08-05）。验收证据见
[Rapid v9 报告](../../reports/ai-training/2026-08-05-rapid-v9-one-step-dagger-distillation.md)。

## 决策

Rapid v8 的 success conditioning 和随后 expert-proximal 原型均未形成稳定策略
提升。尤其是 [expert-proximal NO-GO](../../reports/ai-training/2026-08-05-expert-proximal-prototype.md)
证明：当前 g0 继续拟合同一 BGA expert label 只会增加 group 记忆。Rapid v9
因此只测试一个新变量：在**既有 g0 到达状态**上加入冻结 `one_step:v1` 的动作
标签，同时保留 BGA 专家动作作为策略锚点。

本轮不是复用 self-play winner、terminal return、弱 value head 或 search visit
target。它也不重新抓 replay、不生成新的逻辑 self-play 对局、不读取 BGA
supervised heldout。teacher label 只能改变 policy；value head 必须保持逐字节不变。

## 冻结输入

### Parent

- g0 checkpoint：
  `artifacts/ai-training/rapid-da-is-exit-v2/seed-20260803-v3/warm-start/checkpoint-000256`；
- checkpoint SHA256：
  `9052e1a05c639bd5ee9e2ede97ca5b18cdc13ccde2b35f181cbd3a54b3e74286`；
- g0 bundle SHA256：
  `41be5a08402cdf405d767783c6a3d121e88610ecbbfa5d937db8c601f0d0a776`；
- g0 model SHA256：
  `0492c241db22e627d8c1a8026483d6b2726fc38bf293b66db09033b48d3fda6c`；
- warm-start run manifest SHA256：
  `7bbe64e005394874490e705734b996a6a2ad862d98a2d0fc0395b8a58393389f`。

### BGA policy anchor

- demonstration corpus：165,297 decisions、1,375 games、457 train groups；
- corpus manifest SHA256：
  `d60bb46b0674ad125bb521558ed80093677e89bfc441e116fa32009306bdaed1`；
- 延用已打开的内部诊断边界：按
  `SHA256("expert-only-internal-group-v1:" + group_id)` 排序，前 64 groups 只作
  incremental diagnostic，其余 393 groups 才能进入 Rapid v9 update；
- 这 64 groups 不是冻结的 64-group supervised heldout，不得把结果描述成正式
  held-out 泛化证据；真正 supervised heldout 的 sample payload 继续关闭。

### 既有 g0 轨迹与 teacher

- 只接受 generation-1 self-play manifest：
  `a6320892c03e11c6e0b53fbb3f0cd5b2d5ee9cb098c66c1a0b1f8827c4e540cb`；
- 该输入包含 128 paired roots、256 完整 games、32,035 decisions，source bundle
  必须是上述 g0；raw game 的文件 hash、root seed、seat swap、information state、
  legal actions、chosen action、terminal transcript 均须先与 manifest 重验；
- teacher 固定为 `one_step:v1`，policy hash `770259415840d80e`；labeler 必须在原
  player information boundary 上调用该 teacher，teacher action 必须合法；
- 以 `SHA256("one-step-dagger-v1:collection:" + root_seed)` 排序 128 个 paired
  roots，只取前 64 pairs，且一个 pair 的两个 seat-swap games 不得拆开；
- 在这 64 pairs 内再以
  `SHA256("one-step-dagger-v1:diagnostic:" + root_seed)` 排序，前 16 pairs/32
  games 只作 teacher diagnostic，其余 48 pairs/96 games 进入 update；
- relabel 只能写 information state、legal actions、actor、source action、teacher
  action、root/pair/decision identity 和 teacher verbose identity。terminal return、
  winner、terminal reason、search visits/value 或真实 hidden state 均不得进入训练
  index；terminal transcript 只用于重放完整性验证。

这一步是对已经存在并已正式 admission 的轨迹做确定性 sidecar relabel，不改变
其动作历史或 chance schedule。任一 source mismatch、teacher 非确定、两个座位
拆分、label 越界或输入 hash 漂移都令本轮 `INVALID`。

## 唯一训练档

不做档位 sweep，也不允许在内部或 strength 结果之后修改下列参数：

| 项 | 冻结值 |
| --- | ---: |
| profile | `one-step-dagger-full-kl4` |
| initialization | 精确 g0 model state |
| optimizer | fresh AdamW |
| learning rate | `1e-4` |
| betas | `(0.9, 0.95)` |
| weight decay | `1e-4` |
| updates | 32 |
| total batch | 2,048 |
| BGA expert / teacher | 1,024 / 1,024 |
| policy loss | `0.5 * expert_CE + 0.5 * teacher_CE` |
| proximal loss | `4.0 * KL(g0 || candidate)`，在合并 batch 的合法动作上计算 |
| gradient clip | `1.0` |
| trainable | encoder、residual blocks、final normalization、policy head |
| frozen | value head |
| dtype/device | FP32 / CUDA，确定性算法 |

BGA sampler 在 393 update groups 内保持 uniform-group → game → decision；teacher
sampler保持 uniform-pair → seat-swap game → decision。counter、stream 名、group/
pair 清单和顺序必须进入 training mix hash。不得使用 diagnostic group/pair 更新，
也不得从 teacher verbose breakdown 构造软分数或 margin。

## 内部资格门

训练前后都在完全相同的 probe 上评估：

- BGA：`expert-proximal-diagnostic-v1` 的固定 4,096 samples；
- teacher：全部 16 diagnostic pairs/32 games 的所有 decision；
- 两类 probe 都报告 g0/candidate NLL、top-1 accuracy、合法动作
  `KL(g0 || candidate)` 和 argmax changed fraction。

只有同时满足以下条件才允许导出 candidate bundle 和打开 strength screen：

1. teacher diagnostic NLL 至少下降 `0.02`；
2. teacher diagnostic top-1 accuracy 至少提高 `1.0pp`；
3. BGA diagnostic NLL 增量不高于 `0.005`；
4. BGA diagnostic accuracy 下降不超过 `0.25pp`；
5. 两类 diagnostic 的 KL 均不高于 `0.02`；
6. teacher diagnostic argmax changed 在 `[0.01, 0.10]`；
7. value head state SHA256 与 g0 相同，所有 loss/parameter 有限；
8. 预检固定 2-pair relabel parity 独立复跑得到相同 semantic hash；正式 split、
   training 和 probe 独立复跑得到相同 semantic hash。

任一资格门失败为有效 `NO-GO`，不得用 strength root 选择 update 数、KL 或模块
冻结方式。

## Fresh-root 强度门

资格通过后，candidate 仍部署为普通 `dense-resmlp-v1` bundle，并使用与 g0
完全相同的 256-simulation `rapid-search-v1` wrapper。每个 root 都交换座位。

### Screen

- domain：`learner-one-step-dagger-v1-screen=[52096,52112)`；
- 16 roots / 32 games，唯一比较 `candidate vs g0`；
- 只在总体 `>= 0.50` 且两个座位均 `>= 0.375` 时 armed confirmation；
- screen 只是灾难筛查，不构成 GO。

### Confirmation

- domain：`learner-one-step-dagger-v1-confirmation=[52224,52256)`；
- 32 roots / 64 games each，依次运行：
  1. `candidate vs g0`；
  2. `g0 vs one_step:v1`；
  3. `candidate vs one_step:v1`；
- direct gate：candidate vs g0 总体 `>= 0.515625`，两个座位均
  `>= 0.46875`；
- OneStep paired delta：candidate 减 g0 的总体不低于 `0`，两个座位均不低于
  `-0.03125`；
- 双方 decision P95 均不高于 500 ms，peak RSS 低于 4 GiB；
- 任一非法动作、NaN、assert、crash、root/domain/hash/read-once 违约均令本轮
  `INVALID`。

现有 BGA 审计的先手胜率约 56.024%，因此所有 strength 比较必须继续使用同 root
双座位交换，并单独执行 seat 0/1 门；不得用总体胜率掩盖座位退化。

## 顺序、资源和停止条件

1. 冻结本规格并提交；
2. 实现 label sidecar、paired split、training、probe、bundle 和 protocol tests；
3. 在 pinned DGX image 上运行 generator/Python focused tests、Clang 17 focused
   CTest、真实输入 hash 和 clean-worktree preflight；
4. 从 relabel 开始计时，运行内部资格；失败立即停止；
5. 资格通过才运行 screen；screen 失败立即停止；
6. screen 通过才按固定顺序运行 confirmation；
7. relabel 开始后 65 分钟仍无 terminal report，本轮为 `INVALID` 并停止。

有效 `GO` 必须同时通过内部资格、screen、direct、OneStep delta、性能和资源门。
GO **只授权**使用全新 64-root domain 做一次独立 replication；不授权 correctness
全门、Selection、Validation、Test 或发布。NO-GO 后不得追加 root 或调整本配方。

## Required Evidence

- source commit、clean-worktree、runner/bundle/model/checkpoint/corpus/self-play/
  OneStep policy identities；
- 64 collection pair、48 update pair、16 diagnostic pair 的有序清单和 semantic
  hashes，并证明两个 seat-swap games 同组；
- raw source 验证计数、relabel sidecar hash、固定 2-pair teacher deterministic
  parity hash；
- 训练 mix/config、32-step metrics、value-before/after hash；
- 两类 diagnostic 的 g0/candidate/delta 指标和机械资格布尔值；
- screen/confirmation 的 root domain、W-D-L、总体/双座、paired OneStep delta、
  P95、RSS、report SHA256；
- 总耗时、退出状态、OOM/invalid 数和 terminal `GO`/`NO-GO`/`INVALID` 裁决；
- 明确证明没有重新抓 replay、没有生成新逻辑对局，也没有读取 BGA supervised
  heldout、旧比赛 payload、Selection、Validation 或 Test。
