# Rapid v21：structured search-policy residual distillation

状态：Prototype 已完成并机械判定有效 `NO-GO`。两次 repetition 逐字段精确复现，
但所有 endpoint 均未达到 search visit loss 与 top-1 改善门；formal、Screen、
Confirmation、Replication、Selection、Validation 与 Test 均保持未读。证据见
[Rapid v21 Prototype 报告](../../reports/ai-training/2026-08-05-rapid-v21-structured-search-residual-no-go.md)。
本票只复用了已经存在的 BGA 与 g1–g4 自博弈工件，没有重新抓取 replay 或生成新
逻辑对局。

## 决策依据

Rapid v18/v20 已证明 structured residual 可以改善 BGA 与 OneStep teacher 的离线
指标并满足部署性能，但同一 immutable candidate 在两个 fresh 16-root Screen 上合计
仅为 `33/64 = 51.5625%`。继续改导出或重复同一 teacher preference 目标不能改善策略
本身。

现有 g1–g4 共 `1,024` 局、`126,133` 个决策；每个决策已密封合法动作和恰好
`256` 次 PUCT simulation 的完整 visit count。Rapid v6 使用过同一数据的
`terminal_return * visit_CE` 稠密模型更新，Rapid v8 只训练 success embedding；尚未
验证的是：保持强真人锚点和 frozen v6 parent 时，结构化 action-conditioned residual
能否直接学习无终局符号的搜索访问分布。

## 冻结输入

- parent bundle：`a5432019bfae41c11b3376f84aba35624bbd08f5e4161432443278608ee95b31`；
- parent model state：`ec1b0a5ebb9e8e6466a166bdea9d8f662ab7304e68fc22b1225724587620b9f6`；
- demonstration corpus：`d60bb46b0674ad125bb521558ed80093677e89bfc441e116fa32009306bdaed1`；
- BGA split：`dcea2713d9be42063f7b19990a6fd9a9f0cd286ebb9f93c01c6d6e7c285c25dd`；
- OneStep preference control index：
  `ef063cb64283ac7cc33bd255b2d2ab863ad5fa9a213346352213deeeae826b34`；
- action descriptor：`55cf7841c7b62bb59c1c83b197adfbbdff0c6f25b4553b23606e2543c58bb2f5`；
- g1–g4 self-play manifest：
  `a6320892c03e11c6e0b53fbb3f0cd5b2d5ee9cb098c66c1a0b1f8827c4e540cb`、
  `60f3472843f0e18f07cc5705b1477560b9e74ad3ba12afd2ff8d81e030ab8694`、
  `fb7f0bc7b90a125286973962b6f271af07d92e5c11dbeb85e7fcf5266c18e24e`、
  `e9eb08c8c2f963ffc24df230f668f5137d62446399fb7e72950812cd82c2740e`；
- run seed `20260805`；固定 NGC image
  `sha256:5eaae3d547b5b7fcb2e3bffb47eb51b320ca3f4ea639cec9fead199c3444fa13`。

自博弈按 `pair_index` 在每一代独立切分，两个 seat 永远位于同一 partition：

| Partition | pair index | 每代 games | g1/g2/g3/g4 decisions |
| --- | --- | ---: | --- |
| update | `[0,80)` | 160 | 19,992 / 19,383 / 19,709 / 19,537 |
| control | `[80,104)` | 48 | 6,211 / 5,945 / 5,808 / 5,917 |
| audit | `[104,128)` | 48 | 5,832 / 5,812 / 5,944 / 6,043 |

Prototype 只允许读取 update/control payload。Formal 从零重跑时只读取 update，唯一
endpoint 冻结后才读取 audit。允许读取全部 manifest、partition 边界、行数与 hash
元数据；禁止读取 Rapid v18–v20 比赛 payload、recovery supervised heldout、任何
strength/Selection/Validation/Test root 或 payload。

## 唯一训练变量

以下完全沿用 Rapid v18：

- `anchored-structured-residual-v1` wrapper、`structured-action-policy-v2` residual、
  maximum scale `0.25`；
- 每次从相同 seed 初始化并做 256-update、batch 256 的 BGA structured pretrain；
- residual 64 updates，每步 128 BGA + 128 第二目标，AdamW betas `0.9/0.95`、
  residual LR `1e-4`、raw scale LR `0.05`、weight decay `1e-4`、clip `1.0`；
- `0.625/0.375` loss mixture、`4 * KL(v6 || candidate)`、endpoint
  `1/2/4/8/16/32/64`、CUDA FP32/TF32 deterministic algorithms 和
  `torch.compile(fullgraph=True)`；
- value 输出逐 bit 保持 parent 的冻结零值。

唯一改变是第二目标及其 sampler stream：

```text
v18 = 0.625 * expert_CE + 0.375 * OneStep_pairwise + 4 * KL(parent || candidate)
v21 = 0.625 * expert_CE + 0.375 * search_visit_CE + 4 * KL(parent || candidate)
```

每 update 的 128 search rows 固定为 g1–g4 各 32 rows，从相应 partition 的完整 game
row 范围用 counter sampler 和 stream
`rapid-v21-structured-search-residual:visit-update` 等额抽取。`visit_CE` 使用
`visit_count / 256`；terminal return、winner、物理 seat、终局类型和选择动作均不进入
目标或权重。不得暴露 coefficient、partition 或 endpoint CLI。

## Prototype control 与机械门

两次 repetition 均从零开始。Control 固定读取：BGA 2,048 rows、OneStep teacher
2,048 rows，以及 self-play 2,048 rows（每代 512）。Baseline 必须由独立加载的 frozen
v6 parent 计算；每个 endpoint 必须同时满足：

- self-play visit CE 相对 baseline 至少降低 `2%`；
- self-play visit top-1 agreement 相对 baseline至少提高 `0.5pp`；
- BGA NLL 增量 `<=0.002`，accuracy 下降不超过 `0.25pp`；
- OneStep teacher pairwise loss 最多退化 `1%`，pairwise accuracy 与 top-1 各最多
  退化 `0.5pp`；
- BGA、teacher、self-play 三个 control 上的 `KL(v6||candidate)` 均 `<=0.02`；
- self-play control 上的 parent/candidate argmax changed 位于 `[0.01,0.10]`；
- 所有数值有限，pretrain 行为与 Rapid v18 冻结值匹配，value 未改变。

两次 repetition 排除计时/显存后必须逐字段和 state hash 精确相等。合格 endpoint 按
self-play visit CE 更低、visit top-1 更高、BGA NLL 更低、update 更小机械选择。
至少一个 endpoint 合格才为 prototype `GO`；总时限 `600` 秒。

Prototype `GO` 只授权从零 formal 重跑所选 endpoint。Formal audit 使用相同相对门，
并额外要求 eager/TorchScript 8,192 state bit-exact 或最大误差 `<=1e-5`、C++ runtime
transform 为 `torch-jit-freeze-v1`、125-state 五进程 P95 `<=500 ms`、任一请求
`<5 s`、peak RSS `<4 GiB`。Formal 只发布一个 immutable bundle。

## Fresh strength 域

以下域现在预注册，但 formal 全部门通过前不得读取：

| Stage | evaluation set | roots | games/比较 |
| --- | --- | --- | ---: |
| Screen | `learner-structured-search-residual-v1-screen` | `[55552,55568)` | 32 |
| Confirmation | `learner-structured-search-residual-v1-confirmation` | `[55680,55712)` | 64 |
| Replication | `learner-structured-search-residual-v1-replication` | `[55808,55872)` | 128 |

Screen 是快速灾难筛查，要求 candidate vs parent overall `>=0.5625`、两个 seat
各 `>=0.50`，并满足 formal 性能/RSS 门。失败立即 `NO-GO`；通过才原子写入
Confirmation armed marker。

Confirmation 同 root、同 seat 完成 candidate vs parent、parent vs OneStep、candidate
vs OneStep。Direct 要求 overall `>=0.546875`、两 seat 均 `>0.50`；OneStep delta
要求 overall `>=0`、两 seat 均 `>=-0.03125`。通过只授权同一 bundle 在 Replication
域重跑。

Replication direct 要求 overall `>=0.55`、两 seat 均 `>0.50`；OneStep delta 仍为
overall `>=0`、两 seat均 `>=-0.03125`。只有全部有效且通过，才构成 #33 rapid seed
`GO`，授权两个独立 12 小时 seed；否则关闭本配方。不得追加 root、池化历史 Screen、
放宽门槛或读取后续域。

## 决策边界

- `GO`：按 prototype → formal → Screen → Confirmation → Replication 单向推进，每步
  先密封 hash/report；
- `NO-GO`：关闭 structured visit-target 单变量，不用 control 或比赛结果扫描
  coefficient、terminal-return filter、generation 权重或 residual scale；
- `INVALID`：仅代码、环境、输入身份、时限或完整性失败时，允许修复后以相同合同和
  新输出目录从头运行；不得保留已训练 state；
- 全程不读取 Selection `[60000,60511]`、Validation `[60512,61535]` 或 Test v1
  `[40000,48191]`。
