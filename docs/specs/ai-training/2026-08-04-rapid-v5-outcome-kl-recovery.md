# Rapid v5：Outcome-aware policy improvement + g0 KL 恢复

状态：v1 已执行，资源门 `INVALID`（2026-08-04）。

正式终态见
[Rapid v5 v1 资源门 INVALID 报告](../../reports/ai-training/2026-08-04-rapid-v5-v1-invalid.md)。
三档训练和 value 冻结都成功，但首档 screen 的 g0 对手 decision
P95 为 501.670 ms，超过 500 ms 门 1.670 ms。本域已永久停用；
后续只能按新合同和新根域恢复。

## 问题与恢复变量

Rapid v4 在新 64-root 域证明 `demo-heavy` 的 75/25 标量权重不能
稳定改善强度：direct 仅 52.34375%，后手位为 50%，对 OneStep
的同根同座增量为 -8.59375pp。因此 v5 不再扫描 demonstration /
self-play 权重，也不使用 Rapid v3 的任一 profile 作为起点。

旧路线已排除 shared/independent value、4 倍自博弈数据、replay value
预训练、bottleneck head、shrinkage 校准和在线 value warm-up；它们都
无法在 fresh 轨迹上稳定胜过 seat-constant baseline。2026-07-28 的
warm-up 票预注册了但未执行的一个出口是“MC-advantage policy update +
KL-to-BC 保护”。v5 执行这个尚未验证的学习机制，不重复 value
路线。

只读训练诊断显示，g1 在已有 32,035 个 generation-1 self-play
决策上把 visit cross-entropy 从 g0 的 1.128515 降到 1.101774，但
胜方/败方行分别为 1.101843 / 1.101707，并没有用终局结果区分
好坏决策。`demo-heavy` 对 g0 的 mean KL 为 0.030884，top-1 分歧
15.752%，但 visit cross-entropy 反而为 1.141899。这些数字只用旧
训练 shard，不是强度证据；它们只冻结 v5 的变量选择。

## 冻结输入

- Rapid v4 terminal report canonical SHA256：
  `1527991af37aaf62346cb527b76872a57f2f2997a3c0de9f63520aec5d706c7f`，
  必须是有效 `NO-GO`，direct 与 OneStep 门均为 false。
- Rapid v4 run manifest SHA256：
  `494a77ef8fd233fb57be241981d8ee13666e1af24102adc0b8c7e60a1aa49ce0`。
- g0 bundle SHA256：
  `41be5a08402cdf405d767783c6a3d121e88610ecbbfa5d937db8c601f0d0a776`。
- g0 warm-start checkpoint SHA256：
  `9052e1a05c639bd5ee9e2ede97ca5b18cdc13ccde2b35f181cbd3a54b3e74286`；
  warm-start run manifest SHA256：
  `7bbe64e005394874490e705734b996a6a2ad862d98a2d0fc0395b8a58393389f`。
- generation-1 self-play manifest SHA256：
  `a6320892c03e11c6e0b53fbb3f0cd5b2d5ee9cb098c66c1a0b1f8827c4e540cb`；
  共 256 局、32,035 个完整终局决策，训练只复用密封 memmap
  shard，不新生成自博弈局。
- demonstration corpus/split SHA256：
  `d60bb46b0674ad125bb521558ed80093677e89bfc441e116fa32009306bdaed1` /
  `6018139d9dbd2dca9359db5f2f34f439563b6439ec955da9d1a66c6d271daeda`。
- 固定完整 base game + Pantheon + Agora、`release-search-v1`、belief、
  RNG、schema、action registry、Clang 17 runner 和 pinned DGX image。

正式输出只写：

`artifacts/ai-training/rapid-v5-outcome-kl-recovery/seed-20260803-v1`

## 冻结学习目标

三档都从上述 g0 checkpoint 精确启动，使用全新 AdamW，学习率
`1e-4`、batch `2048`（512 demonstration + 1536 self-play）、gradient clip
`0.5`，固定 sampler counter，运行 64 updates。g0 reference 全程 eval /
no-grad；同一批 self-play 状态的 KL 方向固定为
`KL(pi_g0 || pi_candidate)`，只在合法动作上计算。

对 self-play 行 `i`，记完整 root visit 分布为 `q_i`，执行者终局
回报为 `z_i in {-1,0,1}`，`c_i = CE(q_i, pi_candidate)`，
demonstration expert CE 为 `D`，批内 mean KL 为 `K`。三档目标为：

| Profile | 总 loss | 意图 |
| --- | --- | --- |
| `winner-kl1` | `0.25 D + 0.75 mean(c_i | z_i=+1) + 1.0 K` | 只蒸馏胜方 search visits |
| `signed-kl1` | `0.25 D + 0.75 mean(z_i c_i) + 1.0 K` | 模仿胜方、反向抑制败方 |
| `signed-kl2` | `0.25 D + 0.75 mean(z_i c_i) + 2.0 K` | 同上，但加强 g0 保护 |

三档均不计算 value loss，value head 参数必须与 g0 位级相同，
value 输出必须仍为有限零值。每档在独立子进程训练并退出，避免
runner RSS 继承训练 high-water。未来不得依据 screen 结果调 KL
系数或更改目标符号。

## 新根域、screen 与 confirmation

Python 与 C++ protocol 同时登记：

- `learner-recovery-v1-screen = [50928, 50944)`；
- `learner-recovery-v1-confirmation = [51056, 51088)`。

Screen 固定按 `winner-kl1 -> signed-kl1 -> signed-kl2` 顺序，每档对 g0
运行 16 roots，每根交换座位，共 32 局。全部密封后，候选必须
overall `>=0.50` 且两座均 `>=0.4375` 才可入选；按 overall、
min-seat、seat-sum 降序，完全平局时优先
`signed-kl2 -> winner-kl1 -> signed-kl1`。无入选档时立即产生有效
`NO-GO`，不读 confirmation。

有入选档时，confirmation 固定按以下顺序运行，每项 32 roots /
64 局，三项使用完全相同的 root 和座位：

1. selected vs g0；
2. g0 vs `one_step:v1`；
3. selected vs `one_step:v1`。

run manifest 与 screen/confirmation armed marker 都必须 read-once；根一旦
读取，不得中断后续跑、追加或复用。

## 预注册裁决

Confirmation `GO` 必须全部满足：

- selected vs g0 overall `>=0.515625`，两座均 `>=0.46875`；
- 同根同座的 `(selected vs OneStep) - (g0 vs OneStep)` overall
  `>=0`，两座均 `>=-0.03125`；
- 所有评估的双方 decision P95 均 `<=500 ms`，peak RSS 均
  `<4 GiB`；
- profile 目标、value 冻结、根域 cardinality、策略/bundle/runner/
  protocol hash、有限数值与 read-once 合同全部通过。

`GO` 只授权在新的 64-root 域独立复现 selected objective，不授权
新的流式自博弈、#33 跨 seed、Selection、Validation、Test 或发布。
合同完整但无 screen 入选或 confirmation 强度门失败为 `NO-GO`。
输入、顺序、hash、根域、value 冻结、read-once、P95、RSS 或硬截止
违约为 `INVALID`。

现有 1,519 局准入实战的先手胜率为 56.024%；但本轮所有强度门
都在每个相同 root 交换座位，OneStep 增量还在相同 root/座位
中两次配对，因此固定先手优势不会制造候选增益。

## 时间、隔离与证据

- 正式编排使用 3 个 evaluation workers、root batch size 1；
- 从 run manifest 创建到 terminal report 的硬截止为 65 分钟；
- 训练子进程预计每档少于 15 秒，screen 预计少于 15 分钟，
  confirmation 预计少于 30 分钟；
- 不重新抓取 replay，不生成 self-play，不读 replay heldout、Rapid
  v3/v4 比赛 payload、Selection、Validation 或 Test roots；
- 运行前必须在新提交上通过生成材料检查、聚焦 Python 测试、
  Clang 17 runner 构建与 protocol CTest，并确认工作树干净。

| 需求 | 代码证据 | 正式证据 |
| --- | --- | --- |
| 三档 outcome/KL 目标与 g0 精确绑定 | recovery module tests | training mix + profile reports |
| value 完全冻结 | tensor/hash tests | before/after value state SHA256 |
| 新 screen/confirmation 根域一致 | Python/C++ protocol tests | armed markers + sealed reports |
| 机械选档与 direct/OneStep 裁决 | verdict tests | screen + terminal report |
| 快速反馈与 Test 隔离 | orchestrator | elapsed/resource/isolation fields |
