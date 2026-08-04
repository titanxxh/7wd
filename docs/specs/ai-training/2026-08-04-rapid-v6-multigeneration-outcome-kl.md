# Rapid v6：四代均衡 Outcome/KL 恢复

状态：已冻结，等待实现与新源提交上的正式运行。

## 问题与唯一学习变量

Rapid v5 证明 `signed-return + KL(pi_g0||pi_candidate)` 能把对
OneStep 的总体退化收窄到 0，但只在 generation-1 shard 上训练的
64-update `signed-kl2` 对 g0 在新 32-root confirmation 仅为
48.4375%。同一 shard 上的 loss 标量变体因此停止。

Rapid v2 已生成但后续恢复票尚未共同使用的 generation 1–4 self-play
共有 1,024 局、126,133 个完整终局决策。v6 保留 v5 已通过
的 signed-return、KL2、g0 起点和 value 冻结，只把自博弈训练数据从
g1 扩展到现有 g1–g4 的均衡混合。

默认四代 window 会按最新到最旧分配 40/30/20/10，这会过度采样
已知退化最深的后期 policy 轨迹。v6 事前冻结为每个 batch 四代各
384 行，每代精确 25%；256 updates 让每代被采样 98,304 次，
约为各 shard 的 3.1 倍行数，与 v5 对 g1 的约 3.1 倍曝光一致。
因此 256 updates 是四倍数据的比例预算，不是独立的训练量调参。

## 冻结输入

- Rapid v5 v2 terminal report / run manifest SHA256：
  `f25c75040c79ad25418598df83a07622b9a9db45226160ab7b0eba2dcf56aa3d` /
  `47729bc0e3e69e27b61038b882a4295d3af270df814a88cb73b9fddd94596697`；
  必须是 direct false、OneStep true 的有效 `NO-GO`。
- g0 bundle / warm-start checkpoint / warm-start manifest SHA256：
  `41be5a08402cdf405d767783c6a3d121e88610ecbbfa5d937db8c601f0d0a776` /
  `9052e1a05c639bd5ee9e2ede97ca5b18cdc13ccde2b35f181cbd3a54b3e74286` /
  `7bbe64e005394874490e705734b996a6a2ad862d98a2d0fc0395b8a58393389f`。
- demonstration corpus / split SHA256：
  `d60bb46b0674ad125bb521558ed80093677e89bfc441e116fa32009306bdaed1` /
  `6018139d9dbd2dca9359db5f2f34f439563b6439ec955da9d1a66c6d271daeda`。
- 四代 self-play manifest：

| Generation | Manifest SHA256 | Rows | Games | 终局（civilian/military/political/science） |
| --- | --- | ---: | ---: | --- |
| g1 | `a6320892c03e11c6e0b53fbb3f0cd5b2d5ee9cb098c66c1a0b1f8827c4e540cb` | 32,035 | 256 | 178/59/18/1 |
| g2 | `60f3472843f0e18f07cc5705b1477560b9e74ad3ba12afd2ff8d81e030ab8694` | 31,140 | 256 | 157/69/29/1 |
| g3 | `fb7f0bc7b90a125286973962b6f271af07d92e5c11dbeb85e7fcf5266c18e24e` | 31,461 | 256 | 174/49/29/4 |
| g4 | `e9eb08c8c2f963ffc24df230f668f5137d62446399fb7e72950812cd82c2740e` | 31,497 | 256 | 171/58/25/2 |

- 固定完整 base + Pantheon + Agora、`release-search-v1`、belief、RNG、
  schema、action registry、pinned DGX image 和 Clang 17 runner。

正式输出只写：

`artifacts/ai-training/rapid-v6-multigeneration-recovery/seed-20260803-v1`

## 训练合同

单一候选 ID 为 `balanced-g1-g4-signed-kl2`：

- 从 g0 checkpoint 精确启动，使用全新 AdamW，学习率 `1e-4`、
  gradient clip `0.5`；
- batch 为 2,048：512 demonstration，g1/g2/g3/g4 各 384 self-play；
- 四个单代 `SelfPlayWindowSampler` 使用独立固定 stream
  `multi-generation-balanced-v1`，每代 counter 从 0 连续到 98,303；
- 执行 256 updates，demonstration counter 从 0 连续到 131,071；
- 每批目标仍为
  `0.25 D + 0.75 mean(z_i * CE(q_i, pi_candidate)) + 2.0 KL(pi_g0||pi_candidate)`；
- KL 只在合法动作上计算，g0 reference 全程 eval/no-grad；
- 不计算 value loss，value head before/after logical SHA256 必须均为
  `29a6d5c2a6c2c64b72e3f217db77f5b95962406903a42214445d0be3f53b2945`，
  value 输出必须仍为有限零值。

只读训练原型在 64/128/192/256 updates 的 mean KL 分别约为
0.00542 / 0.00595 / 0.00706 / 0.00822，gradient norm 有限，value 哈希
不变。这些只是数值安全证据，不是强度证据。

## 新根域与快速裁决

Python/C++ protocol 同时登记：

`learner-multigeneration-v1-confirmation = [51456,51488)`。

不再使用 16-root screen，训练密封后写 read-once armed marker，固定按
以下顺序执行三项同根同座评估，每项 32 roots / 64 局：

1. candidate vs g0；
2. g0 vs `one_step:v1`；
3. candidate vs `one_step:v1`。

`GO` 必须全部满足：

- direct overall `>=0.515625`，两座均 `>=0.46875`；
- 同根同座 OneStep delta overall `>=0`，两座均 `>=-0.03125`；
- 三项双方 decision P95 均 `<=500 ms`，peak RSS 均 `<4 GiB`；
- 数据身份、四代精确 25% batch、counter、value 冻结、bundle/runner/
  protocol hash、有限数值和 read-once 合同全部通过。

合同完整但强度门失败为 `NO-GO`；任一身份、资源、顺序或截止
违约为 `INVALID`。`GO` 只授权在全新 64-root 域独立复现，不授权
新 self-play、跨 seed、Selection、Validation、Test 或发布。

每个 root 候选与对手交换座位，OneStep delta 再在相同 root/座位
配对，因此实战数据中 56.024% 的先手胜率不会制造候选增益。

## 时间与隔离

- 固定 2 evaluation workers、root batch size 1；
- 从 run manifest 到 terminal report 硬截止 65 分钟；
- 训练预计 `<60 s`，三项评估预计 `<40 min`；
- 不重新抓 replay、不生成 self-play，不读 Rapid v5 比赛 payload、
  replay heldout、Selection、Validation 或 Test roots；
- 运行前必须在新提交上通过生成材料检查、聚焦 Python 测试、
  Clang 17 runner 构建和 protocol CTest，并确认输出根不存在。
