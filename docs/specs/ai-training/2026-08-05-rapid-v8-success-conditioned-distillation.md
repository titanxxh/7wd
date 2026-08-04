# Rapid v8：成功条件化离线蒸馏

状态：正式运行完成，`NO-GO`（2026-08-05）。验收证据见
[Rapid v8 成功条件化离线蒸馏报告](../../reports/ai-training/2026-08-05-rapid-v8-success-conditioned-distillation.md)。

## 问题与唯一新学习信号

Rapid v7 证明四代均衡 `signed-return + KL2` 能稳定守住 OneStep，但在
64-root 上对 g0 仅为 52.34375%，未达到 55% direct 复现门。该 loss 家族
停止，不再调整 signed-return、winner-only 或 KL 标量。

v8 改用成功条件化监督学习。对每条已有 self-play 决策，将完整终局 actor
return 作为条件 `z∈{-1,0,+1}`，用普通正向 visit-distribution CE 学习
`pi(a|s,z)`；部署时固定 `z=+1`，即请求“成功轨迹中的行为”。输家不再以
负 CE 反向推开动作，而是在 `z=-1` 分支上正常学习，因此赢家与输家信号
可被显式分离。

这是与 v5–v7 不同的学习变量。它继续使用 g0 KL 只作为部署分支的遗忘
护栏，不使用 value loss、signed loss 或 winner-only 筛选。

## 冻结输入

- Rapid v7 terminal / run manifest SHA256：
  `5f2d93f7be6993278aae39912514228a2bf963a5f0ce179c29b43f910d904b08` /
  `68ed756f8b63e7e8ff53b3f1501173ecee38c2e792149f16ed3d00f6cef25107`；
  必须为 direct false、OneStep true 的有效 `NO-GO`；
- g0 bundle / warm-start checkpoint / warm-start manifest：
  `41be5a08402cdf405d767783c6a3d121e88610ecbbfa5d937db8c601f0d0a776` /
  `9052e1a05c639bd5ee9e2ede97ca5b18cdc13ccde2b35f181cbd3a54b3e74286` /
  `7bbe64e005394874490e705734b996a6a2ad862d98a2d0fc0395b8a58393389f`；
- demonstration corpus / split：
  `d60bb46b0674ad125bb521558ed80093677e89bfc441e116fa32009306bdaed1` /
  `6018139d9dbd2dca9359db5f2f34f439563b6439ec955da9d1a66c6d271daeda`；
- g1–g4 self-play manifest、rows、games 与 Rapid v6 完全相同：共 1,024
  局、126,133 决策，不重新抓取、不生成新 self-play。

正式输出只写：

`artifacts/ai-training/rapid-v8-success-conditioning/seed-20260803-v1`

## 条件化模型与精确折叠

从 g0 `DenseResMlp` 精确启动，新增唯一训练参数
`e_success∈R^512`，零初始化。训练前向为：

`h0 = SiLU(encoder(s) + z * e_success)`。

其余四个 residual blocks、normalization、policy head 不变。demonstration
没有终局条件，固定 `z=0`；self-play 使用 actor-perspective terminal return。

训练结束后不改变 bundle/C++ 接口，而是执行：

`encoder.bias := encoder.bias + e_success`。

然后丢弃条件参数并导出普通 `DenseResMlp`。折叠前 `z=+1` 与折叠后普通
forward 的 FP32 合法动作 logits 最大绝对误差必须 `<=5e-5`。导出仍满足
现有 `dense-resmlp-v1`、TorchScript 和 frozen bundle schema。

只读 64-update 原型证据：4.556 秒、KL 0.007380、条件向量 norm 0.070398、
gradient norm 1.532、fold max error `1.836e-5`、value hash 不变。完整
256-update 原型用时 22.652 秒，KL 0.009834、条件向量 norm 0.288520、
gradient norm 1.581、fold max error `3.487e-5`、value hash 不变。正式
`5e-5` 容差在完整原型后、任何强度 root 使用前冻结。这些只证明数值与
折叠安全，不是强度证据。

## 训练合同

单候选 ID `success-conditioned-g1-g4-kl2`：

- fresh AdamW，lr `1e-4`、betas `(0.9,0.95)`、weight decay `1e-4`、
  gradient clip `0.5`；
- batch 2,048：512 demonstration，g1/g2/g3/g4 各 384 self-play；
- 四代沿用固定 `multi-generation-balanced-v1` counter，每代 0–98,303；
- 256 updates，demo counter 0–131,071；
- objective：
  `0.25 CE_demo(z=0) + 0.75 CE_visit(z=terminal_return)`
  `+ 2.0 KL(pi_g0 || pi_candidate(z=+1))`；
- KL 只在合法动作上，在同批 self-play state 上计算；g0 reference 全程
  eval/no-grad；
- value loss absent，value head before/after/fold hash 必须均为
  `29a6d5c2a6c2c64b72e3f217db77f5b95962406903a42214445d0be3f53b2945`；
- 所有 loss、gradient、embedding、fold error 必须有限。

## 快速筛查与 confirmation

Python/C++ 同时登记两个全新域：

- `learner-success-conditioning-v1-screen = [51840,51856)`；
- `learner-success-conditioning-v1-confirmation = [51968,52000)`。

训练密封后先跑 candidate vs g0 的 16-root 双座灾难筛查。只有 overall
`>=0.50` 且两座均 `>=0.375` 才写 confirmation armed marker；否则立即
有效 `NO-GO`。screen 只用于早停，不作为最终 GO 证据。

通过 screen 后，以固定 2 workers 在 32-root confirmation 按顺序完成：

1. candidate vs g0；
2. g0 vs `one_step:v1`；
3. candidate vs `one_step:v1`。

`GO` 必须全部满足：

- direct overall `>=0.515625`，两座均 `>=0.46875`；
- 同 root/seat OneStep delta overall `>=0`，两座均 `>=-0.03125`；
- screen 与三项 confirmation 的双方 decision P95 均 `<=500 ms`，peak
  RSS 均 `<4 GiB`；
- 输入身份、条件 counter、value 冻结、fold、bundle/runner/protocol、
  read-once 和有限数值合同全部通过。

完整但强度门失败为 `NO-GO`；身份、资源、顺序或 65 分钟截止违约为
`INVALID`。`GO` 只授权全新 64-root 独立复现。

每个 root 都交换座位，OneStep 又按同 root/座位配对，因此约 56.024%
的实战先手胜率不能制造候选增益。

## 隔离与运行前门

- 不读 Rapid v7 比赛 payload、replay heldout、Selection、Validation、Test；
- 不重新抓 replay、不生成 self-play；
- 正式运行由 detached user systemd service 承载；
- 运行前通过 generator、聚焦 Python、Clang 17 protocol CTest，并确认
  工作树干净、输出根不存在、无并发 CPU benchmark。
