# Rapid v33：behavior-centered OneStep component natural gradient

## 状态与目标

状态：**CLOSED / DEVELOPMENT NO-GO**。

正式结果见
[`docs/reports/ai-training/2026-08-05-rapid-v33-behavior-centered-onestep-components-no-go.md`](../../reports/ai-training/2026-08-05-rapid-v33-behavior-centered-onestep-components-no-go.md)。
source `5875edb980b1f51b1eeb30963806e5b408372bba` 上的两次完整运行逐 bit
一致，但 combined macro gain、pair bootstrap、early gain 与 generation protection
四个预注册效果门失败。本机制不得产生 candidate，也不得通过过滤 late/age、删除
generation 或扫描 KL/ridge/component 挽救。

Rapid v28 的 full-policy chosen-action terminal update 在新 token29 上方向反转；
Rapid v26/v30/v32 又关闭了把 terminal return 作为绝对、TD potential 或 pairwise
public-state value 的路线。本票不再拟合 state value，也不更新 neural policy。

现有 g1–g4 自博弈在每个决策保存了精确 search visits、实际采样动作和完整终局，
Rapid v15 还为同一批状态保存了 OneStep 对每个合法动作的 12 项 heuristic breakdown
与 tactical rank。v33 把这些 breakdown 当作低维 action-conditional counterfactual
covariates，在真实生成行为分布下中心化，用同 root 双座终局差形成 13 维自然梯度。
它只判断该低容量动作方向能否在两个已消费 pair 分区上同时产生 outcome-aligned
off-policy gain。

无论结果如何，本票都不是 independent audit、可部署 candidate、Rapid seed GO 或
strength 证据。Development GO 只授权另写全新 current-parent collection/integration
票。

## 冻结输入、身份与隔离

### Self-play 与随机 pair split

只允许读取：

`artifacts/ai-training/rapid-da-is-exit-v2/seed-20260803-v3/generations/`

g1–g4 semantic SHA256：

- `a6320892c03e11c6e0b53fbb3f0cd5b2d5ee9cb098c66c1a0b1f8827c4e540cb`；
- `60f3472843f0e18f07cc5705b1477560b9e74ad3ba12afd2ff8d81e030ab8694`；
- `fb7f0bc7b90a125286973962b6f271af07d92e5c11dbeb85e7fcf5266c18e24e`；
- `e9eb08c8c2f963ffc24df230f668f5137d62446399fb7e72950812cd82c2740e`。

沿用 Rapid v15 已冻结随机 pair split，不重新分区：

- path：
  `artifacts/ai-training/rapid-v15-one-step-preference/seed-20260803-v1/teacher/pair-split.json`；
- semantic/file SHA256：
  `b2e4cd71421a4d8fa54f8b3f18d639629c327cb187cce78ce41fb108b44ff6b2` /
  `36ff4fc9184014ae8f6b7e94032c924c9a2e35f58dc89bce62d58ded60dfd14f`；
- update/control/audit：每代 `80/24/24` pairs，总计 `320/96/96` pairs；同 root
  两盘永不拆分；
- discordant roots：`165/39/49`；逐代 update `46/41/39/39`、control
  `10/13/7/9`、audit `12/16/13/8`。

三个分区都已被旧路线消费，只能作 development。control/audit 不提供 independent
confirmation。

### OneStep preference sidecars

只允许复用现有 sidecar，不重新 relabel：

- sidecar manifest semantic/file SHA256：
  `0852116956030aead250727f80e4d5502bebc83431992610893d7d667effaebd` /
  `8a8ced5c4c66764c5284558b475da5de65417826066331013ab93a3653b791bc`；
- update-control index semantic/file SHA256：
  `ef063cb64283ac7cc33bd255b2d2ab863ad5fa9a213346352213deeeae826b34` /
  `59e2be4a19550d952d796a2ff36677240d4304a2efdd6cdef707eeb85b4767b3`；
- audit index semantic/file SHA256：
  `91c6bb5576fd5d41f4ca1a84db23083eceb0d7c8b6193099f43fa3c45ae6dc5c` /
  `ee455c2edc5b6fe83e0a9afa62462f20da6d0f7bae80bbaf4cb9ad274118b230`；
- OneStep policy/hash：`one_step:v1` / `770259415840d80e`；
- rows：update `78,814`、control `23,774`、audit `23,545`；preference entries
  分别属于 update+control `1,013,249`、audit `229,785`。

必须逐 file 验证 mode/size/SHA，逐 row 证明 source generation/row、actor、chosen
action、合法 action 顺序、search visits、sidecar action order 和 terminal return
完全对齐。不得读 BGA/recovery heldout、旧 strength payload、Selection、Validation
或 Test roots；不得生成 self-play、OneStep target 或 replay；不得停止/修改
vLLM/ComfyUI。

## 生成行为分布与可识别支持

对 branching decision 的原 search visit `n_a`，严格复现生成时行为分布：

```text
b(a|s) = n_a / sum(n)                 前 24 个 branching choices
b(a|s) = n_a^4 / sum(n^4)             其后
```

`sum(n)` 必须为 256；实际 chosen action 的 `b>0`。`n_a=0` 的动作始终保持零支持，
不得做 propensity floor、加伪计数或从 OneStep 补支持。forced decision 不进入 fit 或
gain，但计入输入完整性。

运行前未读取 outcome direction 的支持审计已冻结：

| Partition | Branching rows | Support >=2 | Support >=3 | Mean ESS | Chosen propensity P10 / P50 |
| --- | ---: | ---: | ---: | ---: | ---: |
| update | 78,189 | `91.3185%` | `61.5841%` | `1.53754` | `0.25816 / 0.89723` |
| control | 23,587 | `91.0078%` | `61.3940%` | `1.52953` | `0.26791 / 0.90195` |
| audit | 23,369 | `91.0993%` | `61.0296%` | `1.53809` | `0.26702 / 0.90853` |

## Antithetic outcome 与 macro measure

对同 generation/root pair 的当前 game `g`、另一 seat-swap game `g'` 和当前 row
actor `a`：

```text
A(g,a) = 0.5 * (return(g,a) - return(g',a))
```

完整终局 return 只允许 `-1/+1`；discordant root 的 A 为 `-1/+1`，concordant
root 为 0 并保留。A 不进入 feature，也不按 winner 过滤。

每个 partition 的唯一 macro weight：generation 等权、generation 内 pair 等权、
pair 内两盘等权、盘内 branching decisions 等权。全部 float64 且和为 1。另报告
branching decision-micro；forced rows不复制 gain。

## 13 维反事实动作 feature

每个合法动作按固定顺序读取：

```text
terminal, immediate_threat, economy, military, science, politics,
pantheon, conspiracy, wonders, tempo, card_access, victory_points,
tactical_rank_ordinal
```

不使用 `total`（它是 breakdown 分量的派生和）、action ID、opponent response、
teacher argmax、chosen indicator、state/group/game/pair/generation ID、terminal reason、
policy logits 或 observation feature。tactical rank 必须精确映射
`terminal_loss/allows_forced_win/safe/blocks_forced_win/immediate_win -> 0..4`。

对 update 每行以行为分布计算 `mu_s=E_b[phi]` 和 `Cov_b(phi)`。唯一全局 feature
scale：

```text
sigma_j = sqrt(E_update_macro[Cov_b(phi)_{j,j}])
z(s,a) = (phi(s,a) - mu_s) / sigma
```

每个 sigma 必须 `>1e-6`。预审计三个分区 13 个 feature 均 active；update/control/
audit normalized behavior covariance rank 均为 13，最小 eigenvalue 分别
`0.137852 / 0.189468 / 0.175376`。正式只允许用 update sigma；control/audit 不得
重标准化。

## 唯一自然梯度和行为 tilt

固定 image `seven-wonders-duel-dgx:25.11-v1`，image ID
`sha256:5eaae3d547b5b7fcb2e3bffb47eb51b320ca3f4ea639cec9fead199c3444fa13`，
seed `20260805`。全统计为 CPU float64；不得暴露超参数 CLI。

只在完整 update 计算：

```text
g = E_update_macro[A * z(s, chosen)]
F = E_update_macro[E_b[z z^T]]
direction = solve(F + 0.01 I, g)
```

固定 symmetric float64 Cholesky；`g @ direction >0`，F/solve/direction 全部 finite。
不得扫描 ridge、删 feature、拆 age/actor/generation、按 propensity 反加权、训练神经
网络或只取 discordant rows。

候选行为只在原正支持内指数 tilt：

```text
q_scale(a|s) = b(a|s) * exp(scale * direction @ z(s,a)) / Z_s
```

唯一 scale 用 64 次 float64 bisection 在 `[0,64]` 求 update macro
`KL(b||q)=0.002` 的下界，误差 `<=1e-8`；若 scale 64 不足则 INVALID。零支持动作
在 q 仍严格为零。

两次 repetition 各自从 1,024 个 sealed sidecars、原 visit/return shards 和空统计
开始；不得复用 parsed rows、sigma、g/F/factorization/direction/scale。两轮所有输入
数组、sufficient statistics、direction bytes、逐 partition prediction/gain 与 gate
必须逐 bit 一致。

## 固定 development metrics

每个 branching row：

```text
delta_logp = log q(chosen|s) - log b(chosen|s)
outcome_gain = A * delta_logp
```

control、audit 分别报告 macro/micro gain、KL、behavior/candidate entropy、argmax
changed、positive discordant-pair fraction，以及 actor 0/1、age 0..3、early/late、
g1/g2/g3/g4 views。combined 对 control/audit 先各等权。

每个 root pair 先按两盘与 branching rows 求 macro gain。combined bootstrap 对
control 96 roots 和 audit 96 roots 分别有放回抽原数量，再取两个 partition mean 的
等权平均；固定 NumPy PCG64 seed `20260805`、10,000 次、Hyndman-Fan type 7。
不得 bootstrap rows 或只抽 discordant roots。

## Development GO gates

身份、支持、数值、重复性和时限必须全过，并同时满足：

1. control 与 audit macro outcome gain 均严格 `>0`，两者等权 combined
   `>=0.0005`；combined 10,000-pair-bootstrap 95% CI 下界严格 `>0`；
2. control/audit decision-micro gain、actor 0 gain、actor 1 gain全部严格 `>0`；
3. combined age 2、age 3、early、late gain全部严格 `>0`；
4. 八个 partition×generation cells 至少六个 gain严格 `>0`，任一不得
   `<-0.00025`；
5. control+audit 的全部 192 roots 中，discordant pair positive-gain fraction
   `>=0.55`；concordant pair gain 必须在 `1e-12` 内为 0；
6. update macro KL 与 `0.002` 误差 `<=1e-8`；control/audit macro KL各
   `<=0.004`；全部 q 概率有限、正支持归一、零支持保持零；
7. control/audit 等权 argmax changed fraction位于 `[0.005,0.10]`；
8. 13 个 sigma 均 `>1e-6`，F rank 13、Cholesky info 0、`g@direction>0`，两次
   direction/scale/metrics bit-exact。

任何有效效果门失败为 development **NO-GO**。输入/hash/order/support/重复性/数值/
时限失败为 **INVALID**；不能缩数据、改 threshold 或续用 partial state。

## 时限、输出与出口

- 第一轮验证 32 个 sidecars 后必须在 `<60 s` 输出首 progress；
- 两次完整 parse/fit/evaluation 总计 `<360 s`；
- 唯一 output root：
  `artifacts/ai-training/rapid-v33-behavior-centered-onestep-components/development-v1`；
- 总是只写 mode `0600` 的 `report.json`，目录 mode `0700`；报告记录 source full
  commit/dirty check、image/runtime、全部 semantic/file/array/statistics/direction hash、
  支持诊断、views、bootstrap、gates、first/total timing、RSS/cgroup 和
  `selected=null`；不得写 direction payload、TorchScript、bundle 或 runner candidate。

Development GO 只授权另写票，在全新 current-parent roots 上生成同样的 visits +
OneStep component sidecar，做一次 independent audit；随后还须预注册 correction 如何
进入 neural-guided information-set search、完成 action/actor/information-set parity、
CPU P95/RSS 和 fresh-root 双座 strength。在这些完成前不得称为 Rapid seed，不得进入
#33 的 2×12h、generation 96、Selection、Validation 或 Test。

正式 verdict 为 **NO-GO**，因此上述 Development GO 出口没有授权。v33 到此关闭。
