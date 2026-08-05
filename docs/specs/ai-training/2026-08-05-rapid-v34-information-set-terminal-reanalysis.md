# Rapid v34：information-set counterfactual terminal reanalysis

## 状态与问题

状态：**CLOSED / DEVELOPMENT NO-GO**。

正式结果见
[`docs/reports/ai-training/2026-08-05-rapid-v34-information-set-terminal-reanalysis-no-go.md`](../../reports/ai-training/2026-08-05-rapid-v34-information-set-terminal-reanalysis-no-go.md)。
source `90185f817b464b3c7f0c277bd3973028917e5705` 上的两次 512-root terminal
reanalysis 逐 bit 一致，combined gain、bootstrap、v33 improvement、KL、Q support、
argmax 与时限门均通过；但 control actor 1、control g4 protection 和 positive
discordant fraction 三个预注册效果门失败。本机制不得产生 teacher ticket、candidate
或 Rapid Seed，也不得通过筛除 actor/generation、增加 quantile 或扫描 KL 挽救。

2026-08-05 首次正式执行在读取 source outcome 前以
`terminal Q lattice differs` 判为 INVALID，且临时输出已清空。原因是校验器与下文
把四个三值回报的均值误列为半步格点；四个等权 `{-1,0,+1}` 回报的精确均值实际为
四分之一步长。本次修订只纠正该算术不变量，不改变 root、quantile、rollout、scale、
效果门或隔离边界，随后必须继续从空 output root 按原合同重跑。

能力审计见
[information-set counterfactual terminal reanalysis feasibility](../../reports/ai-training/2026-08-05-counterfactual-terminal-reanalysis-feasibility.md)。

Rapid v21 已关闭旧 g1–g4 search visit distillation；v26–v32 已关闭用 source terminal
return 拟合 public-state absolute/TD/rank value；v33 的 OneStep component
action correction 又在 early 与 g3 反转。v34 不再把 source terminal 用作 teacher，
也不复用短深度 root value。它对历史信息集中的每个合法动作，在 compatible hidden
worlds 上强制该动作，再由冻结 v6 direct policy 走到真实终局，得到 action-specific
actor return。

本票只检验该 terminal reanalysis teacher 是否在旧 pair split 上提供可复现、跨分区
的 outcome-aligned 方向。无论结果如何都不是 independent confirmation、可部署
candidate、fresh strength 或 Rapid Seed GO。

## 冻结输入与隔离

只允许读取：

- g1–g4 raw self-play、training shards 与 manifests：
  `artifacts/ai-training/rapid-da-is-exit-v2/seed-20260803-v3/generations/`；
- Rapid v15 pair split：
  `artifacts/ai-training/rapid-v15-one-step-preference/seed-20260803-v1/teacher/pair-split.json`，
  semantic/file SHA256
  `b2e4cd71421a4d8fa54f8b3f18d639629c327cb187cce78ce41fb108b44ff6b2` /
  `36ff4fc9184014ae8f6b7e94032c924c9a2e35f58dc89bce62d58ded60dfd14f`；
- frozen v6 parent bundle：
  `artifacts/ai-training/rapid-v6-multigeneration-recovery/seed-20260803-v1/training/bundle`，
  bundle/model SHA256
  `a5432019bfae41c11b3376f84aba35624bbd08f5e4161432443278608ee95b31` /
  `9c2740f4fba26b1f2e74eb4184b6eac3cf5cb0ccbe8627e6c36365a3ed493071`；
- v33 frozen component direction/report，仅作同-row baseline；不得重拟合或读取
  `selected`：direction/report semantic SHA256
  `4584099c4fd538f40e00663a92acdd2a464b87a4b30a4facfa94fe4d08a92363` /
  `dd82e916f2f0b1594ac0340096d39e814d52382800a1f71a9650ac2084438de8`。

g1–g4 self-play semantic SHA256 依次为：

- `a6320892c03e11c6e0b53fbb3f0cd5b2d5ee9cb098c66c1a0b1f8827c4e540cb`；
- `60f3472843f0e18f07cc5705b1477560b9e74ad3ba12afd2ff8d81e030ab8694`；
- `fb7f0bc7b90a125286973962b6f271af07d92e5c11dbeb85e7fcf5266c18e24e`；
- `e9eb08c8c2f963ffc24df230f668f5137d62446399fb7e72950812cd82c2740e`。

update/control/audit 仍为每代 `80/24/24` pairs，总计 `320/96/96` roots；同 root
两盘永不拆分。三个 split 均已被消费，因此只提供 development 证据。

禁止读取或生成 BGA/recovery heldout、旧 strength payload、新 self-play、Selection、
Validation 或 Test；禁止重抓 replay；不得停止或修改 vLLM/ComfyUI。

## 冻结 root-row 选择

每个 `(generation,pair_index)` 只选择一条 branching decision：

1. physical source game 固定为
   `seat_swap = (generation + pair_index) mod 2`；
2. 候选为该 game 中全部 `len(legal_actions)>1` 的 row；
3. 以 canonical key
   `rapid-v34-root-row-v1:generation:pair:seat:decision_index` 做 SHA256，选择 digest
   最小 row；精确同分取更小 decision index；
4. selector 只能读取 header 与 decision identity/legal/visits，不得读取 terminal、
   chosen outcome、search value、OneStep、v33 component 或 parent output。

最终恰好 update/control/audit `320/96/96` rows，每个 pair 权重相等。selected row
必须重新从 source root_seed/chance/actions 恢复，逐项验证 information tensor、actor、
legal actions、chosen action、256 visits、branching index 与 source transcript prefix。
任一 pair 无 branching row 或任何 identity 不同为 INVALID。

## 标准 ResampleFromInfostate seam

实现只允许给 `DuelState` 增加 OpenSpiel 标准 override：

```text
ResampleFromInfostate(player, rng)
```

它必须调用现有 `DuelBeliefSampler::Sample(*this, player, 16)`，取得 frozen、按 world
ID 升序、uniform-weight list，用一次 `rng()` 的 `[0,1)` 值执行 inverse CDF，并返回
选中 world clone。禁止改 belief sampler、world limit/weights/order、knowledge hash、
state/schema、observation/information encoding、legal action 或历史重建。

聚焦测试必须证明：

- RNG `0` 和 `nextafter(1,0)` 命中首/末 world，中间边界遵循左闭右开；
- 负数、1、NaN、Inf、重复调用 RNG、非 acting player、chance、terminal 全部拒绝；
- W01–W16、10 cross-wonder、五个 terminal profiles、all-extension 与全部既有
  counterfactual fixtures 中，returned state 的 acting player、完整
  InformationStateString/Tensor、LegalActions 与 source 相同；
- sampled serialization 属于同 source 的完整 16-world sampler set；同
  information key 的反事实得到相同 ordered world set 和相同 quantile result；
- `Serialize/Deserialize`、Python registration、512/512 differential、规则与 belief
  全套回归不变。

## 冻结 rollout teacher

固定 image `seven-wonders-duel-dgx:25.11-v1`，image ID
`sha256:5eaae3d547b5b7fcb2e3bffb47eb51b320ca3f4ea639cec9fead199c3444fa13`，
run seed `20260805`。Clang 17 重建 `pyspiel`；TorchScript 在 CUDA FP32 eval/inference
mode，TF32 关闭，deterministic algorithms enabled，不训练参数。

对每个 selected root 只调用四个固定 belief quantile：

```text
u in {0.125, 0.375, 0.625, 0.875}
```

允许小 world set 导致 quantile 重复，但每个 quantile 权重固定 `1/4`；报告 unique
world count 与重复数。每个 returned world 必须通过完整 information/legal 证明，且
source actual serialized state不得作为额外 world。

对 root 的每个升序合法 action `a` 与每个 quantile world：

1. clone 后强制 `ApplyAction(a)`；
2. chance 以 domain `rapid-v34-terminal-chance-v1`、run seed、generation、pair、
   quantile index、chance ordinal、serialized `scope/invocation_index/remaining` 派生
   SplitMix64；派生不含 root action，使同一可比 chance descriptor 在各 action 使用
   common random number；
3. 非 chance 玩家决策构造当前 actor 的完整 18,134 维 information tensor 和 4,512
   legal mask，固定 batch 256 输入 v6 TorchScript；选 masked logit 最大动作，精确同分
   取更小 Action ID；不得读取 actor value；
4. 直到真实 terminal，记录 root actor return `-1/0/+1`；超过引擎
   `MaxGameLength/MaxHistoryLength`、空 legal、非法 argmax、非有限 logit、mask 外有限
   maximum、state/parity 差异均为 INVALID。

每个 action 的唯一 teacher score：

```text
Q(s,a) = mean_four_quantile_terminal_return_for_root_actor
```

Q 只能是 `{-1,-0.75,-0.5,-0.25,0,0.25,0.5,0.75,1}`，全部 action 相同的 row
保留并产生零 correction。不得
增加 chance lane、改 quantile、改 continuation policy、用 source outcome 选择 row、
删除 tie、按 age/actor/generation 过滤或扫描 rollout 参数。

## Behavior-support correction

原 generation behavior `b(a|s)` 由 sealed 256 visits 与 temperature 精确恢复，规则与
v33 相同。为了让旧 chosen-action outcome 评价具备支持，只在 `b>0` 的 action 内：

```text
centered_Q = Q - E_b[Q]
q_scale(a|s) = b(a|s) * exp(scale * centered_Q) / Z
```

`b=0` 的动作即使 Q 更高也保持 q=0，并单独报告 missed-better-action rate；不得 floor、
加伪 count 或把该诊断计入效果。唯一 scale 在 update 320 rows 上用 64 次 float64
bisection 令 pair-macro `KL(b||q)=0.002`，误差 `<=1e-8`；若 scale 64 不足或全部
update Q tie 为 INVALID。scale fit 不读取 source terminal 或 v33 baseline。

两次 repetition 必须各自从 raw game、空 replay state、重新加载的 TorchScript 与空
statistics 开始；不得复用 serialized roots、resampled worlds、model outputs、Q、scale
或 metrics。排除 wall time/resource 后，root/world/action identity、terminal returns、
Q、scale、prediction、gain、bootstrap 与 gates 必须逐 bit 一致。

## 冻结 development 评价

teacher 与 scale 完全冻结后才读取 pair terminal。对 selected source row actor：

```text
A(root,actor) = 0.5 * (return(source game,actor)
                     - return(other seat-swap game,actor))
gain = A * (log q(chosen|s) - log b(chosen|s))
```

concordant root 的 A/gain 必须为 0。partition macro 是 root 等权；combined 对
control/audit 等权。报告 actor、source seat、age、early/late、g1–g4、Q spread、teacher
argmax vs behavior argmax、missed support 与 terminal reason；这些 view 不用于过滤。

combined pair bootstrap 分别对 control/audit 96 roots有放回抽 96 个，再取两分区均值；
NumPy PCG64 seed `20260805`、10,000 次、Hyndman-Fan type 7。不得抽 rows、只抽
discordant roots或池化 partition。

v33 baseline 在同 512 selected rows 用正式 direction/scale 与原 sidecar component
机械重放；它不得影响 v34 Q、scale 或 row selection。若 sidecar identity不能逐 row
对齐则 INVALID，不允许省略 baseline。

## Development GO gates

身份、信息边界、数值、重复性、时限必须全过，并同时满足：

1. control 与 audit macro gain 都严格 `>0`；combined `>=0.001`；combined 10,000-pair
   bootstrap 95% CI 下界严格 `>0`；
2. combined gain 相对同-row v33 baseline 至少增加 `0.00025`；
3. control/audit actor 0、actor 1 gain 全部严格 `>0`；
4. 八个 partition×generation cells 至少六个严格 `>0`，任一不得 `<-0.001`；
5. 88 个 discordant control+audit roots 的 positive-gain fraction `>=0.58`；全部
   concordant gain 在 `1e-12` 内为 0；
6. update target KL 误差 `<=1e-8`，control/audit KL 各 `<=0.004`；combined argmax
   changed fraction在 `[0.005,0.15]`；
7. control、audit 各至少 `60%` rows 的 supported Q range `>0`；全部 partition 的
   teacher-Q argmax 不得单一 action family 占 `>80%`；
8. 两次 repetition 全部 semantic fields bit-exact，所有信息集/rollout/parity/输入隔离
   gates 为真。

任何效果门失败为 **NO-GO**。输入、信息泄漏、构建、hash、重放、parity、数值、
重复性或时限失败为 **INVALID**，修复后必须从空 output root 以相同合同重跑；不得
保留 partial teacher。

## 时限、输出与出口

- 完成第一个 selected root 的全部 action×4 quantile terminal 后必须在 `<60 s`
  输出 progress；
- 两次完整 512-root replay/teacher/evaluation 总计 `<1200 s`；
- 唯一 output root：
  `artifacts/ai-training/rapid-v34-information-set-terminal-reanalysis/development-v1`；
- scratch world/trajectory 只允许在 output 下 mode `0700` 临时目录，成功与失败都在
  report 前删除；最终只保留 mode `0600` `report.json`；
- report 记录 source full commit/dirty、image/build/runtime、所有输入与 model/pyspiel/
  runner hash、row/world/action/trajectory counts、semantic array/Q/prediction/gain hash、
  gates、first/total timing、GPU peak、RSS/cgroup、`selected=null`；不得写 serialized
  state、model payload、direction、bundle 或 candidate。

Development GO 只授权另写一张票：在全新 current-parent roots 上生成 16-world、
多 chance-lane terminal teacher，训练一个 information-state policy correction，并完成
fresh-root direct strength。上述后续再次 GO 才能成为 #33 Rapid Seed，进入两次 12h。
v34 NO-GO 时关闭“v6 direct continuation + four deterministic belief quantiles + terminal
return tilt”；不得改成 late/age/generation 子集、增加 rollout 数、扫描 KL 或复用已读
outcome 挽救。
