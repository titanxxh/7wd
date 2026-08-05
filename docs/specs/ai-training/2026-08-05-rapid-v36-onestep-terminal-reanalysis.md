# Rapid v36：四决策 OneStep 前缀信息集终局重分析

状态：**CLOSED / RUNTIME INVALID / NO EFFECT READ**。

正式运行在 clean source `9b77a4d543141595924b8580b90cf263a1f96bab` 上按本页合同
启动。repetition 1 首根在 `5.245457228 s` 完成，但其余 511 roots 的 20 路
OneStep 前缀在约 `1,794 s` 后才进入 CUDA parent 加载，已经不可能满足两次完整运行
`<1800 s` 的总门；随后 runner 报 CUDA OOM。总容器 elapsed 达到 `1,872 s` 时被按
冻结 deadline 终止，Python exception 清理了唯一 building root。

C++ runner 没有返回 terminal payload，因此 probe 没有执行 `_contexts_to_roots`、
`fit_tilt_scale`、`_read_outcomes`、Q/gain/bootstrap 或任一效果 gate。没有正式
`report.json`，最终 output root 不存在；recovery heldout、fresh strength、Selection、
Validation 与 Test 均未读取。该 INVALID 只证明“四决策×512 roots×双跑 + 全部中间
state 同驻留”的 runtime/memory 实现不可行，不提供 GO/NO-GO 强度证据。

## 目的与独立机制

Rapid v34 证明了 action-specific terminal return 能在旧 pair split 上产生正的平均
方向，但冻结 v6 direct policy 继续到终局时，方向在 actor 1、g4 和逐 root 符号上不
稳定。v36 不修改或挽救 v34 的 continuation 参数；它检验一个新的监督机制：最终目标
对手 `one_step:v1` 能否作为双方共同的、信息集闭合的真实多步前缀 planner，在随后
固定 v6 terminal continuation 下为历史 behavior 产生稳定的 action-specific terminal
ranking。它不是 v33 的单个 root heuristic component，也不是 v34 从 root 起完全由
弱 parent 自举；强制 root action 后，前四个实际 player decisions 会真实改变局面再
交还 parent。

选择 OneStep 不是由 v34 的失败 cell、age 或单局结果驱动。独立依据是冻结的最终目标
本来就是严格优胜 `one_step:v1`，其 policy hash 为 `770259415840d80e`，而旧 Rapid
direct parent 在既有固定双座位 screen 上明显弱于 OneStep。v36 不读取 v34 的逐 root
terminal return、Q、gain 或 hidden world；只允许在报告中把 v34 的公开 aggregate
列为诊断，不作为 gate 或参数输入。

本票只回答 teacher 方向是否值得进入全新 roots 上的 policy-correction 训练。即使
Development GO，也不产生模型、bundle、candidate 或 Rapid Seed，不授权 Selection、
Validation 或 Test。

## 冻结输入与隔离

允许读取的输入与 v34 相同：

- g1–g4 raw self-play、training shards 与 manifests：
  `artifacts/ai-training/rapid-da-is-exit-v2/seed-20260803-v3/generations/`；
- Rapid v15 pair split：
  `artifacts/ai-training/rapid-v15-one-step-preference/seed-20260803-v1/teacher/pair-split.json`，
  semantic/file SHA256
  `b2e4cd71421a4d8fa54f8b3f18d639629c327cb187cce78ce41fb108b44ff6b2` /
  `36ff4fc9184014ae8f6b7e94032c924c9a2e35f58dc89bce62d58ded60dfd14f`；
- 同目录冻结 sidecar，仅用于同-row v33 baseline；
- v33 frozen direction/report，semantic SHA256
  `4584099c4fd538f40e00663a92acdd2a464b87a4b30a4facfa94fe4d08a92363` /
  `dd82e916f2f0b1594ac0340096d39e814d52382800a1f71a9650ac2084438de8`；
- 编译进 runner 的 `one_step:v1`，policy hash
  `770259415840d80e`；
- frozen v6 parent bundle/model SHA256
  `a5432019bfae41c11b3376f84aba35624bbd08f5e4161432443278608ee95b31` /
  `9c2740f4fba26b1f2e74eb4184b6eac3cf5cb0ccbe8627e6c36365a3ed493071`，
  只用于四个 OneStep decisions 之后批量走到真实终局。

g1–g4 self-play semantic SHA256 依次为：

- `a6320892c03e11c6e0b53fbb3f0cd5b2d5ee9cb098c66c1a0b1f8827c4e540cb`；
- `60f3472843f0e18f07cc5705b1477560b9e74ad3ba12afd2ff8d81e030ab8694`；
- `fb7f0bc7b90a125286973962b6f271af07d92e5c11dbeb85e7fcf5266c18e24e`；
- `e9eb08c8c2f963ffc24df230f668f5137d62446399fb7e72950812cd82c2740e`。

update/control/audit 仍为每代 `80/24/24` pairs，总计 `320/96/96` roots；同
root 两盘永不拆分。三个 split 已被消费，只能提供 Development 证据。

禁止读取或生成 BGA/recovery heldout、旧或全新 strength payload、新 self-play、
Selection `[60000,60511]`、Validation `[60512,61535]` 或 Test
`[40000,48191]`；禁止重抓 replay；不得停止或修改 vLLM/ComfyUI。

## Root、belief 与 outcome 边界

逐 pair 的 source game、branching row selector、source transcript 重建、四个 belief
quantile `u={0.125,0.375,0.625,0.875}`、source actual world 排除、合法动作与
information tensor 证明全部逐 bit 复用 v34 冻结合同。selector 只看 header、decision
identity、legal actions 与 visits，不能读取 terminal、OneStep、v33 或 parent output。

每个 root 的每个升序 legal action 在四个 compatible hidden worlds 上都必须执行。
不能按 behavior support、actor、generation、age、early/late、Q spread 或 source
outcome 删除 action/root/world；world 重复时仍保留四个等权 quantile lane。

teacher 与 scale 完全冻结后才可读取 pair terminal。source outcome 只用于同一冻结
评价式：

```text
A(root,actor) = 0.5 * (return(source game,actor)
                     - return(other seat-swap game,actor))
gain = A * (log q(chosen|s) - log b(chosen|s))
```

## OneStep terminal teacher

固定 image `seven-wonders-duel-dgx:25.11-v1`，image ID
`sha256:5eaae3d547b5b7fcb2e3bffb47eb51b320ca3f4ea639cec9fead199c3444fa13`，
run seed `20260805`，Clang 17 Release runner。每条 trajectory：

1. 从 quantile world clone 后强制 root action；
2. chance 精确复用 v34 的 `rapid-v34-terminal-chance-v1` common-random-number
   schedule；action 不进入 chance word，从而 v34/v36 唯一机制差异是 continuation；
3. root action 后的前 `4` 个非 chance decisions 无论 actor 0/1 都调用新的本地
   `OneStepBot`，解析
   `StepVerbose`，要求 action 合法、payload action 一致、policy hash 精确等于
   `770259415840d80e`；不读取裁判 hidden field、source action、source outcome 或任何
   神经 value；
4. 若四个 OneStep decisions 后仍未终局，保持同一 state/chance ordinal，固定 batch
   `256` 输入 v6 CUDA FP32 TorchScript，TF32 关闭并启用 deterministic algorithms；
   每步取 masked-logit argmax、同分更小 Action ID，不读取 actor value，直到真实
   terminal；
5. 记录 root actor return `-1/0/+1` 和 terminal reason；超过
   `MaxGameLength/MaxHistoryLength`、空 legal、非法 action、policy hash/trace、
   parent parity/mask、information boundary 或 state round-trip 不一致均为 INVALID。

固定值 `4` 只由下文 outcome-free runtime qualification 决定，在任何 v36 terminal、
Q、source outcome 或 gain 可见前冻结。不得把 extra turn 改算成 actor round；它精确
计数 trajectory 上的四个 player decision events。提前终局允许少于四个，否则必须
恰好四个。

`OneStepBot` 在前缀的每个 decision 自己只从当前行动玩家可见信息构造 belief；runner 必须以
既有 W01–W16、10 cross-wonder、terminal profiles、all-extension 和 counterfactual
fixtures 的观察闭合门禁约束它。不同 compatible world 在后来公开信息不同后允许选择
不同动作，但 information-state string 相同的两个状态必须给出相同 action 与 verbose
trace。

唯一 teacher score：

```text
Q_prefix4(s,a) = mean_four_quantile_terminal_return_for_root_actor
```

Q 只能处于精确四分之一格点
`{-1,-0.75,-0.5,-0.25,0,0.25,0.5,0.75,1}`。OneStep verbose 与 v6 logits 只
决定各自阶段的合法 action，不作为连续 score；不得混入 OneStep heuristic breakdown、
v6 value、source terminal、v33 component 或 v34 Q。

## 固定并行与可复现性

OneStep 前缀使用恰好 `20` 个 C++ worker threads；每个 worker 拥有自己的 stateless
`OneStepBot`，trajectory 按 canonical job index 分配并只写预分配 slot。随后全部未
终局 state 由单 GPU owner 固定 batch `256` 运行 v6；最终按
`root/action/quantile` 顺序串行归并。容器可用 CPU 少于 20、任何 worker exception、
parent parity/mask 失败、结果重复或缺失均为 INVALID。禁止 OpenMP/Torch 内层并行和
跨 trajectory cache。

两次 repetition 各自从 raw game、空 state、全新 20 个 bots、重新加载的 v6
TorchScript 与空 statistics 开始；
不能复用 serialized roots、sampled worlds、terminal trajectory、Q、scale 或 metrics。
排除 wall/resource 字段后，root/world/action identity、terminal returns/reasons、
OneStep trace hash、Q、scale、prediction、gain、bootstrap 与 gates 必须逐 bit 一致。

## Behavior tilt 与 Development 评价

原 behavior `b(a|s)`、零支持保持、pair-macro target KL `0.002`、64 次 float64
bisection、同-row v33 baseline、control/audit 等权 combined、10,000 次 PCG64
pair bootstrap 和全部诊断字段精确复用 v34。scale 只在 update 320 roots 上拟合，且
必须在 pair terminal 打开前冻结。

Development GO 不放宽 v34 的稳定性门。身份、信息、数值、复现和时限全部通过，并且：

1. control/audit macro gain 都严格 `>0`，combined `>=0.001`，bootstrap 95% CI
   下界严格 `>0`；
2. combined 相对同-row v33 baseline 至少改善 `0.00025`；
3. control/audit 的 actor 0/1 四个 cell 全部严格 `>0`；
4. 八个 partition×generation cells 至少六个严格 `>0`，任一不得 `<-0.001`；
5. 88 个 discordant control+audit roots 的 positive-gain fraction `>=0.58`，全部
   concordant gain 绝对值 `<=1e-12`；
6. update KL 误差 `<=1e-8`，control/audit KL 各 `<=0.004`，combined argmax
   changed fraction 在 `[0.005,0.15]`；
7. control/audit 各至少 `60%` roots 的 supported Q range `>0`，任何 partition 的
   teacher-Q argmax action family 不得占 `>80%`；
8. 两次 repetition semantic fields bit-exact，全部 rollout、OneStep identity、信息集、
   输入隔离和完整性 gate 为真。

公开的 v34 combined gain/CI/actor/generation/root-sign 只作为报告中的机制对照，不改变
上述任何门，也不能用于 v36 选择 subset 或追加 gate。

## 快速反馈、输出与出口

在未保留比分/terminal 的纯 runtime qualification 中，已消费 Development root
`31280` 上 OneStep 对 Uniform 的两局共 53 个 OneStep decisions，game time 合计
`0.650829729 s`；主机 affinity 为 CPU `0-19`。首版全 OneStep continuation 又在旧
pair split 的第一 root 上执行 48 trajectories、4,605 个 OneStep decisions，runner
time 为 `25.270367359 s`。该次只输出 timing/count/policy/trace/resource，Python 返回的
terminal results 立即丢弃，未打印、未保存、未绑定 source outcome、未计算 Q/gain。
线性外推证明全量双跑会超过五小时，因此在任何效果证据可见前冻结上述四决策前缀；
修订后的首根两次 outcome-free qualification 分别为 `2.504439902 / 2.440541269 s`，
均精确执行 48 trajectories、192 个 OneStep decisions、4,745 个 v6 decisions、108 个
parent batches 与 467 个 chance actions，teacher trace hash 都是
`4ca50e48aee48b04`，peak CUDA `115,200,000 B`。这些运行同样未打印或保留 terminal；
修订只基于 runtime/identity，不提供 v36 teacher 效果证据。

- 第一 root 的全部 action×4 quantile terminal 必须在 `<60 s` 输出 progress；
- 两次完整 512-root replay/teacher/evaluation 总计 `<1800 s`；
- output：
  `artifacts/ai-training/rapid-v36-onestep-terminal-reanalysis/development-v1`；
- scratch 仅在 output building root，mode `0700`，成功/失败均删除；最终只保留
  mode `0600` 的 `report.json`；
- report 固定记录 source/image/build/runner/pyspiel/OneStep hash、输入 hash、
  root/world/action/trajectory/decision/chance/terminal counts、canonical teacher trace、
  semantic hashes、两次 repetition、全部 gates、first/total timing、RSS/cgroup、
  `selected=null`；不得写 serialized state、verbose trace、方向、模型或 candidate。

任一效果门失败为 **NO-GO**；输入、构建、hash、观察闭合、worker、重放、数值、复现
或 deadline 失败为 **INVALID**，修复后只能从空 output 以同一合同重跑。

Development GO 只授权另写一张全新票：在未读 fresh roots 上生成相同四决策前缀
teacher，训练唯一 information-state policy correction，并完成 direct double-seat strength
screen。后续再次 GO 才能成为 Rapid Seed，进入 #33 的 2×12h。NO-GO 则关闭
“four real OneStep decision prefix + frozen v6 terminal continuation + four fixed belief
quantiles + terminal-return tilt”；不得改成某 actor/generation/age、减少/增加前缀、
改变 parent、扫描 KL 或复用本次已读 outcome 挽救。

## Requirement-to-evidence checklist

| Requirement | Required evidence before closure |
| --- | --- |
| 新机制仅替换 continuation | v34/v36 input identity hash 相同；runner recipe 与 chance schedule hash；OneStep hash |
| OneStep 信息集闭合且双方共用 | bot/counterfactual focused CTest；前四步 verbose policy hash；actor decision counts |
| 全 action×4 worlds 到真实终局 | exact root/action/world/trajectory counts；terminal return lattice/reason coverage |
| 20 路前缀并行与单 GPU parent 无 cache | worker/batch contract；parent parity/mask；canonical slots；两次 hashes bit-exact |
| outcome/最终根域隔离 | selector/teacher/scale-before-outcome flags；forbidden inputs empty；sealed root flags false |
| 方向稳定性达到原门 | control/audit、CI、actor、generation、root-sign、KL/support/family gates 全部机械输出 |
| 快速反馈与资源边界 | first progress、total、RSS/cgroup、CPU affinity/worker count |
| 不产生候选或越权 | `selected=null`、candidate_use 只允许新 teacher ticket 或 forbidden；无模型/bundle |
| 可审核、可复跑 | clean source commit、pinned image/build hashes、唯一私有 report、两次 semantic exact |
