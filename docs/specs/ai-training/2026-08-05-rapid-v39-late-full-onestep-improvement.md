# Rapid v39：末段 full-OneStep policy-improvement 资格

状态：**CLOSED / INVALID (OUTCOME-FREE ROOT BALANCE)**。clean source `e5ee0d2`
上的正式资格在 `6.78 s` 内重建全部 12 roots 与 16-world boundaries，但冻结 roots 的
actor 为 `0/1 = 7/5`，不满足本票事前要求的 `6/6`，因此在启动 C++ runner、调用
OneStep 或生成任何 terminal/Q 前停止。正式证据见
[v39 INVALID 报告](../../reports/ai-training/2026-08-05-rapid-v39-late-full-onestep-invalid.md)。

这不是 teacher 学习 `NO-GO`。本票明确禁止换 root；后续只能用新票预注册一个完全
outcome-free 的 actor-stratified selector，并复用已经通过构建/测试的 full-OneStep
runner seam。

## 问题与独立机制

Rapid v36 的 outcome-free 资格已经证明，从普通历史 branching root 对每个动作执行
完整 OneStep continuation 能产生最直接的目标对手 policy-improvement teacher；但第一
root 的 48 trajectories 已执行 4,605 个 OneStep decisions、耗时约 25 秒，线性外推
全量双跑超过五小时。v37 把 planner 截成两个 decisions 后虽可运行，随后弱 v6
continuation 的方向没有通过稳定性门。Rapid v38 改在倒数第二个 branching decision
求 sampled-belief MCCFR，但首 root 在 60 秒内没有返回任何 policy。

v39 检验尚未执行的交叉点：对**独立选择的末段信息集**枚举完整 16-world support，
强制每个合法根动作，随后双方一直使用冻结 `one_step:v1` 到真实终局。teacher 直接定义
OneStep 自身的一步 policy-improvement operator：

```text
Q_1step(s,a) = mean_{16 compatible worlds}(terminal return to root actor)
improvement(s) = max_a Q_1step(s,a) - Q_1step(s, OneStep(s))
```

它不同于 v15/v33 的 root heuristic breakdown，不使用 source outcome；不同于 v34 的
全程 v6 continuation；不同于 v36/v37 的 OneStep prefix + v6 terminal；不同于 v38 的
MCCFR。资格 GO 只回答“末段 full-OneStep counterfactual 是否在一分钟内返回、信息集
闭合、可复现并包含双座位正 policy-improvement 信号”，不产生模型、bundle、candidate
或 Rapid Seed。

## 冻结输入与隔离

只允许读取：

- 既有 g1–g4 self-play raw games、policy-only shard 与 manifests；
- Rapid v15 pair split，semantic/file SHA256：
  `b2e4cd71421a4d8fa54f8b3f18d639629c327cb187cce78ce41fb108b44ff6b2` /
  `36ff4fc9184014ae8f6b7e94032c924c9a2e35f58ded60dfd14f`；
- 编译进 runner 的 `one_step:v1`，policy hash `770259415840d80e`；
- v38 公开的 12 个 root identities，仅作为 outcome-free exclusion set。

g1–g4 self-play semantic SHA256 依次为：

- `a6320892c03e11c6e0b53fbb3f0cd5b2d5ee9cb098c66c1a0b1f8827c4e540cb`；
- `60f3472843f0e18f07cc5705b1477560b9e74ad3ba12afd2ff8d81e030ab8694`；
- `fb7f0bc7b90a125286973962b6f271af07d92e5c11dbeb85e7fcf5266c18e24e`；
- `e9eb08c8c2f963ffc24df230f668f5137d62446399fb7e72950812cd82c2740e`。

source loader 只能 map `information_state`、`actor`、`visit_offsets` 和
`visit_actions`；不得 open/hash/map `terminal_return` 或 `visit_counts`。raw prefix 只
重放到冻结 root，selected root 的 source chosen action、visits、terminal row、winner、
return 和 terminal reason 不得成为 teacher 输入、报告字段或 gate。禁止读取或生成
BGA/recovery heldout、新 self-play、旧/新 strength payload、Selection
`[60000,60511]`、Validation `[60512,61535]` 或 Test `[40000,48191]`；禁止重新抓
replay；不得停止或修改 vLLM/ComfyUI。

## Outcome-free root 选择

source partition/generation cardinality 固定为 update `80×4`、control `24×4`、audit
`24×4`。每个 cell 排除 v38 的 root identity 后，对 pair 计算：

```text
SHA256("rapid-v39-late-full-onestep-v1:{partition}:{generation}:{pair_index}")
```

按 digest、pair index 取最小项，共 12 roots。该选择只读取 pair split 元数据；正式
teacher 前冻结为：

- update g1/g2/g3/g4：`90 / 20 / 92 / 24`；
- control g1/g2/g3/g4：`86 / 94 / 81 / 9`；
- audit g1/g2/g3/g4：`81 / 64 / 6 / 117`；
- identity semantic SHA256：
  `9d9ae09f1a497801d112ddb54819f3cfad65e93cf1274a86a9bd543a7c993703`。

每个 selected source game 只取倒数第二个 `len(legal_actions)>1` 的 player decision；
不足两个 branching decisions 为 INVALID。selector 不能按 actor、age、action family、
source action/outcome、OneStep 或任何 v34–v38 effect 结果筛选。12 roots 必须 actor
`0/1 = 6/6`；否则 INVALID，不得换 root。

## 16-world 信息边界

对 root actor 使用现有 `DuelBeliefSampler::Sample(..., 16)` 的 inverse-CDF seam，固定
midpoint quantiles：

```text
u_i = (i + 0.5) / 16, i = 0..15
```

serializations 按 `SHA256(bytes), bytes` 排序；每 root 必须恰好 16 个唯一 worlds。每个
world 与 source 必须有相同 actor、`InformationStateString/Tensor` 和合法动作，并通过
serialize/deserialize round-trip。这里的 16 worlds 只对该条件 public boundary 完整，
不得称为全局 information-set closure；source actual hidden world 不额外加入。

## Full-OneStep terminal teacher

固定 image `seven-wonders-duel-dgx:25.11-v1`，image ID
`sha256:5eaae3d547b5b7fcb2e3bffb47eb51b320ca3f4ea639cec9fead199c3444fa13`，
Clang 17 Release runner，run seed `20260805`，20 个固定 stride C++ workers；不加载
TorchScript、不使用 CUDA、Python policy、RPC 或网络。

新 runner mode/contract：

```text
rapid-v39-late-full-onestep-terminal-rollout
rapid-v39-late-full-onestep-terminal-rollout-input-v1
rapid-v39-late-full-onestep-terminal-rollout-output-v1
```

每个 world 先在未改变 root 上调用一次 `OneStepBot::StepVerbose`。16 个 worlds 的 action、
policy hash 与 canonical verbose trace 必须完全相同，证明 root teacher 没有读取 hidden
world。随后对每个升序合法动作：

1. clone world 并强制 root action；
2. chance 使用新 domain `rapid-v39-late-full-onestep-chance-v1`，由 generation、
   pair、world index、chance ordinal、semantic scope、invocation index 与候选 material
   IDs 派生；root action 不进入 word，所以同一 world 的动作使用 common random number；
3. 每个后续 player decision 无论 actor 都调用 worker-local `OneStepBot::StepVerbose`，
   直到真实 terminal；每次 action、payload、policy hash、legal boundary 必须精确；
4. 记录 root actor `-1/0/+1` return、terminal reason 和 canonical teacher trace。

所有 root/action/world lattice 必须完整。任何 history bound、空 legal、非法 action、
信息边界、policy hash、worker、duplicate/missing result 或非 terminal 都是 INVALID。

每个 action 的 Q 是 16 个 return 的 float64 exact mean；最大 Q 精确同分取更小 Action
ID。`OneStep(s)` action 必须在 legal set，`improvement` 按上式计算，理论上不得为负。
不得用 source behavior、source outcome、OneStep continuous breakdown 或事后温度改变 Q。

## 双跑、快速反馈与 GO 门

两次 repetition 必须分别从 raw prefix、全新 worlds、全新 bots 与空 statistics 开始；
不能复用 serialization、root teacher result、terminal/Q 或 metrics。排除 timing/resource
后，完整 root/world/action identity、root OneStep action/trace、terminal returns/reasons、
Q、best action、improvement 与 aggregate trace 必须逐 bit 相同。

- repetition 1 的首 root 必须在 `<60 s` 返回完整 terminal payload；
- 12-root 双 repetition 总计 `<600 s`；
- 首 root 独占 20 workers；通过后其余 roots 每次最多一个 runner process，避免嵌套
  20-thread oversubscription；
- output：
  `artifacts/ai-training/rapid-v39-late-full-onestep/qualification-v1/report.json`，
  mode `0600`；scratch mode `0700`，任何退出都删除；
- report 不得保存 serialized state、verbose trace、source action/visits/outcome、模型、
  direction、bundle 或 candidate。

身份、隔离、信息边界、双跑、时限和 lattice 全过后，还必须同时满足：

1. 至少 `8/12` roots 的 `max(Q)-min(Q) >= 1/16`；
2. 至少 `7/12` roots 的 improvement 严格 `>0`，且至少 `4/12` roots 的 improvement
   `>=2/16`；
3. 12-root mean improvement `>=1/16`，median improvement严格 `>0`；
4. actor 0 与 actor 1 各自 mean improvement严格 `>0`；
5. 四个 generation 各至少一个 root improvement严格 `>0`；
6. best action 与 root OneStep action 至少 `4/12` 不同；
7. 每个 root improvement `>=0`，全部 Q finite 且位于 `[-1,1]`，两次语义 exact。

任一效果门失败为 **NO-GO**；输入、构建、hash、信息、runner、时限、完整性或复现失败
为 **INVALID**。不允许缩减 world、删除 root/action、增加 chance lanes、改末段 selector、
放宽门槛或按结果扫描 teacher。

## 唯一出口

资格 GO 只授权新票：在全新 current-parent roots 上提取相同 full-OneStep improvement
targets，训练一个只由 information state 决定的 late policy correction，并完成离线
audit、bundle/parity、性能与 fresh-root 同 root 双座位 direct/OneStep strength。该后续
全部 GO 才能成为 #33 Rapid Seed，进入两个独立 12 小时 seed。

资格 NO-GO 关闭“second-last branching + complete 16-world support + full OneStep
continuation policy improvement”；INVALID 只允许修复相同冻结合同的实现并从空 output
重跑。Selection、Validation 与 Test 始终保持未读。
