# Information-set counterfactual terminal reanalysis feasibility audit

## 结论

在 source `4a8d011` 的只读审计上，现有引擎与 DGX Spark 基础设施足以从已密封的
g1–g4 对局恢复历史决策，并为每个合法替代动作生成不读取行动玩家隐藏信息的终局
rollout teacher。该路线不需要重新抓取 replay，也不需要读取 Selection、Validation
或 Test。

它与已关闭路线有实质区别：旧 Rapid self-play 保存的是 256-simulation、maximum
choice depth 8 的 PUCT visits；Rapid v21 已证明这些 visits 与 v6 parent 高度重合。
本路线强制每个根动作后，用冻结 v6 policy 走到真实终局，在 information-set
compatible worlds 上直接估计 actor return。

本报告只证明能力与接口边界，不含新 teacher outcome、候选训练或强度结论。正式
机制与停止门在 Rapid v34 规格中预注册。

## 已有可复用能力

### 历史局面可以逐步恢复

`duel_evaluation_runner` 的 `one-step-preference-relabel` 已经实现并验证以下链路：

1. 从 self-play header 读取 `root_seed` 与 `seat_swap`；
2. 用版本化 `ChanceWord` 逐个重放 chance；
3. 在每个决策校验 decision/branching index、actor、temperature、完整合法动作、
   256 visits、chosen action 和 18,134 维 information state；
4. 应用 source action 并最终校验 terminal 与 transcript。

因此不需要从 information tensor 逆推完整状态，也不需要保存或猜测 source 的隐藏
材料。

### 信息集世界生成器已经存在

`DuelBeliefSampler::Sample` 已提供：

- 只接受当前行动玩家的非 chance、非终局决策；
- 固定行动玩家的 information-state hash tensor 与合法动作；
- 小隐藏域枚举全部 compatible worlds，大隐藏域按 information-state-derived
  `KnowledgeHash` 确定性生成最多 16 个 unique worlds；
- 对未知材料、私有 history、knowledge flags 与 future chance counters 做规范化；
- 每个 world 重新验证 acting player、information state 和 legal actions；
- `BeliefHash`、world ID 与完整 serialized state 已有固定合同。

`duel_belief_test` 和完整 counterfactual fixture 已覆盖两个 viewer、隐藏轴、同
information-key world identity、legal action equality 与重复采样。正式 v34 仍须新增
OpenSpiel `ResampleFromInfostate` seam 的聚焦回归，不能只引用旧测试。

### DGX 直接 policy rollout 可运行

只读兼容性探针在 pinned image
`seven-wonders-duel-dgx:25.11-v1` 中加载现有 Clang/Python `pyspiel` 和冻结 v6
TorchScript：

- game：`pyspiel.load_game("seven_wonders_duel")` 成功；
- bundle SHA256：
  `a5432019bfae41c11b3376f84aba35624bbd08f5e4161432443278608ee95b31`；
- model SHA256：
  `9c2740f4fba26b1f2e74eb4184b6eac3cf5cb0ccbe8627e6c36365a3ed493071`；
- 输入/输出：`[1,18134]` information、`[1,4512]` mask → `[1,4512]`
  logits + actor value；
- device：`NVIDIA GB10`；CUDA inference 成功。

该探针使用旧的 `/tmp` pyspiel build，只证明当前 image、ABI 和模型路径可连通；v34
正式运行必须从预注册 source 用 Clang 17 重建 `pyspiel`，并重新执行 registration、
serialize/deserialize 和 policy parity，不能把本探针当作正式 build evidence。

## 为什么旧 target 不足

对每代按文件名排序前 16 局做了 outcome-free trace 结构审计。branching row 中，
多于一个动作获得 visit 的比例为 `88.84%–92.16%`，但最大动作平均仍占
`59.29%–63.10%` visits；约 `7.84%–11.16%` 的 row 完全塌到单动作。g1 只有
`3.43%` sampled rows 的 root `value_mean` 非零，g2–g4 才达到 100%。

这些数字不是强度证据，只说明现有 shard 的 visits 来自短深度、parent-dominated
search。Rapid v21 的正式 control 又显示 frozen v6 已有 `81.3477%` visit top-1
agreement，结构化 residual 64 updates 只提高 `0.2441pp`，未达到预注册门。继续
蒸馏同一 visits 没有新信息。

## 缺口与选定 seam

OpenSpiel Python 暴露 `State.resample_from_infostate`，但当前 DuelState 调用会明确
报错 `ResampleFromInfostate() not implemented.`。v34 应只增加这个标准 seam：

1. 内部复用 `DuelBeliefSampler::Sample(state, player, 16)`；
2. 用调用者提供的 `[0,1)` CDF word 在冻结的 uniform world list 上选一个 clone；
3. 拒绝非行动玩家、chance、terminal、非有限或越界 RNG；
4. 保持 state serialization、schema version、observation、information tensor、合法
   动作和现有 belief contract 不变。

Python 随后可以在恢复的历史 root 上取固定四个 belief quantile，为全部合法动作
创建 child state，并把 continuation 的 information tensors 做 GPU batch inference。
chance 仍从 serialized `pending_shuffle.scope/invocation_index/remaining` 按新的
domain-separated common-random-number 合同选择；policy 永远只见当前行动玩家的
information state 与 legal mask。

## 安全边界

- full serialized worlds 只能存在于 mode `0600` ignored scratch，不能进入模型输入、
  tracked report 或 bundle；
- root action 对每个 sampled world 必须合法；continuation 每步只向模型传入 acting
  player information tensor；
- source actual hidden world 不作为 rollout world；source terminal 只在 teacher 和
  scale 完全冻结后用于 control/audit outcome-alignment 评价；
- 第一轮只使用已消费的 v15 update/control/audit split，结论最多是 development；
- recovery heldout、fresh strength、Selection `[60000,60511]`、Validation
  `[60512,61535]` 和 Test `[40000,48191]` 保持未读。
