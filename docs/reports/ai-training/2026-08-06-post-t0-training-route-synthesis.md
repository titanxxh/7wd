# T0 Development 后训练路线综合裁决

日期：2026-08-06

性质：基于已密封 T0 Development、当前仓库合同和固定版本一手资料的实施审计。本报告没有启动训练或评测，没有读取 Confirmation、Selection、Validation 或 Test roots，也不授权越过现有评审检查点。

## 裁决

主线保持为：

1. 完成人工评审，并且只按已密封 plan 处理 T0 Confirmation；
2. 以 raw `g4` 为**机械初始化点**，先做 `DenseResMlp` 上的 entropy / reverse-KL loss-only 因子实验；
3. 只有 loss-only 已稳定后，才加入 zero-initialized action-conditioned residual；
4. 只有 centralized Q 的表示、轨迹和校准门独立通过后，才做 VRPO/Q-boosting；
5. 当前关闭 payoff-aware opponent sampling、league 和 PSRO。

这不是因为 `g4` 已强，而是因为 [T0 Development 报告](2026-08-06-t0-population-crossplay-development.md) 的机械规则只能从六个弱 raw actor 中选一个起点：`g4` 对 learned raw population 的 worst paired mean 是 `.523438`，但它对 Greedy/OneStep 只有 `.312500/.210938`。六个 raw actor 对两类 anchor 的 95% CI 上界都低于 `.5`；所有 bundle 也都没有被证明强于 Greedy。两张 population 图均没有预登记 simple cycle，raw restricted mixture 又约 `99.9982% g4`。因此：

- `g4` 不是 teacher、best response、Nash 近似或发布候选；
- bundle/search 结果不能替 raw actor 掩盖训练弱点；
- 当前 population 没有足够的已确认非传递结构，不能据此增加 sampler 复杂度；
- 下一实验必须先回答“正则化是否让同一 raw actor 学得更稳、更强”，不能同时更换网络、轨迹、对手分布和算法。

## 算法边界审计

### Entropy-regularized PPO

PPO 的 clipped surrogate 只控制 sampled-action ratio，并不等价于控制整个合法动作分布；entropy 则直接阻止策略过早塌缩。[ICLR 2026 IIG benchmark v4](https://arxiv.org/html/2502.08938v4) 在五个游戏、7,000 runs、10M steps/run 的固定实验条件下发现，表现较好的 generic PG 配置常用 `.05--.2` entropy，且 PPO/MMD/PPG 整体强于其 NFSP/PSRO/ESCHER/R-NaD 实现。固定代码是 [IIG-RL-Benchmark `591d35d`](https://github.com/nathanlct/IIG-RL-Benchmark/tree/591d35dadf243df846534c9df9f77759f7441814)，其中 [PPO 默认配置](https://github.com/nathanlct/IIG-RL-Benchmark/blob/591d35dadf243df846534c9df9f77759f7441814/configs/algorithm/ppo.yaml) 使用 entropy `.05`。

这只支持在 7WD 中认真调 entropy，不支持照搬短游戏的 `gamma=.99`、3x512 网络或任一单游戏最优配置。7WD 是最长 512 步的 terminal-reward 游戏，当前目标应保持 `gamma=1`；当前 `.01` entropy 必须保留为 control。对变长 legal set，应同时报告 `H` 和 `H/log|A_legal|`。

### MMD-style reverse KL / regularized PG

原始 MMD 在两人零和博弈中同时包含相对 magnet 与相对上一策略的 KL 几何；其收敛结论不能直接转移到 sampled neural PPO。[MMD 论文 v4](https://arxiv.org/abs/2206.05825v4)、作者的 [behavioral/tabular 实现 `0505c94`](https://github.com/ssokota/mmd/tree/0505c94ed30eaee5d239cdb7e07642dc63facefa) 和 [dilated 实现 `1143ab9`](https://github.com/ryan-dorazio/mmd-dilated/tree/1143ab9a1c59fb790588cdd0be24a849bfc4db1e) 是公式/oracle 参考，不是完整 7WD neural trainer。

IIG benchmark 的实际做法是在 PPO 上加入 `KL(pi_new || pi_old)`；固定实现见 [`mmd.py` `591d35d`](https://github.com/nathanlct/IIG-RL-Benchmark/blob/591d35dadf243df846534c9df9f77759f7441814/algorithms/mmd/mmd.py#L400-L481)。本项目应准确称它为 **MMD-style PPO + reverse KL**。`pi_old` 是每轮 rollout 的冻结行为策略，不是永久固定的 `g4`；否则会把 T0 已证明很弱的初始化当成不可离开的磁铁。由于 7WD 每步实测最多约 90 个合法动作，应该在同一 ragged legal support 上精确计算分布 KL，不能以单个 sampled action 的 ratio 冒充 full-distribution KL。

Entropy 与 reverse KL 也不能在第一轮绑成一个 treatment：前者提高合法动作探索，后者约束更新步长。必须有各自独立 arm 才能归因。

### VRPO / Q-boosting

[VRPO/Q-boosting 论文 v1](https://arxiv.org/html/2605.19235v1) 的新增量不是“把 value head 政名为 Q”。它要求 centralized `Q_i(full_state,a)`、逐 player/Nature transition 的完整轨迹、对全部合法动作求 `V_i^pi`，并让 Expected-SARSA trace 穿过对手回合、连续同玩家回合和 chance 节点。论文在 on-policy、`lambda=1` 时给出无偏 score-function 结论；主实验 `lambda=.95` 是 bias/variance 取舍。

VRPO 的 `KL(pi || Uniform_legal)` 对 actor 的梯度等价于同系数 legal entropy bonus，因为 `log|A_legal|` 与 actor 参数无关。因此 T1 已能验证 regularization；T4 真正需要证明的是 Q 校准和 advantage 方差降低。当前 PPO `Decision` 只有 acting-player information state、chosen action、old log-prob/value 和 terminal return，既没有 referee full state，也没有逐 Nature transition，不能声称已实现 Q-boosting。

### Action-conditioned residual

仓库已经有 versioned `structured-action-policy-v2` 和 42 action families，不应另造 action schema。现有证据同时给出机会与边界：

- [Rapid v17 structured v2](2026-08-05-rapid-v17-structured-action-prototype-v2-no-go.md) 的 cold replacement 能学习 action preference，但 warm-start/保持失败；
- [Rapid v17 anchored v5](2026-08-05-rapid-v17-anchored-structured-v5-no-go.md) 改善 teacher 与 BGA accuracy，最终仍因 BGA NLL 增量 `.0024300739` 超过 `.002` 门而 `NO-GO`。

所以 residual 只能在已选 PPO 正则配方之后加入，必须以零初始化保证初始 logits/probability/TorchScript parity。它是受控的表示增量，不是替换 `g4` 全头的许可。

### Population / PSRO

[PSRO 原论文](https://arxiv.org/abs/1711.00832) 的核心是反复训练对 meta-strategy 的近似 best response，再扩充 payoff matrix；OpenSpiel 固定参考为 [`psro_v2` at `112b777`](https://github.com/google-deepmind/open_spiel/tree/112b77704631fc2ce7ad8e4581f6ca09798ce15a/open_spiel/python/algorithms/psro_v2)。“从历史池多抽几个对手”本身不是 PSRO。

T0 没有 cycle，raw population 对 anchors 又整体偏弱，restricted solution 几乎退化到单点 `g4`。这说明当前瓶颈是 response quality，不是 meta-solver。即使 sealed Confirmation 的三条独立 edge 全部确认，它们也不是 Development 预登记 cycle，按 T0 合同仍不能事后拼环或启用 payoff-aware sampler。bundle mixture 也不能用作 raw training meta-strategy，因为 search wrapper 改变了策略语义且未证明超过 anchor。

## 分阶段、可证伪实验梯

每一阶段单独成票、单独评审。后续评测必须另行登记互不重叠的 Development/Confirmation root 域；本报告不分配或读取任何 root。

### P0：关闭 T0 与冻结训练合同

动作：人工复核 T0 Development；若获授权，只运行 sealed plan 中三项 Confirmation。无论三项结果如何，因没有预登记 cycle，T1 opponent distribution 保持原样。另冻结 ARM64 training contract、source/image/build/package hashes、device policy、determinism、rollout topology 与空闲机吞吐门。

硬门：`g4` 必须 strict-load 到 `DenseResMlp`；同设备 eager/TorchScript 对全部合法 logits、概率、value 和确定性动作通过冻结容差；零更新导出必须与原 raw actor 一致。CPU/GPU 是另一项数值合同，不能把同设备 TorchScript 门直接复制成跨设备 raw-logit bit parity。

Kill：任何 artifact/hash 漂移、非 strict load、CPU/GPU parity 失败或旧 x86_64 contract 被静默改写，均不进入训练。

#### ARM64 learner-compute 合成诊断（非 acceptance benchmark）

在 source `1d98af6`、同一 pinned image 和 stopped ComfyUI 条件下，用只读挂载的 raw `g4` `policy.ts` strict-load `13,706,657` 参数 `DenseResMlp`。临时 harness 使用 fixed seed Gaussian input、每样本 16 个确定性 legal actions、policy cross-entropy + `.5` value MSE、Adam `3e-4`，每个配置先 warm up 2 steps，再取 CPU 5 次或 GPU 12 次 optimizer step 的 median。模型和 optimizer 只存在于 `--rm --network none` 容器内；没有生成对局、读取 root 或写模型。

| device | batch | threads | median optimizer step | synthetic samples/s | peak CUDA allocation |
|---|---:|---:|---:|---:|---:|
| CPU | 64 | 1 | `.103645 s` | `617.5` | — |
| CPU | 64 | 16 | `.057702 s` | `1,109.1` | — |
| CPU | 256 | 16 | `.088827 s` | `2,882.0` | — |
| GB10 CUDA, IEEE FP32 | 64 | 1 | `.007139 s` | `8,964.3` | `302,255,104 B` |
| GB10 CUDA, IEEE FP32 | 256 | 1 | `.007742 s` | `33,066.4` | `320,516,096 B` |

在 32 个相同 synthetic inputs 上，TF32/high precision 的 CPU↔GPU legal-logit / legal-probability / value 最大绝对差分别为 `7.4339e-4 / 1.0676e-4 / 2.3842e-7`，deterministic argmax mismatch `0/32`。关闭 TF32 并使用 `highest`/IEEE FP32 后分别为 `2.1458e-6 / 2.5332e-7 / 0`，argmax mismatch 仍为 `0/32`。因此 P0 应以新 PyTorch API 显式冻结 CUDA matmul IEEE FP32，并在**真实合法信息状态 fixture** 上为 legal probability、value 和 deterministic action 分别预注册容差；不能要求跨设备 raw logits bit-identical，也不能因 synthetic `0/32` 就宣布 sampled-action 或完整训练确定性。

该诊断只测固定 batch 已驻留设备后的 dense forward/backward/Adam，不含 pyspiel rollout、CPU→GPU transfer、ragged legal KL、history opponents、checkpoint/export 或 I/O。batch-256 的约 `11.5x` learner-compute 差距支持实现 device-aware learner，但不能外推端到端训练加速比，也不构成 training runtime acceptance evidence。

### P1：loss-only 因子筛选

所有 arm 从同一 `g4` state、相同三 fixed seeds、相同 complete-trajectory **预算**、history/opponent mixture、`gamma=1`、4 epochs 和 minibatch plan 开始；随机流调度相同，但 policy 在首轮后会分叉，不能声称各 arm 实际采到逐字节相同的 trajectories。唯一变量是 loss：

| arm | entropy | reverse KL | 归因问题 |
|---|---:|---:|---|
| C01 | `.01` | `0` | 当前 control |
| H05 | `.05` | `0` | entropy 单因素 |
| H10 | `.10` | `0` | stronger entropy |
| K025 | `.01` | `.025` | reverse-KL 单因素 |
| K050 | `.01` | `.05` | stronger step control |
| HK | `.05` | `.05` | 条件式检验两个单因素是否互补 |

先只对 C01、H05、H10、K025、K050 做每 seed 8 updates × 256 complete games 的校准窗；只有至少一个 entropy arm 和一个 reverse-KL arm 均通过校准、且相对 C01 的初步方向不为负时，才解锁 HK。无故障后才做 32 updates × 256 games 的筛选窗。每 update 保存排序后的 legal action IDs 与旧 legal log-probs，报告 raw/normalized entropy、精确 forward/reverse KL、clip fraction、ratio quantiles、value calibration、gradient norm、两座位回报和按 legal-count 分桶结果。

校准 Kill：任一 NaN/Inf、非法动作概率非零、相同 information state 出现不一致 legal mask、精确 KL 与独立复算不符，立即停止该 arm；median normalized entropy `<.01` 或 `>.995`、或 clip fraction `>.5` 连续三次 update，也立即停止。这样不会因 `g4` 初始 entropy 未知而在第一步事后移动门槛。

筛选 GO：未来规格为每个 seed checkpoint 与对应 C01 分配同一批 64 fresh Development roots、每 root 双座；相对 C01，三 seed 的 raw-policy paired delta 方向一致；value calibration MSE 不恶化超过 10%；对 g0--g4/frozen-v6 的最差 paired mean 不下降超过 `.025`；对 Greedy 和 OneStep 的 paired delta 95% CI 下界均不低于 `-.025`。通过者按 `min(delta_vs_Greedy, delta_vs_OneStep)` 降序、再按 learned-population worst score 降序、最后按表中 arm 顺序打破并列，机械保留至多两个 arm；训练 loss 最低不参与选择。

筛选 Kill：没有 arm 同时通过以上保持门，停止在 P1，先诊断 optimizer/value/rollout，不进入 residual、VRPO 或 population。

### P2：同预算确认 regularized PPO

把 C01 与 P1 最多两个 survivor 各延长到每 seed 128 updates × 256 complete games；同时设置相同 wall-clock ceiling。用新 Development roots 做 raw actor 主评测，bundle 只作分列的部署诊断；选出一个候选后，再在预注册新 Confirmation roots 复核一次。

GO：候选 raw 对 C01 的 paired 95% CI 下界 `>.5` 且两座 point estimate 均 `>.5`；三 seed 均不为负；在同一 fresh roots 上，至少一个 anchor 相对 C01 提升 `>=.05`、paired delta CI 下界 `>0` 且两座 delta 均 `>0`，另一 anchor 的 delta CI 下界不低于 `-.025`；对历史 population 的 worst score 不低于 C01 `-.025`；entropy/KL 未触发 P1 饱和门。这只是下一阶段 GO，不是击败 anchor 或 release 的结论。

Kill：只有 bundle/search 改善、只有单座改善、或 Confirmation 不复现，均不进入 P3。若 entropy-only 胜出，删除 reverse-KL；若 reverse-KL-only 胜出，后续不把组合臂写成“MMD 已验证”。

### P3：zero-initialized structured residual

固定 P2 胜出 loss、数据和预算，只比较：原 dense head 与在同一 base logits 上加入 structured residual。初始 residual 必须精确为零；内部只对 legal candidates gather/score，再 scatter 到现有 4512-output bundle seam。

GO：同设备、同 dtype 的初始 eager/TorchScript legal logits/probability/value 最大绝对误差均 `<=1e-6`，deterministic action 完全一致；跨设备另用 P0 冻结的 IEEE FP32 合同。相同预算下 residual raw 对 dense control 的 paired 95% CI 下界 `>.5` 且两座 point estimate 均 `>.5`；BGA NLL 增量 `<=.002`、accuracy 下降 `<=.25pp`、reference KL `<=.02`；对 anchor/population 的保持门沿用 P2；每千 decisions 的 wall time 增量 `<=25%`。action-family 与 pairwise-preference 只作解释性诊断，不参与 winner selection。

Kill：初始 parity 失败、只改善 teacher loss、BGA NLL 再次越门，或 raw 强度无改善，即保留 P2 dense actor，关闭 residual 路线。

### P4：Q 基础设施与离线可行性门

此阶段先不更新 actor。新增 versioned training-only full-state tensor和逐 transition record，显式保存 `active_entity`、legal action IDs、behavior/chance probabilities、semantic chance descriptor、reward vector 和 next state。Actor 只能读取 acting-player information state；critic 才能读取 full state。

先通过 terminal、两步 deterministic、chance、连续同玩家、opponent turn、`lambda in {0,.95,1}`、exact-Q、actor no-leak、serialization/replay corruption 等手算/枚举测试。再用仅训练域轨迹比较 centralized action-Q 与当前 value/MC baseline。

GO：全部合同测试通过；独立训练 split 上 Q calibration MSE 优于常数/当前 value baseline；在同一 frozen actor 与轨迹合同下，`A_boost` 的条件 MSE/方差相对 terminal-MC 和 matched state-value/GAE diagnostic 均至少下降 10%，且没有 seat/phase/action-family 集中失准。

Kill：full state 泄漏到 actor、chance trace 无法与手算一致、Q 校准不优于 baseline 或方差未降 10%，停止在 P2/P3；不能用更大 replay 掩盖 estimator 未成立。

### P5：最小 VRPO 因子实验

从同一 P2/P3 actor state 比较四个 arm，三 fixed seeds、每 update 256 fresh complete on-policy trajectories：

1. `REG-PPO`：P2 胜出 loss + terminal MC；
2. `V-GAE-.95`：matched centralized state-value critic 与标准 GAE；
3. `Q-CONTROL`：同样训练 Q、支付相同 Q-critic 计算成本，但 actor 仍用 MC；
4. `VRPO-.95`：`gamma=1, lambda=.95` Q-boosted advantage。

Actor/critic 均 4 epochs、4 minibatches，critic replay 先 `1x`；另用总预算 10% 做 `lambda=1` 正确性 diagnostic，不参与 winner selection。Adam 保持主 control；Muon 若做必须是独立 optimizer arm，不能与 Q-boosting 同时变化。

GO：VRPO-.95 同时胜过 REG-PPO、V-GAE-.95 与 Q-CONTROL，三 seed 方向一致；raw paired 95% CI 下界 `>.5`、两座均 `>.5`；Q calibration 与至少 10% advantage variance 改善在训练后半程仍成立；按 complete trajectories 和 wall clock 两种口径均报告，anchor/population 保持门继续通过。

Kill：Q-CONTROL 与 VRPO 相当、收益只来自更多算力，或 critic/variance 门在训练中失效，关闭 VRPO 并保留较简单的 P2/P3 路线。

### P6：Population / PSRO 重新开启条件

当前状态是 **KILLED / NOT AUTHORIZED**。只有同时满足以下条件才写新诊断票：

1. 至少三个独立 seed/recipe 产生的 raw actor 均通过 P2 强度与保持门，而不是同一 checkpoint 的 search wrappers；
2. 新的完整 raw payoff matrix 在预注册 Development 中出现 simple cycle，并由独立 Confirmation 将该 cycle 的每条 edge 全部确认；
3. 已有训练 oracle 能对给定 restricted mixture 产生 paired 95% CI 下界 `>.5` 的新 response；
4. meta-strategy、oracle budget、stopping rule 和新增 root 域在读取结果前冻结。

即使重开，第一步也只是 PSRO oracle feasibility：若连续两轮新 response 都不能显著战胜其训练 mixture，或 restricted support 仍退化为单策略，就停止，不扩 league。没有这些证据时，uniform/current opponent sampling 比 payoff-aware heuristic 更可证伪。

## 最终优先级

`P0 -> P1 -> P2` 是当前唯一主线；`P3` 是可删除的表示增量；`P4 -> P5` 是由校准证据解锁的高成本分支；`P6` 当前关闭。最重要的验收对象始终是 temperature-1 raw actor。bundle/search 必须单列，因为 T0 已经证明 raw 与 bundle 的相对方向会改变，而且 bundle 尚未证明超过 anchor。

## 固定来源与仓库证据

- T0 权威结果：[Development 报告](2026-08-06-t0-population-crossplay-development.md)，source `87e74a694fafd06a980c0c2a14d8a88fd1edaba4`，canonical report SHA256 `8f9c7984ef922249cc802438f9f8fea9aaac657032c20aab7230871d39ffa970`。
- 当前实施基线：[Regularized PG / MMD / VRPO 调研](2026-08-06-regularized-pg-vrpo-implementation-research.md)，仓库基线 `eee6b9d740a9b68c1ff6a55b215818d3f884046c`。
- PPO：Schulman et al., [Proximal Policy Optimization Algorithms, v2](https://arxiv.org/abs/1707.06347v2)。
- IIG benchmark：Rudolph et al., [ICLR 2026 paper v4](https://arxiv.org/html/2502.08938v4)；[code `591d35d`](https://github.com/nathanlct/IIG-RL-Benchmark/tree/591d35dadf243df846534c9df9f77759f7441814)。
- MMD：Sokota et al., [paper v4](https://arxiv.org/abs/2206.05825v4)；[ssokota/mmd `0505c94`](https://github.com/ssokota/mmd/tree/0505c94ed30eaee5d239cdb7e07642dc63facefa)；[mmd-dilated `1143ab9`](https://github.com/ryan-dorazio/mmd-dilated/tree/1143ab9a1c59fb790588cdd0be24a849bfc4db1e)。
- VRPO/Q-boosting：Fan and Farina, [paper v1](https://arxiv.org/html/2605.19235v1)。
- PSRO：Lanctot et al., [paper](https://arxiv.org/abs/1711.00832)；Google DeepMind, [OpenSpiel `psro_v2` at `112b777`](https://github.com/google-deepmind/open_spiel/tree/112b77704631fc2ce7ad8e4581f6ca09798ce15a/open_spiel/python/algorithms/psro_v2)。
- 小局 MMD oracle：Google DeepMind, [`mmd_dilated.py` at `112b777`](https://github.com/google-deepmind/open_spiel/blob/112b77704631fc2ce7ad8e4581f6ca09798ce15a/open_spiel/python/algorithms/mmd_dilated.py)。
