# T1：DenseResMlp loss-only regularized policy gradient 快速有效性试验

状态：**FROZEN SPEC / IMPLEMENTATION PENDING**。

本票只回答一个问题：在完全相同的 raw `g4`、完整游戏自博弈分布、轨迹预算、
optimizer 和评测合同下，单独提高 legal entropy 或加入
`KL(pi_new || pi_behavior)`，能否得到跨三个训练 seed 一致、且不损害实用基线与历史
population 的完整游戏策略。

T0 已完成 7,296 局 Development + Confirmation，未确认任何预登记 cycle，且明确给出
`payoff_aware_opponent_sampler_allowed=false`。因此本票不实现 PSRO、PFSP、league、
payoff-aware sampler、structured residual、GAE、centralized Q 或 VRPO；结果只允许机械
保留至多两个 loss arm，并停在新的 review checkpoint。它不读取 Selection、Validation
或 Test，不构成发布候选或击败 Greedy/OneStep 的结论。

## 权威输入与可证伪问题

T0 权威输入为：

- [Development 报告](../../reports/ai-training/2026-08-06-t0-population-crossplay-development.md)，
  canonical report SHA256
  `8f9c7984ef922249cc802438f9f8fea9aaac657032c20aab7230871d39ffa970`；
- [Confirmation 报告](../../reports/ai-training/2026-08-06-t0-population-crossplay-confirmation.md)，
  canonical report SHA256
  `8929af5d9c6951ad08a304ee78619da61f913117109f91d758c07e3c58c9971c`；
- [T0 后路线综合](../../reports/ai-training/2026-08-06-post-t0-training-route-synthesis.md)；
- [Regularized PG / MMD / VRPO 实施调研](../../reports/ai-training/2026-08-06-regularized-pg-vrpo-implementation-research.md)。

本票依次检验：

1. `dense-resmlp-v1` 能否在新的 ARM64/CUDA learner 合同中严格恢复、确定性 resume，且
   CPU behavior snapshot 与 GPU learner 满足预注册数值容差；
2. `.05/.10` entropy 是否比现有 `.01` control 更有利，而不同时改变其他训练变量；
3. `.025/.05` reverse KL 是否能约束更新，而不把永久 `g4` 当成 magnet；
4. 只有两个单因素都先给出非负方向时，`.05 entropy + .05 reverse KL` 是否值得进入
   同预算 Development；
5. 任一 loss arm 的方向能否在三个训练 seed 上分别复现，而不是把 roots 跨 seed 合并后
   制造虚假的窄置信区间。

## 冻结 parent 身份

训练 parent 是 T0 机械选出的 raw `g4`。`g4` 仍很弱：T0 Development 中 raw actor 对
Greedy/OneStep 只有 `.3125/.2109375`；选择它只因为它在六个 learned raw actor 中最大化
worst paired mean，不表示它是 teacher、best response、Nash 近似或发布候选。

| 字段 | 冻结值 |
|---|---|
| bundle path | `artifacts/ai-training/rapid-da-is-exit-v2/seed-20260803-v3/generations/generation-000004/bundle` |
| bundle manifest file SHA256 | `caacb0419af378f0e0f2074fb0270670705b1912725e8772288a714c178fb376` |
| bundle semantic SHA256 / ID | `a8a214fd72e1b584c4777daf9f237db74c00109f8f5234707e2226bd95e88454` / `12151297823385695620` |
| raw `policy.ts` SHA256 / raw ID | `2de82ff71c2931fde5c5e6ed0b52d38aa6fae59b503d3813e0091da4d2cc1fea` / `3307946664679518717` |
| raw model state semantic SHA256 | `e4b30cf3b94a711faff32f46fb98f4694947ad57e2d31028e61962f231c54ba1` |
| architecture | `dense-resmlp-v1`, 13,706,657 parameters |
| tensor contract | information state `18134`, action registry `4512`, float32, `masked_policy_logits_actor_value` |

正式入口必须先用现有 bundle validator 复算 manifest/bundle/model identity，从原
TorchScript `state_dict` 实例化 `DenseResMlp` 并以 `strict=True` 加载。禁止 key rename、
`strict=False`、legacy `SharedActorCritic`、signed-log preprocessing 或把 masked logits
解释为概率。update 0 checkpoint 的 `policy.ts` 直接复制 parent bytes，因此其文件 SHA256
必须完全相同；eager state 的 semantic hash 也必须与上表完全相同。

## 唯一训练变量与精确 loss

固定 arm 顺序如下。顺序同时用于 canonical plan、执行顺序和最终并列裁决：

| arm | legal entropy coefficient | reverse-KL coefficient | 用途 |
|---|---:|---:|---|
| `C01` | `.01` | `0` | 现有 loss control |
| `H05` | `.05` | `0` | entropy 单因素 |
| `H10` | `.10` | `0` | stronger entropy 单因素 |
| `K025` | `.01` | `.025` | reverse-KL 单因素 |
| `K050` | `.01` | `.05` | stronger reverse-KL 单因素 |
| `HK` | `.05` | `.05` | 仅在两个单因素家族均通过校准后解锁 |

每个 minibatch 的总损失严格为：

```text
ratio(a_t) = exp(log pi_new(a_t|I_t) - log pi_behavior(a_t|I_t))
L_policy   = -mean(min(ratio * A, clip(ratio, .8, 1.2) * A))
L_value    = mean((V_new(I_t) - z_t)^2)
H_legal    = -sum_{a in legal(I_t)} pi_new(a|I_t) log pi_new(a|I_t)
KL_reverse = sum_{a in legal(I_t)} pi_new(a|I_t)
             * (log pi_new(a|I_t) - log pi_behavior(a|I_t))
L_total    = L_policy + .5 * L_value - entropy_coefficient * mean(H_legal)
             + reverse_kl_coefficient * mean(KL_reverse)
```

其中：

- `z_t` 是行动玩家视角的完整终局回报；`gamma=1`，不截断 episode，不做 reward shaping、
  GAE、TD、Q target 或 advantage replay；
- `A = z_t - V_behavior(I_t)`，在完整 update 的全部 current-policy decisions 上以 population
  standard deviation 标准化一次；minibatch 内不重新标准化；
- behavior policy 是**该 update 开始时的冻结 CPU snapshot**，不是永久 `g4`；
- 每个 decision 保存排序且唯一的 legal action IDs、对应完整
  `log pi_behavior(a|I_t)`、selected action、selected old log-prob、old value、行动玩家、
  phase、age、game/task identity 和 terminal return；
- selected old log-prob 必须与完整 ragged snapshot 中对应元素一致；`exp(old_log_probs)` 的
  legal mass 必须在 `1e-6` 内等于 `1`；
- reverse KL 在相同 legal support 上精确枚举，不能用 sampled-action approximate KL、
  logits MSE 或 permanent-parent KL 代替；
- entropy coefficient 乘 raw `H_legal`。同时报告
  `H_legal/log(|A_legal|)`；当只有一个合法动作时 normalized entropy 定义为 `0`，但不改变
  loss；entropy 饱和 Kill 的 median 只在 `|A_legal| > 1` 的 branching decisions 上计算，
  forced decisions 另行报告；
- sampled-action approximate KL 继续只作 PPO 诊断，并明确与 full reverse KL 分列。
  `KL(pi_behavior || pi_new)` 也只作 full-distribution diagnostic，不进入 loss。

除上表两个 coefficient 外，所有 arm 固定：Adam learning rate `3e-4`、betas
`(.9,.999)`、epsilon `1e-8`、无 weight decay、PPO clip `.2`、value coefficient `.5`、
4 optimizer epochs、minibatch `1024`（末 batch 保留）、global gradient norm clip `.5`、
float32 parameters、无 AMP、无 `torch.compile`、无 learning-rate schedule。输入是原始
information-state float32；不得套用 legacy PPO 的 `signed_log1p_v1`。

## 对手分布、轨迹与随机流

旧 4A 的有界历史池合同是条件式的：池为空时 `100%` current-policy self-play；只有池非空
时才是 `4:1` current self-play/history。`g4` 不是旧 PPO checkpoint，当前没有可恢复、
架构相容且通过固定 Validation 的历史池 manifest；本票又禁止读取 Validation。因此
T1 的可证明现有状态是：

- 历史池从开始到结束保持空；
- 每局两个座位都使用同一个 update-start behavior snapshot；
- 每局两个座位的 decisions 都记录；
- Greedy、OneStep、g0--g4、frozen-v6 只进入 Development 对局，不进入训练；
- 不在中途加入 parent、milestone、弱 bot、search bundle 或动态 opponent。

这使所有 arm 的训练 opponent distribution 固定为 `100% current-vs-current raw
temperature-1 self-play`。把任一历史 actor 临时加入池都会同时改变 loss 和对手分布，违反
本票的单因素归因。

三个固定训练 master seed 为：

```text
20260714
20260715
20260716
```

每个 arm/seed/update 都生成 `256` 个从完整基础游戏 + Pantheon + Agora 正式初始状态开始的
完整对局。校准到累计 update `8`，Development 筛选到累计 update `32`；`32` 是总数，不是
在校准后追加 `32`。因此每个完成筛选的 arm/seed 恰好消费 `8,192` 个完整训练对局。

chance 和 policy sampling 都以 SplitMix64 派生。T1 新 policy-sampling lane 只含
`(master_seed, update, game_index, player, decision_index)`，不得混入 arm、checkpoint hash 或
policy ID；内容身份另行记录。这样各 arm 在尚未分叉的相同决策上消费同一 uniform variate。
首轮之后策略、状态和轨迹长度会分叉，因此只声称随机流**调度**相同，不声称轨迹逐字节
相同。worker 必须按 task ID 排序后才交给 learner。

## 深模块与 seam

T1 不修改 legacy `PpoLearner` 的模型假设，也不把它扩成容纳所有未来算法的浅层参数袋。
实现应形成一个 `regularized_pg` 深模块；外部 Interface 只有“验证并运行一个冻结 stage，
返回 sealed report”。CLI 和测试都跨同一 Interface：

```text
run_stage(stage, repository_root, build_root) -> canonical report
```

Interface 包含的必要事实只有 stage、唯一输出根、固定 parent/arm/seed/root/runtime 合同和
fail-closed errors。model loading、CPU behavior snapshot、ragged packing、full-distribution
entropy/KL、GPU minibatches、atomic checkpoint、resume、metrics 和计划重建都隐藏在
Implementation 内，以获得调用者 Leverage 和维护 Locality。

建议文件布局：

```text
tools/ai/regularized_pg/__init__.py
tools/ai/regularized_pg/contract.py
tools/ai/regularized_pg/experiment.py
tools/ai/regularized_pg/learner.py
tools/ai/run_regularized_pg.py
```

具体内部函数不是冻结 Interface，可以在不改变本票行为合同的前提下合并。以下 seam 是真实
而不是假设性的：

- 现有 rollout policy 的 `evaluate(information_state, legal_actions)` seam 已有 Uniform、
  legacy eager 和 probability-TorchScript adapters；新增 concrete DenseResMlp masked-logit
  adapter，使同一 game-loop 能记录完整 legal distribution。禁止再造抽象“任意模型” port；
- OpenSpiel game 与张量运算是 in-process dependencies，测试直接通过深模块 Interface 使用
  固定 game/trajectory fixtures，不暴露内部 mock-only seam；
- C++ runner 是本地 subprocess dependency。正式实现使用真实 runner adapter，单元测试用
  canonical report fixtures验证汇总；不把 runner flags 泄漏进 learner Interface。

`Decision` 可做兼容的 additive 扩展以保存完整 legal log-probs；legacy learner 不消费该
字段。T1 learner 必须验证该字段，不允许从 selected action 反推缺失分布。已有
`DenseResMlp`、bundle validator、action registry 和 C++ raw-logit runner 必须复用，禁止复制
第二套模型/schema/评测器。

## ARM64/CUDA training runtime

本票新增独立 training runtime，不削弱或覆写旧 x86_64/Python 3.11/Torch 2.9 CPU PPO
contract。

| 字段 | 冻结值 |
|---|---|
| image | `seven-wonders-duel-dgx:25.11-v1` |
| exact image ID | `sha256:5eaae3d547b5b7fcb2e3bffb47eb51b320ca3f4ea639cec9fead199c3444fa13` |
| architecture / Python | `aarch64` / `3.12.3` |
| PyTorch | `2.10.0a0+b558c986e8.nv25.11` |
| package inventory | `python3 -m pip freeze --all` SHA256 `2c83f4ebd4550c977f89adf3e9dad633ceae8cd8a288b8cd998781a59078808a` |
| learner device | exactly `cuda:0`, NVIDIA GB10, compute capability `(12,1)` |
| learner math | IEEE FP32, matmul precision `highest`, matmul/conv TF32 disabled |
| rollout | CPU snapshot, 8 actor processes, Torch intra/inter-op `1/1` per process |
| evaluation | existing C++ runner, 3 workers, Torch intra/inter-op `1/1` |

容器必须使用 `--rm --network none --gpus device=0 --shm-size=4g`，设置
`CUBLAS_WORKSPACE_CONFIG=:4096:8`，只读挂载 clean source 和 parent artifacts，仅将唯一 T1
输出根与 same-tree build 设为可写。禁止 `--ipc=host`、网络、RPC、远端 actor、fallback、
多 arm 并发、训练与性能 benchmark 并发。正式阶段前后宿主都必须证明 ComfyUI inactive
且 disabled，并检查没有其他 CPU/GPU 重负载。

每次正式 stage 都要记录 source commit/tree、image/package inventory、Clang/CMake/cache、
`pyspiel` shared object、runner/protocol binary、全部 schema/contract 和 parent hashes。
source 必须是包含本规格、实现和测试的 clean commit；同一 build tree 必须以 Clang 17
Release 重新构建 protocol test 与 evaluation runner，并先运行 protocol test。实现完成后的
实际 binary hash 写入 preflight，不在本规格中预猜。

### 数值、确定性与吞吐 preflight

preflight 使用独立 training-diagnostic RNG namespace，不读取任何 evaluation root。它从
update-0 `g4` 完整自博弈生成并封存 `64` 局 value/parity probe；
probe 保存全部 information state、legal IDs、行动玩家 terminal return、phase/age/seat，
并记录 canonical manifest/data SHA256。该 probe 只用于跨设备 parity 和固定 value MSE，
永不进入 loss。另用不含真实 root、不会落入正式 checkpoint 的 deterministic ragged
learner fixture 驱动下述 discarded two-update/resume probe。

必须同时通过：

1. update-0 copied TorchScript、CPU eager 与原 parent 在 probe 全部 decisions 上：legal
   probability/value 最大绝对误差 `<=1e-6`，deterministic lowest-ID argmax 完全一致，state
   semantic hash 与文件 SHA 完全相同；
2. CPU behavior snapshot 与 CUDA IEEE-FP32 eager：legal probability 最大绝对误差
   `<=5e-6`、value `<=1e-6`、deterministic lowest-ID argmax 完全一致；raw/centered logits
   只报告，不作为跨设备 bit-parity gate；
3. workers `1` 与 `8` 对同一 `16` 个 diagnostic task 的 transcript、returns、terminal、
   chance/decision counts 和完整 behavior log-probs hash 完全一致；
4. 8-worker 空闲机 probe 吞吐至少 `4` complete games/s，peak host RSS `<16 GiB`；CUDA
   learner synthetic/real packing probe peak allocation `<4 GiB`；
5. `torch.use_deterministic_algorithms(True)` 生效；同设备同 image 的两-update continuous 与
   update-1 save/resume 路径得到相同 model-state、optimizer-state、metrics 和 checkpoint ID；
6. 任一 illegal mass、空 legal set、non-finite、同 information state 不一致 mask、parent/
   runtime/hash 漂移或容差失败均使 preflight `INVALID`，不得创建 calibration plan。

吞吐只决定能否按本票运行，不进入 arm 排名。预检、训练与评测都记录 wall time、peak RSS、
peak CUDA allocation 和每阶段输出字节数。

## P1A：8-update calibration

先为 `C01/H05/H10/K025/K050` 的三个 seed 各从同一 update-0 state 和全新 Adam state 运行
累计 `8 * 256 = 2,048` 局。任何 arm/seed 不允许从另一个 arm、seed 或输出根 resume。
基础 calibration 固定为 `5 * 3 * 2,048 = 30,720` 个完整训练对局；若解锁 `HK`，再增加
`3 * 2,048 = 6,144` 局。墙钟变慢不能自动缩减该预算。

每 update 记录：

- complete games、decisions、两座位/phase/age/terminal counts；
- rollout/packing/learner/checkpoint seconds、games/s、decisions/s、RSS/CUDA peak；
- policy/value/total loss、raw/normalized entropy 的 mean/median/quantiles；
- exact reverse/forward legal KL、sampled-action approximate KL、clip fraction、ratio
  quantiles、gradient norm before/after clip；
- pre-update 与 post-update fixed-probe value MSE，并按 seat/phase/age 分列；
- legal-count buckets `1,2,3-4,5-8,9-16,17-32,33-64,65+` 的 count、entropy、KL、clip；
- behavior/model/checkpoint/rollout-manifest hashes与原子 update counters。

任一 NaN/Inf、illegal probability、空 legal set、selected/full old-log-prob 不一致、相同
information state 出现不同 legal mask、full KL 与独立 float64 复算误差 `>1e-6`、checkpoint
原子性/resume 失败，立即使整个 formal stage 为 `INVALID`，不计作算法 No-Go。修复后保留
无效根作证据，并以原 arm/seed/plan 从空正式输出根重跑；普通进程中断只有在 checkpoint、
metrics prefix 和 runtime 全部重验通过时才可在同根 resume。以下属于预注册算法 Kill：

- median normalized entropy `<.01` 或 `>.995` 连续三个 update；
- clip fraction `>.5` 连续三个 update；
- fixed-probe value MSE 相对 update 0 恶化超过 `50%` 连续三个 update；
- 单 update rollout `>600 s`、learner `>300 s` 或 checkpoint `>120 s` 连续三次，且已证明
  主机仍空闲、不是基础设施故障。

算法 Kill 是有效 No-Go，不以改 threshold、学习率、worker、batch 或 seed 原地重跑。任一
treatment seed 触发 Kill 时，该 arm 三 seed 整体退出；`C01` 任一 seed 触发 Kill 时 T1
整体 `NO-GO`，因为已失去可比较 control。

### Calibration root 域与 HK 解锁

Python/C++ protocol 同时登记：

```text
learner-regularized-pg-v1-calibration = [57344,57360)
```

`H05/H10/K025/K050` 的每个有效 seed 在 update 8 与对应 seed 的 `C01` raw checkpoint 运行
16 roots、逐 root 交换座位，共 `12` comparisons / `384` games。只使用
temperature-1 masked-logit stochastic actor；不运行 bundle/search 或 anchor。

该 16-root 结果只允许解锁组合臂，不产生正面强度结论。一个单因素 arm 的 preliminary
direction 合格，当且仅当三个 seed 中至少两个 candidate paired mean `>=.5`，剩余 seed
`>=.4375`，且三个 seed 均通过上述 calibration safety/Kill 门。禁止跨 seed 合并 roots 或
计算 pooled CI。

只有至少一个 `H05/H10` 和至少一个 `K025/K050` 均合格时，才从原始 update-0 parent 为
三个 seed 启动 `HK`。`HK` 先独立完成相同 8-update safety calibration；它不回读
calibration roots 决定超参数，也不改变已封存的 unlock report。若条件不满足，canonical
plan 明确记录 `HK=not-authorized`。

12 个 direct comparisons 完成后、任何 `HK` update 前，入口必须原子写入不可变
`calibration/unlock.json`，固定 comparison/result hashes 与机械判定。Calibration report
随后封存 parent/runtime/plan/unlock hash、15 个基础 run 的状态、12 个 direct
comparison、HK 解锁判定和（若授权）3 个 HK safety run；随后停止在 review checkpoint。
只有三个 `C01` 均有效、报告为 `VALID` 且至少一个 treatment arm 尚存，才允许进入 P1B。

## P1B：32-update Development screen

每个 calibration-surviving treatment arm、`C01` 以及获授权的 `HK`，从自己的 update-8
checkpoint 继续到累计 update `32`。不得从头用新随机流重跑，也不得给某个 seed 追加不同
预算。每个完成 arm/seed 总训练量固定为 `8,192` 完整游戏。

Python/C++ protocol 同时登记：

```text
learner-regularized-pg-v1-development = [57360,57424)
```

Development 使用全部 64 roots、每 root 双座位。令 `A` 为 `C01` 加全部完成 update 32 的
treatment arms；对每个训练 seed 分别运行：

- `A` 中每个 actor 对 raw `g0,g1,g2,g3,g4,frozen-v6,greedy:v1,one_step:v1`，共
  `8 * |A|` comparisons；
- 每个 treatment actor 直接对同 seed `C01`，共 `|A|-1` comparisons；
- 最大 `|A|=6` 时，每 seed `53` comparisons，三 seed 共 `159` comparisons / `20,352`
  games。

最大全流程训练量为 `6 * 3 * 32 * 256 = 147,456` 个完整对局；calibration 与
Development 评测最多另有 `384 + 20,352 = 20,736` 局。任何 arm 被 Kill 时只减少未授权的
后续工作，不把已消费的较小预算模型与完整预算 survivor 并列。

任何 Development root 被读取前，入口必须从磁盘重验 preflight、calibration plan/unlock/
report、全部 metrics prefix 和 update-8 checkpoints，机械生成并封存
`development/plan.json`。plan 固定 `A`、三 seed、exact comparison set、root、runner 配置和
全部输入 hash；任一字段不能重建即 fail closed。

所有比较固定为 temperature-1 raw masked-logit stochastic actor、C++ runner 3 workers、
同一 roots/座位。禁止 bundle/search 掩盖 raw actor。每个 seed 单独保存 W/D/L、paired mean/
CI、两座、五类终局、timing/RSS 和 canonical result hash。

对同一 external opponent，candidate 与对应 `C01` 的每-root双座平均分做 paired delta；
使用固定 seed 的 root bootstrap 计算 95% CI。bootstrap 只能在该训练 seed 的 64 roots 内
重采样，绝不跨训练 seed 合并。

一个 treatment arm 只有逐 seed 同时满足以下全部条件才是 survivor：

1. 三个 seed 都未触发 safety/Kill，update/game/decision/checkpoint counters 完整；
2. direct candidate-vs-`C01` 的三个 seed paired mean 都 `>=.5`，即方向一致；
3. fixed value probe MSE 对每个 seed 都不超过对应 `C01` 的 `1.10x`；
4. 对六个 learned raw opponents 的最差 paired mean，每个 seed 都不低于对应 `C01`
   worst score 减 `.025`；
5. 对 Greedy 与 OneStep 的 candidate-minus-`C01` paired delta 95% CI 下界，每个 seed、
   每个 anchor 都不低于 `-.025`；
6. illegal/non-finite/invalid games 为零，decision P95 `<=500 ms`、任一 decision `<5 s`、
   runner peak RSS `<4 GiB`。

训练 loss、entropy 大小、单一最好 seed、bundle 结果和跨 seed pooled statistics 均不参与
survivor 判定。

若 survivor 超过两个，按以下机械规则保留至多两个：

1. 最大化 `min(seed, anchor)` 的 paired-delta point estimate；
2. 再最大化 `min(seed, learned opponent)` 的 candidate paired mean；
3. 再按冻结 arm 顺序 `H05,H10,K025,K050,HK`。

若没有 survivor，T1 为有效 `NO-GO`：停止并优先诊断 optimizer/value/rollout，不进入
structured residual、VRPO 或 population。若有 survivor，T1 为 `GO-TO-P2-SPEC`：只授权
编写同预算 128-update Confirmation 规格，不直接启动 P2、Selection、Validation、Test 或
发布。

## Checkpoint、resume 与输出完整性

唯一正式输出根：

```text
artifacts/ai-training/regularized-pg-v1/
```

目录模式严格 `0700`，文件严格 `0600`；不接受 symlink、socket、device 或其他特殊文件。
宿主 launcher 只创建一个 owned、模式 `0700`、内容为空的 mount root；preflight 只接受该
exact empty directory，存在任何内容即 fail closed。后续 stage/resume 只接受该根内
canonical plan 登记的同 arm/seed checkpoint。

固定顶层结构：

```text
run-manifest.json
runtime/preflight.json
runtime/package-inventory.txt
runtime/value-probe.npz
runtime/value-probe-manifest.json
calibration/plan.json
calibration/seed-<seed>/<arm>-vs-c01/report.json
calibration/unlock.json
calibration/report.json
arms/<arm>/seed-<seed>/metrics.jsonl
arms/<arm>/seed-<seed>/latest/...
arms/<arm>/seed-<seed>/checkpoints/update-000000/...
arms/<arm>/seed-<seed>/checkpoints/update-000008/...
arms/<arm>/seed-<seed>/checkpoints/update-000032/...
development/plan.json
development/seed-<seed>/<candidate>-vs-<opponent>/report.json
development/report.json
```

`HK` 未授权、arm 被 Kill 或尚未进入 Development 时，exact expected-tree inventory 由已封存
plan 机械生成；不得留下伪 checkpoint 或空目录。失败 scratch 位于私有 `.failures/`，错误
时保留，中断后不能误作 formal report。

每个 checkpoint 原子保存 model/optimizer state、CPU behavior state、update/game/decision
counters、arm/seed/RNG contract、parent/runtime/schema hashes、最近 rollout manifest、metrics
prefix hash 和 policy export。`latest` 是同一 arm/seed 的可恢复原子快照；milestone
`000000/000008/000032` 一旦封存不可覆盖。resume 必须从相同输出根、source、image、device、
arm、seed、plan 和 metrics prefix 恢复；任何不同均拒绝。

每个 stage 结束时从磁盘重新 strict-load 全部相关 checkpoints，重新计算 state/export/hash、
metrics、comparison summaries、gates 和 exact tree inventory，不能信任内存 summary。artifacts
保持 ignored，任何 checkpoint、probe、failure 或原始 game payload 都不得提交。

## 正式入口与阶段命令

实现后的唯一入口为 `python3 -m tools.ai.run_regularized_pg`，只接受
`--stage preflight|calibration|development`、same-tree runner/protocol paths；`--output` 不可
重定向。固定容器形态为：

```bash
docker run --rm --network none --gpus device=0 --shm-size=4g \
  --user 1000:1000 \
  -e CUBLAS_WORKSPACE_CONFIG=:4096:8 \
  -e SEVEN_WONDERS_DUEL_IMAGE_ID=sha256:5eaae3d547b5b7fcb2e3bffb47eb51b320ca3f4ea639cec9fead199c3444fa13 \
  -e PYTHONPATH=/workspace/build/open_spiel-build/python:/workspace/7wd \
  -v /home/xxh/7wd:/workspace/7wd:ro \
  -v /home/xxh/7wd/artifacts/ai-training/regularized-pg-v1:/workspace/7wd/artifacts/ai-training/regularized-pg-v1 \
  -v /tmp/seven-wonders-duel-dgx-v6-retry:/workspace/build \
  -w /workspace/7wd \
  sha256:5eaae3d547b5b7fcb2e3bffb47eb51b320ca3f4ea639cec9fead199c3444fa13 \
  python3 -m tools.ai.run_regularized_pg \
  --stage STAGE \
  --runner /workspace/build/duel_evaluation_runner \
  --protocol-test /workspace/build/duel_evaluation_protocol_test
```

`preflight` 成功并人工复核后才能运行 `calibration`；sealed calibration report 机械授权后才
能运行 `development`。不得绕过入口直接拼训练或 runner 命令。

## 验证命令与测试范围

实现阶段先运行 focused tests，再运行相关全套；正式训练前每个昂贵 full gate 只运行一次。
最低测试范围：

```bash
python3 -m unittest \
  tools.ai.tests.test_regularized_pg_contract \
  tools.ai.tests.test_regularized_pg_rollout \
  tools.ai.tests.test_regularized_pg_learner \
  tools.ai.tests.test_regularized_pg_experiment \
  tools.ai.tests.test_ppo_rollout \
  tools.ai.tests.test_population_crossplay \
  tools.ai.tests.test_ppo_evaluation
python3 tools/ai/generate.py --check
cmake --build /tmp/seven-wonders-duel-dgx-v6-retry \
  --target duel_evaluation_runner duel_evaluation_protocol_test --parallel 2
ctest --test-dir /tmp/seven-wonders-duel-dgx-v6-retry \
  --output-on-failure -R '^duel_evaluation_protocol_test$'
PYTHONPATH=/tmp/seven-wonders-duel-dgx-v6-retry/open_spiel-build/python \
  python3 -c 'import pyspiel; pyspiel.load_game("seven_wonders_duel")'
```

同一 focused Python suite 还必须在 pinned image、断网、GPU 可见的正式 mount 中通过。
测试至少覆盖：

- 六 arm loss 的手算向量、reverse/forward KL 方向、single-legal entropy、ragged padding、
  selected/full old-log-prob consistency、illegal/non-finite rejection；
- DenseResMlp strict load、masked-logit adapter、update-0 exact copy、CPU/GPU parity fixture；
- pure current self-play、双座记录、policy RNG 与 policy content ID 解耦、workers 1/8 exact
  transcript、固定 task ordering；
- update 原子 rollback、continuous/resume exact identity、cross-arm/seed/root resume rejection；
- calibration/HK mechanical gate、跨 seed 禁止 pooling、survivor/ranking fixed vectors；
- 新 root domains 的 Python/C++ exact range 和 Selection/Validation/Test 边界拒绝；
- private modes、conditional exact tree、failure preservation、sealed report 全量重算。

## 隔离、停止与非目标

- 不读取或写入 Selection `[60000,60512)`、Validation `[60512,61536)`、Test
  `[40000,48192)`；
- 不读取已消费/恢复监督 held-out，不抓 BGA replay，不生成 search teacher/self-play
  visits，不使用示范 Policy 锚；
- 不改变规则、information/action/state schema、`DenseResMlp` architecture、optimizer、
  trajectories、opponent distribution、temperature、worker 或预算来救某个 arm；
- 不运行 bundle/search strength，不把训练 self-play return、loss 或 value MSE称为强度；
- 不实现 structured action residual、GAE、Q critic、VRPO、Muon、MMD magnet、PSRO、league、
  curriculum 或 dynamic sampling；
- preflight 基础设施错误为 `INVALID`，修复后以原合同从空正式根重跑；算法 Kill/Development
  failure 为 `NO-GO`，不得改参数后仍称同一 T1；
- calibration 与 Development 各自结束后停在 review checkpoint。只有本票全部完成且报告
  封存，才可根据结果编写下一张规格。

## Requirement-to-evidence checklist

| Requirement | Authoritative evidence |
|---|---|
| T0 只授权 loss-only 且禁止 payoff-aware sampling | T0 Development/Confirmation canonical report hash、`confirmed_simple_cycles=[]`、sampler flag 与 T1 run manifest |
| parent 是 exact raw g4 | manifest/bundle/model/state SHA、strict load、13,706,657 parameter count、update-0 exact file/state parity |
| 唯一变量只有两个 loss coefficients | canonical arm table/config hash、同 parent/optimizer/seed/task/budget/opponent plan diff test |
| reverse KL 是完整 legal distribution | Decision ragged snapshot、手算/independent float64 fixtures、selected log-prob consistency、per-update recomputation hash |
| opponent distribution 未改变 | empty history manifest、每局双方 current policy、256/256 self-play、无 opponent IDs、rollout manifest exact test |
| ARM64/CUDA runtime 真实且确定 | exact image/package/device/build hashes、IEEE FP32 flags、CPU/GPU probe、workers 1/8 identity、continuous/resume checkpoint identity |
| 三 seed 不被合并 | per-seed reports/CIs、aggregator rejection fixtures、gate/rank inputs保留 seed dimension |
| HK 只由预注册单因素证据解锁 | sealed 16-root calibration plan、12 exact comparisons、immutable unlock report、mechanical unlock fixture |
| 训练预算完整且相等 | 每 arm/seed update/game/decision counters、rollout manifests、checkpoint prefix hashes |
| Development 保持门完整 | 64-root双座 direct/8 external comparisons、value probe、paired delta bootstrap、worst-population 与两 anchor逐 seed gate |
| raw actor 不被 bundle 掩盖 | runner policy kind `torchscript_logits_stochastic`、temperature 1、无 bundle task/output test |
| root 与保留集隔离 | Python/C++ protocol tests、boundary probes、isolation fields、无 Selection/Validation/Test output |
| 输出可恢复且不可伪造 | atomic checkpoint、same-root resume checks、private exact tree、stage-end disk revalidation、canonical hashes |
| T1 结论机械可复核 | immutable preflight/calibration/development reports、commands、counts、timings、all artifact/result SHA256 |
