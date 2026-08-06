# Regularized PG / MMD / VRPO 实施调研

日期：2026-08-06

仓库基线：`eee6b9d740a9b68c1ff6a55b215818d3f884046c`

性质：一手资料与现有代码的实施研究；本次没有改训练代码、没有读取合法 evaluation root、没有启动训练。

本文刻意区分三类陈述：

- **来源事实**：论文、作者仓库或 OpenSpiel 官方实现直接支持；
- **项目事实**：当前 7WD 代码、已密封报告或 runner 检查直接支持；
- **工程建议**：基于前两者对下一实现的推断，不能反写成论文结论。

## 结论与 action tickets

结论是：先用 T0 选出可恢复 population 中的 raw parent，下一条主线再做该
**`DenseResMlp` actor 上的 regularized PPO / MMD-style loss-only 实验**，随后补齐
**VRPO 所需的全状态 Q-critic 与逐 transition 轨迹契约**。PPG 不应排在前面。动作表示
也不应从零重做：仓库已有 `structured-action-policy-v2`，历史实验证明它能学习动作偏好；
正确起点是 **T0 parent + zero-initialized structured residual**。若 T0 仍选中
frozen-v6，这就退化为此前最接近通过保持门的 frozen-v6 anchored 路线，而不是 cold
replacement head。

建议按以下票据执行，每张票单独评审：

| 顺序 | 票据 | 可交付物与硬门 |
|---:|---|---|
| T0 | 评测与环境预检 | raw-policy cross-play 和 runner-bundle cross-play 分成两张矩阵；使用既有 ARM64 DGX runtime 重建/验证 runner；已在 Python/C++ protocol 登记 development `[57216,57280)` 与 confirmation `[57280,57344)`，绝不复用旧域，也不触碰 Selection `[60000,60512)`。旧 PPO `.venv` 固定为 x86_64 contract，不能在 ARM64 主机伪装通过；T1 前须另行冻结真实训练 runtime。 |
| T1 | MMD-style loss-only | 保持现有完整对局、`gamma=1` 和 rollout 预算；固定 T0 机械选出的 raw parent，g0--g4/frozen-v6 均按同构 `DenseResMlp` strict-load；所有 arm 使用相同 parent state 与初始化，不得以旧 `SharedActorCritic` 代替；在每个决策保存旧策略在**全部合法动作**上的分布；加入 legal-only entropy 与 `KL(pi_new || pi_ref)`；三固定 seed，报告 normalized entropy、KL、clip fraction、value calibration、双座位与 cross-play。 |
| T2 | 动作打分路径 | 复用 `create_action_descriptors()`、descriptor SHA 和 `structured-action-policy-v2`；以 T0 parent 为行为锚，residual 初值严格为零；内部只 gather/scoring 最多约 90 个合法候选，外部仍 scatter 成 4512 logits，保持现有 bundle seam。 |
| T3 | VRPO 数据契约 | 新增 versioned、training-only full-state tensor；轨迹保存每一个 player/Nature transition、全状态、合法候选、动作、行为概率和奖励；用微型确定性/含 chance fixture 手算验证 Expected-SARSA trace。 |
| T4 | 最小 VRPO | decentralized actor 只读 acting-player information state；centralized per-player Q critic 只在训练路径读取 full state；`gamma=1, lambda=.95`，先以 legacy workload 的 256 complete trajectories/update 和 1x critic replay 起步，4 actor epochs、4 critic epochs、4 minibatches；`.02` clip 与 `.1` regularization 只是 sweep center。 |
| T5 | PPG 条件实验 | 只有在 T1/T4 的诊断明确显示 representation/value underfit 时再做；先设计紧凑 auxiliary storage，不能直接照搬 benchmark 的 dense buffer。 |

T1 是最低风险、最能回答问题的一步。T3/T4 才能声称实现了 VRPO；只把当前
Monte-Carlo return 换成一个 action-value head，不保存完整 transition，也不处理 Nature
节点，不是论文中的 Q-boosting。

## 当前 7WD 边界

### 游戏与训练契约

**项目事实：**

| 项目 | 当前事实 | 实施含义 |
|---|---|---|
| 游戏类型 | sequential、explicit stochastic、imperfect information、2-player、zero-sum、terminal reward | 与 MMD 的 2p zero-sum 前提及 VRPO 的 sequential/Nature 建模相容。 |
| utility | 终局严格为 `{1,-1}` 或 `{-1,1}`，`UtilitySum()=0` | 目标是 undiscounted terminal utility，应保持 `gamma=1`。 |
| horizon | `MaxGameLength=512`，chance history 最多 512，chance outcomes 最多 25 | 不能沿用“短棋盘游戏所以 `.99` 足够”的假设；trace 必须覆盖长序列和 chance。 |
| actor input | information state `18134` | actor 必须继续满足信息集不泄漏。 |
| action registry | 4506 generated actions + 6 payment actions = 4512；41 generated families + payment = 42 families | 外部模型与 bundle 仍以 4512 registry 为版本化接口。 |
| 实测 legal set | 历史 frozen 数据的 maximum legal actions 为 90 | 精确枚举 legal actions 做 entropy、reverse KL 和 Q expectation 很便宜，无需先改变游戏时序。 |
| 可恢复 population actor | `dense-resmlp-v1`：`18134 -> 512 SiLU`，4 个 LayerNorm/SiLU residual blocks，final LayerNorm，4512 policy head + scalar value，共 13,706,657 参数；forward 同时接收 information state 与 legal mask | T0 的 g0--g4/frozen-v6 都属于这条模型谱系；下一训练 parent 必须从它们 strict-load，不能由旧 PPO 网络冒充。 |
| legacy 4A PPO actor | `signed_log1p -> 256 ReLU -> 256 ReLU` shared trunk，4512 policy head + scalar value，约 5,868,193 参数；forward 只接收 information state，mask 在外部应用 | 它是现有 `PpoLearner` 的硬编码实现边界，不是 frozen-v6 的架构；本次 inventory 中 `artifacts/ppo/` 不存在，无法把旧 50M PPO run 当作可恢复 parent。 |
| legacy 4A PPO loss | Adam `3e-4`、clip `.2`、value `.5`、entropy `.01`、4 epochs、minibatch 1024、grad norm `.5` | `.01` entropy 是应保留的 loss control；不是文献推荐值的结论。 |
| legacy 4A rollout | 每 update 256 个完整游戏；`Decision` 只存 player decision，target 是 acting player terminal return | 可作为 T1 相同工作量的起点；当前等价于 `gamma=1` 的 terminal Monte-Carlo target，不是 GAE，也不具备 Q-boosting trace 所需的数据。 |

对应代码为 `cpp/game/seven_wonders_duel.{h,cc}`、`tools/ai/ppo/model.py`、
`tools/ai/ppo/learner.py`、`tools/ai/ppo/rollout.py`、`tools/ai/train_ppo.py`、
`tools/ai/neural_search/model.py` 和
`tools/ai/neural_search/preference_distillation.py::_load_bundle_model`。

### 模型谱系修正：T1 不能直接复用旧 PPO learner

**项目事实（2026-08-06 artifact state inspection）：** 六个 T0 raw model 的 state 均与
`DenseResMlp` 对齐：`encoder.weight` 为 `[512,18134]`，有 4 个 width-512 residual
blocks、final LayerNorm、`policy.weight [4512,512]` 与 `value.weight [1,512]`。这与
`SharedActorCritic` 的两层 width-256 state 完全不同；输入预处理也不同，不能靠 key rename
或非 strict load 迁移。pinned image 中的 fresh probe 对六个 artifact 全部 strict-load
成功，参数数目均为 13,706,657，wall `1.025 s`。

当前 `PpoLearner`/`TorchPolicy` 还硬编码了三项不兼容假设：调用
`model(information_states)` 而不是 `model(information_states, legal_mask)`；value-only 路径
只识别 `value_head.*`；构造时无条件把模型复制到 CPU。正确的 T1 实现必须新增一个显式的
`DenseResMlp` PPO seam（或经测试的统一 actor-critic protocol），而不是修改 state dict
让现有 learner 勉强接受。parent 加载应复用现有 preference-distillation 路径的原则：

1. 读取 bundle manifest 并核对 bundle/model semantic SHA；
2. 从 `policy.ts` 取得 state，实例化 `DenseResMlp`，`strict=True` 加载；
3. 验证 eager/TorchScript 的 legal logits、probability、value 与动作 parity；
4. 再复制同一 state 给 control 与所有 regularization arms。

因此，T1 的“loss-only”含义是**固定 T0 选中的 DenseResMlp 架构、parent state、rollout
计划和预算，只改变 loss 系数**；不是继续训练一个当前并不存在的 legacy PPO checkpoint。

### 不要重造 structured action head

**项目事实：** `tools/ai/neural_search/structured_model.py` 已经从
`tools/ai/action_schema.json` 和 generated material 构造 versioned action descriptors，
覆盖 4506 generated actions 与 6 个 payment actions；当前 descriptor SHA256 为
`55cf7841c7b62bb59c1c83b197adfbbdff0c6f25b4553b23606e2543c58bb2f5`。
模型已有 256 维 state/action 表示及 action-conditioned 打分。

历史证据的边界也很清楚：

- [Rapid v17 structured v2](2026-08-05-rapid-v17-structured-action-prototype-v2-no-go.md)
  的 cold 模型把 teacher pairwise loss 降约 28%，pair accuracy 提升约 13.5pp，证明
  表示有学习能力；但 warm-start 本身及训练后 BGA 保持均失败。
- [Rapid v17 anchored v5](2026-08-05-rapid-v17-anchored-structured-v5-no-go.md)
  的 update 64 改善 teacher 与 BGA accuracy，唯一未通过门是 BGA NLL：实际增量
  `0.0024300739`，上限 `0.002`，仅超 `0.0004300739`。它仍然是正式 `NO-GO`，但
  说明 frozen-v6 行为锚 + structured residual 的路线比 cold replacement 更接近可用。

**工程建议：** T2 应让 T0-selected parent 的基础 logits 在 residual 为零时
bit/parity-equivalent；若 parent 是 frozen-v6，就严格复现此前 anchored 路线的零残差
边界。然后只改变 legal-candidate 的 residual 计算。不要手写第二套 action schema，
不要手改 `cpp/generated/`，也不要用 VRPO 论文的 token vocabulary 替换本仓库已版本化
的描述符。

### cross-play、bundle 与 root 不能混为一谈

**项目事实（2026-08-06 本地核对，随后按 authoritative artifact inventory 修正）：**

- 废弃的 `rapid-da-is-exit-v1/bootstrap-policy-v1` 确实是不可加载的 schema-v1
  prototype，但它不是 Rapid v6/v7 正式使用的 g0；
- 正式 g0 位于 `rapid-da-is-exit-v2/seed-20260803-v3/warm-start/bundle`，与 g1--g4、
  frozen-v6 一样是 schema-v2，均可由
  `seven-wonders-duel-dgx:25.11-v1` 中的 runner `describe`；
- raw-policy matrix 与 runner-bundle matrix 仍必须分别命名、分别报告，但两张矩阵都能
  完整覆盖正式 g0--g4 与 frozen-v6；
- 当前仓库 `.venv` 不存在，而且旧 PPO contract 明确要求 x86_64/Python 3.11/Torch 2.9
  CPU；当前 ARM64 主机不能伪装通过。T0 使用既有 ARM64 DGX evaluation runtime，T1
  前必须另行恢复真实 x86_64 环境或预注册新的 ARM64 training contract；
- 已用 root 到 57215，Selection 从 60000 开始。新实验只能先在未分配
  `[57216,60000)` 中登记明确子区间，不能把“区间目前空闲”当作已获授权的 root。

可恢复的学习策略如下。raw policy ID 已按 model SHA 前 16 个十六进制字符冻结为
独立身份；它不能与 bundle policy ID 混用，因为前者表示随机网络策略，后者表示网络加
确定性 search 的整体策略。

| policy | bundle schema / ID | bundle SHA256 | raw model SHA256 / raw ID | 当前 runner 状态 |
|---|---|---|---|---|
| g0 | `v2` / `4737322849523261248` | `41be5a08…d0a776` | `0492c241…3fda6c` / `329539310856627751` | raw、bundle 均可 describe |
| g1 | `v2` / `15057541125455248185` | `d0f721e0…2156426` | `102901a7…ce37e3f` / `1164463797208862602` | raw、bundle 均可 describe |
| g2 | `v2` / `16142716499822183462` | `e0067320…5ddf908` | `3cc339d9…ace499d` / `4378406867424498835` | raw、bundle 均可 describe |
| g3 | `v2` / `336686687323701610` | `04ac26c2…4e360aa` | `8c5f5d34…40c3a51` / `10114905766478270774` | raw、bundle 均可 describe |
| g4 | `v2` / `12151297823385695620` | `a8a214fd…5e88454` | `2de82ff7…2cc1fea` / `3307946664679518717` | raw、bundle 均可 describe |
| frozen-v6 | `v2` / `11908397134659862977` | `a5432019…e95b31` | `9c2740f4…d493071` / `11252033614946396959` | raw、bundle 均可 describe |

artifact 可读性验证使用历史匹配环境 `seven-wonders-duel-dgx:25.11-v1`，其中 PyTorch 为
`2.10.0a0+b558c986e8.nv25.11`；用不匹配的 libtorch 得到的加载失败不能归因于 artifact
损坏。随后实现预检只执行了 inventory、runner `--describe-policies` 与明确非法的边界拒绝
probe，没有发牌或读取任何合法 evaluation root。

**已冻结、已实现、待正式执行的 T0 合同：** Python/C++ protocol 与测试已同时登记
development `[57216,57280)` 与 confirmation `[57280,57344)`。development 将在相同
64 roots、双座位和 common random numbers 上运行：

- raw matrix：g0--g4、frozen-v6 共 6 个随机网络策略，15 个非对角 learned pairs；
- bundle matrix：g0--g4、frozen-v6 共 6 个 search 策略，15 个 learned pairs；
- 每个可用策略另对 Greedy 与 OneStep 做 anchor，但 bot-vs-bot 不参与 learned matrix；
- 每对只提交一个方向，因为 runner 已在每个 root 交换座位；对角线定义为 `.5`，反向
  cell 由零和反对称关系派生，不用相同 policy ID 运行自对局。

development 结果只负责发现候选循环或集中弱点。预注册的 cycle/edge 选择规则随后在
confirmation 的 64 个新 roots 上复核；16/32-root 点估计不能产生正面结论。bootstrap
必须以 root 为重采样单位，保留同一 root 的两个座位；同时报告 overall、两座、terminal
profile、paired interval、P95、RSS、invalid 和 artifact hash。

search-bundle 评测应固定 3 workers。历史同机诊断中，4 workers 的 g2-vs-g0 P95 为
`505.28/510.71 ms`，3 workers 在 paired score 不变时降至
`393.82/391.74 ms`。Rapid v7 的三个 64-root bundle comparisons 总耗时
`3168.904 s`；线性外推 27 个 bundle comparisons 已接近 7.9 小时，所以完整矩阵需要
单独的空闲机器窗口，不能与性能 benchmark 或训练并发。

将 paired score `s_ij` 转成 `A_ij=2*s_ij-1` 并强制 `A_ji=-A_ij` 后，可以用
OpenSpiel Apache-2.0 的 NumPy `regret_matching.py` 求一个近似**受限策略集鞍点**。
当前 `requirements-ai.lock` 没有 `cvxpy`，不能直接走
`psro_v2.meta_strategies.nash_strategy` 所导入的 LP 路径，也不应只为 5--6 阶矩阵扩充
训练依赖。报告 row/column mixture、restricted saddle gap、最差支持策略得分，并在
root bootstrap 中重算 mixture 稳定性；这些量都不能命名为完整 7WD exploitability、
NashConv 或 Nash policy。

### T0 实现与预检状态（2026-08-06）

**项目事实：** T0 规格与实现已经完成，但正式 Development 尚未开始。规格要求 source
必须是包含规格、实现与测试的 clean commit；当前 source 仍是基线 commit
`eee6b9d740a9b68c1ff6a55b215818d3f884046c` 加未提交的 T0 变更，所以预检没有创建正式
输出根，也没有读取 `[57216,57344)` 的任何合法 root。

fresh correctness evidence：

- 宿主执行
  `python3 -m unittest tools.ai.tests.test_population_crossplay tools.ai.tests.test_ppo_evaluation tools.ai.tests.test_neural_search_bundle tools.ai.tests.test_generation`：
  40 tests，测试体 `10.614 s`，wall `10.68 s`，max RSS `27,040 KiB`，PASS；同一命令在
  pinned image 内为 40 tests，测试体 `10.807 s`，wall `10.868 s`，PASS；新增 regression
  覆盖唯一正式输出根、same-tree build、private/exact output tree、失败 shard 留存、sealed
  Development 全量重算、resealed orchestration drift，以及禁止从其他 confirmation reasons
  事后拼出新 cycle；
- `python3 tools/ai/generate.py --check`：wall `0.08 s`，max RSS `25,112 KiB`，PASS；
- pinned image 内 `ctest --test-dir /workspace/build --output-on-failure -R
  '^duel_evaluation_protocol_test$'`：1/1，CTest `0.01 s`、wall `0.091 s`，PASS；宿主直接
  运行同一 protocol binary 也为 exit 0、`0.00 s`；
- rebuilt runner SHA256 为
  `08af6e0006e6d733bf7ea3fe2cbf40d24cf5a24336dcd8231a31c6ab8186097a`，protocol test
  SHA256 为 `70a9ceb0a04ebb2a5d06bca2af3d83366e0e246f1fc1a313df7f380ff821e9a1`，Release/Clang 17
  build 的 CMake cache SHA256 为
  `9f77a54ea872400604361b7c82e08ba5b44d87088d2bf513a4d150b0e0552458`；入口已在断网容器
  中实际完成 same-tree rebuild、protocol execution，并验证 `/.dockerenv`、image-ID env、
  loopback-only interface 与 Torch `1/1` threads；
- 六个 bundle 的 artifact inventory SHA256 为
  `f910bc1ca19baae45dc2b880bfdfd6ccf2d54df851d48d1814a8e9087e41263d`
  （`0.499 s`）；12 个 raw/bundle runner descriptions 的 SHA256 为
  `074d888d1d6436ce65769279a9b1359040fbf4df7212b097843e768cc31210cb`
  （`5.643 s`）；两个域各 3 个非法 boundary probes 的 SHA256 为
  `6d61755b4492499835ef26c6bea70b98920e7e57bae8d6a9d074519556637cb4`
  （`1.611 s`），字段明确为 `fresh_roots_read=false`；三项合计 `7.754 s`。
- 以规格中的固定镜像、断网 mounts 和正式入口实际启动 Development 时，当前 dirty
  worktree 在第一道 clean-source 门即以 exit `1` 拒绝；正式输出根仍不存在。该失败路径
  没有进入 runtime/build/root probe，更没有读取 `[57216,57344)`。

这证明实现、身份与拒绝边界已可执行；它不替代 6912-game Development，也不构成训练
效果或运行时性能证据。

### ARM64 / DGX training runtime 可行性审计（2026-08-06）

**项目事实：** exact image
`sha256:5eaae3d547b5b7fcb2e3bffb47eb51b320ca3f4ea639cec9fead199c3444fa13`
为 `aarch64`、Python `3.12.3`、PyTorch `2.10.0a0+b558c986e8.nv25.11`。以
`--gpus all --network none` 启动时，PyTorch 识别 `NVIDIA GB10`、CUDA available、compute
capability `(12,1)`；现有 build 的 `pyspiel` 能加载 `seven_wonders_duel`，并报告 action
4512、information-state 18134、max game length 512、max chance outcomes 25。

容器内执行
`python3 -m unittest tools.ai.tests.test_ppo_model tools.ai.tests.test_ppo_learner
tools.ai.tests.test_ppo_history_pool tools.ai.tests.test_ppo_rollout`，40 tests，测试体
`35.522 s`、wall `36.899 s`，PASS。这只证明 legacy PPO 代码在 ARM image 上功能兼容；
测试没有启用 GPU，也不是吞吐 benchmark。

旧 `tools/ai/ppo/contract.py` 正确地固定 x86_64、Python 3.11、Torch `2.9.0+cpu` 与
`requirements-ai.lock`。当前 lock SHA256 为
`86c3fbc2e52370b7a7825dc22270f2e2b02bf9408b8b91008e069441ad0b703b`；ARM image 的
`pip freeze --all` SHA256 为
`2c83f4ebd4550c977f89adf3e9dad633ceae8cd8a288b8cd998781a59078808a`，二者不是同一环境，
`lock_matches_environment` 必须保持 false。不能削弱旧 contract 来让新机器“通过”。

另外，当前 `PpoLearner` 与 rollout `TorchPolicy` 都无条件 `.cpu()`，默认 16 Torch
threads；`collect_planned_update()` 以 Python comprehension 顺序跑完整对局。也就是说，
**硬件看得到 GPU，不等于当前 PPO 会使用 GPU**。审计时 `ComfyUI-Remix` 持续占用约一个
CPU 核，机器不满足空闲性能门，因此本文不记录任何 training throughput、scaling 或 RSS
acceptance 数字。

**工程建议：** T1 前单独冻结一个新的 ARM training runtime contract，至少记录 exact
image ID、完整 materialized package inventory 与 hash、Clang/build/pyspiel hash、source
commit、CPU/GPU device policy、determinism contract、batch/rollout topology、空闲机吞吐与
peak RSS。若 T1 要用 GPU，必须显式实现 device-aware learner/batching 并重新证明
CPU/GPU parity；不能只给 Docker 增加 `--gpus all`。恢复真实 x86_64 legacy runtime 仍是
合法 control，但它不能 strict-load T0 的 `DenseResMlp` parent，除非同样新增对应 learner
seam。

## 一手资料与许可证边界

检索截止 2026-08-06。固定源码 revision 是为了让下述实现观察可复核，不表示推荐
直接复制。

| 资料 | 固定版本 | 可复用性结论 |
|---|---|---|
| [Reevaluating Policy Gradient Methods for Imperfect-Information Games](https://arxiv.org/html/2502.08938v4) | arXiv `2502.08938v4`，2026-05-27，ICLR 2026 | 论文 CC BY 4.0。 |
| [IIG-RL-Benchmark](https://github.com/nathanlct/IIG-RL-Benchmark/tree/591d35dadf243df846534c9df9f77759f7441814) | `591d35dadf243df846534c9df9f77759f7441814` | 根目录没有 LICENSE/COPYING，`setup.py` 也无 license metadata。PPO、PPG、MMD 单文件带 Apache-2.0 header，但不能据此把整个仓库、配置和 glue code 统称 Apache-2.0；本项目应按论文/配置重写，并只在复制明确有 header 的文件片段时履行其条款。 |
| [exp-a-spiel](https://github.com/gabrfarina/exp-a-spiel/tree/9412882c24e521fad7cbd96fdd68311d9bf6f203) | `9412882c24e521fad7cbd96fdd68311d9bf6f203` | MIT；但实现专门面向 benchmark 游戏，不是任意 OpenSpiel game 的 drop-in evaluator。 |
| [GAE Falls Short in Imperfect-Information Self-Play Reinforcement Learning](https://arxiv.org/html/2605.19235v1) | arXiv `2605.19235v1`，2026-05-19 | 论文 CC BY 4.0。截至截止日，论文、arXiv metadata 和作者一手链接均未给出实现仓库；没有可报告的软件许可证。 |
| [MMD paper](https://arxiv.org/abs/2206.05825) | arXiv `2206.05825v4`，ICLR 2023 | arXiv non-exclusive distribution license，不是软件许可。 |
| [mmd-dilated](https://github.com/ryan-dorazio/mmd-dilated/tree/1143ab9a1c59fb790588cdd0be24a849bfc4db1e) | `1143ab9a1c59fb790588cdd0be24a849bfc4db1e` | MIT；sequence-form / dilated-entropy 表格实现。 |
| [ssokota/mmd](https://github.com/ssokota/mmd/tree/0505c94ed30eaee5d239cdb7e07642dc63facefa) | `0505c94ed30eaee5d239cdb7e07642dc63facefa` | MIT；主要是 tabular NFG/EFG/QRE 实验。 |
| [OpenSpiel MMD](https://github.com/google-deepmind/open_spiel/blob/112b77704631fc2ce7ad8e4581f6ca09798ce15a/open_spiel/python/algorithms/mmd_dilated.py) | OpenSpiel `112b77704631fc2ce7ad8e4581f6ca09798ce15a` | Apache-2.0；可合法复用，但算法和内存形态只适合小型显式 game tree。 |

VRPO 的“没有公开实现”应理解为本次一手来源检索未找到，不能证明不存在私有仓库或
未来发布。论文仍缺少 optimizer parameter grouping、初始化、精确 RMSNorm 放置、
replay 抽样/target detach、变长轨迹 padding 与分布式汇总等可执行细节。

## ICLR 2026 benchmark：实际训练配方

### 实验设计与能支持的结论

**来源事实：** 论文核心设计是 5 games × 7 algorithms × 50 hyperparameter
configurations × 3 seeds = 5250 个 tuning runs。每个 game/algorithm 取最终平均
exploitability 最低的 5 个配置，用 10 个新 seeds 各重跑一次，形成 1750 个 final
runs；每次 10M environment steps。论文报告合计 7000 runs、350 configurations 和
超过 345,000 CPU hours。

每个被调的正实数默认值乘 `2^N`，其中
`N ~ Uniform({-3,-2,-1,0,1,2,3})`；上界为 1 的参数使用幂变换，整数再取整。
所有算法统一 Adam 与 3 个 512-unit fully-connected hidden layers。

在这五个游戏和 10M-step 预算内，NFSP、PSRO、ESCHER、R-NaD 没有胜过 MMD、PPO、
PPG。论文的 entropy 分析显示最优配置经常落在 `.05--.2`，高于常见 PPO
`.0--.01`。这支持“认真调 generic PG”，但**不支持**“PPO 在任意大型 IIG 都优于
CFR/PSRO”，也不支持把某个单游戏最优超参数原样移植到 7WD。

### 默认 PPO、MMD、PPG

配置来源分别是
[ppo.yaml](https://github.com/nathanlct/IIG-RL-Benchmark/blob/591d35dadf243df846534c9df9f77759f7441814/configs/algorithm/ppo.yaml)、
[mmd.yaml](https://github.com/nathanlct/IIG-RL-Benchmark/blob/591d35dadf243df846534c9df9f77759f7441814/configs/algorithm/mmd.yaml) 和
[ppg.yaml](https://github.com/nathanlct/IIG-RL-Benchmark/blob/591d35dadf243df846534c9df9f77759f7441814/configs/algorithm/ppg.yaml)。

| 项目 | PPO default | MMD default | PPG 增量 default |
|---|---:|---:|---:|
| learning rate | `2.5e-4` | inherited | inherited |
| parallel envs / steps | `8 / 128` = 1024 transitions | inherited | inherited |
| gamma / GAE lambda | `.99 / .95` | inherited | inherited |
| minibatches / update epochs | `4 / 4` | inherited | inherited |
| PPO clip | `.1` | inherited | inherited |
| entropy / value coefficient | `.05 / .5` | inherited | inherited |
| max grad norm | `.5` | inherited | inherited |
| LR anneal / GAE / normalized advantage / clipped value | all enabled | inherited | inherited |
| target KL | disabled | inherited | inherited |
| reverse-KL coefficient | -- | `.05` | -- |
| policy phases before auxiliary | -- | -- | `n_iteration=32` |
| auxiliary epochs / clone beta | -- | -- | `6 / 1` |
| auxiliary rollout minibatch / grad accumulation | -- | -- | `4 / 1` |
| declared `e_policy / v_value` | -- | -- | `1 / 1` |

PPO 与 MMD 使用独立 actor/critic；两者都是
`input -> 512 Tanh -> 512 Tanh -> 512 Tanh -> output`，orthogonal init，actor
输出头 std `.01`，critic 输出头 std `1`，非法 logit 为 `-1e9`。一套 actor 网络被
两个座位共用；代码将 player 1 的 actor advantage 乘 `-1`，critic 则按 player-0
reward stream 训练。

若把这套 dense 网络原样接到 7WD：actor 为 12,125,088 参数，critic 为
9,810,945，合计 21,936,033；仅两个 `18134 x 512` 输入权重矩阵就有
18,569,216 个权重。它约为 legacy shared 2x256 模型 5,868,193 参数的 3.74 倍，故
“统一 3x512”应被当成 architecture arm，而不是 loss-only 对照的一部分。

### benchmark 的 MMD-style loss

**来源事实：** 该仓库实现不是把 OpenSpiel sequence-form MMD 直接神经化，而是在
PPO loss 上加入 reference/old policy 的 reverse KL：

\[
r(a)=\frac{\pi_{new}(a\mid I)}{\pi_{old}(a\mid I)},\qquad
\widehat{KL}(\pi_{new}\Vert\pi_{old})
=\mathbb E_{a\sim\pi_{old}}[r\log r-(r-1)]
\]

\[
L=L_{PPO}-c_H H(\pi_{new})+c_V L_V+c_{KL}\widehat{KL}.
\]

代码见
[mmd.py](https://github.com/nathanlct/IIG-RL-Benchmark/blob/591d35dadf243df846534c9df9f77759f7441814/algorithms/mmd/mmd.py#L400-L481)。
代码计算了 `sqrt(total_steps/(steps_so_far+1000))`，但没有乘到 entropy 或 KL
term；实际为常数系数，和 v4 论文 Appendix G.7 的描述一致。

这应命名为 **benchmark MMD-style PPO + reverse-KL**。原 MMD 更新同时包含对 magnet
`rho` 的 `-alpha KL(pi,rho)` 和对上一步策略的
`-(1/eta) KL(pi,pi_t)`；两者在表格几何中的收敛论证不能自动转移到这个 clipped、
sampled、neural PPO loss。

### PPG 的真实 auxiliary phase 与成本

PPG 的 policy base 是 3x512 Tanh，接 actor head 与 auxiliary value head；另有一套
独立 3x512 critic。auxiliary phase 先冻结当前 policy 为 `old_pi`，再优化：

\[
L_{aux}=\tfrac12(V_{aux}-R)^2
+\beta_{clone}KL(\pi_{old}\Vert\pi_{new})
+\tfrac12(V_{critic}-R)^2.
\]

实现见
[ppg.py](https://github.com/nathanlct/IIG-RL-Benchmark/blob/591d35dadf243df846534c9df9f77759f7441814/algorithms/ppg/ppg.py#L525-L607)。
当前固定 commit 中，`e_policy` 与 `v_value` 只被保存，训练循环没有读取；policy
phase 实际使用 inherited `update_epochs`。所以下表 YAML 中这两个字段是记录事实，
不是当前代码下有效的控制旋钮。

默认 auxiliary window 是 `32 × 8 × 128 = 32768` states。对 7WD，单是 float32
observation 约 2.377 GB，bool 4512-action mask 约 148 MB，float32 frozen logits
约 591 MB，三项合计约 3.116 GB（2.90 GiB），还未计 returns、网络、optimizer、
梯度和临时副本。源码注释提到 observation 可改 uint8，但默认仍分配 float32。因此
PPG 不是低成本的下一实验。

### 每游戏最佳 final-exploitability 配置

所有下表配置仍固定 `envs=8, gamma=.99, lambda=.95`，启用 LR anneal、GAE、
advantage normalization、clipped value，并关闭 target KL。游戏缩写：ADH3、APTTT、
DH3、PTTT、LD2D5F。

PPO：

| Game | LR | steps | minibatches | epochs | clip | entropy | value coef | grad norm |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| ADH3 | `2.5e-4` | 256 | 8 | 4 | `.025` | `.05` | `.0625` | `2` |
| APTTT | `2.5e-4` | 512 | 1 | 4 | `.8` | `.2` | `.5` | `1` |
| DH3 | `.002` | 512 | 4 | 8 | `.025` | `.05` | `1` | `2` |
| PTTT | `2.5e-4` | 128 | 4 | 4 | `.1` | `.05` | `.5` | `.5` |
| LD2D5F | `6.25e-5` | 256 | 1 | 8 | `.025` | `.1` | `.0625` | `.5` |

MMD：

| Game | LR | steps | minibatches | epochs | clip | entropy | reverse KL | value coef | grad norm |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| ADH3 | `6.25e-5` | 32 | 32 | 2 | `.8` | `.05` | `.1` | `.0625` | `.5` |
| APTTT | `2.5e-4` | 16 | 1 | 4 | `.8` | `.2` | `.2` | `1` | `.25` |
| DH3 | `6.25e-5` | 128 | 4 | 1 | `.1` | `.2` | `.025` | `2` | `2` |
| PTTT | `2.5e-4` | 128 | 4 | 4 | `.1` | `.05` | `.05` | `.5` | `.5` |
| LD2D5F | `6.25e-5` | 256 | 1 | 8 | `.025` | `.1` | `.025` | `.0625` | `.5` |

PPG：

| Game | LR | steps / minibatches / epochs | clip / entropy / value / grad | `n_iter / e_aux / aux_rollouts / beta / accum` | declared `e_policy / v_value` |
|---|---:|---|---|---|---|
| ADH3 | `5e-4` | `256 / 2 / 2` | `.0125 / .1 / 1 / .25` | `4 / 12 / 4 / .125 / 1` | `1 / 2` |
| APTTT | `6.25e-5` | `16 / 32 / 1` | `.2 / .05 / 2 / .5` | `64 / 6 / 2 / .5 / 1` | `1 / 2` |
| DH3 | `1.25e-4` | `512 / 1 / 1` | `.4 / .1 / .25 / .25` | `64 / 1 / 8 / 4 / 2` | `1 / 1` |
| PTTT | `6.25e-5` | `64 / 1 / 32` | `.2 / .1 / .5 / 2` | `128 / 1 / 1 / 8 / 8` | `1 / 2` |
| LD2D5F | `3.125e-5` | `16 / 16 / 1` | `.8 / .05 / .25 / 2` | `8 / 48 / 16 / 2 / 1` | `2 / 2` |

这些结果最重要的信息恰恰是**没有一个稳定的万能配置**：clip 从 `.0125` 到 `.8`，
steps 从 16 到 512，PPG auxiliary 参数跨越更大。对 7WD 应将 `.05--.2` entropy、
`.025--.2` reverse KL 等看作搜索范围的来源，而不是默认答案。

### 训练与评测代码的复现缺口

- 论文 exact evaluation 会枚举所有 information sets，以 temperature `1` 将网络 logits
  变成 tabular strategy，再用 traverser 计算 exploitability；也报告 head-to-head matrix。
- `exp-a-spiel` 是 MIT，但专门实现论文的五个游戏，不能直接加载完整 7WD。
- 当前 `IIG-RL-Benchmark` commit 的 `main.py` game table 和
  `eas_exploitability.py` 只接四个棋盘游戏；仓库虽保留 LD2D5F best YAML，当前公开入口
  不能 turnkey 重跑论文五游戏全套。
- 7WD 无法枚举完整 information-state graph；因此不能把 fixed-root head-to-head 的
  “胜过几名历史对手”写成 exact exploitability。

## VRPO / Q-boosting：论文给出的精确算法

### 游戏与 estimator

**来源事实：** VRPO 将所有随机转移显式化为固定策略的 `Nature` player；每个
non-terminal state 由某一玩家或 Nature 选择动作，之后转移确定。对每个真实玩家
`i`，centralized critic 定义在 full state 和当前动作上：

\[
V_i^\pi(s)=\sum_{a\in A(s)}\pi(a\mid s)Q_i(s,a),
\]

\[
\delta^+_{i,t}=r_i(s_t,a_t)+\gamma V_i^\pi(s_{t+1})-Q_i(s_t,a_t),
\]

\[
\hat A^{boost}_{i,t}=Q_i(s_t,a_t)-V_i^\pi(s_t)
+\sum_{u\ge t}(\lambda\gamma)^{u-t}\delta^+_{i,u},
\]

\[
Q_i^{target}(s_t,a_t)=Q_i(s_t,a_t)
+\sum_{u\ge t}(\lambda\gamma)^{u-t}\delta^+_{i,u}.
\]

论文证明：on-policy 且 `lambda=1` 时，任意固定 Q critic 都给出无偏的 score-function
policy-gradient term；对 `lambda in (0,1]`，若未来动作的真实 Q 值存在方差，足够准确
的 Q critic 比 exact-V GAE 有更低的条件 advantage MSE。实验使用 `lambda=.95`；这
是 bias/variance 取舍，不再享有 `lambda=1` 那条无偏陈述的全部条件。

一个关键细节是 trace 穿过 opponent 和 Nature states，`pi(.|s)` 在 opponent state
是 opponent policy，在 Nature state 是固定 chance distribution。不能假设玩家严格
交替，也不能仅在“我方决策索引”上递推。

### actor、critic 与数据使用

Actor 仍用 PPO clipped surrogate，只把 advantage 换成 stop-gradient
`A_boost`，并最小化：

\[
L_i^{actor}=L_i^{clipped\ PPO}
+\alpha\sum_{t:i(s_t)=i}KL(\pi_i(\cdot\mid o_t)\Vert Uniform).
\]

Critic 最小化：

\[
L_i^{critic}=\sum_t\tfrac12
\left(Q_i(s_t,a_t)-Q_i^{target}(s_t,a_t)\right)^2.
\]

每次 iteration 先冻结 reference actor，再收集 `B` 条**完整、新鲜、on-policy
trajectories**。Actor 只用本轮 rollout；每个 actor minibatch 都用当前 actor 概率重新
计算 `V_i^pi` 等 policy-expectation terms，Q 值保持固定，最后 detach advantage。
只有 critic 可以读 cyclic replay。默认 replay capacity 是 `64B`，但 replay ratio
`1,4,16,64` 的 ablation 中，`1x`（只用当前 rollout）表现可比，故 replay 不是论文
增益成立的必要条件。

**工程推断：** 在 7WD，Uniform 必须明确定义为当前 `A_legal(s)` 上的均匀分布。
当前代码已经计算 legal-only entropy，并且对每个样本：

\[
KL(\pi\Vert U_{legal})=\log |A_{legal}|-H(\pi).
\]

`log |A_legal|` 对 actor 参数是常数，所以 VRPO 的 uniform-KL gradient 与同系数
legal entropy bonus 完全等价。T1 无需先发明新 regularizer primitive；真正的新东西是
regularization 的量级/调度、Q-boosting 和 centralized Q critic。由于 legal-set size
跨状态变化，报告应同时给 raw entropy 与 `H/log|A_legal|`，避免把动作更多的状态误判
为“探索更好”。

### 网络

**来源事实：** VRPO 对所有游戏使用同一类网络：

1. 每 timestep 的 observation-delta tokens 嵌入 128 维、求和并加 player ID；
2. 历史进入 4-layer、4-head、FF expansion ratio 2 的 LLaMA-style causal decoder；
3. decoder 输出与当前 binary channels 拼接，进入带 RMSNorm 的 3-layer、width-256
   state MLP；
4. 每个 candidate action 的 256-d tokens 求和，进入 2-layer action MLP；
5. state/action feature 逐元素乘并汇总/线性投影得到 action logit；
6. critic 为各玩家使用参数独立的 history/state encoder，拼接后由 width-256 的
   2-layer residual MLP mixer 融合，再用同类 action interaction 输出每玩家每候选动作 Q。

论文环境经 action decomposition 后的单步 maximum candidates 是 APTTT 9、ADH3 9、
LiDi 11、Dou Dizhu 35、HUNL200 16。7WD 实测 maximum 90 仍足以精确枚举 expectation；
现在不应把一个合法 move 分解为多 timestep，因为那会改变 horizon、信息结构与 game
semantics。先做 legal gather/scatter 即可。

### optimizer、batch 与 schedule

| 项目 | 论文值 |
|---|---:|
| optimizer | Muon；Nesterov momentum `.95` |
| base LR | `4e-4` |
| projection weight decay | `.01` |
| actor / critic epochs | `4 / 4` |
| minibatches | `4` |
| base PPO clip | `.02` |
| base regularization | `.1` |
| gamma / lambda | `1 / .95` |
| default critic replay capacity | `64B` complete trajectories |

第 `T` 个 iteration：

\[
\eta_{actor}=4\cdot10^{-4}\min(1,T_\eta/T),\quad
\eta_{critic}=4\cdot10^{-4}\min(1,T_\eta/T)^{1/2},
\]

\[
\epsilon=.02\min(1,T_\eta/T),\quad
\alpha=.1\min(1,T_\alpha/T)^{1/2}.
\]

| 游戏 | iterations | `T_eta` | `T_alpha` | `B` complete trajectories |
|---|---:|---:|---:|---:|
| APTTT / ADH3 / LiDi | 2,000 | 500 | 500 | 2,048 |
| Dou Dizhu | 40,000 | 5,000 | 500 | 2,048 |
| HUNL200 | 40,000 | 5,000 | 500 | 8,192 |

Dou Dizhu 与 HUNL 另以 beta `.999` 的 policy EMA 评测；EMA 不参与 rollout。exact-game
evaluation 用 temperature `1`；大游戏分别用 `0` 和 `.1`。论文明确指出改 temperature
会造成 distribution shift，因此 7WD 应以 stochastic temperature-1 policy 为主报告，
任何 deterministic/search 包装结果另列。

三个 exact games 的 ablation 中，base alpha `.1` 在
`{.02,.05,.1,.2}` 内均最好，base clip `.02` 在 `{.02,.05,.1,.2}` 内均最好；critic
epochs 在 `{1,2,4,8}` 中越多越稳定，主实验取 4。它们适合做 7WD sweep center，
不构成跨游戏最优保证。

## MMD 与 OpenSpiel：哪些代码真的可复用

### 原 MMD 论文与 neural 实验

**来源事实：** `2206.05825v4` 的深度实验基于 RLlib PPO，把 adaptive forward KL
换成 reverse KL，并使用：

\[
\eta_t=.05\sqrt{10{,}000{,}000/t},\qquad
\alpha_t=.05\sqrt{10{,}000{,}000/t},
\]

其余沿用 RLlib defaults；通过 OpenSpiel RLlib wrapper 自博弈但改用 information
state。checkpoint 在 1M/10M timesteps，5 seeds；approximate exploitability 用
OpenSpiel DQN best response 训练 10M steps并评测 2,000 games。

两个作者 MMD 仓库目前没有这套 RLlib deep training tree。`mmd-dilated` 和
`ssokota/mmd` 都是合法可用的 MIT tabular/sequence-form 参考，但不是 neural PPO
trainer。因 IIG benchmark 根目录许可证不完整，7WD 的 neural MMD 应根据公式独立实现，
而不是整体 vendor 其仓库。

### OpenSpiel 官方 `mmd_dilated.py`

**来源事实：** 官方实现断言 2-player、zero-sum、sequential，chance 必须 deterministic
或 explicit stochastic，正好覆盖 7WD 的类型标签。它提供 current/average policy、
regularized saddle gap 和单元测试；`alpha>0` 的 last iterate 指向 regularized QRE，
`alpha=0` 时只有合适 stepsize 下 average policy 趋近 Nash。`alpha=0` 时默认 stepsize
也会变成 0 并报警，必须显式 schedule。OpenSpiel 文档将其标为 `~`（lightly tested）。

但初始化会递归遍历完整 game tree，并由 `sequence_form_utils.construct_vars(game)`
显式构造 sequence-form payoff matrix；内部存在形如
`zeros((nplayers, sequence_count_p0, sequence_count_p1))` 的 dense 分配。完整 7WD 的
game tree 不可能承受这一内存/遍历。因此：

- **可复用：** 既有 information-closed microgames、tiny deterministic/chance fixture
  的 oracle；验证 loss direction、average/current policy 与小局 exploitability；
- **不可复用：** 完整 7WD 主训练器或完整 exploitability evaluator；
- **不要混淆：** OpenSpiel dilated MMD、原论文 deep RLlib approximation、ICLR
  benchmark 的 PPO+constant reverse-KL 是三个不同层级的实现。

## 面向 7WD 的具体设计

### T1：最小 regularized PPO / MMD-style

保持 terminal-MC 目标、rollout 计划和工作量不动，但先建立前述显式 `DenseResMlp` PPO
seam；实验维度只新增可开关 loss 和所需行为分布：

1. `Decision` 保存排序后的 `legal_actions` 以及相同顺序的 `old_legal_log_probs`；不必
   存 4512 个 dense float。最多 90 个候选，float32 仅约 360 bytes/decision。
2. learner 依据该 ragged list gather 当前 logits，并在完全相同 legal support 上算精确
   `KL(pi_new || pi_ref)`；禁止只用 sampled-action ratio 近似 full-distribution KL。
3. current PPO `.01` entropy 是 control。第一轮建议预注册以下小矩阵，而不是直接跑
   论文全量 50-config random search：

| arm | entropy | reverse-KL | 目的 |
|---|---:|---:|---|
| control | `.01` | `0` | 当前行为复现 |
| H05 | `.05` | `0` | 单独测试高 entropy |
| H10 | `.1` | `0` | 单独测试更强 entropy |
| M025 | `.05` | `.025` | benchmark low-KL center |
| M050 | `.05` | `.05` | benchmark default |
| M100 | `.1` | `.1` | 强 regularization corner |

4. 每 arm 至少 3 个固定 seed；相同 complete trajectories 和 wall-clock ceiling；模型、
   initialization、history mixture、epochs 不随 arm 改变。
5. 每 update 记录 raw/normalized entropy、exact forward/reverse KL、clip fraction、
   sampled-action ratio quantiles、value MSE/calibration、gradient norm、legal count 分桶，
   并做 checkpoint cross-play。选择不能只看对 frozen-v6 或 OneStep 单一对手。

此阶段保持 `gamma=1` 与 terminal return。ICLR benchmark 的 `.99` 是其短游戏固定值；
改成 `.99` 会同时改变 7WD 的训练目标，破坏 loss-only 归因。

### T2：动作 scorer 的兼容实现

建议接口仍为：

```text
(information_state[18134], legal_mask[4512])
    -> masked_logits[4512], actor_value
```

内部路径改为：

```text
legal action ids
    -> gather versioned descriptors
    -> action-conditioned residual score for <= 90 candidates
    -> scatter onto T0-selected parent base logits
    -> existing legal mask / 4512-output bundle seam
```

必须有以下 contract tests：

- zero residual 与 T0 parent logits/probabilities、action、TorchScript 输出 parity；
- descriptor SHA、registry version、payment actions 与 42 families 全覆盖；
- legal gather/scatter 与 dense 4512 scoring 在小 batch 一致；
- 同一 information state/legal set 的 compatible hidden worlds 产生相同 actor logits；
- 非法动作概率严格为 0；schema/hash 变化 fail closed；
- 不把 centralized critic 参数或 full-state tensor打进 exported actor bundle。

### T3：centralized Q critic 与 full-state observer

当前 `InformationStateTensor(player)` 仍是 player-filtered view。把两个玩家 observation
简单拼接也可能遗漏双方都不知道、但 referee 知道的未来 hidden material；这不是
论文定义的 full state。

建议新增 training-only、versioned C++ observer，从 `DuelStateData` 生成 canonical
full-state tensor，manifest 至少记录：

- tensor schema/version/hash、shape、dtype 和 preprocessing；
- action registry、chance-scope registry、material schema 与 state-format version；
- player-relative 与 absolute-seat 字段定义；
- hidden fields 全覆盖测试及 serialization round-trip parity。

原型可以从 serialized state 解析以验证表示，但高吞吐正式路线不应在 Python 每步解析
JSON。Actor API 不接受该 tensor；review/test 要证明 full state 只流入 critic。

不能用“把两份 18134 维信息状态逐步落盘”代替紧凑 full-state 设计。现有 g4 shard 的
256 个完整游戏共有 31,497 个决策，单份 `information_state.i16` 已是
`1,142,333,196` bytes；按论文的 2,048 trajectories 线性放大约 9.14 GB，再保存另一
玩家视图会超过 18 GB，尚未计算 legal/Q tensor、JSON、optimizer 或 replay。优先方案是
存储初始身份、完整 ordinal+semantic transcript 与 hash，在 learner 中顺序 replay 一次
生成 training-only full-state tensor；若正式保存逐步 tensor，则必须先给出 compact
schema、二进制 ragged layout 与 256-game 实测体积/吞吐，不能照搬论文 batch 后才发现
I/O 不可承受。

Q critic 最小形态可复用 structured action descriptors：

```text
full-state encoder -> centralized context
legal action descriptor encoder -> action features
context x action interaction -> Q0(s,a), Q1(s,a)
```

先显式输出 `Q0/Q1`，再用 zero-sum parity test 检查 `Q0 approx -Q1`；不要在实现尚未
验证前强行只输出一个标量并到处人工翻符号。

### T3b：完整 transition record

当前 `Decision` 只记录被训练 actor 的 player decision，chance transcript 只有 slot ID。
VRPO 至少需要一个新的 trajectory step：

```text
full_state_t
active_entity_t            # player 0 / player 1 / Nature
acting_information_state_t # player states only; Nature is absent
legal_action_ids_t
behavior_probabilities_t   # player policy or exact chance distribution
action_t
reward_vector_t
full_state_t_plus_1 / terminal
semantic_chance_descriptor # scope, invocation, material id
```

7WD chance action ID 是 context-local 的 `0..N-1`，而
`chance:scope:invocation:material_id` 才有跨状态语义。训练记录应保存 semantic descriptor
或等价 versioned encoding，并证明它与 `ChanceOutcomes()` 概率一一对应。可以选择：

- 显式为 Nature state/action 预测 Q，并按 chance probability 求 expectation；或
- 将 chance transitions 数学上 collapse 到相邻 player state。

第一种最贴论文、也最容易逐式审计。若选择 collapse，必须先给出 trace 等价推导和含
连续 chance nodes 的回归测试，不能静默跳过。

### T4：Q-boosting 实现门

先在微型 fixture 上通过以下测试，再运行完整游戏：

1. terminal transition：`V(terminal)=0`，Q target 与手算一致；
2. 两步 deterministic game：`lambda in {0,.95,1}` 均与手算递推一致；
3. chance game：Nature expectation 使用精确 outcome probabilities；
4. consecutive same-player turns：不做错误的交替符号翻转；
5. opponent turn：为固定玩家 `i` 的 return stream 连续计算 `Q_i`；
6. exact-Q fixture：pathwise Expected-SARSA residual 为 0；
7. `lambda=1`：用枚举小树核对 policy-gradient expectation；
8. actor minibatch：current actor probability 重算 expectation、critic frozen、advantage
   stop-gradient；
9. compatible hidden worlds：actor invariance，critic tensor 允许不同；
10. illegal action、NaN、schema mismatch、resume/replay corruption 全部 fail closed。

最小完整游戏配置建议为：

- 共享 decentralized actor；不因论文写 `pi_i` 就复制两套座位网络；
- `gamma=1, lambda=.95`；另设 `.1` 预算的 `lambda=1` diagnostic，而非默认；
- 256 complete trajectories/update 起步，与现有吞吐和 budget 可比较；
- actor/critic 各 4 epochs、4 minibatches；critic replay 先 1x；
- clip sweep `{.02,.05}`，alpha/entropy sweep `{.05,.1}`；
- optimizer 先做 Adam-control 与 Muon-arm。VRPO 论文没有公开 optimizer grouping 代码，
  不能把无法复核的 Muon 细节与 Q-boosting 一次性绑死；
- 所有比较同时按 complete trajectories 与 wall clock 对齐，并报告 critic inference 的
  额外成本。

## 评测设计与停止条件

完整 7WD 没有可承受的 exact exploitability。建议证据分层：

1. **算法正确性：** tiny closed games 用 OpenSpiel MMD/tabular oracle 与枚举；
2. **训练诊断：** advantage variance、Q calibration、Expected-SARSA residual、entropy、
   reverse KL、clip fraction；
3. **策略稳健性：** 双座位 frozen checkpoint cross-play payoff matrix、固定 bots、
   reserved development roots；
4. **近似 exploiter：** 只在协议固定、训练预算与 seed 固定时作为 approximate-BR 指标，
   名称中明确 `approximate`；
5. **产品路径：** raw actor、bundle actor、search wrapper 分开报告，temperature-1 actor
   是算法主指标，低 temperature 或 search 是独立部署指标。

T1 的 GO 至少需要：三 seed 方向一致；相同预算下不劣于 control；两座位与多历史对手
没有集中退化；entropy/KL 未饱和；value calibration 不恶化；raw 与 bundle parity
证据完整。T4 还需要：全部 trace contract tests、full-state no-leak test、Q calibration
和相对 T1 的 advantage variance 改善。单一 16/32-root 胜率或一个训练 loss 下降均不足以
判 GO。

如果 regularized PPO 已消除大部分不稳定且 VRPO critic 不校准，应停在 T1/T2；不要因
论文新而继续烧 T4。若 T1 稳定但 plateau、Q critic 校准且 `A_boost` 方差显著下降，再
扩到论文的 2048 trajectories、replay `{1,4,16,64}` 或 schedule ablation。

## 直接来源

- Max Rudolph et al., [Reevaluating Policy Gradient Methods for Imperfect-Information Games, v4](https://arxiv.org/html/2502.08938v4).
- Nathan Lichtlé et al., [IIG-RL-Benchmark at inspected commit](https://github.com/nathanlct/IIG-RL-Benchmark/tree/591d35dadf243df846534c9df9f77759f7441814).
- Gabriele Farina, [exp-a-spiel at inspected commit](https://github.com/gabrfarina/exp-a-spiel/tree/9412882c24e521fad7cbd96fdd68311d9bf6f203).
- Zhiyuan Fan and Gabriele Farina, [GAE Falls Short in Imperfect-Information Self-Play Reinforcement Learning, v1](https://arxiv.org/html/2605.19235v1).
- Samuel Sokota et al., [A Unified Approach to Reinforcement Learning, Quantal Response Equilibria, and Two-Player Zero-Sum Games, v4](https://arxiv.org/abs/2206.05825).
- Ryan D'Orazio, [mmd-dilated](https://github.com/ryan-dorazio/mmd-dilated/tree/1143ab9a1c59fb790588cdd0be24a849bfc4db1e).
- Samuel Sokota, [behavioral/tabular MMD](https://github.com/ssokota/mmd/tree/0505c94ed30eaee5d239cdb7e07642dc63facefa).
- Google DeepMind, [OpenSpiel `mmd_dilated.py`](https://github.com/google-deepmind/open_spiel/blob/112b77704631fc2ce7ad8e4581f6ca09798ce15a/open_spiel/python/algorithms/mmd_dilated.py) and [sequence-form utilities](https://github.com/google-deepmind/open_spiel/blob/112b77704631fc2ce7ad8e4581f6ca09798ce15a/open_spiel/python/algorithms/sequence_form_utils.py).
