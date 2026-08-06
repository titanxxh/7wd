# T0：历史策略 population cross-play 诊断

状态：**FROZEN / IMPLEMENTED / FORMAL EXECUTION PENDING**。

本票在不训练、不读取 Selection/Validation/Test 的前提下，对仍可恢复的 Rapid g0--g4
与 frozen-v6 建立两张完整交叉 payoff matrix：一张衡量以温度 `1` 从 raw network masked
logits 采样的随机策略，另一张衡量同一网络绑定 `release-search-v1` 后的 deterministic
bundle policy。结果只用于决定
下一张 regularized PG 训练票的起点与 opponent sampling 假设，不构成完整游戏
exploitability、Nash 策略、候选晋级或发布证据。

## 背景与要回答的问题

Rapid v6 在 32-root confirmation 上对 g0 达到 `60.9375%`，但 v7 的独立 64-root
replication 只有 `52.34375%`。v17 证明 structured residual 可学习但未过保持门，v41
又关闭了继续前移 late-OneStep terminal teacher 的路线。当前仍缺三项直接证据：

1. g0--g4、frozen-v6 是否存在稳定的非传递循环；
2. frozen-v6 是否忘记了某个历史 generation，或只是对单一 g0 的小样本波动；
3. `release-search-v1` 是否改变 raw network 之间的相对排序。

没有这些证据，不得把历史池改成 PSRO/PFSP/league，也不得凭单一 parent 对局决定下一
训练起点。

## 冻结策略身份

正式 g0 是 Rapid v2/v6/v7 使用的 schema-v2 warm-start，不是废弃的
`rapid-da-is-exit-v1/bootstrap-policy-v1` schema-v1 prototype。

raw policy ID 固定为 model SHA256 前 16 个十六进制字符按无符号 64 位大端解析；bundle
ID 继续使用 manifest 中由 bundle SHA256 导出的身份。两类 ID 不得混用。

六个 `dense-resmlp-v1` 模型的第一项输出合同是
`masked_policy_logits_actor_value`，不是概率。raw cell 必须以显式
`--candidate-logits`/`--opponent-logits` 类型加载原始 `policy.ts`：runner 要求每个非法动作
logit 精确等于架构常量 `-1e9`、每个 logit 与 value 都 finite，然后只对合法动作执行稳定的
temperature-1 softmax，并使用既有 policy RNG 采样。该解释不生成或修改模型文件，不改变
model hash/raw ID，也不允许把 PPO 的 `torchscript_stochastic` 概率输出静默改成 logits。

| 名称 | bundle 路径（相对仓库） | bundle SHA256 / ID | model SHA256 / raw ID |
|---|---|---|---|
| g0 | `artifacts/ai-training/rapid-da-is-exit-v2/seed-20260803-v3/warm-start/bundle` | `41be5a08402cdf405d767783c6a3d121e88610ecbbfa5d937db8c601f0d0a776` / `4737322849523261248` | `0492c241db22e627d8c1a8026483d6b2726fc38bf293b66db09033b48d3fda6c` / `329539310856627751` |
| g1 | `artifacts/ai-training/rapid-da-is-exit-v2/seed-20260803-v3/generations/generation-000001/bundle` | `d0f721e015987b391f15ada23ad92e680e94ce073c5c07b81c26ca84d2156426` / `15057541125455248185` | `102901a76a6fcf8a9c7e937e668cfbeb02c49d06d05aee8399f1e12f8ce37e3f` / `1164463797208862602` |
| g2 | `artifacts/ai-training/rapid-da-is-exit-v2/seed-20260803-v3/generations/generation-000002/bundle` | `e0067320f9bd0426206d2858455861f3989d38fb2a8cea2d4b5f48c655ddf908` / `16142716499822183462` | `3cc339d91ef7d49373e6838fd2b99d22c5d351237a9c75c26ff972229ace499d` / `4378406867424498835` |
| g3 | `artifacts/ai-training/rapid-da-is-exit-v2/seed-20260803-v3/generations/generation-000003/bundle` | `04ac26c21e88416a835d18d8c4245a160631b426581f8f1d1cd11090d4e360aa` / `336686687323701610` | `8c5f5d341b7cd136eae54a0f5325a7120f25c3a0586bb9332c604005f40c3a51` / `10114905766478270774` |
| g4 | `artifacts/ai-training/rapid-da-is-exit-v2/seed-20260803-v3/generations/generation-000004/bundle` | `a8a214fd72e1b584c4777daf9f237db74c00109f8f5234707e2226bd95e88454` / `12151297823385695620` | `2de82ff71c2931fde5c5e6ed0b52d38aa6fae59b503d3813e0091da4d2cc1fea` / `3307946664679518717` |
| frozen-v6 | `artifacts/ai-training/rapid-v6-multigeneration-recovery/seed-20260803-v1/training/bundle` | `a5432019bfae41c11b3376f84aba35624bbd08f5e4161432443278608ee95b31` / `11908397134659862977` | `9c2740f4fba26b1f2e74eb4184b6eac3cf5cb0ccbe8627e6c36365a3ed493071` / `11252033614946396959` |

所有 manifest、policy bytes、derived ID 与 runner `--describe-policies` 必须在运行前和运行后
各验证一次。任何变化为 `INVALID`。

## 全新 root 域与矩阵

Python/C++ protocol 同时登记：

```text
learner-population-crossplay-v1-development  = [57216,57280)
learner-population-crossplay-v1-confirmation = [57280,57344)
```

Development 使用全部 64 roots；每个 root 交换座位，共 128 局。两张矩阵使用相同 roots
和座位以形成 common-random-number 诊断，但 raw 与 bundle 的策略语义、policy ID、报告和
矩阵不得合并。

固定 learned policy 顺序为 `g0,g1,g2,g3,g4,frozen-v6`。每张矩阵运行：

- 上三角 15 个 learned-vs-learned pair；
- 六个 learned policy 分别对 `greedy:v1` 与 `one_step:v1`，共 12 个 anchor pair；
- 合计 27 comparisons、3456 games；两张矩阵共 54 comparisons、6912 games。

每对只运行固定顺序中的前者作为 candidate；因为 runner 已逐 root 交换座位，反向 cell
由零和关系 `score(j,i)=1-score(i,j)` 派生，对角定义为 `.5`。禁止用相同 policy ID
额外运行 diagonal。

## 正式运行时与资源合同

- source 必须是包含本规格、实现与测试的 clean commit；本文不授权自动 commit；
- pinned image：`seven-wonders-duel-dgx:25.11-v1`，image ID
  `sha256:5eaae3d547b5b7fcb2e3bffb47eb51b320ca3f4ea639cec9fead199c3444fa13`；
- image 内固定 Clang/Clang++ 17、Release、PyTorch
  `2.10.0a0+b558c986e8.nv25.11`；
- runner 与 protocol test 必须是同一 build tree 中名为
  `duel_evaluation_runner`/`duel_evaluation_protocol_test` 的 sibling targets；CMake cache
  必须指向当前 source、Release、Clang/Clang++ 17 且 evaluation runner target 为 ON；正式
  入口在每个阶段开始及结束时执行同一 `cmake --build ... --parallel 2` 并冻结 cache/binary
  hash；
- root batch size `1`、evaluation workers `3`、Torch intra/inter-op `1/1`；
- 空闲机器独占运行，不与训练或性能 benchmark 并发；
- 每个 policy decision P95 `<=500 ms`、任一 decision `<5 s`、peak RSS `<4 GiB`；
- 容器必须存在 `/.dockerenv`、只能看到 loopback interface，并由 launcher 通过
  `SEVEN_WONDERS_DUEL_IMAGE_ID` 声明上面的 exact image ID；不允许网络、RPC、fallback、
  低预算 search、temperature 修改或 policy rewrap。

### 首次正式尝试的 fail-closed 修复记录

授权后的首次 Development 尝试以 clean commit
`4b6cd6a6f23bfeab30c7aa04f0ebc3cdfae3ce22` 启动，preflight 全部通过，但首个
`development/raw/g0-vs-g1` cell 在任何 root shard 完成前以
`TorchScript policy has illegal probability` 失败。检查两个原始 TorchScript graph 和固定
mask fixture 后确认：非法位置精确为 `-1e9`、graph 含 `where` 而不含 `softmax`，因此故障是
orchestrator 把已登记的 masked logits 当成概率，不是模型漂移或数值 epsilon。

该无效输出已原样保留在忽略目录
`artifacts/ai-training/population-crossplay-v1-invalid-4b6cd6a-logits-contract/`；其中只有
`run-manifest.json` 与首 cell 的 failure manifest，没有 root shard、cell report 或矩阵结论。
修复必须经 focused/full tests、形成新的 clean commit，并从不存在的唯一正式输出根重新
执行；禁止恢复或复用这次无效 scratch。

正式入口固定为 `tools/ai/run_population_crossplay.py`。`--output` 不得重定向，只接受下文
唯一正式输出根。入口先验证 clean source、容器/断网 runtime、同一 build tree 并重建两个
targets，再执行 protocol test、六个不消费合法 root 的边界拒绝 probe、12 个 runner
policy-description probe，最后才创建输出根。Development 的固定启动形态为：

```bash
docker run --rm --network none --user 1000:1000 \
  -e SEVEN_WONDERS_DUEL_IMAGE_ID=sha256:5eaae3d547b5b7fcb2e3bffb47eb51b320ca3f4ea639cec9fead199c3444fa13 \
  -e PYTHONPATH=/workspace/build/open_spiel-build/python:/workspace/7wd \
  -v /home/xxh/7wd:/workspace/7wd:ro \
  -v /home/xxh/7wd/artifacts/ai-training:/workspace/7wd/artifacts/ai-training \
  -v /tmp/seven-wonders-duel-dgx-v6-retry:/workspace/build \
  -w /workspace/7wd \
  sha256:5eaae3d547b5b7fcb2e3bffb47eb51b320ca3f4ea639cec9fead199c3444fa13 \
  python3 -m tools.ai.run_population_crossplay \
  --stage development \
  --runner /workspace/build/duel_evaluation_runner \
  --protocol-test /workspace/build/duel_evaluation_protocol_test
```

只有 sealed Development report 生成的 `confirmation/plan.json` 非空时，才以相同 source
mount、build tree、image 和参数把 `--stage` 改为 `confirmation`。不得绕过入口直接拼 runner
命令，也不得把边界拒绝 probe 当作已读取 Development/Confirmation root。正式运行前仍须
在宿主确认没有 ComfyUI、训练或其他 CPU/GPU 重负载；容器内断网检查不能代替宿主空闲门。

旧 PPO `.venv` 的 contract 固定为 x86_64/Python 3.11/Torch 2.9 CPU，当前 ARM64 主机不能
伪装通过。T0 runner/evaluator 使用上面的既有 DGX runtime；T0 结束后，regularized PG
训练必须另行决定是在真实 x86_64 环境恢复旧 contract，还是预注册新的 ARM64 training
runtime，不能静默修改旧 contract。

## 输出与完整性

唯一正式输出根：

```text
artifacts/ai-training/population-crossplay-v1/
```

目录模式严格为 `0700`，JSON 模式严格为 `0600`。Development 完成时文件树必须**恰好**
包含下列 aggregate 文件与 54 个 cell reports，不接受 symlink、特殊文件或额外文件：

```text
run-manifest.json
development/raw/<pair>/report.json
development/bundle/<pair>/report.json
development/report.json
confirmation/plan.json
```

每个 cell 的原始 report 必须重新通过 `summarize_runner_output()`，不能信任缓存 summary。
aggregate report 记录 source/image/runner、两类 policy identity、root、54 个 cell 的
canonical result hash、W-D-L、overall、两座、95% paired interval、terminal profile、
P95/RSS、完整 payoff matrices 与缺失/invalid 计数。正式输出根已存在、cell 重复、身份
漂移或 partial matrix 均 fail closed；中断不得把 partial matrix 当结论。

每个 cell 运行时使用输出根下的私有 `.failures/<stage>/<mode>/<pair>/` scratch。cell 完成并
封存 report 后删除对应 scratch；runner 错误、中断或校验失败时保留已完成 root shards
用于诊断。存在 `.failures` 的输出根不是可恢复的正式矩阵，只能按本规格修复基础设施后从
空输出根重跑。

## 受限策略集统计

对每张 learned matrix 的 paired score `s_ij` 定义：

```text
A_ij = 2 * s_ij - 1
A_ji = -A_ij
A_ii = 0
```

使用固定 `100000` iterations、exploration `1e-6`、全轨迹平均的 deterministic regret
matching，分别报告 row/column mixture、restricted saddle lower/upper value 与 gap。算法
必须有 matching-pennies、rock-paper-scissors、dominant-strategy 和输入反对称测试。

这些统计只能称为 `restricted_population_mixture` 和 `restricted_saddle_gap`；禁止称为
完整游戏 Nash、NashConv 或 exploitability。Elo 只能作附加摘要，不进入判断。

raw matrix 的 `recommended_training_parent` 机械定义为：最大化对其他 learned policies 的
最差 paired mean；并列时依次最大化对 OneStep、Greedy 的 paired mean，再取较小 raw
policy ID。它只是下一规格的默认起点，不授权训练。

## Development 到 Confirmation 的冻结选择

Development 中，directed edge `i -> j` 只有在 paired mean `>=.55` 且两个座位 point
estimate 都严格 `>.50` 时才成为 suspected edge。confirmation plan 是以下 edge 的并集：

1. 任一 simple directed cycle 所含的 suspected edges；
2. 任一历史 g0--g4 对 frozen-v6 的 suspected edge；
3. raw 与 bundle 方向相反且双方各自绝对偏离 `.50` 至少 `.05` 的 pair。

plan 在读取 Confirmation 前原子封存并记录 Development report SHA256，同时按 mode 保存
Development 中实际发现的 canonical `suspected_simple_cycles`。若并集为空，
Confirmation 保持未读，结果只能写“未发现需复核的 population signal”。

edge 身份包含 `mode`：`raw:i -> j` 与 `bundle:i -> j` 是两个不同任务。cycle 与历史
遗忘规则只复核产生信号的 mode；raw/bundle 方向相反时同时封存两个 mode 各自的胜方向，
不得把一种策略语义的 Development 信号拿到另一种语义上确认。

Confirmation 启动前必须逐个重新读取并运行 `summarize_runner_output()` 验证全部 54 个
Development cell，重建 raw/bundle matrices、recommended parent 与 confirmation plan；
任何不能逐字段机械复现的 sealed aggregate/plan 均 fail closed。

若并集非空，每个选中 edge 在 `[57280,57344)` 的同一 64 roots 上重跑。confirmed edge
要求 paired 95% CI 下界严格 `>.50` 且两个座位 point estimate 都严格 `>.50`。只有一条
**Development plan 已登记的 suspected simple cycle** 的全部 edge 均 confirmed，才允许
下一训练票加入 payoff-aware opponent sampler；禁止把 historical/disagreement 原因入选的
独立 confirmed edges 在事后重新拼成新 cycle。否则 T1 保持现有 opponent distribution，
先做 loss-only regularization。

## 隔离与停止条件

- 不训练、不生成 self-play、不读取示范 held-out 或旧比赛 payload；
- 不读取 Selection `[60000,60512)`、Validation `[60512,61536)`、Test
  `[40000,48192)`；
- 不用 Development 结果换 policy、root、search budget、worker 数或阈值；
- raw 与 bundle 任一完整矩阵失败均为 `INVALID`，只能修基础设施后从空输出根重跑；
- T0 完成后停在 review checkpoint。它只授权编写 T1 regularized PG 规格，不直接授权
  Selection、Validation、Test、长训练、PSRO/league 或发布。

## Requirement-to-evidence checklist

| Requirement | Authoritative evidence |
|---|---|
| 六个正式策略身份完整且不漂移 | pre/post manifest+artifact hash、derived raw ID、runner describe 单元/集成测试 |
| root 域唯一且边界正确 | Python `ROOT_DOMAINS` 测试、C++ `EvaluationRootDomain`/range test、protocol CTest |
| raw/bundle 语义不混合 | 54-task canonical manifest、显式 `torchscript_logits_stochastic` 与 temperature-1 masked-softmax regression、policy kind/ID/hash 校验、独立矩阵字段测试 |
| 每个 root 双座位且矩阵完整 | 每 cell 128 games、64 pair cardinality、aggregate exact pair-set test |
| 原始报告未被伪造 | Development aggregate 与 Confirmation 启动时都对每 cell 重新运行 `summarize_runner_output()` 并匹配 canonical hash；重新构造 matrices/plan |
| 受限 mixture 算法正确且确定 | 四类 matrix fixture、重复运行逐字段一致、finite/gap tests |
| confirmation 没有事后挑 root/环 | sealed plan hash、固定第二域、plan 内 frozen suspected cycles、禁止从其他 confirmed reasons 事后拼环的 fixture test |
| 运行时与资源合格 | clean source、exact output、container/loopback attestation、same-tree rebuild/cache/binary hash、Clang 17、P95/RSS/invalid 字段 |
| 中断证据保留且不可误用 | 私有 `.failures` shard test、完成 cell 清理 scratch、exact finished-tree inventory |
| 保留评测隔离 | aggregate isolation 字段、root allow-list、无 Selection/Validation/Test 输出 |
| T0 结论可复核 | immutable development/confirmation reports、commands、counts、timings、SHA256 |
