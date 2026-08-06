# T0 population cross-play 正式执行前审计

日期：2026-08-06

状态：**FORMAL ATTEMPT INVALIDATED / LOGITS CONTRACT REPAIR VERIFIED / CLEAN RERUN PENDING**

本报告只审计
[T0 population cross-play 规格](../../specs/ai-training/2026-08-06-t0-population-crossplay.md)
是否已经具备正式执行条件，并记录首次 fail-closed 尝试与基础设施修复。本轮没有训练、
没有生成 self-play，也没有读取 Confirmation `[57280,57344)`、Selection、Validation 或
Test root。首次 Development 调用触及 `[57216,57280)` 的首 cell，但在任何 root shard 或
比赛结果生成前因输出类型不匹配退出；该尝试不构成矩阵证据。

## 结论

用户随后明确授权提交、停止 `ComfyUI-Remix` 并立即执行 T0。服务已停止且仍为 disabled；
T0 implementation 形成 clean commit
`4b6cd6a6f23bfeab30c7aa04f0ebc3cdfae3ce22`。首次正式 Development 的 runtime、build、
protocol、root boundary 和 12 个 policy-description preflight 全部通过，但首个
`raw/g0-vs-g1` cell 把 `dense-resmlp-v1` 的 masked logits 当成概率，以
`TorchScript policy has illegal probability` fail closed。

检查原始 TorchScript graph 与固定 mask 后确认非法输出精确为架构合同值 `-1e9`，graph
有 `where`、无 `softmax`；这不是模型漂移或数值 epsilon。修复增加独立的
`torchscript_logits_stochastic` 类型，在不 rewrap 模型、不改变 hash/raw ID 的前提下对
合法 logits 执行稳定 temperature-1 softmax；原有 PPO 概率型 TorchScript 语义不变。
修复已经通过 Python focused/full adapter tests、Clang 17 rebuild、protocol regression 和
旧 calibration root 上的 raw-vs-anchor/raw-vs-raw 双座位整局检查。

无效现场保留于
`artifacts/ai-training/population-crossplay-v1-invalid-4b6cd6a-logits-contract/`，只含 run
manifest 与 failure manifest，没有 root shard、cell report 或矩阵结论。唯一正式输出根
当前重新不存在；正式重跑必须使用包含本修复的新 clean commit 并从空根开始，禁止恢复
无效 scratch。

## Fresh pre-execution evidence

### 正确性

- 宿主执行
  `python3 -m unittest tools.ai.tests.test_population_crossplay tools.ai.tests.test_ppo_evaluation tools.ai.tests.test_neural_search_bundle tools.ai.tests.test_generation`：
  40 tests，测试体 `10.708 s`，wall `10.76 s`，max RSS `26,996 KiB`，PASS；
- exact pinned image、`--network none` 中执行同一命令：40 tests，测试体 `10.835 s`，PASS；
- `python3 tools/ai/generate.py --check`、相关文件 `compileall` 与 `git diff --check`：PASS；
- 同一 Release/Clang 17 build tree 的 protocol test：PASS。

修复后的 fresh evidence：

- `python3 -m unittest tools.ai.tests.test_agent_evaluation
  tools.ai.tests.test_population_crossplay tools.ai.tests.test_ppo_evaluation
  tools.ai.tests.test_neural_search_bundle tools.ai.tests.test_generation`：62 tests，测试体
  `40.606 s`，wall `40.67 s`，max RSS `58,168 KiB`，PASS；
- fixed image 内用 Clang 17 重新构建 `duel_evaluation_runner` 与
  `duel_evaluation_protocol_test`，protocol test PASS；
- CTest 的 33 个本项目启用项中 32 项直接 PASS；唯一首次失败是
  `duel_mccfr_subgame_test` 在尝试写只读 source mount 下的忽略产物时触发
  `ofstream.good()`。将 `artifacts/mccfr` 单独映射到隔离可写目录后，同一固定测试完整运行
  `1327.93 s` 并 PASS；有意 disabled 的上游 OpenSpiel tests 未被误报为依赖缺失；
- 非 T0 旧 calibration roots `31280`/`31281` 上，logits raw-vs-Greedy 与
  logits raw-vs-raw 均完成 2 局 double-seat，双方 policy kind 与 inference timing 完整；
- fixed-logit softmax regression 覆盖数值稳定性、精确非法 mask 与空 legal mask 拒绝。

### 固定 runtime、build 与策略身份

断网 pinned image
`sha256:5eaae3d547b5b7fcb2e3bffb47eb51b320ca3f4ea639cec9fead199c3444fa13`
内重新执行 runtime probe、same-tree rebuild、protocol test、六个 artifact inventory、12 个
raw/bundle descriptions 和两个 root 域各三项非法边界探针，得到：

| evidence | SHA256 / 结果 |
|---|---|
| CMake cache | `9f77a54ea872400604361b7c82e08ba5b44d87088d2bf513a4d150b0e0552458` |
| evaluation runner | `08af6e0006e6d733bf7ea3fe2cbf40d24cf5a24336dcd8231a31c6ab8186097a` |
| protocol test | `70a9ceb0a04ebb2a5d06bca2af3d83366e0e246f1fc1a313df7f380ff821e9a1` |
| policy inventory | `f910bc1ca19baae45dc2b880bfdfd6ccf2d54df851d48d1814a8e9087e41263d` |
| runner descriptions | `074d888d1d6436ce65769279a9b1359040fbf4df7212b097843e768cc31210cb` |
| invalid-boundary probes | `6d61755b4492499835ef26c6bea70b98920e7e57bae8d6a9d074519556637cb4` |
| fresh legal roots read | `false` |

runtime 同时验证 aarch64、Python `3.12.3`、PyTorch
`2.10.0a0+b558c986e8.nv25.11`、Clang `17.0.6`、`/.dockerenv`、仅 `lo` 网络接口、
Torch intra/inter-op `1/1` 和进程 umask `0077`。

### Fail-closed 正式入口

初始审计曾用 dirty worktree 调用正式入口，并在 clean-source gate 以
`formal population cross-play requires a clean worktree` 拒绝。授权形成 clean commit 后的
首次正式调用通过全部 preflight，随后又在首个 cell 的输出合同处 fail closed；两个失败
路径都没有产生可误认成 Development matrix 的报告。修复现场被移出唯一正式根后，入口仍
会拒绝复用旧 `.failures`，也不会把边界 probe 或 partial scratch 计作已完成 root。

## Requirement-to-evidence audit

| Requirement | 当前证据 | 状态 |
|---|---|---|
| 六个正式策略身份完整且不漂移 | bundle/model hash、derived ID、12 个 runner descriptions 重复得到相同 inventory/description hash | 预检 PASS；正式 pre/post 待运行 |
| root 域唯一且边界正确 | Python/C++ 登记、协议测试、全域无重叠检查、六个非法边界 probe | 合同 PASS；首次无效尝试触及 Development 域但无 shard/result，valid rerun 待执行 |
| raw/bundle 语义不混合 | 54-task exact inventory、显式 logits/probability policy kind、稳定 masked-softmax、不同 ID/hash、独立 analysis 与输出路径测试 | 修复 PASS；矩阵待重跑 |
| 每 root 双座位且矩阵完整 | runner summarizer 强制 64 pairs/128 games，Development exact 15 learned + 12 anchors × 2 modes | 实现 PASS；6,912 games 待运行 |
| cell 原始证据不可由 cached summary 替代 | aggregate 与 Confirmation 均重新调用 `summarize_runner_output()`；forged cached-summary regression | PASS |
| restricted mixture 正确且确定 | matching-pennies、RPS、dominant、antisymmetry/finite fixtures，固定 100,000 iterations | PASS |
| Confirmation 不事后挑 root/环 | sealed mode-scoped plan、完整 Development 重算、禁止由其他 reasons 事后拼环的 regression | PASS |
| runtime/build/resource 合格 | exact image、loopback-only、same-tree rebuild 与 binary hashes已验证 | runtime/build 预检 PASS；实际 P95/RSS 待空闲机 |
| 中断证据保留且不可误用 | 首次 formal failure 原样归档且无 shard/report；private `.failures` fixture、finished-tree exact inventory | PASS；必须空根重跑 |
| 保留评测隔离 | allow-list、非法边界 probe、无效尝试未生成 root shard、Confirmation/Selection/Validation/Test 未读 | 截至本报告 PASS |
| T0 结论可复核 | source/report schemas 与 seal/revalidation 已实现 | 科学结论 PENDING；尚无 matrix |

## 仍不能声称的结果

当前证据不支持以下任何表述：

- g0--g4 与 frozen-v6 是否存在稳定循环；
- frozen-v6 是否遗忘某个历史 generation；
- raw policy 与 search bundle 的排序是否不同；
- 哪个 raw policy 应成为 T1 parent；
- 是否允许 payoff-aware opponent sampler；
- 任一策略已接近完整游戏 Nash 或具有可报告的 exploitability。

这些问题只能由 clean commit 上的完整 Development，以及 sealed plan 非空时的独立
Confirmation 回答。

## 下一步门禁

正式推进顺序保持为：

1. 以包含 masked-logits repair、regression 与本追记的 clean `fix:` commit 作为 formal
   source；
2. 再次确认正式输出根不存在、source clean、策略/runner hash 未漂移；
3. 确认宿主无 ComfyUI、训练或其他 CPU/GPU 重负载后，按冻结 Docker 命令从空根重跑
   Development；
4. Development 输出 exact tree 后停下复核；仅当 sealed plan 非空才运行 Confirmation；
5. T0 完成并 review 后，才允许编写 T1 regularized DenseResMlp PPO 规格。

本报告不把首次失败当成强度结论，也不授权跳过新的 clean-source formal preflight。
