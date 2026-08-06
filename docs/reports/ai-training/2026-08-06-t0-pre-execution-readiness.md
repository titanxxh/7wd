# T0 population cross-play 正式执行前审计

日期：2026-08-06

状态：**IMPLEMENTATION READY / FORMAL EXECUTION BLOCKED**

本报告只审计
[T0 population cross-play 规格](../../specs/ai-training/2026-08-06-t0-population-crossplay.md)
是否已经具备正式执行条件。本轮没有训练、没有生成 self-play，也没有读取 Development
`[57216,57280)`、Confirmation `[57280,57344)`、Selection、Validation 或 Test root。

## 结论

T0 的规格、实现、协议登记、身份预检、统计逻辑和失败路径已经达到可评审状态；正式
Development 尚不能启动，原因不是实现测试失败，而是两个合同前置条件仍不成立：

1. source 必须是包含本规格、实现、测试和报告的 clean commit；当前 HEAD 仍是
   `eee6b9d740a9b68c1ff6a55b215818d3f884046c`，T0 变更尚未提交，而规格不授权自动 commit；
2. 正式矩阵要求空闲机器独占运行；审计时 `ComfyUI-Remix` 持续占用约一个 CPU 核和大量
   统一内存，不能把并发负载下的 P95/RSS 当成 acceptance evidence。

唯一正式输出根
`artifacts/ai-training/population-crossplay-v1/` 仍不存在。因此当前没有 partial matrix，
也没有已消费但未报告的正式 root。

## Fresh pre-execution evidence

### 正确性

- 宿主执行
  `python3 -m unittest tools.ai.tests.test_population_crossplay tools.ai.tests.test_ppo_evaluation tools.ai.tests.test_neural_search_bundle tools.ai.tests.test_generation`：
  40 tests，测试体 `10.708 s`，wall `10.76 s`，max RSS `26,996 KiB`，PASS；
- exact pinned image、`--network none` 中执行同一命令：40 tests，测试体 `10.835 s`，PASS；
- `python3 tools/ai/generate.py --check`、相关文件 `compileall` 与 `git diff --check`：PASS；
- 同一 Release/Clang 17 build tree 的 protocol test：PASS。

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

使用规格中的正式 Docker mounts、断网镜像、runner、protocol test、stage 和唯一输出路径
实际调用入口。当前 dirty worktree 在第一道 clean-source gate 即以 exit `1` 拒绝，错误为
`formal population cross-play requires a clean worktree`。入口没有进入 runtime/build/root
probe，正式输出根在调用后仍不存在。

这项结果证明“当前不满足合同会拒绝”，不证明 Development 已运行或模型有任何强度结论。

## Requirement-to-evidence audit

| Requirement | 当前证据 | 状态 |
|---|---|---|
| 六个正式策略身份完整且不漂移 | bundle/model hash、derived ID、12 个 runner descriptions 重复得到相同 inventory/description hash | 预检 PASS；正式 pre/post 待运行 |
| root 域唯一且边界正确 | Python/C++ 登记、协议测试、全域无重叠检查、六个非法边界 probe | PASS；合法 roots 未读 |
| raw/bundle 语义不混合 | 54-task exact inventory、不同 policy kind/ID/hash、独立 analysis 与输出路径测试 | 实现 PASS；矩阵待运行 |
| 每 root 双座位且矩阵完整 | runner summarizer 强制 64 pairs/128 games，Development exact 15 learned + 12 anchors × 2 modes | 实现 PASS；6,912 games 待运行 |
| cell 原始证据不可由 cached summary 替代 | aggregate 与 Confirmation 均重新调用 `summarize_runner_output()`；forged cached-summary regression | PASS |
| restricted mixture 正确且确定 | matching-pennies、RPS、dominant、antisymmetry/finite fixtures，固定 100,000 iterations | PASS |
| Confirmation 不事后挑 root/环 | sealed mode-scoped plan、完整 Development 重算、禁止由其他 reasons 事后拼环的 regression | PASS |
| runtime/build/resource 合格 | exact image、loopback-only、same-tree rebuild 与 binary hashes已验证 | runtime/build 预检 PASS；实际 P95/RSS 待空闲机 |
| 中断证据保留且不可误用 | private `.failures` shard fixture、成功 cell 清理、finished-tree exact inventory | 实现 PASS；正式中断未制造 |
| 保留评测隔离 | allow-list、非法边界 probe、输出根不存在、`fresh_roots_read=false` | 截至本报告 PASS |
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

1. 获得明确 commit 授权，review 当前 T0 scope 后形成一个 clean source commit；
2. 再次确认正式输出根不存在、source clean、策略/runner hash 未漂移；
3. 等宿主无 ComfyUI、训练或其他 CPU/GPU 重负载时，按冻结 Docker 命令运行 Development；
4. Development 输出 exact tree 后停下复核；仅当 sealed plan 非空才运行 Confirmation；
5. T0 完成并 review 后，才允许编写 T1 regularized DenseResMlp PPO 规格。

在前两项授权/外部状态改变之前，不自动 commit、不停止用户服务、不读取正式 roots。
