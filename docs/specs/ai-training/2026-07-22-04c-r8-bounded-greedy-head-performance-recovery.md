# 阶段 4C-R8：按根动作限额的内部 Greedy Head 性能恢复

状态：已执行，Development 未通过（2026-07-22）

## Problem Statement

R7 的 `ismcts:v5` 只有 L2 通过 Development：total `0.578125`、seat 0
`0.546875`、seat 1 `0.609375`。但固定 125-state 性能门禁的五轮 median P95
为 `174.207575 ms`、max P95 为 `181.625895 ms`，违反 `80/100 ms` 门槛，
所以 Tune V5、Holdout V5、Validation 和 Test roots 均未读取。

`perf` 显示 `SelectGreedyAction` 约占 64% CPU，canonical belief sampling 约占
45%，state serialization 约占 33%。临时诊断显示每个决策展开节点数中位数为
31、P95 为 45。V5 为几乎每个只访问一次的新内部信息集都计算完整 Greedy
head；这与固定 64 simulation 预算不相称。诊断代码已经删除。

## Solution

发布候选升级为 `ismcts:v6`。保留 V5 的观测封闭 Greedy head，但把覆盖范围
限制为：对每个 retained root action，仅其第一次到达的非根信息集可以创建一个
Greedy-head-guided node。若该信息集已由另一根动作创建，其既有 action order
同时服务两个根动作，不重复计算。该根动作后续到达的新节点按 Action ID 升序
展开。根配对 schedule 保证 round 0 依 retained order 各执行一次，因此该合同
确定、与线程调度无关；每次决策的 Greedy head 数不超过 retained root action
数，L1/L2 最多 2，L3 最多 4。

belief、canonical world、Greedy、DuelHeuristic、根证明、根 OneStep guidance、
配对 sample rounds、override margin、UCT、leaf、深度和总 simulation 预算全部
保持 V5 不变。只有 V6 通过 Development、性能、Tune、Holdout、完整规则、信息
封闭和双跑 Validation 后，阶段 4C 才完成。

## User Stories

1. As a player, I want search to retain meaningful immediate child guidance without paying for low-value one-visit nodes.
2. As an information-set reviewer, I want every retained head to depend only on the acting player's observation and canonical belief.
3. As a performance reviewer, I want an explicit per-decision head bound so latency cannot grow with every expanded node.
4. As a strength reviewer, I want the recovered policy to beat OneStep from both seats before any selection roots are read.
5. As a reproducibility reviewer, I want fixed root order, fixed seeds, exact hashes, and fresh single-runner measurements.
6. As a release reviewer, I want all V1-V5 calibration roots rejected and new Tune/Holdout domains opened only once.
7. As a rules reviewer, I want base, Pantheon, Agora, W01-W16, conspiracies, decrees, and all terminal routes rechecked.
8. As a maintainer, I want one final Validation-only token and a requirement-to-evidence completion report.

## Implementation Decisions

- Reuse `SearchNode`, `SearchMetrics`, `RunIsmctsSimulation`, the existing Greedy selector, belief sampler, and root schedule; add no dependency or generic prior framework.
- Track which retained root actions have reached their first non-root information set within one `Step()` call. Mark the action on first reach, whether the node is newly created or already shared.
- Compute a Greedy head only when that first-reached node is new. Never reorder an existing node and never compute a second head for the same retained root action.
- Add canonical verbose evidence `greedy_head_nodes`; require it to be no greater than `root_retained_actions.size()` or the number of expanded non-root nodes.
- Version expansion bytes as `first-information-set-per-root-action-greedy-head-v1` under `ismcts:v6`; regenerate all four policy SHA256 contracts and 64-bit IDs.
- Keep profiles unchanged: L0 no search; L1 Top-2/32 rounds/margin 0; L2 Top-2/32 rounds/margin `1/32`; L3 Top-4/16 rounds/margin `1/16`; all search profiles use 64 simulations, depth 8, proof limit 256, leaf scale 8192.
- Reuse Development `[20000,20063]` only as a go/no-go diagnostic. Require total `>=0.55` and both seats `>0.50` for at least one profile.
- Permanently reject prior calibration roots `[20064,20639]`. Reserve Tune V6 `[20640,20703]` and Holdout V6 `[20704,20767]`.
- Benchmark every Development-qualified profile for five fresh 125-state single-runner rounds. Require median P95 `<=80 ms`, every P95 `<=100 ms`, peak RSS `<4 GiB`, stable checksum, and zero illegal/non-finite outputs.
- Run only performance-qualified profiles once on Tune V6. Select highest paired score; within `0.01`, prefer lower median P95, then lower policy ID.
- Run the selected profile exactly once on Holdout V6. Require total `>=0.55` and both seats `>0.50`; failure stops without fallback or retuning.
- Freeze exactly one final `ismcts:v6` token with the selected profile's canonical bytes, contract SHA256, and ID. It accepts Validation only; calibration tokens reject Validation.
- Keep Validation `[30000,30255]` sealed until freeze and reject Test `[40000,48191]` throughout stage 4C.
- Keep all work local in the main worktree, execute issues serially, and commit each issue independently.

## Testing Decisions

- RED is the public L2 125-state benchmark: V5 reproducibly reports P95 `168–182 ms`. GREEN requires the unchanged hard thresholds; no loaded timing is evidence.
- Extend the existing public `StepVerbose` fixture to prove the first child uses the independently worked Greedy head, deeper/new nodes are bounded, legal actions remain exact, and `greedy_head_nodes` is deterministic.
- Test shared first-child information sets so two retained roots do not duplicate the Greedy computation or reorder an existing node.
- Freeze V6 canonical bytes, hashes, IDs, exact root domains, old-domain rejection, final-token isolation, and selector input version 2 through public protocol tests.
- Run focused C++ and Python tests, then two byte-identical complete 4C-0B reports with zero counterexamples, 512 games, both viewers/seats, 41 action families, W01-W16, 10 cross-wonder contracts, and all extensions.
- Run Clang 17 Release build and every enabled CTest before Development.
- Run L0-L3 on Development with one worker, 64 fixed roots, and double-seat games. Do not inspect Tune unless Development and performance both pass.
- After Holdout freeze, rerun information, wonder, Pantheon, Agora, conspiracy, decree, five-terminal, illegal-action atomicity, generator, Python AI, 512/512 PHP/C++, local syntax, Node, server/browser smoke, and stress gates.
- Run four 256-root double-seat Validation matchups against OneStep, Greedy, frozen 50M PPO, and Uniform twice. The OneStep matchup requires total `>=0.55`, 95% lower bound `>0.50`, and both seats `>0.50`; all rerun hashes must match.

## Execution Evidence

V6 的有界 Greedy head 由 `792a059` 实现。最初手填的四个 policy hash 与
canonical bytes 不一致；runner 在读取任何 Development root 前拒绝执行。
`f8dad1e` 增加 runner 级 hash/ID 校验并修正合同，所有修复前产物移至
`pre-contract-fix/`，不作为证据。修复后的 L2 公开 125-state 初筛为 P50
`32.009455 ms`、P95 `86.192638 ms`、max `152.360159 ms`、peak RSS
`540868608 B`，checksum `0d389d49ab9a10fd`，非法动作和非有限值均为零，
满足进入 Development 前的单轮 P95 门槛。

完整 4C-0B 使用下列命令串行执行两次：

```sh
taskset -c 0-23 /tmp/seven-wonders-duel-clang/duel_bot_test \
  --search-closure artifacts/ismcts/observation-corpus
```

两份 canonical JSON 逐字节相同，SHA256 均为
`cd3262a414ae4b65f427902785160649637cd616542452edf39df07a36671d34`，
用时 `781.54 s` 和 `783.00 s`。每份覆盖 512 局、59036 个决策根、944583
个反事实对、两个 viewer、两个 seat、41 类动作、W01-W16、10 个
cross-wonder contract 和全部扩展流程；顶层及 observation
`counterexample=null`。

Clang 17 Release 重新配置并构建成功。全量 CTest 的 31/31 个 enabled 测试
通过，总计 `2773.02 s`，其中 `duel_mccfr_subgame_test` 为 `2382.93 s`；
283 个上游 OpenSpiel 测试按配置保持 `Disabled`。新增的
`duel_evaluation_runner_contract_test` 直接证明四档 canonical bytes 的 SHA256
和 64 位 policy ID 一致。runner SHA256 为
`47d87456b41d2b6d24eb1a45d6e5af4cd2c023a4c6e83287b40b98485315ed0f`，
配置后的 `pyspiel` 导入成功。

L0-L3 随后在 Development `[20000,20063]` 上以单 worker、每 root 双座对战
`one_step:v1`，每档完成 64 对、128 局：

```sh
PYTHONPATH=/tmp/seven-wonders-duel-clang/open_spiel-build/python \
taskset -c 0-23 .venv/bin/python -m tools.ai.evaluate_agent \
  --runner /tmp/seven-wonders-duel-clang/duel_evaluation_runner \
  --candidate ismcts:lN --opponent one_step:v1 \
  --evaluation-set development --root-start 20000 --root-count 64 \
  --root-batch-size 1 --workers 1 --scratch-dir SCRATCH --output REPORT
```

| Profile | Policy contract SHA256 | W/D/L | Total | Seat 0 | Seat 1 | Terminal C/M/S/P/D | Wall time | Canonical result SHA256 |
| --- | --- | --- | ---: | ---: | ---: | --- | ---: | --- |
| L0 | `cc93220ce1570adca3e5950effd3e22ea7eed716e074497a76f73ea1f80adc52` | 63/2/63 | 0.5000000 | 0.5078125 | 0.4921875 | 83/10/24/9/2 | 293.68 s | `074979a4b32c5375b0b41e831a6808c57842c1885908855dbd886d59a3584e7c` |
| L1 | `c6294c7e1c67a4e1ff182edba96f14b3856a2ef23e9bdaf14d4a610ab0063025` | 68/0/60 | 0.5312500 | 0.5781250 | 0.4843750 | 83/10/25/10/0 | 389.97 s | `0cfd3f98ab03146e07104d29a48bbc90e5dc090038d0135915e922b20d9b0743` |
| L2 | `4337f531101b21ef824c2ce758791ff45881a24fafe23cfacff1dc137262eb05` | 68/2/58 | 0.5390625 | 0.4921875 | 0.5859375 | 84/14/23/5/2 | 362.40 s | `3b52e9911d8870c56ac7607357f394332faca6e595ff19ff59c95234fffc1283` |
| L3 | `8176a577bfd0632fe8a99333658b52c0484e479cac12db2b30a21dc917ef7589` | 64/1/63 | 0.5039062 | 0.4531250 | 0.5546875 | 87/11/25/4/1 | 351.77 s | `2e330e9f4f9b0e3ea4131e2760176d45e6c9f8df5d7203f7f2a33022fec55164` |

没有档位同时满足 total `>=0.55` 且两个 seat 均 `>0.50`。R8 因而按
预注册规则在正式五轮性能门禁前停止；Tune V6 `[20640,20703]`、Holdout V6
`[20704,20767]`、Validation 和 Test roots 均未读取，`ismcts:v6` 未注册为
final policy。后续恢复必须另行预注册新版本，不得重新选择或解释 R8 结果。

## Recovery Boundaries

- If the one-round GREEN benchmark still exceeds P95 `100 ms`, stop V6 before Development and preregister a separate algorithmic recovery; do not increase threads or weaken the metric.
- If no Development profile qualifies, stop before performance and do not reinterpret V5 evidence.
- If performance, Tune, or Holdout fails, retain artifacts but do not read any later root domain.
- No result may change the fixed profiles, thresholds, root domains, selection rule, or final Validation matrix after execution begins.

## Out of Scope

- Changing rules, wonder effects, Pantheon/Agora defaults, belief semantics, Greedy/OneStep behavior, DuelHeuristic weights, root proof, UCT, leaf scale, simulations, or depth.
- Parallelizing search decisions, adding neural priors, training PPO, persisting trees across turns, or adding a runtime tuning surface.
- Reading prior Tune/Holdout domains, Validation before freeze, or any Test root.
- Changing browser UI, generated action/material registries, PPO weights, or local runtime behavior.

## Completion Evidence

The final report must include commands, commits, Clang/runner hashes, policy bytes/hash/ID,
4C-0B hashes and counts, all Development/Tune/Holdout/Validation W/D/L and seat scores,
five terminal modes, five fresh performance rounds, latency/RSS, differential and local gate
counts, failures, static limitations, and a requirement-to-evidence checklist. Ignored
artifacts retain raw reports; committed documentation contains canonical summaries only.
