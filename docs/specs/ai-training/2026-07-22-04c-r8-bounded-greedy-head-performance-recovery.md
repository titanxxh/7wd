# 阶段 4C-R8：按根动作限额的内部 Greedy Head 性能恢复

状态：已预注册，待执行（2026-07-22）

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
