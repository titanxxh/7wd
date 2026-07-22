# 阶段 4C-R7：观测封闭的内部首展开与完整验收

状态：已预注册，待执行（2026-07-22）

## Problem Statement

`ismcts:v4` 已证明配对根样本能恢复部分搜索强度：L2 在 Development 上达到
`0.55859375`，但 seat 0 恰为 `0.50`，未满足两个座位均严格高于 OneStep 的
门槛。根以下新信息集节点仍按最小 Action ID 选择首个未访问动作，并在该叶立即
截断；因此低预算搜索的首个叶值由动作编号决定，而不是由现有完整规则启发式
决定。阶段 4C 仍未通过，不能读取 V4 Tune/Holdout、Validation 或 Test roots。

## Solution

发布候选升级为 `ismcts:v5`。每个新建的根以下信息集节点仅计算一次观测封闭的
Greedy 首选动作：从当前玩家信息状态通过既有 belief sampler 取得固定的一个
world，再复用现有 Greedy/DuelHeuristic 选择。该动作排在未访问队列首位并缓存在
节点中，其余未访问动作继续按 Action ID 升序；所有动作访问后仍使用既有 UCT。

根 Top-K、配对 sample rounds、保守 override margin、根战术证明、叶值、最大
选择深度及总 simulation 预算保持 V4 不变。L0 继续精确等于 OneStep。V5 只有
在 Development、性能、Tune、Holdout、完整规则与信息封闭门禁全部通过后才能
冻结；随后完成两次固定 Validation 矩阵和最终 AI 提升报告。

## User Stories

1. As a maintainer, I want internal search expansion to follow game quality rather than numeric action IDs, so that limited simulations spend their first visit on a meaningful action.
2. As a player, I want the search bot to improve from either seat, so that its strength is not an artifact of turn order.
3. As a rules maintainer, I want internal guidance to use only the acting player's information, so that the bot never observes referee-hidden state.
4. As a reproducibility reviewer, I want every belief and action choice derived from fixed contracts and seeds, so that independent runs are byte-identical.
5. As an AI evaluator, I want L0 to remain exactly equivalent to OneStep, so that strength changes have an unchanged baseline.
6. As an AI evaluator, I want each search profile to keep its preregistered budget and margin, so that the internal expansion change is causally isolated.
7. As a performance reviewer, I want five fresh single-runner measurements per candidate, so that loaded throughput cannot hide latency regressions.
8. As a release reviewer, I want selection to use only the new Tune domain and one Holdout run, so that failed historical domains cannot influence V5.
9. As a release reviewer, I want Holdout to exceed OneStep in total and from both seats, so that an asymmetric candidate cannot be frozen.
10. As a rules reviewer, I want W01-W16 and all cross-wonder contracts rechecked, so that search work cannot mask a wonder regression.
11. As an expansion user, I want Pantheon and Agora enabled in every full game, so that the policy is a complete-game strategy.
12. As a differential-test reviewer, I want all fixed PHP/C++ paired games to agree, so that the high-speed engine remains faithful to the reference implementation.
13. As a local maintainer, I want syntax, Node, server, and browser smoke gates to pass, so that AI changes do not break the playable runtime.
14. As a validation reviewer, I want the final policy evaluated against OneStep, Greedy, frozen PPO, and Uniform twice, so that strength and determinism are independently demonstrated.
15. As a future trainer, I want a final report with policy hashes, W/D/L, seat scores, terminal modes, latency, memory, and exact commands, so that stage five starts from auditable evidence.
16. As a project maintainer, I want every local issue developed serially and committed independently, so that each causal change remains reviewable.

## Implementation Decisions

- Reuse the existing belief sampler, Greedy selection, DuelHeuristic, search node, UCT, runner, and evaluation protocol; add no dependency or generic prior abstraction.
- Compute the internal Greedy head only when a non-root information-set node is created, cache its action order in that node, and never recompute it on later visits.
- Use one canonical belief world with opponent-threat probing and parallel action evaluation disabled. This preserves the current player's observation boundary and limits cost.
- Place only the Greedy head before the existing ascending Action ID order. Full all-action OneStep ordering is excluded because it duplicates expensive response search.
- Keep V4 profile values unchanged: L0 has no search; L1 uses Top-2, 32 rounds/action, margin 0; L2 uses Top-2, 32 rounds/action, margin `1/32`; L3 uses Top-4, 16 rounds/action, margin `1/16`.
- Preserve root proof, root guidance, paired belief/chance streams, conservative root selection, maximum choice depth 8, leaf scale 8192, and total search budget 64.
- Version canonical policy bytes as `ismcts:v5`, record the observation-closed Greedy-head expansion contract, and assign distinct SHA256 contracts and 64-bit policy IDs.
- Reuse Development `[20000,20063]` only as a go/no-go diagnostic. Permanently reject all V1-V4 calibration roots `[20064,20511]` for V5 selection.
- Reserve Tune V5 `[20512,20575]` and Holdout V5 `[20576,20639]`. Keep Validation `[30000,30255]` sealed until final freeze and reject Test `[40000,48191]` throughout stage 4C.
- Require at least one Development profile with total score `>=0.55` and both seat scores `>0.50`; otherwise stop V5 and create a separately preregistered recovery version.
- Benchmark every Development-qualified profile on the fixed 125-state corpus for five fresh single-runner rounds. Median P95 must be `<=80 ms`, every P95 `<=100 ms`, and peak RSS `<4 GiB`.
- Run each performance-qualified profile once on Tune V5. Select the highest paired score; within `0.01`, prefer lower median P95 and then lower policy ID.
- Run the selected profile exactly once on Holdout V5. Require total `>=0.55` and both seats `>0.50`; failure stops without fallback or Validation access.
- After Holdout, freeze one final V5 token and rerun all information, rules, differential, local, stress, and Validation gates before reporting completion.
- Keep all work local in the main worktree, execute issues serially, and make one narrowly scoped commit per issue.

## Testing Decisions

- Test search behavior through `IsmctsBot::StepVerbose`: a fixed public state must expose a Greedy head different from the minimum Action ID, retain exact legal actions, and produce the independently worked expected action and contract fields.
- Test the evaluation protocol through its public root-domain and policy-description interfaces, including V5 hashes/IDs, old-domain rejection, final-token isolation, and exact Tune/Holdout bounds.
- Use no mocks and add no private testing seam. Existing fixed complete-game fixtures and runner reports are the source of truth.
- Follow a red-green loop per vertical slice: first demonstrate V4 behavior fails the new public assertion, then implement only enough V5 behavior to pass it.
- Run focused C++ and Python evaluation tests before the expensive gates.
- Run complete 4C-0B twice and require byte-identical reports, zero counterexamples, both viewers/seats, 41 action families, W01-W16, 10 cross-wonder contracts, and the all-extension flow.
- Run Clang 17 Release build and every enabled CTest before Development.
- Use fixed roots, single worker, double-seat games, and exact report hashes for Development, Tune, Holdout, and Validation.
- After freeze, rerun wonder, Pantheon, Agora, conspiracy, decree, five-terminal, illegal-action atomicity, generator, Python AI, 512/512 PHP/C++, local syntax, Node, server smoke, browser smoke, and stress gates.
- Run the four 256-root double-seat Validation matchups twice. The OneStep matchup must have total `>=0.55`, 95% lower bound `>0.50`, and both seats `>0.50`; all four report hashes must match their independent reruns.

## Out of Scope

- Changing PHP or C++ rules, wonder effects, Pantheon/Agora defaults, belief semantics, Greedy/OneStep behavior, or DuelHeuristic weights.
- Increasing simulations or depth, changing UCT or leaf scale, adding neural priors, PPO training, or cross-turn tree persistence.
- Fully sorting internal actions with OneStep, adding a runtime tuning surface, or introducing a reusable prior framework.
- Reading V1-V4 calibration domains, Validation before freeze, or any Test root.
- Changing browser UI, generated registries, training checkpoints, or stage-five algorithms.

## Further Notes

- All CPU-intensive commands run under `taskset -c 0-23`; correctness and performance evidence are collected serially with fixed seeds.
- Clang 17 is the only supported C++ compiler, and Python evaluation uses the repository `.venv` plus the configured pyspiel build.
- Ignored artifacts retain full reports and failures; committed reports contain commands, counts, timings, hashes, and static boundaries without committing bulky game transcripts.
- The final AI improvement report compares Random, Greedy, OneStep, prior ISMCTS recovery versions, and the frozen V5 using only already authorized evidence domains.
