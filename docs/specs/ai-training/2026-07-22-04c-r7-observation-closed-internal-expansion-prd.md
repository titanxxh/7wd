# 阶段 4C-R7：观测封闭的内部首展开与完整验收

状态：Issue 02 已通过；Issue 03 因性能停止（2026-07-22）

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

## Execution Evidence — Issue 02

完整信息封闭门禁执行两次：

```sh
taskset -c 0-23 /tmp/seven-wonders-duel-clang/duel_bot_test \
  --search-closure artifacts/ismcts/observation-corpus
```

两份 canonical JSON 逐字节相同，SHA256 均为
`d011986db8cc7f866fb6f55e08a636572e4f324f3c2e838c52cc5374cdca7ccf`。
每份报告覆盖 512 局、59036 个决策根、944583 个反事实对、两个 viewer、两个
seat、41 类动作、W01-W16、10 个 cross-wonder contract 和全部扩展流程；
`counterexample=null`。L0-L3 各自也覆盖全部 41 类动作、16 个奇迹及五类私有
反事实轴。

Clang 17 Release 使用下列配置，cached build 成功；全量 CTest 30/30 个 enabled
测试通过，用时 `2690.92 s`，其中 `duel_mccfr_subgame_test` 用时 `2302.18 s`。
283 个上游 OpenSpiel 测试按配置保持 `Disabled`，不是依赖缺失。

```sh
taskset -c 0-23 env CC=clang-17 CXX=clang++-17 cmake -S . \
  -B /tmp/seven-wonders-duel-clang -DCMAKE_BUILD_TYPE=Release \
  -DSEVEN_WONDERS_DUEL_BUILD_EVALUATION_RUNNER=ON \
  -DPython3_EXECUTABLE=$PWD/.venv/bin/python
taskset -c 0-23 cmake --build /tmp/seven-wonders-duel-clang --parallel 24
taskset -c 0-23 ctest --test-dir /tmp/seven-wonders-duel-clang \
  --output-on-failure
```

四档随后以 runner SHA256
`be649f37879cd0c963168f539a00b5e27395dc782ae3fe00c148fef8176b10f3`
在 Development `[20000,20063]` 上单 worker、双座位对战 `one_step:v1`：

```sh
PYTHONPATH=/tmp/seven-wonders-duel-clang/open_spiel-build/python \
taskset -c 0-23 .venv/bin/python -m tools.ai.evaluate_agent \
  --runner /tmp/seven-wonders-duel-clang/duel_evaluation_runner \
  --candidate ismcts:lN --opponent one_step:v1 \
  --evaluation-set development --root-start 20000 --root-count 64 \
  --root-batch-size 1 --workers 1 --scratch-dir SCRATCH --output REPORT
```

| Profile | Policy contract SHA256 | Total | Seat 0 | Seat 1 | Terminal C/M/S/P/D | Wall time | Canonical result SHA256 |
| --- | --- | ---: | ---: | ---: | --- | ---: | --- |
| L0 | `15dc0992a5d5ba7b6c68f56b0e7f2c65d147d307826a07806d63b98990b02096` | 0.5000000 | 0.5078125 | 0.4921875 | 83/10/24/9/2 | 293.2 s | `8fccc4398926f6bbeee5c1f0615aa0c80ceccb15c227ead6b198fa49ab6a4521` |
| L1 | `62de50c40158208e4d3979a849c8e0ddfb06a9aa9c46000f14018cb99c0b3d0c` | 0.4531250 | 0.4531250 | 0.4531250 | 86/9/21/12/0 | 590.0 s | `6c23c45a1c93ea5fe2ad558d51f0f2c842c5ea27b8343ced4be4a68fe1acf799` |
| L2 | `55686db868b9f4543b1d1b50fb53d08d9e1da6b9d6170ef4717d9b5f848a7357` | **0.5781250** | **0.5468750** | **0.6093750** | 87/10/23/8/0 | 621.3 s | `ac021e9b41992179aefe03a6c2b55092c7b1b2a7e6736924f97d0030e4258ef9` |
| L3 | `d997ac6175db1e0066c474c4df55f1c94012a00629a53e93e1d35ad236c59c32` | 0.5390625 | 0.5156250 | 0.5625000 | 84/14/24/6/0 | 520.7 s | `3380fb58c2834c6564cbf7732953c0bbd2a59a54be8f51020a27cc9bf0123d1d` |

每档均完成 64 对、128 局，并覆盖 civilian、military、science、political 四种
胜利终局。L2 是唯一满足 total `>=0.55` 且两个 seat 均 `>0.50` 的档位，因而
是唯一进入性能资格检查的候选。执行 Issue 02 期间未读取 Tune V5、Holdout V5、
Validation 或 Test roots。

## Execution Evidence — Issue 03 Stop

R7 首先以公开 selector seam 验证“只有 Development 合格档才能进入性能与
Tune”。旧 `selection_input_version=1` 强制四档都携带五轮 benchmark，不能表达
本次仅 L2 合格的事实，RED 为 `selection input fields mismatch`。最小修复将输入
和选择规则升级为版本 2：每档显式记录 `development_qualified`；未合格档必须没有
benchmark 或 Tune 数据。五个 selection/freeze 聚焦测试随后通过。

机器空闲后，L2 以五个 fresh process 执行固定 125-state 门禁：

```sh
taskset -c 0-23 /tmp/seven-wonders-duel-clang/duel_benchmark \
  --ismcts-profile l2
```

| Round | P50 | P95 | Max | Peak RSS |
| --- | ---: | ---: | ---: | ---: |
| 1 | 60.657400 ms | 168.469821 ms | 309.832601 ms | 557977600 B |
| 2 | 60.463578 ms | 180.858460 ms | 313.913546 ms | 70729728 B |
| 3 | 60.075047 ms | 174.207575 ms | 303.734502 ms | 70967296 B |
| 4 | 60.594288 ms | 168.825615 ms | 310.833829 ms | 71516160 B |
| 5 | 60.242377 ms | 181.625895 ms | 306.360805 ms | 71356416 B |

五轮 checksum 均为 `143e62d0fd58901a`，非法动作和非有限值均为零。聚合 median
P95 为 `174.207575 ms`、max P95 为 `181.625895 ms`、峰值 RSS 为
`557977600 B`；延迟违反 median `<=80 ms` 和每轮 `<=100 ms` 两项硬门槛。
因此 L2 不具备性能资格，R7 按预注册规则停止，未读取 Tune V5、Holdout V5、
Validation 或 Test roots，也未注册 final policy。

同机 L0 诊断 P95 为 `68.491472 ms`。一次固定 L2 `perf` 采样显示
`SelectGreedyAction` 约占 64% CPU，canonical belief sampling 约占 45%，state
serialization 约占 33%，而 root proof 约占 22%。临时计数进一步显示每个决策
展开节点中位数为 31、P95 为 45；诊断代码已删除。后续恢复必须预注册并限制
昂贵 Greedy-head 的覆盖范围，不能放宽门槛或复用本次失败的 Tune/Holdout 域。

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
