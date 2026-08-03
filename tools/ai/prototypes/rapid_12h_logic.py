"""Pure state machine for the throwaway 12-hour experiment prototype.

Question: does the frozen runtime, data, search, evaluation, and stop contract
compose into a feasible 12-hour experiment whose Go / No-Go / Invalid result is
unambiguous? This prototype schedules work; it does not train or run OpenSpiel.
"""

from __future__ import annotations

from dataclasses import dataclass, replace


TOTAL_MINUTES = 12 * 60
IMAGE_ID = "sha256:5eaae3d547b5b7fcb2e3bffb47eb51b320ca3f4ea639cec9fead199c3444fa13"


@dataclass(frozen=True)
class Stage:
    key: str
    start_minute: int
    end_minute: int
    title: str
    resources: str
    output: str
    generations: int = 0

    @property
    def duration(self) -> int:
        return self.end_minute - self.start_minute


STAGES = (
    Stage("runtime", 0, 20, "Pinned runtime and ABI preflight", "CPU+GPU idle gate", "preflight.json"),
    Stage("precision", 20, 35, "BF16/FP32 and compile gates", "single GPU owner", "execution-contract.json"),
    Stage("actors", 35, 50, "8/12/16 actor sweep", "CPU actors + GPU inference", "actor-sweep.json"),
    Stage("resume", 50, 60, "Checkpoint/resume and deterministic smoke", "1 actor + GPU", "runtime-go.json"),
    Stage("warmstart", 60, 110, "Freeze split and masked policy warm-start", "GPU learner", "warmstart + split manifests"),
    Stage("t2_freeze", 110, 120, "CPU export parity and t2 freeze", "CPU guide, actors drained", "checkpoint/t02"),
    Stage("t2_trend", 120, 135, "t2 trend baseline vs OneStep", "CPU evaluation only", "trend/t02.json"),
    Stage("learn_2_4", 135, 230, "DA-IS-ExIt generations t2→t4", "actors / learner alternate", "4 generation shards", 4),
    Stage("t4_freeze", 230, 240, "Drain and freeze t4", "actors drained", "checkpoint/t04"),
    Stage("t4_trend", 240, 260, "t4 trend vs t2 and OneStep", "CPU evaluation only", "trend/t04.json"),
    Stage("learn_4_8", 260, 470, "DA-IS-ExIt generations t4→t8", "actors / learner alternate", "10 generation shards", 10),
    Stage("t8_freeze", 470, 480, "Drain and freeze t8", "actors drained", "checkpoint/t08"),
    Stage("t8_trend", 480, 500, "t8 trend and sole early-stop gate", "CPU evaluation only", "trend/t08.json"),
    Stage("learn_8_11", 500, 650, "DA-IS-ExIt generations t8→t11", "actors / learner alternate", "7 generation shards", 7),
    Stage("t11_freeze", 650, 660, "Drain, export, freeze t11", "actors and learner stopped", "checkpoint/t11"),
    Stage("t11_trend", 660, 680, "t11 trend vs t2 and OneStep", "CPU evaluation only", "trend/t11.json"),
    Stage("confirmation", 680, 715, "One-shot 256-root confirmation", "CPU evaluation only", "confirmation.json"),
    Stage("report", 715, 720, "Mechanical verdict and report", "CPU report only", "rapid-report.json"),
)


MODEL_CONFIG = (
    "dense-resmlp-v1: 18134 → 512, four pre-LN SiLU residual blocks",
    "policy head: 4512 masked logits; value head: actor-perspective tanh scalar",
    "value output is zero-initialized and receives no warm-start gradient",
    "about 14M parameters; FP32 CPU artifact; GPU BF16 only if gate passes",
    "AdamW beta=(0.9,0.95), weight_decay=1e-4, grad_clip=1.0",
    "warm-start: 256 steps, batch 2048, lr=3e-4, policy-only",
    "self-play learner: 64 steps/generation, batch 2048, lr=1e-4",
)


SEARCH_CONFIG = (
    "rapid-search-v1: 16 canonical observation-closed worlds",
    "256 PUCT simulations, maximum choice depth 8, c_puct=1.5",
    "root tactical proof: 256 transitions per legal root action",
    "all legal root actions; neural prior/value; no OneStep or heuristic fallback",
    "self-play: visit sampling, T=1.0 first 24 choices then T=0.25",
    "evaluation/release: argmax visits, fixed work, no noise",
)


DATA_CONFIG = (
    "457 train groups / 64 sealed recovery-supervised held-out groups",
    "warm-start 100% demo; self-play batches 25% demo / 75% search",
    "demo sampler: uniform group → game → decision; no Elo/family reweighting",
    "256 complete symmetric self-play games per generation",
    "active generations newest→oldest: 40% / 30% / 20% / 10%",
    "whole-game admission; terminal return is the only value target; no belief target",
)


@dataclass(frozen=True)
class TrendMetric:
    checkpoint: str
    vs_one_step: float
    direct_vs_t2: float | None
    direct_seat_deltas: tuple[float, float] | None


@dataclass(frozen=True)
class ConfirmationMetric:
    direct_vs_t2: float
    direct_ci_lower: float
    direct_seats: tuple[float, float]
    one_step_delta: float
    one_step_seat_deltas: tuple[float, float]


@dataclass(frozen=True)
class Scenario:
    key: str
    description: str
    trend: tuple[TrendMetric, ...]
    confirmation: ConfirmationMetric
    invalid_stage: str | None = None
    invalid_reason: str | None = None
    confirmation_extra_minutes: int = 0


SCENARIOS = {
    "go": Scenario(
        "go",
        "steady external strength rise; all confirmation gates pass",
        (
            TrendMetric("t2", 0.44, None, None),
            TrendMetric("t4", 0.46, 0.53, (0.01, 0.03)),
            TrendMetric("t8", 0.49, 0.56, (0.04, 0.06)),
            TrendMetric("t11", 0.52, 0.58, (0.07, 0.09)),
        ),
        ConfirmationMetric(0.58, 0.53, (0.57, 0.59), 0.06, (0.04, 0.05)),
    ),
    "flat": Scenario(
        "flat",
        "flat but valid run; training completes and final verdict is No-Go",
        (
            TrendMetric("t2", 0.46, None, None),
            TrendMetric("t4", 0.46, 0.51, (0.00, 0.01)),
            TrendMetric("t8", 0.47, 0.52, (0.01, 0.01)),
            TrendMetric("t11", 0.46, 0.51, (0.00, 0.00)),
        ),
        ConfirmationMetric(0.51, 0.47, (0.52, 0.50), 0.00, (0.00, 0.00)),
    ),
    "early": Scenario(
        "early",
        "unambiguous two-seat regression; sole t8 early No-Go fires",
        (
            TrendMetric("t2", 0.50, None, None),
            TrendMetric("t4", 0.47, 0.48, (-0.02, -0.03)),
            TrendMetric("t8", 0.44, 0.44, (-0.05, -0.07)),
            TrendMetric("t11", 0.44, 0.44, (-0.05, -0.07)),
        ),
        ConfirmationMetric(0.44, 0.39, (0.45, 0.43), -0.06, (-0.05, -0.07)),
    ),
    "invalid": Scenario(
        "invalid",
        "a t4 observation-closure mismatch invalidates infrastructure evidence",
        (
            TrendMetric("t2", 0.44, None, None),
            TrendMetric("t4", 0.46, 0.53, (0.01, 0.03)),
            TrendMetric("t8", 0.49, 0.56, (0.04, 0.06)),
            TrendMetric("t11", 0.52, 0.58, (0.07, 0.09)),
        ),
        ConfirmationMetric(0.58, 0.53, (0.57, 0.59), 0.06, (0.04, 0.05)),
        invalid_stage="t4_trend",
        invalid_reason="observation-closure action mismatch",
    ),
    "overrun": Scenario(
        "overrun",
        "valid strength signal, but one-shot confirmation overruns 12 hours",
        (
            TrendMetric("t2", 0.44, None, None),
            TrendMetric("t4", 0.46, 0.53, (0.01, 0.03)),
            TrendMetric("t8", 0.49, 0.56, (0.04, 0.06)),
            TrendMetric("t11", 0.52, 0.58, (0.07, 0.09)),
        ),
        ConfirmationMetric(0.58, 0.53, (0.57, 0.59), 0.06, (0.04, 0.05)),
        confirmation_extra_minutes=10,
    ),
}


@dataclass(frozen=True)
class ExperimentState:
    scenario_key: str = "go"
    stage_index: int = 0
    elapsed_minutes: int = 0
    generations: int = 0
    self_play_games: int = 0
    learner_steps: int = 0
    checkpoints: tuple[str, ...] = ()
    metric_events: tuple[str, ...] = ()
    artifacts: tuple[str, ...] = ()
    verdict: str = "RUNNING"
    reason: str = "waiting for runtime gate"
    last_event: str = "prototype initialized; no real work has run"

    @property
    def scenario(self) -> Scenario:
        return SCENARIOS[self.scenario_key]

    @property
    def next_stage(self) -> Stage | None:
        if self.stage_index >= len(STAGES) or self.verdict != "RUNNING":
            return None
        return STAGES[self.stage_index]


def reset(scenario_key: str = "go") -> ExperimentState:
    if scenario_key not in SCENARIOS:
        raise ValueError("preset must be go, flat, early, invalid, or overrun")
    return ExperimentState(
        scenario_key=scenario_key,
        reason=f"preset={scenario_key}; ready to start",
        last_event=f"selected scenario: {SCENARIOS[scenario_key].description}",
    )


def _format_trend(metric: TrendMetric) -> str:
    direct = "baseline" if metric.direct_vs_t2 is None else f"vs-t2={metric.direct_vs_t2:.2f}"
    return f"{metric.checkpoint}: vs-OneStep={metric.vs_one_step:.2f}, {direct}"


def _early_no_go(scenario: Scenario) -> bool:
    t2 = scenario.trend[0]
    t8 = scenario.trend[2]
    return (
        t8.direct_vs_t2 is not None
        and t8.direct_vs_t2 <= 0.45
        and t8.vs_one_step - t2.vs_one_step <= -0.05
        and t8.direct_seat_deltas is not None
        and all(delta < 0 for delta in t8.direct_seat_deltas)
    )


def final_gate_results(scenario: Scenario) -> tuple[tuple[str, bool], ...]:
    confirmation = scenario.confirmation
    scores = [metric.vs_one_step for metric in scenario.trend]
    adjacent = [right - left for left, right in zip(scores, scores[1:])]
    direct_gate = (
        confirmation.direct_vs_t2 >= 0.55
        and confirmation.direct_ci_lower > 0.50
        and all(score > 0.50 for score in confirmation.direct_seats)
    )
    one_step_gate = (
        confirmation.one_step_delta >= 0.03
        and all(delta >= -0.01 for delta in confirmation.one_step_seat_deltas)
    )
    trend_gate = (
        sum(delta > 0 for delta in adjacent) >= 2
        and scores[-1] - scores[0] >= 0.03
        and all(delta >= -0.03 for delta in adjacent)
    )
    return (
        ("confirmation t11 directly beats t2", direct_gate),
        ("relative OneStep improvement", one_step_gate),
        ("t2/t4/t8/t11 trend", trend_gate),
    )


def advance(state: ExperimentState) -> ExperimentState:
    stage = state.next_stage
    if stage is None:
        return state
    scenario = state.scenario
    duration = stage.duration
    if stage.key == "confirmation":
        duration += scenario.confirmation_extra_minutes
    elapsed = state.elapsed_minutes + duration

    if elapsed > TOTAL_MINUTES:
        return replace(
            state,
            stage_index=state.stage_index + 1,
            elapsed_minutes=elapsed,
            verdict="INVALID",
            reason=f"12-hour wall clock exceeded by {elapsed - TOTAL_MINUTES} minute(s)",
            last_event=f"{stage.title} overran the sealed deadline",
        )

    artifacts = state.artifacts + (stage.output,)
    generations = state.generations + stage.generations
    games = state.self_play_games + stage.generations * 256
    learner_steps = state.learner_steps + stage.generations * 64
    checkpoints = state.checkpoints
    metric_events = state.metric_events

    checkpoint_by_stage = {
        "t2_freeze": "t2",
        "t4_freeze": "t4",
        "t8_freeze": "t8",
        "t11_freeze": "t11",
    }
    if stage.key in checkpoint_by_stage:
        checkpoints += (checkpoint_by_stage[stage.key],)

    trend_by_stage = {
        "t2_trend": scenario.trend[0],
        "t4_trend": scenario.trend[1],
        "t8_trend": scenario.trend[2],
        "t11_trend": scenario.trend[3],
    }
    if stage.key in trend_by_stage:
        metric_events += (_format_trend(trend_by_stage[stage.key]),)

    next_state = replace(
        state,
        stage_index=state.stage_index + 1,
        elapsed_minutes=elapsed,
        generations=generations,
        self_play_games=games,
        learner_steps=learner_steps,
        checkpoints=checkpoints,
        metric_events=metric_events,
        artifacts=artifacts,
        reason="protocol valid; continue without tuning",
        last_event=f"completed {stage.title}; wrote {stage.output}",
    )

    if scenario.invalid_stage == stage.key:
        return replace(
            next_state,
            verdict="INVALID",
            reason=scenario.invalid_reason or "protocol failure",
            last_event=f"stopped at {stage.title}: {scenario.invalid_reason}",
        )

    if stage.key == "t8_trend" and _early_no_go(scenario):
        return replace(
            next_state,
            verdict="NO-GO",
            reason="sole t8 early-stop gate: direct<=0.45, OneStep delta<=-0.05, both seats down",
            last_event="training stopped at the pre-registered t8 regression gate",
        )

    if stage.key == "confirmation":
        gates = final_gate_results(scenario)
        metric_events += tuple(
            f"{'PASS' if passed else 'FAIL'} {name}" for name, passed in gates
        )
        next_state = replace(
            next_state,
            metric_events=metric_events,
            reason="confirmation read once; verdict awaits mechanical report",
        )

    if stage.key == "report":
        gates = final_gate_results(scenario)
        passed = all(result for _, result in gates)
        return replace(
            next_state,
            verdict="GO" if passed else "NO-GO",
            reason="all three strength gates passed" if passed else "valid run, at least one strength gate failed",
            last_event="sealed rapid-report.json with the mechanical verdict",
        )

    return next_state


def run_to_terminal(state: ExperimentState) -> ExperimentState:
    while state.verdict == "RUNNING" and state.next_stage is not None:
        state = advance(state)
    return state
