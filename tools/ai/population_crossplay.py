from __future__ import annotations

import hashlib
import json
import math
import subprocess
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, Mapping, Sequence

from tools.ai.neural_search.bundle import BundleError, load_bundle
from tools.ai.neural_search.split import semantic_sha256
from tools.ai.ppo.evaluation import (
    POLICY_FIELDS,
    PROTOCOL_FIELDS,
    EvaluationError,
    summarize_runner_output,
)


ROOT = Path(__file__).resolve().parents[2]
RUN_CONTRACT_ID = "learner-population-crossplay-v1"
DEVELOPMENT_REPORT_CONTRACT_ID = (
    "learner-population-crossplay-v1-development-report-v1"
)
CONFIRMATION_PLAN_CONTRACT_ID = (
    "learner-population-crossplay-v1-confirmation-plan-v1"
)
CONFIRMATION_REPORT_CONTRACT_ID = (
    "learner-population-crossplay-v1-confirmation-report-v1"
)
PINNED_IMAGE = "seven-wonders-duel-dgx:25.11-v1"
PINNED_IMAGE_ID = (
    "sha256:5eaae3d547b5b7fcb2e3bffb47eb51b320ca3f4ea639cec9fead199c3444fa13"
)

DEVELOPMENT_EVALUATION_SET = "learner-population-crossplay-v1-development"
DEVELOPMENT_ROOT_START = 57_216
DEVELOPMENT_ROOT_COUNT = 64
CONFIRMATION_EVALUATION_SET = "learner-population-crossplay-v1-confirmation"
CONFIRMATION_ROOT_START = 57_280
CONFIRMATION_ROOT_COUNT = 64
EVALUATION_WORKERS = 3
ROOT_BATCH_SIZE = 1

POLICY_ORDER = ("g0", "g1", "g2", "g3", "g4", "frozen-v6")
MODES = ("raw", "bundle")
ANCHORS = ("greedy:v1", "one_step:v1")
DECISION_P95_LIMIT_NS = 500_000_000
DECISION_MAX_LIMIT_NS = 5_000_000_000
RSS_LIMIT_KB = 4 * 1024 * 1024
REGRET_MATCHING_ITERATIONS = 100_000
REGRET_MATCHING_EXPLORATION = 1e-6
CONFIRMATION_REASONS = frozenset(
    (
        "suspected-simple-cycle",
        "historical-beats-frozen-v6",
        "raw-bundle-direction-disagreement",
    )
)
EMPTY_CONFIRMATION_REASON = "no population signal met the frozen confirmation rule"


class PopulationCrossplayError(RuntimeError):
    pass


@dataclass(frozen=True)
class FrozenPolicy:
    name: str
    bundle_path: str
    bundle_sha256: str
    bundle_id: int
    model_sha256: str
    raw_id: int


FROZEN_POLICIES = (
    FrozenPolicy(
        name="g0",
        bundle_path=(
            "artifacts/ai-training/rapid-da-is-exit-v2/seed-20260803-v3/"
            "warm-start/bundle"
        ),
        bundle_sha256=(
            "41be5a08402cdf405d767783c6a3d121e88610ecbbfa5d937db8c601f0d0a776"
        ),
        bundle_id=4_737_322_849_523_261_248,
        model_sha256=(
            "0492c241db22e627d8c1a8026483d6b2726fc38bf293b66db09033b48d3fda6c"
        ),
        raw_id=329_539_310_856_627_751,
    ),
    FrozenPolicy(
        name="g1",
        bundle_path=(
            "artifacts/ai-training/rapid-da-is-exit-v2/seed-20260803-v3/"
            "generations/generation-000001/bundle"
        ),
        bundle_sha256=(
            "d0f721e015987b391f15ada23ad92e680e94ce073c5c07b81c26ca84d2156426"
        ),
        bundle_id=15_057_541_125_455_248_185,
        model_sha256=(
            "102901a76a6fcf8a9c7e937e668cfbeb02c49d06d05aee8399f1e12f8ce37e3f"
        ),
        raw_id=1_164_463_797_208_862_602,
    ),
    FrozenPolicy(
        name="g2",
        bundle_path=(
            "artifacts/ai-training/rapid-da-is-exit-v2/seed-20260803-v3/"
            "generations/generation-000002/bundle"
        ),
        bundle_sha256=(
            "e0067320f9bd0426206d2858455861f3989d38fb2a8cea2d4b5f48c655ddf908"
        ),
        bundle_id=16_142_716_499_822_183_462,
        model_sha256=(
            "3cc339d91ef7d49373e6838fd2b99d22c5d351237a9c75c26ff972229ace499d"
        ),
        raw_id=4_378_406_867_424_498_835,
    ),
    FrozenPolicy(
        name="g3",
        bundle_path=(
            "artifacts/ai-training/rapid-da-is-exit-v2/seed-20260803-v3/"
            "generations/generation-000003/bundle"
        ),
        bundle_sha256=(
            "04ac26c21e88416a835d18d8c4245a160631b426581f8f1d1cd11090d4e360aa"
        ),
        bundle_id=336_686_687_323_701_610,
        model_sha256=(
            "8c5f5d341b7cd136eae54a0f5325a7120f25c3a0586bb9332c604005f40c3a51"
        ),
        raw_id=10_114_905_766_478_270_774,
    ),
    FrozenPolicy(
        name="g4",
        bundle_path=(
            "artifacts/ai-training/rapid-da-is-exit-v2/seed-20260803-v3/"
            "generations/generation-000004/bundle"
        ),
        bundle_sha256=(
            "a8a214fd72e1b584c4777daf9f237db74c00109f8f5234707e2226bd95e88454"
        ),
        bundle_id=12_151_297_823_385_695_620,
        model_sha256=(
            "2de82ff71c2931fde5c5e6ed0b52d38aa6fae59b503d3813e0091da4d2cc1fea"
        ),
        raw_id=3_307_946_664_679_518_717,
    ),
    FrozenPolicy(
        name="frozen-v6",
        bundle_path=(
            "artifacts/ai-training/rapid-v6-multigeneration-recovery/"
            "seed-20260803-v1/training/bundle"
        ),
        bundle_sha256=(
            "a5432019bfae41c11b3376f84aba35624bbd08f5e4161432443278608ee95b31"
        ),
        bundle_id=11_908_397_134_659_862_977,
        model_sha256=(
            "9c2740f4fba26b1f2e74eb4184b6eac3cf5cb0ccbe8627e6c36365a3ed493071"
        ),
        raw_id=11_252_033_614_946_396_959,
    ),
)
POLICY_BY_NAME = {policy.name: policy for policy in FROZEN_POLICIES}


@dataclass(frozen=True, order=True)
class ComparisonTask:
    mode: str
    candidate: str
    opponent: str

    def __post_init__(self) -> None:
        if self.mode not in MODES:
            raise PopulationCrossplayError("cross-play task mode is invalid")
        if self.candidate not in POLICY_BY_NAME:
            raise PopulationCrossplayError("cross-play candidate is invalid")
        if self.opponent not in POLICY_BY_NAME and self.opponent not in ANCHORS:
            raise PopulationCrossplayError("cross-play opponent is invalid")
        if self.candidate == self.opponent:
            raise PopulationCrossplayError("cross-play diagonal task is forbidden")

    @property
    def key(self) -> tuple[str, str, str]:
        return (self.mode, self.candidate, self.opponent)

    @property
    def slug(self) -> str:
        clean = lambda value: value.replace(":", "-").replace("_", "-")
        return f"{clean(self.candidate)}-vs-{clean(self.opponent)}"

    def manifest(self, *, stage: str) -> dict[str, object]:
        evaluation_set, root_start, root_count = stage_roots(stage)
        return {
            "mode": self.mode,
            "candidate": self.candidate,
            "opponent": self.opponent,
            "evaluation_set": evaluation_set,
            "root_start": root_start,
            "root_count": root_count,
            "root_batch_size": ROOT_BATCH_SIZE,
            "evaluation_workers": EVALUATION_WORKERS,
            "output": (
                f"{stage}/{self.mode}/{self.slug}/report.json"
                if stage == "development"
                else f"confirmation/{self.mode}/{self.slug}/report.json"
            ),
        }


@dataclass(frozen=True)
class PairObservation:
    mode: str
    candidate: str
    opponent: str
    paired_mean: float
    paired_interval: tuple[float, float]
    seat_means: tuple[float, float]
    wins_draws_losses: tuple[int, int, int] = (0, 0, 0)
    terminal_counts: tuple[tuple[str, int], ...] = ()
    candidate_p95_ns: float = 0.0
    candidate_max_ns: float = 0.0
    opponent_p95_ns: float = 0.0
    opponent_max_ns: float = 0.0
    peak_rss_kb: int = 0
    canonical_result_sha256: str = ""
    report_sha256: str = ""

    @property
    def task(self) -> ComparisonTask:
        return ComparisonTask(self.mode, self.candidate, self.opponent)


def stage_roots(stage: str) -> tuple[str, int, int]:
    if stage == "development":
        return (
            DEVELOPMENT_EVALUATION_SET,
            DEVELOPMENT_ROOT_START,
            DEVELOPMENT_ROOT_COUNT,
        )
    if stage == "confirmation":
        return (
            CONFIRMATION_EVALUATION_SET,
            CONFIRMATION_ROOT_START,
            CONFIRMATION_ROOT_COUNT,
        )
    raise PopulationCrossplayError("cross-play stage is invalid")


def canonical_sha256(value: object) -> str:
    return semantic_sha256(value)


def _is_sha256(value: object) -> bool:
    return (
        isinstance(value, str)
        and len(value) == 64
        and all(character in "0123456789abcdef" for character in value)
    )


def _confirmation_selection_rule() -> dict[str, object]:
    return {
        "suspected_edge": {
            "paired_mean_at_least": 0.55,
            "both_seat_means_strictly_greater_than": 0.50,
        },
        "reasons": sorted(CONFIRMATION_REASONS),
        "direction_disagreement_absolute_margin_at_least": 0.05,
    }


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as source:
        while chunk := source.read(1024 * 1024):
            digest.update(chunk)
    return digest.hexdigest()


def development_tasks() -> tuple[ComparisonTask, ...]:
    result = []
    for mode in MODES:
        for left_index, candidate in enumerate(POLICY_ORDER):
            for opponent in POLICY_ORDER[left_index + 1 :]:
                result.append(ComparisonTask(mode, candidate, opponent))
        for candidate in POLICY_ORDER:
            for opponent in ANCHORS:
                result.append(ComparisonTask(mode, candidate, opponent))
    if len(result) != 54 or len({task.key for task in result}) != 54:
        raise PopulationCrossplayError("development task inventory is incomplete")
    return tuple(result)


def _policy_token(policy: FrozenPolicy, mode: str, root: Path) -> Path:
    bundle = (root / policy.bundle_path).resolve()
    return bundle / "policy.ts" if mode == "raw" else bundle


def task_endpoint(
    name: str, mode: str, *, root: Path = ROOT
) -> tuple[Path | str, int | None]:
    if name in ANCHORS:
        return name, None
    policy = POLICY_BY_NAME[name]
    policy_id = policy.raw_id if mode == "raw" else policy.bundle_id
    return _policy_token(policy, mode, Path(root).resolve()), policy_id


def validate_inventory(*, root: Path = ROOT) -> dict[str, object]:
    root = Path(root).resolve()
    policies = {}
    shared_contract = None
    for policy in FROZEN_POLICIES:
        if policy.raw_id != int(policy.model_sha256[:16], 16):
            raise PopulationCrossplayError(f"{policy.name} raw policy ID differs")
        if policy.bundle_id != int(policy.bundle_sha256[:16], 16):
            raise PopulationCrossplayError(f"{policy.name} bundle policy ID differs")
        bundle = (root / policy.bundle_path).resolve()
        try:
            manifest = load_bundle(bundle, root=root)
        except (BundleError, OSError) as error:
            raise PopulationCrossplayError(
                f"{policy.name} bundle validation failed: {error}"
            ) from error
        model = bundle / "policy.ts"
        manifest_path = bundle / "manifest.json"
        if (
            not bundle.is_relative_to(root)
            or manifest["bundle_sha256"] != policy.bundle_sha256
            or int(manifest["policy_id"]) != policy.bundle_id
            or manifest["model"]["sha256"] != policy.model_sha256
            or manifest["search"].get("id") != "release-search-v1"
            or manifest["candidate_kind"] != "neural_search_deterministic"
            or file_sha256(model) != policy.model_sha256
        ):
            raise PopulationCrossplayError(f"{policy.name} frozen identity differs")
        comparison_contract = {
            "schema_version": manifest["schema_version"],
            "candidate_kind": manifest["candidate_kind"],
            "algorithm_id": manifest["algorithm_id"],
            "model": {
                key: value
                for key, value in manifest["model"].items()
                if key != "sha256"
            },
            "search": manifest["search"],
            "belief_proposal": manifest["belief_proposal"],
            "rng": manifest["rng"],
            "targets": manifest["targets"],
            "contracts": manifest["contracts"],
        }
        comparison_sha256 = canonical_sha256(comparison_contract)
        if shared_contract is None:
            shared_contract = comparison_sha256
        if comparison_sha256 != shared_contract:
            raise PopulationCrossplayError("frozen policy runtime contracts differ")
        policies[policy.name] = {
            "bundle_path": policy.bundle_path,
            "bundle_sha256": policy.bundle_sha256,
            "bundle_id": policy.bundle_id,
            "model_sha256": policy.model_sha256,
            "raw_id": policy.raw_id,
            "manifest_file_sha256": file_sha256(manifest_path),
            "model_file_sha256": file_sha256(model),
            "comparison_contract_sha256": comparison_sha256,
        }
    result = {
        "policy_order": list(POLICY_ORDER),
        "comparison_contract_sha256": shared_contract,
        "policies": policies,
    }
    result["inventory_sha256"] = canonical_sha256(result)
    return result


def _description_policy(value: Mapping[str, object], prefix: str) -> dict[str, object]:
    return {
        field: value[f"{prefix}_{field}"]
        for field in POLICY_FIELDS
    }


def describe_inventory(
    runner: Path, *, root: Path = ROOT
) -> dict[str, object]:
    runner = Path(runner).resolve()
    if not runner.is_file() or runner.is_symlink():
        raise PopulationCrossplayError("evaluation runner is missing or symlinked")
    runner_sha256 = file_sha256(runner)
    descriptions = {}
    protocol = None
    expected_fields = set(PROTOCOL_FIELDS)
    for prefix in ("candidate", "opponent"):
        expected_fields.update(f"{prefix}_{field}" for field in POLICY_FIELDS)
    for mode in MODES:
        descriptions[mode] = {}
        for policy in FROZEN_POLICIES:
            token, policy_id = task_endpoint(policy.name, mode, root=root)
            option = (
                "--candidate-bundle"
                if mode == "bundle"
                else "--candidate-logits"
            )
            completed = subprocess.run(
                [
                    str(runner),
                    "--describe-policies",
                    "true",
                    option,
                    str(token),
                    "--candidate-id",
                    str(policy_id),
                    "--opponent",
                    "greedy:v1",
                ],
                capture_output=True,
                text=True,
            )
            if completed.returncode != 0:
                detail = completed.stderr.strip() or completed.stdout.strip()
                raise PopulationCrossplayError(
                    "runner policy description failed for "
                    f"{mode}/{policy.name}: {detail}"
                )
            try:
                value = json.loads(completed.stdout)
            except json.JSONDecodeError as error:
                raise PopulationCrossplayError(
                    f"runner policy description is invalid for {mode}/{policy.name}"
                ) from error
            if not isinstance(value, dict) or set(value) != expected_fields:
                raise PopulationCrossplayError("runner description fields differ")
            current_protocol = {field: value[field] for field in PROTOCOL_FIELDS}
            if protocol is None:
                protocol = current_protocol
            if current_protocol != protocol:
                raise PopulationCrossplayError(
                    "runner protocol changed across descriptions"
                )
            candidate = _description_policy(value, "candidate")
            opponent = _description_policy(value, "opponent")
            expected_hash = (
                policy.model_sha256[:16]
                if mode == "raw"
                else policy.bundle_sha256
            )
            expected_kind = (
                "torchscript_logits_stochastic"
                if mode == "raw"
                else "neural_search_deterministic"
            )
            expected_contract = None if mode == "raw" else policy.bundle_sha256
            if (
                candidate["id"] != policy_id
                or candidate["token"] != str(token)
                or candidate["policy_hash"] != expected_hash
                or candidate["policy_kind"] != expected_kind
                or candidate["policy_contract_sha256"] != expected_contract
                or candidate["policy_canonical_bytes"] is not None
                or opponent["token"] != "greedy:v1"
                or opponent["policy_kind"] != "builtin_deterministic"
            ):
                raise PopulationCrossplayError(
                    f"runner identity differs for {mode}/{policy.name}"
                )
            descriptions[mode][policy.name] = candidate
    if file_sha256(runner) != runner_sha256:
        raise PopulationCrossplayError("evaluation runner changed during description")
    result = {
        "runner_sha256": runner_sha256,
        "protocol": protocol,
        "policies": descriptions,
    }
    result["description_sha256"] = canonical_sha256(result)
    return result


def _report_endpoint(
    report: Mapping[str, object], prefix: str
) -> dict[str, object]:
    return {
        field: report[f"{prefix}_{field}"]
        for field in POLICY_FIELDS
    }


def _validate_report_endpoint(
    report: Mapping[str, object],
    prefix: str,
    name: str,
    mode: str,
    *,
    root: Path,
) -> None:
    metadata = _report_endpoint(report, prefix)
    artifact = report[f"{prefix}_artifact_sha256"]
    if name in ANCHORS:
        if (
            metadata["token"] != name
            or metadata["policy_kind"] != "builtin_deterministic"
            or artifact is not None
        ):
            raise PopulationCrossplayError(f"{prefix} anchor identity differs")
        return
    policy = POLICY_BY_NAME[name]
    token, policy_id = task_endpoint(name, mode, root=root)
    expected_hash = policy.model_sha256[:16] if mode == "raw" else policy.bundle_sha256
    expected_kind = (
        "torchscript_logits_stochastic"
        if mode == "raw"
        else "neural_search_deterministic"
    )
    expected_contract = None if mode == "raw" else policy.bundle_sha256
    expected_artifact = policy.model_sha256 if mode == "raw" else policy.bundle_sha256
    if (
        metadata["id"] != policy_id
        or metadata["token"] != str(token)
        or metadata["policy_hash"] != expected_hash
        or metadata["policy_kind"] != expected_kind
        or metadata["policy_contract_sha256"] != expected_contract
        or metadata["policy_canonical_bytes"] is not None
        or artifact != expected_artifact
    ):
        raise PopulationCrossplayError(f"{prefix} frozen policy identity differs")


def validate_cell_report(
    report: Mapping[str, object],
    task: ComparisonTask,
    *,
    stage: str,
    root: Path = ROOT,
    expected_runner_sha256: str | None = None,
    expected_protocol: Mapping[str, object] | None = None,
) -> PairObservation:
    if not isinstance(report, Mapping):
        raise PopulationCrossplayError("cross-play cell report is not an object")
    expected_fields = {
        "runner_sha256",
        "manifest_sha256",
        "candidate_artifact_sha256",
        "opponent_artifact_sha256",
        "evaluation_set",
        "root_start",
        "root_count",
        "peak_rss_kb",
        "games",
        "summary",
        "report_sha256",
        *PROTOCOL_FIELDS,
    }
    for prefix in ("candidate", "opponent"):
        expected_fields.update(f"{prefix}_{field}" for field in POLICY_FIELDS)
    if set(report) != expected_fields:
        raise PopulationCrossplayError("cross-play cell report fields differ")
    identity = {
        key: value for key, value in report.items() if key != "report_sha256"
    }
    if report["report_sha256"] != semantic_sha256(identity):
        raise PopulationCrossplayError("cross-play cell report SHA256 differs")
    evaluation_set, root_start, root_count = stage_roots(stage)
    if (
        report["evaluation_set"] != evaluation_set
        or report["root_start"] != root_start
        or report["root_count"] != root_count
    ):
        raise PopulationCrossplayError("cross-play cell root domain differs")
    if (
        expected_runner_sha256 is not None
        and report["runner_sha256"] != expected_runner_sha256
    ):
        raise PopulationCrossplayError("cross-play cell runner identity differs")
    for field in ("runner_sha256", "manifest_sha256"):
        value = report[field]
        if (
            not isinstance(value, str)
            or len(value) != 64
            or any(character not in "0123456789abcdef" for character in value)
        ):
            raise PopulationCrossplayError(f"cross-play cell {field} is invalid")
    if expected_protocol is not None and {
        field: report[field] for field in PROTOCOL_FIELDS
    } != dict(expected_protocol):
        raise PopulationCrossplayError("cross-play cell protocol identity differs")
    try:
        verified = summarize_runner_output(dict(identity))
    except EvaluationError as error:
        raise PopulationCrossplayError(
            f"cross-play cell runner evidence is invalid: {error}"
        ) from error
    if canonical_sha256(report["summary"]) != canonical_sha256(verified):
        raise PopulationCrossplayError("cross-play cell cached summary differs")
    _validate_report_endpoint(
        report, "candidate", task.candidate, task.mode, root=Path(root).resolve()
    )
    _validate_report_endpoint(
        report, "opponent", task.opponent, task.mode, root=Path(root).resolve()
    )
    peak_rss_kb = report["peak_rss_kb"]
    if (
        not isinstance(peak_rss_kb, int)
        or isinstance(peak_rss_kb, bool)
        or not 0 < peak_rss_kb < RSS_LIMIT_KB
    ):
        raise PopulationCrossplayError("cross-play cell peak RSS gate failed")
    timings = verified["timings_ns"]
    for side in ("candidate", "opponent"):
        decision = timings[side]["decision"]
        if (
            decision["p95"] > DECISION_P95_LIMIT_NS
            or decision["max"] >= DECISION_MAX_LIMIT_NS
        ):
            raise PopulationCrossplayError(
                f"cross-play cell {side} decision timing gate failed"
            )
    summary = verified
    return PairObservation(
        mode=task.mode,
        candidate=task.candidate,
        opponent=task.opponent,
        paired_mean=float(summary["paired_mean_score"]),
        paired_interval=tuple(summary["paired_confidence_interval_95"]),
        seat_means=(
            float(summary["by_seat"]["0"]["mean_score"]),
            float(summary["by_seat"]["1"]["mean_score"]),
        ),
        wins_draws_losses=tuple(summary["wins_draws_losses"]),
        terminal_counts=tuple(sorted(summary["terminal_counts"].items())),
        candidate_p95_ns=float(timings["candidate"]["decision"]["p95"]),
        candidate_max_ns=float(timings["candidate"]["decision"]["max"]),
        opponent_p95_ns=float(timings["opponent"]["decision"]["p95"]),
        opponent_max_ns=float(timings["opponent"]["decision"]["max"]),
        peak_rss_kb=peak_rss_kb,
        canonical_result_sha256=summary["canonical_result_sha256"],
        report_sha256=report["report_sha256"],
    )


def observation_evidence(observation: PairObservation) -> dict[str, object]:
    return {
        "mode": observation.mode,
        "candidate": observation.candidate,
        "opponent": observation.opponent,
        "paired_mean_score": observation.paired_mean,
        "paired_confidence_interval_95": list(observation.paired_interval),
        "by_seat": {
            "0": observation.seat_means[0],
            "1": observation.seat_means[1],
        },
        "wins_draws_losses": list(observation.wins_draws_losses),
        "terminal_counts": dict(observation.terminal_counts),
        "decision_timing_ns": {
            "candidate": {
                "p95": observation.candidate_p95_ns,
                "max": observation.candidate_max_ns,
            },
            "opponent": {
                "p95": observation.opponent_p95_ns,
                "max": observation.opponent_max_ns,
            },
        },
        "peak_rss_kb": observation.peak_rss_kb,
        "canonical_result_sha256": observation.canonical_result_sha256,
        "report_sha256": observation.report_sha256,
    }


def _require_score(value: float, name: str) -> float:
    if (
        isinstance(value, bool)
        or not isinstance(value, (int, float))
        or not math.isfinite(value)
        or not 0.0 <= value <= 1.0
    ):
        raise PopulationCrossplayError(f"{name} is not a finite score")
    return float(value)


def oriented_scores(
    observation: PairObservation, source: str, target: str
) -> tuple[float, tuple[float, float]]:
    mean = _require_score(observation.paired_mean, "paired mean")
    seats = tuple(
        _require_score(value, "seat mean") for value in observation.seat_means
    )
    if (source, target) == (observation.candidate, observation.opponent):
        return mean, seats
    if (source, target) == (observation.opponent, observation.candidate):
        return 1.0 - mean, (1.0 - seats[1], 1.0 - seats[0])
    raise PopulationCrossplayError("observation does not cover oriented pair")


def regret_matching(
    payoff_matrix: Sequence[Sequence[float]],
    *,
    iterations: int = REGRET_MATCHING_ITERATIONS,
    exploration: float = REGRET_MATCHING_EXPLORATION,
) -> dict[str, object]:
    if (
        not isinstance(iterations, int)
        or isinstance(iterations, bool)
        or iterations <= 0
        or isinstance(exploration, bool)
        or not isinstance(exploration, (int, float))
        or not math.isfinite(exploration)
        or not 0.0 <= exploration < 1.0
    ):
        raise PopulationCrossplayError("regret-matching parameters are invalid")
    size = len(payoff_matrix)
    if size == 0 or any(len(row) != size for row in payoff_matrix):
        raise PopulationCrossplayError("payoff matrix must be non-empty and square")
    matrix = []
    for row in payoff_matrix:
        converted = []
        for value in row:
            if (
                isinstance(value, bool)
                or not isinstance(value, (int, float))
                or not math.isfinite(value)
            ):
                raise PopulationCrossplayError("payoff matrix must be finite")
            converted.append(float(value))
        matrix.append(converted)

    def strategy(regrets: Sequence[float]) -> list[float]:
        positive = [max(0.0, value) for value in regrets]
        total = math.fsum(positive)
        base = (
            [value / total for value in positive]
            if total > 0.0
            else [1.0 / size] * size
        )
        return [
            (1.0 - exploration) * value + exploration / size
            for value in base
        ]

    row_regrets = [0.0] * size
    column_regrets = [0.0] * size
    row_sum = [0.0] * size
    column_sum = [0.0] * size
    for _ in range(iterations):
        row_strategy = strategy(row_regrets)
        column_strategy = strategy(column_regrets)
        for index in range(size):
            row_sum[index] += row_strategy[index]
            column_sum[index] += column_strategy[index]
        pure_row_values = [
            math.fsum(matrix[row][column] * column_strategy[column]
                      for column in range(size))
            for row in range(size)
        ]
        pure_column_values = [
            math.fsum(row_strategy[row] * matrix[row][column]
                      for row in range(size))
            for column in range(size)
        ]
        value = math.fsum(
            row_strategy[row] * pure_row_values[row] for row in range(size)
        )
        for index in range(size):
            row_regrets[index] += pure_row_values[index] - value
            column_regrets[index] += value - pure_column_values[index]
    row_average = [value / iterations for value in row_sum]
    column_average = [value / iterations for value in column_sum]
    lower = min(
        math.fsum(row_average[row] * matrix[row][column]
                  for row in range(size))
        for column in range(size)
    )
    upper = max(
        math.fsum(matrix[row][column] * column_average[column]
                  for column in range(size))
        for row in range(size)
    )
    empirical = math.fsum(
        row_average[row]
        * matrix[row][column]
        * column_average[column]
        for row in range(size)
        for column in range(size)
    )
    tolerance = 1e-12
    if upper + tolerance < lower:
        raise PopulationCrossplayError("restricted saddle bounds are inconsistent")
    return {
        "algorithm": "deterministic-regret-matching-v1",
        "iterations": iterations,
        "exploration": float(exploration),
        "row_mixture": row_average,
        "column_mixture": column_average,
        "restricted_saddle_lower": lower,
        "restricted_saddle_upper": upper,
        "restricted_saddle_gap": max(0.0, upper - lower),
        "restricted_empirical_value": empirical,
    }


def validate_antisymmetric_payoff(
    payoff_matrix: Sequence[Sequence[float]], *, tolerance: float = 1e-12
) -> None:
    size = len(payoff_matrix)
    if size == 0 or any(len(row) != size for row in payoff_matrix):
        raise PopulationCrossplayError("population payoff matrix must be square")
    for row in range(size):
        for column in range(size):
            left = payoff_matrix[row][column]
            right = payoff_matrix[column][row]
            if (
                isinstance(left, bool)
                or isinstance(right, bool)
                or not isinstance(left, (int, float))
                or not isinstance(right, (int, float))
                or not math.isfinite(left)
                or not math.isfinite(right)
                or abs(float(left) + float(right)) > tolerance
            ):
                raise PopulationCrossplayError(
                    "population payoff matrix must be finite and antisymmetric"
                )


def simple_cycles(
    nodes: Sequence[str], edges: Iterable[tuple[str, str]]
) -> tuple[tuple[str, ...], ...]:
    order = {node: index for index, node in enumerate(nodes)}
    if len(order) != len(nodes):
        raise PopulationCrossplayError("cycle nodes must be unique")
    adjacency = {node: [] for node in nodes}
    for source, target in set(edges):
        if source not in order or target not in order or source == target:
            raise PopulationCrossplayError("cycle edge is invalid")
        adjacency[source].append(target)
    for targets in adjacency.values():
        targets.sort(key=order.__getitem__)
    cycles = set()
    for start in nodes:
        path = [start]
        visited = {start}

        def visit(current: str) -> None:
            for target in adjacency[current]:
                if target == start and len(path) >= 2:
                    if start == min(path, key=order.__getitem__):
                        cycles.add(tuple(path))
                elif target not in visited and order[target] >= order[start]:
                    visited.add(target)
                    path.append(target)
                    visit(target)
                    path.pop()
                    visited.remove(target)

        visit(start)
    return tuple(
        sorted(cycles, key=lambda cycle: tuple(order[node] for node in cycle))
    )


def _cycle_evidence(cycle: Sequence[str]) -> dict[str, object]:
    closed = [*cycle, cycle[0]]
    return {
        "nodes": closed,
        "edges": [
            {"source": source, "target": target}
            for source, target in zip(closed, closed[1:])
        ],
    }


def _validated_cycle(value: object) -> tuple[str, ...]:
    if not isinstance(value, Mapping) or set(value) != {"nodes", "edges"}:
        raise PopulationCrossplayError("confirmation cycle evidence is invalid")
    nodes = value["nodes"]
    if (
        not isinstance(nodes, list)
        or len(nodes) < 4
        or nodes[0] != nodes[-1]
        or any(node not in POLICY_BY_NAME for node in nodes)
        or len(set(nodes[:-1])) != len(nodes) - 1
    ):
        raise PopulationCrossplayError("confirmation cycle nodes are invalid")
    cycle = tuple(nodes[:-1])
    order = {name: index for index, name in enumerate(POLICY_ORDER)}
    if cycle[0] != min(cycle, key=order.__getitem__):
        raise PopulationCrossplayError("confirmation cycle is not canonical")
    if dict(value) != _cycle_evidence(cycle):
        raise PopulationCrossplayError("confirmation cycle edges differ")
    return cycle


def analyze_mode(
    mode: str, observations: Sequence[PairObservation]
) -> dict[str, object]:
    if mode not in MODES:
        raise PopulationCrossplayError("analysis mode is invalid")
    selected = [item for item in observations if item.mode == mode]
    expected_tasks = [task for task in development_tasks() if task.mode == mode]
    by_key = {item.task.key: item for item in selected}
    if len(by_key) != len(selected) or set(by_key) != {
        task.key for task in expected_tasks
    }:
        raise PopulationCrossplayError(f"{mode} observation matrix is incomplete")
    size = len(POLICY_ORDER)
    paired = [[0.5 if row == column else math.nan for column in range(size)]
              for row in range(size)]
    seat_zero = [[0.5 if row == column else math.nan for column in range(size)]
                 for row in range(size)]
    seat_one = [[0.5 if row == column else math.nan for column in range(size)]
                for row in range(size)]
    anchors = {name: {} for name in POLICY_ORDER}
    learned_observations = {}
    for observation in selected:
        if observation.opponent in ANCHORS:
            anchors[observation.candidate][observation.opponent] = {
                "paired_mean_score": observation.paired_mean,
                "by_seat": {
                    "0": observation.seat_means[0],
                    "1": observation.seat_means[1],
                },
                "paired_confidence_interval_95": list(
                    observation.paired_interval
                ),
            }
            continue
        left = POLICY_ORDER.index(observation.candidate)
        right = POLICY_ORDER.index(observation.opponent)
        if not left < right:
            raise PopulationCrossplayError("development learned pair order differs")
        learned_observations[
            (observation.candidate, observation.opponent)
        ] = observation
        for source, target, row, column in (
            (observation.candidate, observation.opponent, left, right),
            (observation.opponent, observation.candidate, right, left),
        ):
            mean, seats = oriented_scores(observation, source, target)
            paired[row][column] = mean
            seat_zero[row][column] = seats[0]
            seat_one[row][column] = seats[1]
    if any(not math.isfinite(value) for matrix in (paired, seat_zero, seat_one)
           for row in matrix for value in row):
        raise PopulationCrossplayError(f"{mode} payoff matrix has missing cells")
    if any(set(value) != set(ANCHORS) for value in anchors.values()):
        raise PopulationCrossplayError(f"{mode} anchor matrix is incomplete")
    advantage = [
        [2.0 * paired[row][column] - 1.0 for column in range(size)]
        for row in range(size)
    ]
    validate_antisymmetric_payoff(advantage)
    mixture = regret_matching(advantage)
    mixture["policy_order"] = list(POLICY_ORDER)
    suspected = []
    suspected_pairs = set()
    for left_index, left in enumerate(POLICY_ORDER):
        for right in POLICY_ORDER[left_index + 1 :]:
            observation = learned_observations[(left, right)]
            for source, target in ((left, right), (right, left)):
                mean, seats = oriented_scores(observation, source, target)
                if mean >= 0.55 and all(value > 0.50 for value in seats):
                    suspected_pairs.add((source, target))
                    suspected.append(
                        {
                            "source": source,
                            "target": target,
                            "paired_mean_score": mean,
                            "by_seat": {"0": seats[0], "1": seats[1]},
                        }
                    )
    cycles = simple_cycles(POLICY_ORDER, suspected_pairs)
    return {
        "mode": mode,
        "policy_order": list(POLICY_ORDER),
        "paired_score_matrix": paired,
        "seat_0_score_matrix": seat_zero,
        "seat_1_score_matrix": seat_one,
        "advantage_matrix": advantage,
        "anchors": anchors,
        "restricted_population_mixture": mixture,
        "suspected_edges": suspected,
        "suspected_simple_cycles": [_cycle_evidence(cycle) for cycle in cycles],
    }


def recommended_training_parent(
    raw_analysis: Mapping[str, object]
) -> dict[str, object]:
    if raw_analysis.get("mode") != "raw" or raw_analysis.get("policy_order") != list(
        POLICY_ORDER
    ):
        raise PopulationCrossplayError("raw parent analysis identity differs")
    matrix = raw_analysis["paired_score_matrix"]
    anchors = raw_analysis["anchors"]
    ranking = []
    for index, name in enumerate(POLICY_ORDER):
        worst = min(
            matrix[index][opponent]
            for opponent in range(len(POLICY_ORDER))
            if opponent != index
        )
        one_step = anchors[name]["one_step:v1"]["paired_mean_score"]
        greedy = anchors[name]["greedy:v1"]["paired_mean_score"]
        raw_id = POLICY_BY_NAME[name].raw_id
        ranking.append(
            {
                "policy": name,
                "worst_learned_paired_mean": worst,
                "one_step_paired_mean": one_step,
                "greedy_paired_mean": greedy,
                "raw_policy_id": raw_id,
            }
        )
    ranking.sort(
        key=lambda item: (
            -item["worst_learned_paired_mean"],
            -item["one_step_paired_mean"],
            -item["greedy_paired_mean"],
            item["raw_policy_id"],
        )
    )
    return {
        "selection_rule": "maximin-then-one-step-then-greedy-then-raw-id-v1",
        "selected": ranking[0]["policy"],
        "ranking": ranking,
    }


def _edge_set(analysis: Mapping[str, object]) -> set[tuple[str, str]]:
    return {
        (edge["source"], edge["target"])
        for edge in analysis["suspected_edges"]
    }


def _cycle_edge_set(analysis: Mapping[str, object]) -> set[tuple[str, str]]:
    return {
        (edge["source"], edge["target"])
        for cycle in analysis["suspected_simple_cycles"]
        for edge in cycle["edges"]
    }


def build_confirmation_plan(
    *,
    development_report_sha256: str,
    raw_analysis: Mapping[str, object],
    bundle_analysis: Mapping[str, object],
) -> dict[str, object]:
    if not _is_sha256(development_report_sha256):
        raise PopulationCrossplayError("development report SHA256 is invalid")
    if (
        raw_analysis.get("mode") != "raw"
        or bundle_analysis.get("mode") != "bundle"
        or raw_analysis.get("policy_order") != list(POLICY_ORDER)
        or bundle_analysis.get("policy_order") != list(POLICY_ORDER)
    ):
        raise PopulationCrossplayError("confirmation analysis identity differs")
    reasons: dict[ComparisonTask, set[str]] = {}

    def add(mode: str, source: str, target: str, reason: str) -> None:
        task = ComparisonTask(mode, source, target)
        reasons.setdefault(task, set()).add(reason)

    analyses = {"raw": raw_analysis, "bundle": bundle_analysis}
    for mode, analysis in analyses.items():
        suspected = _edge_set(analysis)
        for source, target in _cycle_edge_set(analysis):
            add(mode, source, target, "suspected-simple-cycle")
        for source in POLICY_ORDER[:-1]:
            if (source, "frozen-v6") in suspected:
                add(mode, source, "frozen-v6", "historical-beats-frozen-v6")
    raw_matrix = raw_analysis["paired_score_matrix"]
    bundle_matrix = bundle_analysis["paired_score_matrix"]
    for left_index, left in enumerate(POLICY_ORDER):
        for right_index in range(left_index + 1, len(POLICY_ORDER)):
            right = POLICY_ORDER[right_index]
            raw_score = raw_matrix[left_index][right_index]
            bundle_score = bundle_matrix[left_index][right_index]
            if (
                abs(raw_score - 0.5) >= 0.05
                and abs(bundle_score - 0.5) >= 0.05
                and (raw_score - 0.5) * (bundle_score - 0.5) < 0.0
            ):
                raw_edge = (left, right) if raw_score > 0.5 else (right, left)
                bundle_edge = (
                    (left, right) if bundle_score > 0.5 else (right, left)
                )
                add("raw", *raw_edge, "raw-bundle-direction-disagreement")
                add("bundle", *bundle_edge, "raw-bundle-direction-disagreement")
    tasks = [
        {
            **task.manifest(stage="confirmation"),
            "reasons": sorted(reasons[task]),
        }
        for task in sorted(
            reasons,
            key=lambda item: (
                MODES.index(item.mode),
                POLICY_ORDER.index(item.candidate),
                POLICY_ORDER.index(item.opponent),
            ),
        )
    ]
    suspected_cycles = {
        mode: list(analyses[mode]["suspected_simple_cycles"])
        for mode in MODES
    }
    plan = {
        "contract_id": CONFIRMATION_PLAN_CONTRACT_ID,
        "schema_version": 1,
        "development_report_sha256": development_report_sha256,
        "selection_rule": _confirmation_selection_rule(),
        "evaluation_set": CONFIRMATION_EVALUATION_SET,
        "root_start": CONFIRMATION_ROOT_START,
        "root_count": CONFIRMATION_ROOT_COUNT,
        "tasks": tasks,
        "suspected_cycles": suspected_cycles,
        "confirmation_read": False,
        "empty_reason": None if tasks else EMPTY_CONFIRMATION_REASON,
    }
    plan["plan_sha256"] = semantic_sha256(plan)
    return plan


def confirmation_tasks(plan: Mapping[str, object]) -> tuple[ComparisonTask, ...]:
    expected_fields = {
        "contract_id",
        "schema_version",
        "development_report_sha256",
        "selection_rule",
        "evaluation_set",
        "root_start",
        "root_count",
        "tasks",
        "suspected_cycles",
        "confirmation_read",
        "empty_reason",
        "plan_sha256",
    }
    if not isinstance(plan, Mapping) or set(plan) != expected_fields:
        raise PopulationCrossplayError("confirmation plan fields differ")
    if (
        plan.get("contract_id") != CONFIRMATION_PLAN_CONTRACT_ID
        or plan.get("schema_version") != 1
        or not _is_sha256(plan.get("development_report_sha256"))
        or plan.get("selection_rule") != _confirmation_selection_rule()
        or plan.get("evaluation_set") != CONFIRMATION_EVALUATION_SET
        or plan.get("root_start") != CONFIRMATION_ROOT_START
        or plan.get("root_count") != CONFIRMATION_ROOT_COUNT
        or plan.get("confirmation_read") is not False
    ):
        raise PopulationCrossplayError("confirmation plan contract differs")
    identity = {key: value for key, value in plan.items() if key != "plan_sha256"}
    if plan.get("plan_sha256") != semantic_sha256(identity):
        raise PopulationCrossplayError("confirmation plan SHA256 differs")

    cycle_values = plan.get("suspected_cycles")
    if not isinstance(cycle_values, Mapping) or set(cycle_values) != set(MODES):
        raise PopulationCrossplayError("confirmation suspected cycles differ")
    order = {name: index for index, name in enumerate(POLICY_ORDER)}
    cycle_edges = {mode: set() for mode in MODES}
    for mode in MODES:
        values = cycle_values[mode]
        if not isinstance(values, list):
            raise PopulationCrossplayError("confirmation cycle list is invalid")
        cycles = [_validated_cycle(value) for value in values]
        expected_cycles = sorted(
            set(cycles), key=lambda cycle: tuple(order[node] for node in cycle)
        )
        if cycles != expected_cycles:
            raise PopulationCrossplayError("confirmation cycles are not canonical")
        for cycle in cycles:
            closed = (*cycle, cycle[0])
            cycle_edges[mode].update(zip(closed, closed[1:]))

    values = plan.get("tasks")
    if not isinstance(values, list):
        raise PopulationCrossplayError("confirmation task list is invalid")
    tasks = []
    task_reasons = {}
    for value in values:
        if not isinstance(value, Mapping):
            raise PopulationCrossplayError("confirmation task is invalid")
        task = ComparisonTask(
            value.get("mode"), value.get("candidate"), value.get("opponent")
        )
        if task.opponent not in POLICY_BY_NAME:
            raise PopulationCrossplayError("confirmation anchors are forbidden")
        expected = task.manifest(stage="confirmation")
        if set(value) != {*expected, "reasons"} or any(
            value.get(key) != item for key, item in expected.items()
        ):
            raise PopulationCrossplayError("confirmation task contract differs")
        reasons = value.get("reasons")
        if (
            not isinstance(reasons, list)
            or not reasons
            or reasons != sorted(set(reasons))
            or not set(reasons).issubset(CONFIRMATION_REASONS)
        ):
            raise PopulationCrossplayError("confirmation task reasons differ")
        edge = (task.candidate, task.opponent)
        if ("suspected-simple-cycle" in reasons) != (
            edge in cycle_edges[task.mode]
        ):
            raise PopulationCrossplayError("confirmation cycle reason differs")
        if "historical-beats-frozen-v6" in reasons and not (
            task.candidate in POLICY_ORDER[:-1] and task.opponent == "frozen-v6"
        ):
            raise PopulationCrossplayError("confirmation historical reason differs")
        tasks.append(task)
        task_reasons[task] = set(reasons)
    if len(tasks) != len(set(tasks)):
        raise PopulationCrossplayError("confirmation plan contains duplicate tasks")
    for mode in MODES:
        for source, target in cycle_edges[mode]:
            task = ComparisonTask(mode, source, target)
            if "suspected-simple-cycle" not in task_reasons.get(task, set()):
                raise PopulationCrossplayError("confirmation cycle task is missing")
    expected_empty_reason = None if tasks else EMPTY_CONFIRMATION_REASON
    if plan.get("empty_reason") != expected_empty_reason:
        raise PopulationCrossplayError("confirmation empty reason differs")
    return tuple(tasks)


def analyze_confirmation(
    plan: Mapping[str, object], observations: Sequence[PairObservation]
) -> dict[str, object]:
    tasks = confirmation_tasks(plan)
    reasons_by_key = {
        (value["mode"], value["candidate"], value["opponent"]): value["reasons"]
        for value in plan["tasks"]
    }
    by_key = {observation.task.key: observation for observation in observations}
    if len(by_key) != len(observations) or set(by_key) != {task.key for task in tasks}:
        raise PopulationCrossplayError("confirmation observation set differs from plan")
    confirmed_by_mode = {mode: set() for mode in MODES}
    evidence = []
    for task in tasks:
        observation = by_key[task.key]
        if (
            not isinstance(observation.paired_interval, tuple)
            or len(observation.paired_interval) != 2
        ):
            raise PopulationCrossplayError("confirmation paired interval is invalid")
        mean = _require_score(observation.paired_mean, "confirmation paired mean")
        lower = _require_score(
            observation.paired_interval[0], "confirmation paired interval lower"
        )
        upper = _require_score(
            observation.paired_interval[1], "confirmation paired interval upper"
        )
        seats = tuple(
            _require_score(value, "confirmation seat mean")
            for value in observation.seat_means
        )
        if len(seats) != 2 or not lower <= mean <= upper:
            raise PopulationCrossplayError("confirmation score ordering is invalid")
        confirmed = (
            lower > 0.50 and all(value > 0.50 for value in seats)
        )
        if confirmed:
            confirmed_by_mode[task.mode].add((task.candidate, task.opponent))
        evidence.append(
            {
                **observation_evidence(observation),
                "reasons": reasons_by_key[task.key],
                "confirmed": confirmed,
            }
        )
    cycles = {mode: [] for mode in MODES}
    for mode in MODES:
        for value in plan["suspected_cycles"][mode]:
            cycle = _validated_cycle(value)
            closed = (*cycle, cycle[0])
            if all(
                (source, target) in confirmed_by_mode[mode]
                for source, target in zip(closed, closed[1:])
            ):
                cycles[mode].append(value)
    allowed = any(cycles.values())
    return {
        "confirmation_rule": {
            "paired_confidence_lower_strictly_greater_than": 0.50,
            "both_seat_means_strictly_greater_than": 0.50,
        },
        "tasks": evidence,
        "planned_suspected_cycles": plan["suspected_cycles"],
        "confirmed_simple_cycles": cycles,
        "payoff_aware_opponent_sampler_allowed": allowed,
        "t1_opponent_distribution": (
            "payoff-aware-sampler-may-be-specified"
            if allowed
            else "retain-existing-opponent-distribution"
        ),
    }
