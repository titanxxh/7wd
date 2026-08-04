from __future__ import annotations

import hashlib
import json
import math
import os
from dataclasses import dataclass
from pathlib import Path

from .bundle import load_bundle
from .split import semantic_sha256


RAPID_RUN_CONTRACT_ID = "rapid-da-is-exit-v2"
RAPID_TREND_START = 50_000
RAPID_TREND_ROOTS = 32
RAPID_CONFIRMATION_START = 50_128
RAPID_CONFIRMATION_ROOTS = 64
MILESTONE_GENERATIONS = {"g0": 0, "g2": 2, "g4": 4}
RAPID_FIRST_PHASE_MAXIMUM_SECONDS = 30 * 60
RAPID_MAXIMUM_SECONDS = 5 * 60 * 60 + 15 * 60
RAPID_STAGE_START_MINUTES = {
    "warm-start": 30,
    "g0-freeze": 40,
    "g0-trend": 40,
    "generation-1": 50,
    "g2-freeze": 120,
    "g2-trend": 125,
    "generation-3": 150,
    "g4-freeze": 220,
    "g4-trend": 225,
    "confirmation": 250,
    "report": 310,
}
RAPID_STAGE_DEADLINE_MINUTES = {
    "warm-start": 40,
    "g0-freeze": 40,
    "g0-trend": 50,
    "generation-2": 120,
    "g2-trend": 150,
    "generation-4": 220,
    "g4-trend": 250,
    "confirmation": 310,
    "report": 315,
}
DECISION_P95_LIMIT_NS = 500_000_000
RSS_LIMIT_KB = 4 * 1024 * 1024


class RapidError(RuntimeError):
    pass


@dataclass(frozen=True)
class ScoreDelta:
    overall: float
    by_seat: tuple[float, float]


@dataclass(frozen=True)
class RapidVerdict:
    verdict: str
    direct_gate: bool
    one_step_gate: bool
    trend_gate: bool
    reason: str


def _canonical_sha256(value: object) -> str:
    return hashlib.sha256(
        json.dumps(value, sort_keys=True, separators=(",", ":")).encode()
    ).hexdigest()


def write_json_once(path: Path, value: object, *, mode: int = 0o600) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
    descriptor = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, mode)
    with os.fdopen(descriptor, "w", encoding="utf-8") as target:
        target.write(json.dumps(value, ensure_ascii=False, indent=2, sort_keys=True))
        target.write("\n")


def bundle_comparison_contract(manifest: dict[str, object]) -> dict[str, object]:
    model = dict(manifest["model"])
    model.pop("sha256")
    return {
        "schema_version": manifest["schema_version"],
        "candidate_kind": manifest["candidate_kind"],
        "algorithm_id": manifest["algorithm_id"],
        "model": model,
        "search": manifest["search"],
        "belief_proposal": manifest["belief_proposal"],
        "rng": manifest["rng"],
        "targets": manifest["targets"],
        "contracts": manifest["contracts"],
        "run_seed": manifest["training"]["run_seed"],
    }


def validate_milestone_bundles(paths: dict[str, Path]) -> dict[str, object]:
    if set(paths) != set(MILESTONE_GENERATIONS):
        raise RapidError("rapid milestone bundle set must be exactly g0/g2/g4")
    manifests = {name: load_bundle(path) for name, path in paths.items()}
    contracts = {
        name: bundle_comparison_contract(manifest)
        for name, manifest in manifests.items()
    }
    if len({_canonical_sha256(contract) for contract in contracts.values()}) != 1:
        raise RapidError("rapid milestone search/model/runtime contracts drifted")
    for name, generation in MILESTONE_GENERATIONS.items():
        if manifests[name]["training"]["generation"] != generation:
            raise RapidError(f"rapid milestone {name} has the wrong generation")
    return {
        "comparison_contract": contracts["g0"],
        "comparison_contract_sha256": _canonical_sha256(contracts["g0"]),
        "bundles": {
            name: {
                "generation": manifest["training"]["generation"],
                "bundle_sha256": manifest["bundle_sha256"],
                "checkpoint_sha256": manifest["training"]["checkpoint_sha256"],
                "training_mix_sha256": manifest["training"][
                    "training_mix_sha256"
                ],
            }
            for name, manifest in manifests.items()
        },
    }


def seal_evaluation_report(payload: dict[str, object]) -> dict[str, object]:
    report = dict(payload)
    if "report_sha256" in report:
        raise RapidError("evaluation report is already sealed")
    report["report_sha256"] = semantic_sha256(report)
    return report


def _finite(value: object) -> bool:
    if isinstance(value, bool) or value is None or isinstance(value, (str, int)):
        return True
    if isinstance(value, float):
        return math.isfinite(value)
    if isinstance(value, list):
        return all(_finite(item) for item in value)
    if isinstance(value, dict):
        return all(_finite(item) for item in value.values())
    return False


def validate_strength_report(
    report: dict[str, object],
    *,
    evaluation_set: str,
    root_start: int,
    root_count: int,
) -> None:
    claimed = report.get("report_sha256")
    identity = {key: value for key, value in report.items() if key != "report_sha256"}
    if claimed != semantic_sha256(identity):
        raise RapidError("strength report SHA256 differs")
    if (
        report.get("evaluation_set") != evaluation_set
        or report.get("root_start") != root_start
        or report.get("root_count") != root_count
        or report.get("summary", {}).get("pair_count") != root_count
        or report.get("summary", {}).get("game_count") != root_count * 2
    ):
        raise RapidError("strength report root domain or cardinality differs")
    if not _finite(report):
        raise RapidError("strength report contains a non-finite value")
    if report.get("peak_rss_kb", RSS_LIMIT_KB) >= RSS_LIMIT_KB:
        raise RapidError("strength report exceeded the 4 GiB RSS limit")
    for side in ("candidate", "opponent"):
        timing = report["summary"]["timings_ns"][side]["decision"]
        if timing["p95"] > DECISION_P95_LIMIT_NS:
            raise RapidError(
                f"strength report {side} exceeded the 500 ms decision P95"
            )
    games = report.get("games")
    if not isinstance(games, list) or len(games) != root_count * 2:
        raise RapidError("strength report game evidence is incomplete")
    expected = {
        (root, seat)
        for root in range(root_start, root_start + root_count)
        for seat in (0, 1)
    }
    actual = {(game.get("root_seed"), game.get("candidate_seat")) for game in games}
    if actual != expected:
        raise RapidError("strength report does not contain every double-seat root")


def _scores(report: dict[str, object]) -> dict[tuple[int, int], float]:
    result = {}
    for game in report["games"]:
        key = (game["root_seed"], game["candidate_seat"])
        score = game["candidate_score"]
        if key in result or score not in (0.0, 0.5, 1.0):
            raise RapidError("strength report contains a duplicate or invalid score")
        result[key] = float(score)
    return result


def paired_score_delta(
    later: dict[str, object], baseline: dict[str, object]
) -> ScoreDelta:
    later_scores = _scores(later)
    baseline_scores = _scores(baseline)
    if set(later_scores) != set(baseline_scores):
        raise RapidError("paired score delta reports use different roots or seats")
    if later.get("opponent_policy_hash") != baseline.get("opponent_policy_hash"):
        raise RapidError("paired score delta reports use different opponents")
    deltas = {
        key: later_scores[key] - baseline_scores[key] for key in later_scores
    }
    by_seat = tuple(
        math.fsum(value for (root, candidate_seat), value in deltas.items() if candidate_seat == seat)
        / sum(candidate_seat == seat for root, candidate_seat in deltas)
        for seat in (0, 1)
    )
    return ScoreDelta(
        math.fsum(deltas.values()) / len(deltas),
        (by_seat[0], by_seat[1]),
    )


def early_no_go(
    *,
    g0_vs_one_step: dict[str, object],
    g2_vs_one_step: dict[str, object],
    g2_vs_g0: dict[str, object],
) -> bool:
    delta = paired_score_delta(g2_vs_one_step, g0_vs_one_step)
    direct = g2_vs_g0["summary"]
    return (
        direct["paired_mean_score"] <= 0.45
        and delta.overall <= -0.05
        and all(value < 0 for value in delta.by_seat)
    )


def final_verdict(
    *,
    trend_vs_one_step: dict[str, dict[str, object]],
    confirmation_g4_vs_g0: dict[str, object],
    confirmation_g0_vs_one_step: dict[str, object],
    confirmation_g4_vs_one_step: dict[str, object],
) -> RapidVerdict:
    if tuple(trend_vs_one_step) != ("g0", "g2", "g4"):
        raise RapidError("rapid trend reports are not ordered g0/g2/g4")
    direct = confirmation_g4_vs_g0["summary"]
    direct_gate = (
        direct["paired_mean_score"] >= 0.55
        and direct["paired_confidence_interval_95"][0] > 0.50
        and all(direct["by_seat"][str(seat)]["mean_score"] > 0.50 for seat in (0, 1))
    )
    one_step_delta = paired_score_delta(
        confirmation_g4_vs_one_step, confirmation_g0_vs_one_step
    )
    one_step_gate = one_step_delta.overall >= 0.03 and all(
        value >= -0.01 for value in one_step_delta.by_seat
    )
    trend_scores = [
        trend_vs_one_step[name]["summary"]["paired_mean_score"]
        for name in ("g0", "g2", "g4")
    ]
    adjacent = [right - left for left, right in zip(trend_scores, trend_scores[1:])]
    trend_gate = (
        all(value > 0 for value in adjacent)
        and trend_scores[-1] - trend_scores[0] >= 0.03
        and all(value >= -0.03 for value in adjacent)
    )
    passed = direct_gate and one_step_gate and trend_gate
    return RapidVerdict(
        verdict="GO" if passed else "NO-GO",
        direct_gate=direct_gate,
        one_step_gate=one_step_gate,
        trend_gate=trend_gate,
        reason=(
            "all three pre-registered strength gates passed"
            if passed
            else "valid run failed at least one pre-registered strength gate"
        ),
    )
