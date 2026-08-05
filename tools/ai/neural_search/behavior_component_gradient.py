from __future__ import annotations

import hashlib
import json
import math
from dataclasses import dataclass
from typing import Mapping, Sequence

import numpy as np


CONTRACT_ID = "rapid-v33-behavior-centered-onestep-components-v1"
REPORT_CONTRACT_ID = "rapid-v33-behavior-centered-onestep-components-report-v1"
SCHEMA_VERSION = 1
RUN_SEED = 20_260_805
GENERATIONS = (1, 2, 3, 4)
COMPONENT_FIELDS = (
    "terminal",
    "immediate_threat",
    "economy",
    "military",
    "science",
    "politics",
    "pantheon",
    "conspiracy",
    "wonders",
    "tempo",
    "card_access",
    "victory_points",
    "tactical_rank_ordinal",
)
FEATURE_COUNT = len(COMPONENT_FIELDS)
FISHER_RIDGE = 0.01
TARGET_KL = 0.002
SCALE_UPPER = 64.0
BISECTION_STEPS = 64
BOOTSTRAP_REPETITIONS = 10_000
FIRST_PROGRESS_SIDECARS = 32
FIRST_PROGRESS_DEADLINE_SECONDS = 60
TOTAL_DEADLINE_SECONDS = 360

EXPECTED_PARTITION_COUNTS = {
    "update": {"pairs": 320, "games": 640, "rows": 78_814, "branching": 78_189},
    "control": {"pairs": 96, "games": 192, "rows": 23_774, "branching": 23_587},
    "audit": {"pairs": 96, "games": 192, "rows": 23_545, "branching": 23_369},
}
EXPECTED_DISCORDANT_ROOTS = {"update": 165, "control": 39, "audit": 49}


class BehaviorComponentGradientError(RuntimeError):
    pass


def sha256_array(value: object) -> str:
    array = np.asarray(value)
    if not array.flags.c_contiguous:
        array = np.ascontiguousarray(array)
    return hashlib.sha256(memoryview(array)).hexdigest()


def canonical_sha256(value: object) -> str:
    payload = json.dumps(
        value, ensure_ascii=False, separators=(",", ":"), sort_keys=True
    ).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


@dataclass(frozen=True)
class ComponentPartition:
    name: str
    features: np.ndarray
    behavior_probability: np.ndarray
    offsets: np.ndarray
    chosen_entry: np.ndarray
    advantage: np.ndarray
    weight: np.ndarray
    actor: np.ndarray
    age: np.ndarray
    early: np.ndarray
    generation: np.ndarray
    pair_key: np.ndarray
    source_rows: int
    source_games: int
    zero_support_entries: int
    identity_sha256: str


def validate_partition(data: ComponentPartition) -> None:
    expected = EXPECTED_PARTITION_COUNTS.get(data.name)
    rows = len(data.advantage)
    entries = len(data.behavior_probability)
    arrays = (
        data.chosen_entry,
        data.weight,
        data.actor,
        data.age,
        data.early,
        data.generation,
        data.pair_key,
    )
    if (
        expected is None
        or data.features.shape != (entries, FEATURE_COUNT)
        or data.offsets.shape != (rows + 1,)
        or any(np.asarray(value).shape != (rows,) for value in arrays)
        or rows != expected["branching"]
        or data.source_rows != expected["rows"]
        or data.source_games != expected["games"]
        or data.offsets[0] != 0
        or data.offsets[-1] != entries
        or np.any(np.diff(data.offsets) < 1)
        or np.any(data.chosen_entry < data.offsets[:-1])
        or np.any(data.chosen_entry >= data.offsets[1:])
        or not np.all(np.isfinite(data.features))
        or not np.all(np.isfinite(data.behavior_probability))
        or np.any(data.behavior_probability <= 0.0)
        or not np.all(np.isin(data.advantage, (-1.0, 0.0, 1.0)))
        or not np.all(np.isin(data.actor, (0, 1)))
        or not np.all(np.isin(data.age, (0, 1, 2, 3)))
        or data.early.dtype != np.bool_
        or not np.all(np.isin(data.generation, GENERATIONS))
        or not np.all(np.isfinite(data.weight))
        or np.any(data.weight <= 0.0)
        or not math.isclose(float(data.weight.sum()), 1.0, rel_tol=0.0, abs_tol=1e-12)
    ):
        raise BehaviorComponentGradientError("component partition arrays differ")
    probability_sum = np.add.reduceat(
        data.behavior_probability, data.offsets[:-1]
    )
    if not np.allclose(probability_sum, 1.0, rtol=0.0, atol=1e-12):
        raise BehaviorComponentGradientError(
            "component behavior probabilities do not sum to one"
        )
    if len(np.unique(data.pair_key)) != expected["pairs"]:
        raise BehaviorComponentGradientError("component pair coverage differs")
    discordant = len(np.unique(data.pair_key[data.advantage != 0.0]))
    if discordant != EXPECTED_DISCORDANT_ROOTS[data.name]:
        raise BehaviorComponentGradientError(
            f"component discordant roots differ: {discordant}"
        )


def _entry_rows(offsets: np.ndarray) -> np.ndarray:
    return np.repeat(np.arange(len(offsets) - 1, dtype=np.int64), np.diff(offsets))


def behavior_centered_features(
    data: ComponentPartition, sigma: object | None = None
) -> tuple[np.ndarray, np.ndarray, dict[str, object]]:
    validate_partition(data)
    probability = data.behavior_probability
    entry_rows = _entry_rows(data.offsets)
    mean = np.add.reduceat(
        probability[:, None] * data.features, data.offsets[:-1], axis=0
    )
    centered = data.features - mean[entry_rows]
    variance = np.add.reduceat(
        probability[:, None] * np.square(centered), data.offsets[:-1], axis=0
    )
    if sigma is None:
        second = np.sum(data.weight[:, None] * variance, axis=0, dtype=np.float64)
        scale = np.sqrt(second)
    else:
        scale = np.asarray(sigma, dtype=np.float64)
    if (
        scale.shape != (FEATURE_COUNT,)
        or not np.all(np.isfinite(scale))
        or np.any(scale <= 1.0e-6)
    ):
        raise BehaviorComponentGradientError("component sigma is invalid")
    standardized = centered / scale
    weighted = standardized * np.sqrt(
        probability * data.weight[entry_rows]
    )[:, None]
    covariance = weighted.T @ weighted
    covariance = (covariance + covariance.T) * 0.5
    eigenvalues = np.linalg.eigvalsh(covariance)
    metadata = {
        "sigma": scale.tolist(),
        "sigma_sha256": sha256_array(scale.astype("<f8", copy=False)),
        "covariance_sha256": sha256_array(covariance.astype("<f8", copy=False)),
        "covariance_rank": int(np.linalg.matrix_rank(covariance, tol=1.0e-8)),
        "minimum_eigenvalue": float(eigenvalues.min()),
        "maximum_eigenvalue": float(eigenvalues.max()),
    }
    return standardized, scale, metadata


def fit_component_direction(
    data: ComponentPartition,
) -> tuple[dict[str, np.ndarray], dict[str, object]]:
    if data.name != "update":
        raise BehaviorComponentGradientError("component fit requires update data")
    standardized, sigma, feature_metadata = behavior_centered_features(data)
    entry_rows = _entry_rows(data.offsets)
    chosen = standardized[data.chosen_entry]
    gradient = np.sum(
        data.weight[:, None] * data.advantage[:, None] * chosen,
        axis=0,
        dtype=np.float64,
    )
    weighted = standardized * np.sqrt(
        data.behavior_probability * data.weight[entry_rows]
    )[:, None]
    fisher = weighted.T @ weighted
    fisher = (fisher + fisher.T) * 0.5
    regularized = fisher.copy()
    regularized.flat[:: FEATURE_COUNT + 1] += FISHER_RIDGE
    try:
        factor = np.linalg.cholesky(regularized)
        direction = np.linalg.solve(factor.T, np.linalg.solve(factor, gradient))
    except np.linalg.LinAlgError as error:
        raise BehaviorComponentGradientError(
            "component Fisher Cholesky failed"
        ) from error
    ascent = float(np.dot(gradient, direction))
    if (
        not np.all(np.isfinite(gradient))
        or not np.all(np.isfinite(fisher))
        or not np.all(np.isfinite(direction))
        or ascent <= 0.0
    ):
        raise BehaviorComponentGradientError("component direction is invalid")
    parameters = {
        "sigma": sigma.astype("<f8", copy=False),
        "direction": direction.astype("<f8", copy=False),
    }
    payload = parameters["sigma"].tobytes() + parameters["direction"].tobytes()
    metadata = {
        "features": feature_metadata,
        "gradient": gradient.tolist(),
        "gradient_sha256": sha256_array(gradient.astype("<f8", copy=False)),
        "fisher_sha256": sha256_array(fisher.astype("<f8", copy=False)),
        "fisher_rank": int(np.linalg.matrix_rank(fisher, tol=1.0e-8)),
        "direction": direction.tolist(),
        "direction_sha256": sha256_array(direction.astype("<f8", copy=False)),
        "gradient_dot_direction": ascent,
        "parameter_payload_sha256": hashlib.sha256(payload).hexdigest(),
    }
    return parameters, metadata


def _tilt_probabilities(
    data: ComponentPartition, score: np.ndarray, scale: float
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    if not math.isfinite(scale) or scale < 0.0 or scale > SCALE_UPPER:
        raise BehaviorComponentGradientError("component tilt scale is invalid")
    if score.shape != data.behavior_probability.shape or not np.all(
        np.isfinite(score)
    ):
        raise BehaviorComponentGradientError("component tilt score differs")
    log_behavior = np.log(data.behavior_probability)
    raw = log_behavior + scale * score
    entry_rows = _entry_rows(data.offsets)
    maximum = np.maximum.reduceat(raw, data.offsets[:-1])
    exponent = np.exp(raw - maximum[entry_rows])
    denominator = np.add.reduceat(exponent, data.offsets[:-1])
    candidate = exponent / denominator[entry_rows]
    if (
        not np.all(np.isfinite(candidate))
        or np.any(candidate <= 0.0)
        or not np.allclose(
            np.add.reduceat(candidate, data.offsets[:-1]),
            1.0,
            rtol=0.0,
            atol=1e-12,
        )
    ):
        raise BehaviorComponentGradientError("component tilt probability differs")
    log_candidate = np.log(candidate)
    row_kl = np.add.reduceat(
        data.behavior_probability * (log_behavior - log_candidate),
        data.offsets[:-1],
    )
    return candidate, log_behavior, log_candidate, row_kl


def _tilt_from_score(
    data: ComponentPartition, score: np.ndarray, scale: float
) -> dict[str, np.ndarray]:
    candidate, log_behavior, log_candidate, row_kl = _tilt_probabilities(
        data, score, scale
    )
    row_entropy_behavior = -np.add.reduceat(
        data.behavior_probability * log_behavior, data.offsets[:-1]
    )
    row_entropy_candidate = -np.add.reduceat(
        candidate * log_candidate, data.offsets[:-1]
    )
    behavior_argmax = np.empty(len(data.advantage), dtype=np.int64)
    candidate_argmax = np.empty(len(data.advantage), dtype=np.int64)
    for row, (start, stop) in enumerate(zip(data.offsets[:-1], data.offsets[1:])):
        behavior_argmax[row] = int(start) + int(
            np.argmax(data.behavior_probability[start:stop])
        )
        candidate_argmax[row] = int(start) + int(np.argmax(candidate[start:stop]))
    delta_logp = log_candidate[data.chosen_entry] - log_behavior[data.chosen_entry]
    gain = data.advantage * delta_logp
    return {
        "candidate_probability": candidate,
        "row_kl": row_kl,
        "behavior_entropy": row_entropy_behavior,
        "candidate_entropy": row_entropy_candidate,
        "argmax_changed": behavior_argmax != candidate_argmax,
        "delta_logp": delta_logp,
        "gain": gain,
        "score": score,
    }


def tilt_arrays(
    data: ComponentPartition,
    *,
    sigma: object,
    direction: object,
    scale: float,
) -> dict[str, np.ndarray]:
    standardized, _, _ = behavior_centered_features(data, sigma)
    direction = np.asarray(direction, dtype=np.float64)
    if direction.shape != (FEATURE_COUNT,) or not np.all(np.isfinite(direction)):
        raise BehaviorComponentGradientError("component tilt direction differs")
    return _tilt_from_score(data, standardized @ direction, scale)


def fit_tilt_scale(
    data: ComponentPartition, *, sigma: object, direction: object
) -> tuple[float, dict[str, object]]:
    standardized, _, _ = behavior_centered_features(data, sigma)
    direction = np.asarray(direction, dtype=np.float64)
    if direction.shape != (FEATURE_COUNT,) or not np.all(np.isfinite(direction)):
        raise BehaviorComponentGradientError("component scale direction differs")
    score = standardized @ direction
    lower = 0.0
    upper = SCALE_UPPER
    _, _, _, upper_row_kl = _tilt_probabilities(data, score, upper)
    upper_kl = float(np.dot(data.weight, upper_row_kl))
    if upper_kl < TARGET_KL:
        raise BehaviorComponentGradientError("component scale upper bound is too small")
    for _ in range(BISECTION_STEPS):
        midpoint = (lower + upper) * 0.5
        _, _, _, row_kl = _tilt_probabilities(data, score, midpoint)
        kl = float(np.dot(data.weight, row_kl))
        if kl <= TARGET_KL:
            lower = midpoint
        else:
            upper = midpoint
    _, _, _, final_row_kl = _tilt_probabilities(data, score, lower)
    final_kl = float(np.dot(data.weight, final_row_kl))
    if abs(final_kl - TARGET_KL) > 1.0e-8:
        raise BehaviorComponentGradientError("component target KL differs")
    return lower, {
        "scale": lower,
        "target_kl": TARGET_KL,
        "update_macro_kl": final_kl,
        "upper_kl": upper_kl,
        "bisection_steps": BISECTION_STEPS,
    }


def _metric_view(
    data: ComponentPartition,
    arrays: Mapping[str, np.ndarray],
    selected: np.ndarray,
    weights: np.ndarray,
) -> dict[str, float | int]:
    if selected.shape != data.advantage.shape or not np.any(selected):
        raise BehaviorComponentGradientError("component metric view is empty")
    local = weights[selected]
    local = local / local.sum()
    return {
        "samples": int(selected.sum()),
        "outcome_gain": float(np.dot(local, arrays["gain"][selected])),
        "kl": float(np.dot(local, arrays["row_kl"][selected])),
        "behavior_entropy": float(
            np.dot(local, arrays["behavior_entropy"][selected])
        ),
        "candidate_entropy": float(
            np.dot(local, arrays["candidate_entropy"][selected])
        ),
        "argmax_changed": float(
            np.dot(local, arrays["argmax_changed"][selected])
        ),
    }


def evaluate_partition(
    data: ComponentPartition,
    *,
    sigma: object,
    direction: object,
    scale: float,
) -> tuple[dict[str, object], dict[str, np.ndarray]]:
    validate_partition(data)
    arrays = tilt_arrays(data, sigma=sigma, direction=direction, scale=scale)
    all_rows = np.ones(len(data.advantage), dtype=np.bool_)
    micro_weight = np.full(
        len(data.advantage), 1.0 / len(data.advantage), dtype=np.float64
    )
    report = {
        "macro": _metric_view(data, arrays, all_rows, data.weight),
        "micro": _metric_view(data, arrays, all_rows, micro_weight),
        "actors": {
            str(actor): _metric_view(
                data, arrays, data.actor == actor, data.weight
            )
            for actor in (0, 1)
        },
        "ages": {
            str(age): _metric_view(data, arrays, data.age == age, data.weight)
            for age in range(4)
        },
        "temperature": {
            "early": _metric_view(data, arrays, data.early, data.weight),
            "late": _metric_view(data, arrays, ~data.early, data.weight),
        },
        "generations": {
            str(generation): _metric_view(
                data, arrays, data.generation == generation, data.weight
            )
            for generation in GENERATIONS
        },
    }
    pairs = np.unique(data.pair_key)
    pair_gain = np.empty(len(pairs), dtype=np.float64)
    pair_discordant = np.empty(len(pairs), dtype=np.bool_)
    for index, pair in enumerate(pairs):
        selected = data.pair_key == pair
        local = data.weight[selected] / data.weight[selected].sum()
        pair_gain[index] = float(np.dot(local, arrays["gain"][selected]))
        pair_discordant[index] = bool(np.any(data.advantage[selected] != 0.0))
        if not pair_discordant[index] and abs(pair_gain[index]) > 1.0e-12:
            raise BehaviorComponentGradientError(
                "component concordant pair gain is non-zero"
            )
    report["pairs"] = {
        "roots": len(pairs),
        "discordant_roots": int(pair_discordant.sum()),
        "positive_discordant_roots": int(
            np.sum(pair_gain[pair_discordant] > 0.0)
        ),
        "positive_discordant_fraction": float(
            np.mean(pair_gain[pair_discordant] > 0.0)
        ),
        "mean_gain": float(pair_gain.mean()),
        "gain_sha256": sha256_array(pair_gain),
    }
    report["hashes"] = {
        "candidate_probability_sha256": sha256_array(
            arrays["candidate_probability"]
        ),
        "delta_logp_sha256": sha256_array(arrays["delta_logp"]),
        "gain_sha256": sha256_array(arrays["gain"]),
    }
    output_arrays = {
        **arrays,
        "weight": data.weight,
        "actor": data.actor,
        "age": data.age,
        "early": data.early,
        "generation": data.generation,
        "pair_key": data.pair_key,
        "advantage": data.advantage,
        "pair_gain": pair_gain,
        "pair_discordant": pair_discordant,
    }
    return report, output_arrays


def combine_evaluations(
    control: Mapping[str, np.ndarray], audit: Mapping[str, np.ndarray]
) -> dict[str, object]:
    gain = np.concatenate([control["gain"], audit["gain"]])
    weight = np.concatenate([control["weight"] * 0.5, audit["weight"] * 0.5])
    actor = np.concatenate([control["actor"], audit["actor"]])
    age = np.concatenate([control["age"], audit["age"]])
    early = np.concatenate([control["early"], audit["early"]])
    changed = np.concatenate(
        [control["argmax_changed"], audit["argmax_changed"]]
    )

    def gain_view(selected: np.ndarray) -> float:
        local = weight[selected] / weight[selected].sum()
        return float(np.dot(local, gain[selected]))

    control_pair_gain = np.asarray(control["pair_gain"], dtype=np.float64)
    audit_pair_gain = np.asarray(audit["pair_gain"], dtype=np.float64)
    rng = np.random.Generator(np.random.PCG64(RUN_SEED))
    bootstrap = np.empty(BOOTSTRAP_REPETITIONS, dtype=np.float64)
    for repetition in range(BOOTSTRAP_REPETITIONS):
        left = control_pair_gain[
            rng.integers(0, len(control_pair_gain), size=len(control_pair_gain))
        ]
        right = audit_pair_gain[
            rng.integers(0, len(audit_pair_gain), size=len(audit_pair_gain))
        ]
        bootstrap[repetition] = 0.5 * (float(left.mean()) + float(right.mean()))
    interval = np.quantile(bootstrap, [0.025, 0.975], method="linear").tolist()
    discordant_gain = np.concatenate(
        [
            control_pair_gain[control["pair_discordant"]],
            audit_pair_gain[audit["pair_discordant"]],
        ]
    )
    return {
        "macro_outcome_gain": gain_view(np.ones(len(gain), dtype=np.bool_)),
        "actors": {str(value): gain_view(actor == value) for value in (0, 1)},
        "ages": {str(value): gain_view(age == value) for value in range(4)},
        "temperature": {
            "early": gain_view(early),
            "late": gain_view(~early),
        },
        "argmax_changed": float(np.dot(weight, changed)),
        "positive_discordant_fraction": float(np.mean(discordant_gain > 0.0)),
        "discordant_roots": len(discordant_gain),
        "bootstrap_95": interval,
        "bootstrap_repetitions": BOOTSTRAP_REPETITIONS,
        "bootstrap_seed": RUN_SEED,
        "bootstrap_sha256": sha256_array(bootstrap),
    }


def development_gates(
    control: Mapping[str, object],
    audit: Mapping[str, object],
    combined: Mapping[str, object],
    *,
    update_kl: float,
    fit_integrity: bool,
    reproducible: bool,
) -> dict[str, bool]:
    gates: dict[str, bool] = {
        "fit_integrity": bool(fit_integrity),
        "reproducible": bool(reproducible),
        "control_macro_gain": control["macro"]["outcome_gain"] > 0.0,
        "audit_macro_gain": audit["macro"]["outcome_gain"] > 0.0,
        "combined_macro_gain": combined["macro_outcome_gain"] >= 0.0005,
        "pair_bootstrap": combined["bootstrap_95"][0] > 0.0,
        "positive_discordant_fraction": combined[
            "positive_discordant_fraction"
        ]
        >= 0.55,
        "update_target_kl": abs(update_kl - TARGET_KL) <= 1.0e-8,
        "control_kl": control["macro"]["kl"] <= 0.004,
        "audit_kl": audit["macro"]["kl"] <= 0.004,
        "argmax_changed_min": combined["argmax_changed"] >= 0.005,
        "argmax_changed_max": combined["argmax_changed"] <= 0.10,
    }
    for label, view in (("control", control), ("audit", audit)):
        gates[f"{label}_micro_gain"] = view["micro"]["outcome_gain"] > 0.0
        for actor in ("0", "1"):
            gates[f"{label}_actor_{actor}_gain"] = (
                view["actors"][actor]["outcome_gain"] > 0.0
            )
    for age in ("2", "3"):
        gates[f"combined_age_{age}_gain"] = combined["ages"][age] > 0.0
    for name in ("early", "late"):
        gates[f"combined_{name}_gain"] = combined["temperature"][name] > 0.0
    positive_cells = 0
    protected_cells = True
    for view in (control, audit):
        for generation in ("1", "2", "3", "4"):
            gain = view["generations"][generation]["outcome_gain"]
            positive_cells += gain > 0.0
            protected_cells &= gain >= -0.00025
    gates["generation_cells_positive"] = positive_cells >= 6
    gates["generation_cells_protected"] = protected_cells
    gates["passed"] = all(gates.values())
    return gates


def reproducible_view(report: Mapping[str, object]) -> dict[str, object]:
    return {
        key: value
        for key, value in report.items()
        if key
        not in {
            "repetition",
            "progress_events",
            "elapsed_seconds",
            "peak_rss_kib",
        }
    }
