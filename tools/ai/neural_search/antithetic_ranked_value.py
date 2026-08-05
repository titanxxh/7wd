from __future__ import annotations

import hashlib
import json
import math
from dataclasses import dataclass
from typing import Mapping, Sequence

import numpy as np

from .structured_outcome_value import weighted_auc
from .structured_selfplay_value import (
    calibrated_prediction,
    fit_public_age_scale,
    fit_structured_ridge,
    predict_structured_ridge,
    standardize_features,
    weighted_standardizer,
)


CONTRACT_ID = "rapid-v32-antithetic-ranked-leaf-value-v1"
REPORT_CONTRACT_ID = "rapid-v32-antithetic-ranked-leaf-value-report-v1"
SCHEMA_VERSION = 1
RUN_SEED = 20_260_805
GENERATIONS = (1, 2, 3, 4)
CALIBRATION_FOLDS = 5
PHASE_COUNT = 4
NEWTON_STEPS = 12
RANK_L2 = 0.1
FEATURE_BATCH_SIZE = 2_048
FIRST_PROGRESS_DEADLINE_SECONDS = 60
TOTAL_DEADLINE_SECONDS = 360
BOOTSTRAP_REPETITIONS = 10_000

PARTITION_BOUNDS = {
    "update": (0, 80),
    "control_a": (80, 104),
    "control_b": (104, 128),
}
EXPECTED_PARTITION_ROWS = {
    "update": {1: 19_992, 2: 19_383, 3: 19_709, 4: 19_537},
    "control_a": {1: 6_211, 2: 5_945, 3: 5_808, 4: 5_917},
    "control_b": {1: 5_832, 2: 5_812, 3: 5_944, 4: 6_043},
}
EXPECTED_PARTITION_COUNTS = {
    "update": {"pairs": 320, "games": 640, "rows": 78_621},
    "control_a": {"pairs": 96, "games": 192, "rows": 23_881},
    "control_b": {"pairs": 96, "games": 192, "rows": 23_631},
}
EXPECTED_DISCORDANT_ROOTS = {"update": 176, "control_a": 40, "control_b": 37}
EXPECTED_CONTRASTS = {"update": 5_136, "control_a": 1_201, "control_b": 1_076}


class AntitheticRankedValueError(RuntimeError):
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
class RankedGame:
    generation: int
    pair_index: int
    pair_key: int
    seat_swap: int
    row_start: int
    decisions: int
    returns: tuple[int, int]


@dataclass(frozen=True)
class RankedPartition:
    name: str
    features: np.ndarray
    target: np.ndarray
    actor: np.ndarray
    age: np.ndarray
    starter_self: np.ndarray
    generation: np.ndarray
    pair_index: np.ndarray
    pair_key: np.ndarray
    seat_swap: np.ndarray
    weights: np.ndarray
    games: tuple[RankedGame, ...]
    identity_sha256: str


@dataclass(frozen=True)
class ContrastStratum:
    generation: int
    pair_index: int
    pair_key: int
    actor: int
    age: int
    phase: int
    winner_rows: np.ndarray
    loser_rows: np.ndarray


def trajectory_phase(count: int) -> np.ndarray:
    if count < 1:
        raise AntitheticRankedValueError("ranked value phase count is invalid")
    ordinal = np.arange(count, dtype=np.int64)
    phase = np.minimum(PHASE_COUNT - 1, PHASE_COUNT * ordinal // count)
    if phase.shape != (count,) or np.any(phase < 0) or np.any(phase >= PHASE_COUNT):
        raise AntitheticRankedValueError("ranked value phase assignment differs")
    return phase


def validate_partition(data: RankedPartition) -> None:
    rows = len(data.target)
    arrays = (
        data.actor,
        data.age,
        data.starter_self,
        data.generation,
        data.pair_index,
        data.pair_key,
        data.seat_swap,
        data.weights,
    )
    expected = EXPECTED_PARTITION_COUNTS.get(data.name)
    if (
        expected is None
        or data.features.ndim != 2
        or data.features.shape[0] != rows
        or any(np.asarray(value).shape != (rows,) for value in arrays)
        or rows != expected["rows"]
        or len(data.games) != expected["games"]
        or not np.all(np.isfinite(data.features))
        or not np.all(np.isin(data.target, (-1.0, 1.0)))
        or not np.all(np.isin(data.actor, (0, 1)))
        or not np.all(np.isin(data.age, (0, 1, 2, 3)))
        or not np.all(np.isin(data.starter_self, (0, 1)))
        or not np.all(np.isin(data.generation, GENERATIONS))
        or not np.all(np.isin(data.seat_swap, (0, 1)))
        or not np.all(np.isfinite(data.weights))
        or np.any(data.weights <= 0.0)
        or not math.isclose(float(data.weights.sum()), 1.0, rel_tol=0.0, abs_tol=1e-12)
    ):
        raise AntitheticRankedValueError("ranked value partition arrays differ")


def build_contrast_strata(data: RankedPartition) -> tuple[ContrastStratum, ...]:
    validate_partition(data)
    games = {(game.pair_key, game.seat_swap): game for game in data.games}
    if len(games) != len(data.games):
        raise AntitheticRankedValueError("ranked value game identity is duplicated")
    strata: list[ContrastStratum] = []
    discordant = 0
    for pair_key in sorted({game.pair_key for game in data.games}):
        first = games[(pair_key, 0)]
        second = games[(pair_key, 1)]
        if (
            first.generation != second.generation
            or first.pair_index != second.pair_index
            or first.returns[0] != -first.returns[1]
            or second.returns[0] != -second.returns[1]
        ):
            raise AntitheticRankedValueError("ranked value paired game contract differs")
        if first.returns == second.returns:
            continue
        discordant += 1
        for actor in (0, 1):
            game_keys: list[dict[tuple[int, int], np.ndarray]] = []
            for game in (first, second):
                rows = np.arange(
                    game.row_start, game.row_start + game.decisions, dtype=np.int64
                )
                rows = rows[data.actor[rows] == actor]
                cells: dict[tuple[int, int], np.ndarray] = {}
                for age in range(4):
                    selected = rows[data.age[rows] == age]
                    if not len(selected):
                        continue
                    phases = trajectory_phase(len(selected))
                    for phase in range(PHASE_COUNT):
                        cell = selected[phases == phase]
                        if len(cell):
                            cells[(age, phase)] = cell
                game_keys.append(cells)
            common = sorted(set(game_keys[0]) & set(game_keys[1]))
            if not common:
                raise AntitheticRankedValueError(
                    "ranked value discordant actor has no common stratum"
                )
            winner_seat = 0 if first.returns[actor] == 1 else 1
            loser_seat = 1 - winner_seat
            for age, phase in common:
                strata.append(
                    ContrastStratum(
                        generation=first.generation,
                        pair_index=first.pair_index,
                        pair_key=pair_key,
                        actor=actor,
                        age=age,
                        phase=phase,
                        winner_rows=game_keys[winner_seat][(age, phase)],
                        loser_rows=game_keys[loser_seat][(age, phase)],
                    )
                )
    if (
        discordant != EXPECTED_DISCORDANT_ROOTS[data.name]
        or len(strata) != EXPECTED_CONTRASTS[data.name]
    ):
        raise AntitheticRankedValueError(
            "ranked value contrast count differs: "
            f"discordant={discordant}/{EXPECTED_DISCORDANT_ROOTS[data.name]} "
            f"contrasts={len(strata)}/{EXPECTED_CONTRASTS[data.name]}"
        )
    return tuple(strata)


def select_strata(
    strata: Sequence[ContrastStratum], selected_pair_keys: set[int]
) -> tuple[ContrastStratum, ...]:
    result = tuple(item for item in strata if item.pair_key in selected_pair_keys)
    if not result:
        raise AntitheticRankedValueError("ranked value selected strata are empty")
    return result


def contrast_weights(strata: Sequence[ContrastStratum]) -> np.ndarray:
    if not strata:
        raise AntitheticRankedValueError("ranked value contrast strata are empty")
    result = np.empty(len(strata), dtype=np.float64)
    generations = sorted({item.generation for item in strata})
    if generations != list(GENERATIONS):
        raise AntitheticRankedValueError("ranked value generations are incomplete")
    for generation in GENERATIONS:
        generation_rows = [
            index for index, item in enumerate(strata) if item.generation == generation
        ]
        pairs = sorted({strata[index].pair_key for index in generation_rows})
        if not pairs:
            raise AntitheticRankedValueError("ranked value generation has no pairs")
        for pair_key in pairs:
            pair_rows = [
                index for index in generation_rows if strata[index].pair_key == pair_key
            ]
            for actor in (0, 1):
                actor_rows = [
                    index for index in pair_rows if strata[index].actor == actor
                ]
                if not actor_rows:
                    raise AntitheticRankedValueError(
                        "ranked value pair lacks an actor contrast"
                    )
                weight = 1.0 / (
                    len(GENERATIONS) * len(pairs) * 2.0 * len(actor_rows)
                )
                result[actor_rows] = weight
    if not math.isclose(float(result.sum()), 1.0, rel_tol=0.0, abs_tol=1e-12):
        raise AntitheticRankedValueError("ranked value contrast weights differ")
    return result


def contrast_differences(
    values: object, strata: Sequence[ContrastStratum]
) -> np.ndarray:
    array = np.asarray(values)
    if array.ndim not in (1, 2) or not np.all(np.isfinite(array)):
        raise AntitheticRankedValueError("ranked value contrast values are invalid")
    shape = (len(strata),) if array.ndim == 1 else (len(strata), array.shape[1])
    result = np.empty(shape, dtype=np.float32)
    for index, item in enumerate(strata):
        winner = np.mean(array[item.winner_rows], axis=0, dtype=np.float64)
        loser = np.mean(array[item.loser_rows], axis=0, dtype=np.float64)
        result[index] = winner - loser
    if not np.all(np.isfinite(result)):
        raise AntitheticRankedValueError("ranked value contrast difference is non-finite")
    return result


def fit_rank_newton(
    differences: object, weights: object, device: object
) -> tuple[np.ndarray, dict[str, object]]:
    import torch

    difference = np.asarray(differences, dtype=np.float32)
    weight = np.asarray(weights, dtype=np.float64)
    if (
        difference.ndim != 2
        or not len(difference)
        or weight.shape != (len(difference),)
        or not np.all(np.isfinite(difference))
        or not np.all(np.isfinite(weight))
        or np.any(weight <= 0.0)
        or not math.isclose(float(weight.sum()), 1.0, rel_tol=0.0, abs_tol=1e-12)
    ):
        raise AntitheticRankedValueError("ranked value Newton input differs")
    x = torch.from_numpy(difference).to(device)
    q = torch.from_numpy(weight.astype(np.float32)).to(device)
    parameter = torch.zeros(difference.shape[1], dtype=torch.float32, device=device)
    steps = []
    for step in range(NEWTON_STEPS):
        margin = x @ parameter
        probability = torch.sigmoid(-margin)
        gradient = -(x.transpose(0, 1) @ (q * probability))
        gradient = gradient + RANK_L2 * parameter
        curvature = q * probability * (1.0 - probability)
        weighted_x = x * torch.sqrt(curvature).unsqueeze(1)
        hessian = weighted_x.transpose(0, 1) @ weighted_x
        hessian = (hessian + hessian.transpose(0, 1)) * 0.5
        hessian.diagonal().add_(RANK_L2)
        factor, info = torch.linalg.cholesky_ex(hessian)
        if int(info.item()) != 0:
            raise AntitheticRankedValueError("ranked value Newton Cholesky failed")
        delta = torch.cholesky_solve(gradient.unsqueeze(1), factor).squeeze(1)
        parameter = parameter - delta
        objective = torch.sum(q * torch.nn.functional.softplus(-(x @ parameter)))
        objective = objective + 0.5 * RANK_L2 * torch.dot(parameter, parameter)
        steps.append(
            {
                "step": step + 1,
                "objective": float(objective.item()),
                "gradient_l2": float(torch.linalg.vector_norm(gradient).item()),
                "delta_l2": float(torch.linalg.vector_norm(delta).item()),
                "cholesky_info": int(info.item()),
            }
        )
    result = parameter.detach().cpu().numpy().astype("<f4", copy=False)
    if not np.all(np.isfinite(result)):
        raise AntitheticRankedValueError("ranked value Newton parameter is non-finite")
    metadata = {
        "steps": steps,
        "parameter_l2": float(np.linalg.norm(result.astype(np.float64))),
        "parameter_sha256": sha256_array(result),
    }
    del x, q, parameter
    if getattr(device, "type", None) == "cuda":
        torch.cuda.empty_cache()
    return result, metadata


def predict_rank_score(
    features: object, mean: object, inverse_scale: object, weight: object
) -> np.ndarray:
    standardized = standardize_features(features, mean, inverse_scale)
    parameter = np.asarray(weight, dtype=np.float32)
    if parameter.shape != (standardized.shape[1],):
        raise AntitheticRankedValueError("ranked value parameter shape differs")
    score = np.tanh(standardized @ parameter).astype("<f4", copy=False)
    if not np.all(np.isfinite(score)) or np.any(score < -1.0) or np.any(score > 1.0):
        raise AntitheticRankedValueError("ranked value score is invalid")
    return score


def fit_ranked_endpoint(
    data: RankedPartition, strata: Sequence[ContrastStratum], device: object
) -> tuple[dict[str, np.ndarray], dict[str, object]]:
    validate_partition(data)
    oof = np.empty(len(data.target), dtype="<f4")
    folds = []
    for fold in range(CALIBRATION_FOLDS):
        training = data.pair_index % CALIBRATION_FOLDS != fold
        training_weights = data.weights[training].copy()
        training_weights /= training_weights.sum()
        mean, inverse_scale, standardizer = weighted_standardizer(
            data.features[training], training_weights
        )
        standardized = standardize_features(data.features, mean, inverse_scale)
        pair_keys = set(np.unique(data.pair_key[training]).tolist())
        training_strata = select_strata(strata, pair_keys)
        difference = contrast_differences(standardized, training_strata)
        rank_weight = contrast_weights(training_strata)
        parameter, fit = fit_rank_newton(difference, rank_weight, device)
        heldout = ~training
        oof[heldout] = np.tanh(
            standardized[heldout] @ parameter
        ).astype("<f4", copy=False)
        folds.append(
            {
                "fold": fold,
                "training_rows": int(training.sum()),
                "heldout_rows": int(heldout.sum()),
                "contrasts": len(training_strata),
                "standardizer": standardizer,
                "fit": fit,
            }
        )
    discordant_keys = {item.pair_key for item in strata}
    discordant = np.isin(data.pair_key, np.fromiter(discordant_keys, dtype=np.int64))
    calibration_weight = data.weights[discordant].copy()
    calibration_weight /= calibration_weight.sum()
    age_scale = fit_public_age_scale(
        prediction=oof[discordant],
        target=data.target[discordant],
        age=data.age[discordant],
        weights=calibration_weight,
    )
    mean, inverse_scale, standardizer = weighted_standardizer(
        data.features, data.weights
    )
    standardized = standardize_features(data.features, mean, inverse_scale)
    difference = contrast_differences(standardized, strata)
    rank_weight = contrast_weights(strata)
    parameter, final_fit = fit_rank_newton(difference, rank_weight, device)
    parameters = {
        "mean": mean,
        "inverse_scale": inverse_scale,
        "weight": parameter,
        "age_scale": age_scale,
    }
    prediction = predict_rank_score(data.features, mean, inverse_scale, parameter)
    prediction = (prediction * age_scale[data.age]).astype("<f4", copy=False)
    payload = b"".join(
        np.asarray(parameters[name], dtype="<f4").tobytes(order="C")
        for name in ("mean", "inverse_scale", "weight", "age_scale")
    )
    metadata = {
        "folds": folds,
        "standardizer": standardizer,
        "final_fit": final_fit,
        "oof_sha256": sha256_array(oof),
        "age_scale": age_scale.tolist(),
        "age_scale_sha256": sha256_array(age_scale),
        "parameter_payload_bytes": len(payload),
        "parameter_payload_sha256": hashlib.sha256(payload).hexdigest(),
        "update_prediction_sha256": sha256_array(prediction),
    }
    return parameters, metadata


def ranked_prediction(
    data: RankedPartition, parameters: Mapping[str, object]
) -> np.ndarray:
    score = predict_rank_score(
        data.features,
        parameters["mean"],
        parameters["inverse_scale"],
        parameters["weight"],
    )
    scale = np.asarray(parameters["age_scale"], dtype=np.float32)
    if scale.shape != (4,) or np.any(scale < 0.0) or np.any(scale > 1.0):
        raise AntitheticRankedValueError("ranked value age scale differs")
    return (score * scale[data.age]).astype("<f4", copy=False)


def fit_v26_endpoint(
    data: RankedPartition, device: object
) -> tuple[dict[str, np.ndarray], dict[str, object]]:
    """Recompute the frozen Rapid v26 ridge endpoint on the shared update view."""
    validate_partition(data)
    if data.name != "update":
        raise AntitheticRankedValueError("v26 baseline fit requires update data")
    oof = np.empty(len(data.target), dtype="<f4")
    folds = []
    for fold in range(CALIBRATION_FOLDS):
        training = data.pair_index % CALIBRATION_FOLDS != fold
        heldout = ~training
        training_weights = data.weights[training].copy()
        training_weights /= training_weights.sum()
        parameters, metadata = fit_structured_ridge(
            features=data.features[training],
            target=data.target[training],
            weights=training_weights,
            device=device,
        )
        oof[heldout] = predict_structured_ridge(
            data.features[heldout], parameters
        )
        folds.append(
            {
                "fold": fold,
                "training_rows": int(training.sum()),
                "heldout_rows": int(heldout.sum()),
                "fit": metadata,
            }
        )
    age_scale = fit_public_age_scale(
        prediction=oof,
        target=data.target,
        age=data.age,
        weights=data.weights,
    )
    parameters, final_fit = fit_structured_ridge(
        features=data.features,
        target=data.target,
        weights=data.weights,
        device=device,
    )
    parameters["age_scale"] = age_scale
    prediction = calibrated_prediction(
        predict_structured_ridge(data.features, parameters),
        data.age,
        age_scale,
    )
    payload = b"".join(
        np.asarray(parameters[name], dtype="<f4").tobytes(order="C")
        for name in ("mean", "inverse_scale", "weight", "bias", "age_scale")
    )
    metadata = {
        "folds": folds,
        "final_fit": final_fit,
        "oof_sha256": sha256_array(oof),
        "age_scale": age_scale.tolist(),
        "age_scale_sha256": sha256_array(age_scale),
        "parameter_payload_bytes": len(payload),
        "parameter_payload_sha256": hashlib.sha256(payload).hexdigest(),
        "update_prediction_sha256": sha256_array(prediction),
    }
    return parameters, metadata


def v26_prediction(
    data: RankedPartition, parameters: Mapping[str, object]
) -> np.ndarray:
    return calibrated_prediction(
        predict_structured_ridge(data.features, parameters),
        data.age,
        parameters["age_scale"],
    )


def _rank_metrics(margin: np.ndarray, weight: np.ndarray) -> dict[str, float | int]:
    normalized = weight / weight.sum()
    return {
        "samples": len(margin),
        "logistic_loss": float(np.dot(normalized, np.logaddexp(0.0, -margin))),
        "strict_accuracy": float(np.dot(normalized, margin > 0.0)),
        "tie_fraction": float(np.dot(normalized, margin == 0.0)),
        "signed_margin": float(np.dot(normalized, margin)),
    }


def _raw_metrics(
    prediction: np.ndarray, target: np.ndarray, weight: np.ndarray
) -> dict[str, float]:
    normalized = weight / weight.sum()
    mean = float(np.dot(normalized, prediction))
    return {
        "mse": float(np.dot(normalized, np.square(prediction - target))),
        "auc": weighted_auc(prediction, target, normalized),
        "sign_accuracy": float(
            np.dot(normalized, (prediction >= 0.0) == (target > 0.0))
        ),
        "mean": mean,
        "standard_deviation": float(
            np.sqrt(np.dot(normalized, np.square(prediction - mean)))
        ),
    }


def evaluate_ranked_partition(
    data: RankedPartition,
    strata: Sequence[ContrastStratum],
    candidate: object,
    baseline: object,
) -> tuple[dict[str, object], dict[str, np.ndarray]]:
    candidate = np.asarray(candidate, dtype=np.float64)
    baseline = np.asarray(baseline, dtype=np.float64)
    if (
        candidate.shape != data.target.shape
        or baseline.shape != data.target.shape
        or not np.all(np.isfinite(candidate))
        or not np.all(np.isfinite(baseline))
        or np.any(np.abs(candidate) > 1.0)
        or np.any(np.abs(baseline) > 1.0)
    ):
        raise AntitheticRankedValueError("ranked value evaluation prediction differs")
    candidate_margin = contrast_differences(candidate, strata).astype(np.float64)
    baseline_margin = contrast_differences(baseline, strata).astype(np.float64)
    weight = contrast_weights(strata)

    def subgroup(selected: np.ndarray) -> dict[str, object]:
        if not np.any(selected):
            raise AntitheticRankedValueError("ranked value evaluation subgroup is empty")
        result = {
            "candidate": _rank_metrics(candidate_margin[selected], weight[selected]),
            "baseline": _rank_metrics(baseline_margin[selected], weight[selected]),
        }
        result["roots"] = len(np.unique(pair_key[selected]))
        return result

    actor_array = np.asarray([item.actor for item in strata], dtype=np.int64)
    age_array = np.asarray([item.age for item in strata], dtype=np.int64)
    generation_array = np.asarray(
        [item.generation for item in strata], dtype=np.int64
    )
    pair_key = np.asarray([item.pair_key for item in strata], dtype=np.int64)
    trajectory_candidate = []
    trajectory_baseline = []
    trajectory_weight = []
    for generation in GENERATIONS:
        generation_pairs = sorted(
            set(pair_key[generation_array == generation].tolist())
        )
        for key in generation_pairs:
            for actor in (0, 1):
                selected = (pair_key == key) & (actor_array == actor)
                local_weight = weight[selected] / weight[selected].sum()
                trajectory_candidate.append(
                    float(np.dot(local_weight, candidate_margin[selected]))
                )
                trajectory_baseline.append(
                    float(np.dot(local_weight, baseline_margin[selected]))
                )
                trajectory_weight.append(1.0 / (4.0 * len(generation_pairs) * 2.0))
    trajectory_candidate_array = np.asarray(trajectory_candidate, dtype=np.float64)
    trajectory_baseline_array = np.asarray(trajectory_baseline, dtype=np.float64)
    trajectory_weight_array = np.asarray(trajectory_weight, dtype=np.float64)
    candidate_loss = np.logaddexp(0.0, -candidate_margin)
    baseline_loss = np.logaddexp(0.0, -baseline_margin)
    unique_pairs = np.unique(pair_key)
    pair_gain = np.empty(len(unique_pairs), dtype=np.float64)
    pair_generation = np.empty(len(unique_pairs), dtype=np.int64)
    for index, key in enumerate(unique_pairs):
        selected = pair_key == key
        local_weight = weight[selected] / weight[selected].sum()
        pair_gain[index] = float(
            np.dot(local_weight, baseline_loss[selected] - candidate_loss[selected])
        )
        pair_generation[index] = int(generation_array[selected][0])
    micro = np.full(len(data.target), 1.0 / len(data.target), dtype=np.float64)
    report = {
        "counts": {
            "rows": len(data.target),
            "pairs": len(np.unique(data.pair_key)),
            "discordant_pairs": len(unique_pairs),
            "contrasts": len(strata),
        },
        "rank": subgroup(np.ones(len(strata), dtype=np.bool_)),
        "trajectory": {
            "candidate": _rank_metrics(
                trajectory_candidate_array, trajectory_weight_array
            ),
            "baseline": _rank_metrics(
                trajectory_baseline_array, trajectory_weight_array
            ),
        },
        "actors": {
            str(actor): subgroup(actor_array == actor) for actor in (0, 1)
        },
        "ages": {
            "0": subgroup(age_array == 0),
            "1": subgroup(age_array == 1),
            "late_2_3": subgroup(age_array >= 2),
        },
        "generations": {
            str(generation): subgroup(generation_array == generation)
            for generation in GENERATIONS
        },
        "raw_value": {
            "pair_macro": {
                "candidate": _raw_metrics(candidate, data.target, data.weights),
                "baseline": _raw_metrics(baseline, data.target, data.weights),
            },
            "decision_micro": {
                "candidate": _raw_metrics(candidate, data.target, micro),
                "baseline": _raw_metrics(baseline, data.target, micro),
            },
        },
        "hashes": {
            "candidate_prediction_sha256": sha256_array(
                candidate.astype("<f4", copy=False)
            ),
            "baseline_prediction_sha256": sha256_array(
                baseline.astype("<f4", copy=False)
            ),
            "candidate_margin_sha256": sha256_array(candidate_margin),
            "baseline_margin_sha256": sha256_array(baseline_margin),
            "pair_loss_gain_sha256": sha256_array(pair_gain),
        },
    }
    arrays = {
        "candidate_margin": candidate_margin,
        "baseline_margin": baseline_margin,
        "weight": weight,
        "actor": actor_array,
        "age": age_array,
        "generation": generation_array,
        "pair_key": pair_key,
        "pair_loss_gain": pair_gain,
        "pair_generation": pair_generation,
        "candidate_prediction": candidate,
        "baseline_prediction": baseline,
        "target": data.target.astype(np.float64, copy=False),
        "raw_weight": data.weights,
    }
    return report, arrays


def combine_ranked_evaluations(
    first: Mapping[str, np.ndarray], second: Mapping[str, np.ndarray]
) -> tuple[dict[str, object], list[float]]:
    candidate = np.concatenate(
        [first["candidate_margin"], second["candidate_margin"]]
    )
    baseline = np.concatenate(
        [first["baseline_margin"], second["baseline_margin"]]
    )
    weight = np.concatenate([first["weight"] * 0.5, second["weight"] * 0.5])
    actor = np.concatenate([first["actor"], second["actor"]])
    age = np.concatenate([first["age"], second["age"]])

    def view(selected: np.ndarray) -> dict[str, object]:
        return {
            "candidate": _rank_metrics(candidate[selected], weight[selected]),
            "baseline": _rank_metrics(baseline[selected], weight[selected]),
        }

    report = {
        "rank": view(np.ones(len(candidate), dtype=np.bool_)),
        "actors": {str(value): view(actor == value) for value in (0, 1)},
        "ages": {
            "0": view(age == 0),
            "1": view(age == 1),
            "late_2_3": view(age >= 2),
        },
    }
    raw_candidate = np.concatenate(
        [first["candidate_prediction"], second["candidate_prediction"]]
    )
    raw_baseline = np.concatenate(
        [first["baseline_prediction"], second["baseline_prediction"]]
    )
    raw_target = np.concatenate([first["target"], second["target"]])
    macro_weight = np.concatenate(
        [first["raw_weight"] * 0.5, second["raw_weight"] * 0.5]
    )
    micro_weight = np.concatenate(
        [
            np.full(
                len(first["target"]), 0.5 / len(first["target"]), dtype=np.float64
            ),
            np.full(
                len(second["target"]),
                0.5 / len(second["target"]),
                dtype=np.float64,
            ),
        ]
    )
    report["raw_value"] = {
        "pair_macro": {
            "candidate": _raw_metrics(raw_candidate, raw_target, macro_weight),
            "baseline": _raw_metrics(raw_baseline, raw_target, macro_weight),
        },
        "decision_micro": {
            "candidate": _raw_metrics(raw_candidate, raw_target, micro_weight),
            "baseline": _raw_metrics(raw_baseline, raw_target, micro_weight),
        },
    }
    rng = np.random.Generator(np.random.PCG64(RUN_SEED))
    first_gain = np.asarray(first["pair_loss_gain"], dtype=np.float64)
    second_gain = np.asarray(second["pair_loss_gain"], dtype=np.float64)
    samples = np.empty(BOOTSTRAP_REPETITIONS, dtype=np.float64)
    for repetition in range(BOOTSTRAP_REPETITIONS):
        left = first_gain[rng.integers(0, len(first_gain), size=len(first_gain))]
        right = second_gain[rng.integers(0, len(second_gain), size=len(second_gain))]
        samples[repetition] = 0.5 * (float(left.mean()) + float(right.mean()))
    interval = np.quantile(samples, [0.025, 0.975], method="linear").tolist()
    report["pair_loss_gain"] = {
        "pairs": len(first_gain) + len(second_gain),
        "partition_equal_mean": 0.5
        * (float(first_gain.mean()) + float(second_gain.mean())),
        "bootstrap_95": interval,
        "bootstrap_repetitions": BOOTSTRAP_REPETITIONS,
        "bootstrap_seed": RUN_SEED,
        "bootstrap_sha256": sha256_array(samples),
    }
    return report, interval


def development_gates(
    control_a: Mapping[str, object],
    control_b: Mapping[str, object],
    combined: Mapping[str, object],
    *,
    age_scale: Sequence[float],
    reproducible: bool,
    integrity: bool,
) -> dict[str, bool]:
    gates: dict[str, bool] = {
        "integrity": bool(integrity),
        "reproducible": bool(reproducible),
    }
    for label, view in (
        ("control_a", control_a),
        ("control_b", control_b),
        ("combined", combined),
    ):
        rank = view["rank"]
        gates[f"{label}_rank_accuracy"] = (
            rank["candidate"]["strict_accuracy"] >= 0.58
        )
        gates[f"{label}_rank_accuracy_gain"] = (
            rank["candidate"]["strict_accuracy"]
            >= rank["baseline"]["strict_accuracy"] + 0.02
        )
        gates[f"{label}_rank_loss"] = (
            rank["candidate"]["logistic_loss"]
            < rank["baseline"]["logistic_loss"]
        )
    for label, view in (("control_a", control_a), ("control_b", control_b)):
        gates[f"{label}_trajectory_accuracy"] = (
            view["trajectory"]["candidate"]["strict_accuracy"] >= 0.575
        )
        for weighting in ("pair_macro", "decision_micro"):
            raw = view["raw_value"][weighting]
            gates[f"{label}_{weighting}_mse"] = (
                raw["candidate"]["mse"] <= raw["baseline"]["mse"] + 0.02
            )
            gates[f"{label}_{weighting}_auc"] = (
                raw["candidate"]["auc"] >= raw["baseline"]["auc"] - 0.02
            )
    for actor in ("0", "1"):
        gates[f"combined_actor_{actor}"] = (
            combined["actors"][actor]["candidate"]["strict_accuracy"] >= 0.56
        )
    for age in ("0", "1", "late_2_3"):
        view = combined["ages"][age]
        gates[f"combined_age_{age}_accuracy"] = (
            view["candidate"]["strict_accuracy"] >= 0.55
        )
        gates[f"combined_age_{age}_protection"] = (
            view["candidate"]["strict_accuracy"]
            >= view["baseline"]["strict_accuracy"]
        )
    improved_cells = 0
    cell_protection = True
    cell_support = True
    for label, view in (("control_a", control_a), ("control_b", control_b)):
        for generation in ("1", "2", "3", "4"):
            cell = view["generations"][generation]
            candidate_accuracy = cell["candidate"]["strict_accuracy"]
            baseline_accuracy = cell["baseline"]["strict_accuracy"]
            improved_cells += candidate_accuracy > baseline_accuracy
            cell_protection &= candidate_accuracy >= baseline_accuracy - 0.05
            cell_support &= cell["roots"] >= 5
    gates["generation_cells_improved"] = improved_cells >= 6
    gates["generation_cells_protected"] = cell_protection
    gates["generation_cells_supported"] = cell_support
    prediction_std = combined["raw_value"]["pair_macro"]["candidate"][
        "standard_deviation"
    ]
    gates["prediction_std"] = 0.10 <= prediction_std <= 0.60
    scale = np.asarray(age_scale, dtype=np.float64)
    gates["age_scale"] = (
        scale.shape == (4,)
        and np.all(np.isfinite(scale))
        and np.all((0.0 <= scale) & (scale <= 1.0))
        and int(np.sum(scale > 0.0)) >= 3
    )
    gates["pair_bootstrap"] = combined["pair_loss_gain"]["bootstrap_95"][0] > 0.0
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
            "peak_cuda_bytes",
        }
    }
