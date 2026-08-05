from __future__ import annotations

import hashlib
import json
import math
from dataclasses import dataclass
from typing import Mapping, Sequence

import numpy as np

from .family_outcome_prior import group_bootstrap_interval
from .structured_outcome_value import (
    FEATURE_COUNT,
    RIDGE_LAMBDA,
    STANDARD_DEVIATION_FLOOR,
    STANDARDIZED_CLIP,
    StructuredBaselines,
    baseline_predictions,
)


CONTRACT_ID = "rapid-v26-structured-selfplay-leaf-value-v1"
REPORT_CONTRACT_ID = "rapid-v26-structured-selfplay-leaf-value-report-v1"
SCHEMA_VERSION = 1
RUN_SEED = 20260805
GENERATIONS = (1, 2, 3, 4)
CALIBRATION_FOLDS = 5
FEATURE_BATCH_SIZE = 2_048
STATISTICS_BATCH_SIZE = 4_096
FIRST_PROGRESS_DEADLINE_SECONDS = 60
TOTAL_DEADLINE_SECONDS = 360

EXPECTED_SELF_PLAY_SHA256 = {
    1: "a6320892c03e11c6e0b53fbb3f0cd5b2d5ee9cb098c66c1a0b1f8827c4e540cb",
    2: "60f3472843f0e18f07cc5705b1477560b9e74ad3ba12afd2ff8d81e030ab8694",
    3: "fb7f0bc7b90a125286973962b6f271af07d92e5c11dbeb85e7fcf5266c18e24e",
    4: "e9eb08c8c2f963ffc24df230f668f5137d62446399fb7e72950812cd82c2740e",
}
EXPECTED_SELF_PLAY_MANIFEST_FILE_SHA256 = {
    1: "5de996ae8798ad3e6f08d8f46d44571e5f7e2ff3680a255b67d129676a877418",
    2: "66636fd73883b0c1223db740010cb80b089bc3a9acf9340995efc218ebe474fe",
    3: "963642970dfc97d382d9258c061e365eeca91045791ff1f178f81c7d3204fec0",
    4: "479e7c0c5318d069c41fe77a7d23d50d355024ad144f974014b2290915e1e40c",
}
EXPECTED_SOURCE_BUNDLES = {
    1: "41be5a08402cdf405d767783c6a3d121e88610ecbbfa5d937db8c601f0d0a776",
    2: "d0f721e015987b391f15ada23ad92e680e94ce073c5c07b81c26ca84d2156426",
    3: "e0067320f9bd0426206d2858455861f3989d38fb2a8cea2d4b5f48c655ddf908",
    4: "04ac26c21e88416a835d18d8c4245a160631b426581f8f1d1cd11090d4e360aa",
}
PARTITION_BOUNDS = {
    "update": (0, 80),
    "audit": (104, 128),
}
EXPECTED_PARTITION_ROWS = {
    "update": {1: 19_992, 2: 19_383, 3: 19_709, 4: 19_537},
    "audit": {1: 5_832, 2: 5_812, 3: 5_944, 4: 6_043},
}
EXPECTED_PARTITION_COUNTS = {
    "update": {"pairs": 320, "games": 640, "rows": 78_621},
    "audit": {"pairs": 96, "games": 192, "rows": 23_631},
}


class StructuredSelfPlayValueError(RuntimeError):
    pass


def canonical_sha256(value: object) -> str:
    payload = json.dumps(
        value, ensure_ascii=False, separators=(",", ":"), sort_keys=True
    ).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


@dataclass(frozen=True)
class PartitionSpan:
    generation: int
    partition: str
    row_start: int
    rows: int
    games: tuple[Mapping[str, object], ...]
    identity_sha256: str


def _partition_span(
    *,
    generation: int,
    partition: str,
    games: Sequence[Mapping[str, object]],
    lower_pair: int,
    upper_pair: int,
    expected_rows: int,
) -> PartitionSpan:
    selected = sorted(
        (
            {
                "pair_index": int(game["pair_index"]),
                "seat_swap": int(game["seat_swap"]),
                "root_seed": int(game["root_seed"]),
                "row_start": int(game["row_start"]),
                "decisions": int(game["decisions"]),
            }
            for game in games
            if lower_pair <= int(game["pair_index"]) < upper_pair
        ),
        key=lambda game: int(game["row_start"]),
    )
    pair_count = upper_pair - lower_pair
    if len(selected) != pair_count * 2 or not selected:
        raise StructuredSelfPlayValueError(
            f"structured self-play {partition} game count differs"
        )
    expected_pair_seats = [
        (pair_index, seat_swap)
        for pair_index in range(lower_pair, upper_pair)
        for seat_swap in (0, 1)
    ]
    actual_pair_seats = sorted(
        (game["pair_index"], game["seat_swap"]) for game in selected
    )
    if actual_pair_seats != expected_pair_seats:
        raise StructuredSelfPlayValueError(
            f"structured self-play {partition} pair/seat coverage differs"
        )
    for pair_index in range(lower_pair, upper_pair):
        roots = {
            game["root_seed"]
            for game in selected
            if game["pair_index"] == pair_index
        }
        if len(roots) != 1:
            raise StructuredSelfPlayValueError(
                f"structured self-play {partition} seat-swap root differs"
            )
    cursor = selected[0]["row_start"]
    for game in selected:
        if (
            game["row_start"] != cursor
            or game["decisions"] < 1
            or game["pair_index"] < lower_pair
            or game["pair_index"] >= upper_pair
            or game["seat_swap"] not in (0, 1)
        ):
            raise StructuredSelfPlayValueError(
                f"structured self-play {partition} row span differs"
            )
        cursor += game["decisions"]
    rows = cursor - selected[0]["row_start"]
    if rows != expected_rows:
        raise StructuredSelfPlayValueError(
            f"structured self-play {partition} row count differs"
        )
    identity = {
        "generation": generation,
        "partition": partition,
        "pair_bounds": [lower_pair, upper_pair],
        "row_start": selected[0]["row_start"],
        "rows": rows,
        "games": selected,
    }
    return PartitionSpan(
        generation=generation,
        partition=partition,
        row_start=selected[0]["row_start"],
        rows=rows,
        games=tuple(selected),
        identity_sha256=canonical_sha256(identity),
    )


def generation_partition_span(
    manifest: Mapping[str, object], *, generation: int, partition: str
) -> PartitionSpan:
    if generation not in GENERATIONS or partition not in PARTITION_BOUNDS:
        raise StructuredSelfPlayValueError(
            "structured self-play partition request is invalid"
        )
    admission = manifest.get("admission", {})
    training_shard = manifest.get("training_shard", {})
    if (
        manifest.get("manifest_sha256") != EXPECTED_SELF_PLAY_SHA256[generation]
        or manifest.get("collection_generation") != generation
        or manifest.get("source_bundle_sha256")
        != EXPECTED_SOURCE_BUNDLES[generation]
        or admission.get("games") != 256
        or not isinstance(training_shard, Mapping)
        or len(training_shard.get("games", [])) != 256
    ):
        raise StructuredSelfPlayValueError(
            f"structured self-play generation {generation} identity differs"
        )
    lower, upper = PARTITION_BOUNDS[partition]
    return _partition_span(
        generation=generation,
        partition=partition,
        games=training_shard["games"],
        lower_pair=lower,
        upper_pair=upper,
        expected_rows=EXPECTED_PARTITION_ROWS[partition][generation],
    )


def partition_row_weights(
    games: Sequence[Mapping[str, object]], *, total_pairs: int
) -> np.ndarray:
    if total_pairs < 1 or len(games) != total_pairs * 2:
        raise StructuredSelfPlayValueError(
            "structured self-play weighting game count differs"
        )
    weights = []
    for game in games:
        decisions = int(game["decisions"])
        if decisions < 1:
            raise StructuredSelfPlayValueError(
                "structured self-play weighting decision count differs"
            )
        weights.append(
            np.full(
                decisions,
                1.0 / (total_pairs * 2.0 * decisions),
                dtype=np.float64,
            )
        )
    result = np.concatenate(weights)
    if not math.isclose(float(result.sum()), 1.0, rel_tol=0.0, abs_tol=1e-12):
        raise StructuredSelfPlayValueError(
            "structured self-play weights do not sum to one"
        )
    return result


def weighted_standardizer(
    features: object, weights: object
) -> tuple[np.ndarray, np.ndarray, dict[str, object]]:
    features = np.asarray(features, dtype=np.float32)
    weights = np.asarray(weights, dtype=np.float64)
    if (
        features.ndim != 2
        or features.shape[1] != FEATURE_COUNT
        or weights.shape != (len(features),)
        or not len(features)
        or not np.all(np.isfinite(features))
        or not np.all(np.isfinite(weights))
        or np.any(weights <= 0.0)
        or not math.isclose(float(weights.sum()), 1.0, rel_tol=0.0, abs_tol=1e-12)
    ):
        raise StructuredSelfPlayValueError(
            "structured self-play standardizer input differs"
        )
    mean = np.zeros(FEATURE_COUNT, dtype=np.float64)
    second = np.zeros(FEATURE_COUNT, dtype=np.float64)
    for offset in range(0, len(features), STATISTICS_BATCH_SIZE):
        stop = min(offset + STATISTICS_BATCH_SIZE, len(features))
        chunk = features[offset:stop].astype(np.float64)
        chunk_weight = weights[offset:stop, None]
        mean += np.sum(chunk * chunk_weight, axis=0, dtype=np.float64)
        second += np.sum(np.square(chunk) * chunk_weight, axis=0, dtype=np.float64)
    variance = np.maximum(0.0, second - np.square(mean))
    deviation = np.sqrt(variance)
    inverse_scale = np.ones(FEATURE_COUNT, dtype=np.float64)
    np.divide(
        1.0,
        deviation,
        out=inverse_scale,
        where=deviation >= STANDARD_DEVIATION_FLOOR,
    )
    mean32 = mean.astype("<f4")
    inverse32 = inverse_scale.astype("<f4")
    if not np.all(np.isfinite(mean32)) or not np.all(np.isfinite(inverse32)):
        raise StructuredSelfPlayValueError(
            "structured self-play standardizer is non-finite"
        )
    metadata = {
        "constant_features": int(
            np.sum(deviation < STANDARD_DEVIATION_FLOOR)
        ),
        "minimum_nonconstant_std": float(
            deviation[deviation >= STANDARD_DEVIATION_FLOOR].min()
        ),
        "maximum_std": float(deviation.max()),
        "mean_sha256": hashlib.sha256(mean32.tobytes()).hexdigest(),
        "inverse_scale_sha256": hashlib.sha256(
            inverse32.tobytes()
        ).hexdigest(),
    }
    return mean32, inverse32, metadata


def standardize_features(
    features: object, mean: object, inverse_scale: object
) -> np.ndarray:
    features = np.asarray(features, dtype=np.float32)
    mean = np.asarray(mean, dtype=np.float32)
    inverse_scale = np.asarray(inverse_scale, dtype=np.float32)
    if (
        features.ndim != 2
        or features.shape[1] != FEATURE_COUNT
        or mean.shape != (FEATURE_COUNT,)
        or inverse_scale.shape != (FEATURE_COUNT,)
    ):
        raise StructuredSelfPlayValueError(
            "structured self-play standardization shape differs"
        )
    standardized = np.empty_like(features)
    for offset in range(0, len(features), STATISTICS_BATCH_SIZE):
        stop = min(offset + STATISTICS_BATCH_SIZE, len(features))
        standardized[offset:stop] = np.clip(
            (features[offset:stop] - mean) * inverse_scale,
            -STANDARDIZED_CLIP,
            STANDARDIZED_CLIP,
        )
    if not np.all(np.isfinite(standardized)):
        raise StructuredSelfPlayValueError(
            "structured self-play standardized feature is non-finite"
        )
    return standardized


def fit_structured_ridge(
    *, features: object, target: object, weights: object, device: object
) -> tuple[dict[str, np.ndarray], dict[str, object]]:
    import torch

    features = np.asarray(features, dtype=np.float32)
    target = np.asarray(target, dtype=np.float32)
    weights = np.asarray(weights, dtype=np.float64)
    if (
        target.shape != (len(features),)
        or weights.shape != target.shape
        or not np.all(np.isin(target, (-1.0, 1.0)))
        or not np.all(np.isfinite(weights))
        or np.any(weights <= 0.0)
        or not math.isclose(float(weights.sum()), 1.0, rel_tol=0.0, abs_tol=1e-12)
    ):
        raise StructuredSelfPlayValueError(
            "structured self-play ridge labels differ"
        )
    mean, inverse_scale, standardizer = weighted_standardizer(features, weights)
    standardized = standardize_features(features, mean, inverse_scale)
    target_mean = float(np.dot(weights, target.astype(np.float64)))
    bias = np.asarray([target_mean], dtype="<f4")
    centered_target = target - bias[0]

    x = torch.from_numpy(standardized).to(device)
    square_root_weight = torch.from_numpy(
        np.sqrt(weights).astype(np.float32)
    ).to(device)
    weighted_x = x * square_root_weight.unsqueeze(1)
    weighted_y = torch.from_numpy(centered_target).to(device) * square_root_weight
    gram = weighted_x.transpose(0, 1) @ weighted_x
    gram = (gram + gram.transpose(0, 1)) * 0.5
    gram.diagonal().add_(RIDGE_LAMBDA)
    right = weighted_x.transpose(0, 1) @ weighted_y
    factor, info = torch.linalg.cholesky_ex(gram)
    if int(info.item()) != 0:
        raise StructuredSelfPlayValueError(
            "structured self-play ridge Cholesky failed"
        )
    weight = torch.cholesky_solve(right.unsqueeze(1), factor).squeeze(1)
    weight_array = weight.detach().cpu().numpy().astype("<f4", copy=False)
    if weight_array.shape != (FEATURE_COUNT,) or not np.all(
        np.isfinite(weight_array)
    ):
        raise StructuredSelfPlayValueError(
            "structured self-play ridge parameter differs"
        )
    parameters = {
        "mean": mean,
        "inverse_scale": inverse_scale,
        "weight": weight_array,
        "bias": bias,
    }
    payload = b"".join(
        np.asarray(parameters[name], dtype="<f4").tobytes(order="C")
        for name in ("mean", "inverse_scale", "weight", "bias")
    )
    metadata = {
        "standardizer": standardizer,
        "target_mean_float64": target_mean,
        "weight_l2": float(np.linalg.norm(weight_array.astype(np.float64))),
        "parameter_sha256": hashlib.sha256(payload).hexdigest(),
        "cholesky_info": int(info.item()),
        "parameter_bytes": len(payload),
    }
    del x, square_root_weight, weighted_x, weighted_y, gram, right, factor, weight
    if getattr(device, "type", None) == "cuda":
        torch.cuda.empty_cache()
    return parameters, metadata


def predict_structured_ridge(
    features: object, parameters: Mapping[str, object]
) -> np.ndarray:
    standardized = standardize_features(
        features, parameters["mean"], parameters["inverse_scale"]
    )
    raw = standardized @ np.asarray(parameters["weight"], dtype=np.float32)
    raw = raw + np.asarray(parameters["bias"], dtype=np.float32)[0]
    prediction = np.clip(raw, -1.0, 1.0).astype("<f4", copy=False)
    if not np.all(np.isfinite(prediction)):
        raise StructuredSelfPlayValueError(
            "structured self-play prediction is non-finite"
        )
    return prediction


def fit_public_age_scale(
    *, prediction: object, target: object, age: object, weights: object
) -> np.ndarray:
    prediction = np.asarray(prediction, dtype=np.float64)
    target = np.asarray(target, dtype=np.float64)
    age = np.asarray(age, dtype=np.int64)
    weights = np.asarray(weights, dtype=np.float64)
    if (
        prediction.ndim != 1
        or target.shape != prediction.shape
        or age.shape != prediction.shape
        or weights.shape != prediction.shape
        or not np.all(np.isfinite(prediction))
        or not np.all(np.isin(target, (-1.0, 1.0)))
        or not np.all(np.isin(age, (0, 1, 2, 3)))
        or not np.all(np.isfinite(weights))
        or np.any(weights <= 0.0)
    ):
        raise StructuredSelfPlayValueError(
            "structured self-play age calibration arrays differ"
        )
    scale = np.empty(4, dtype="<f4")
    for age_id in range(4):
        selected = age == age_id
        numerator = float(
            np.dot(weights[selected], prediction[selected] * target[selected])
        )
        denominator = float(
            np.dot(weights[selected], np.square(prediction[selected]))
        )
        if denominator <= 0.0 or not math.isfinite(numerator / denominator):
            raise StructuredSelfPlayValueError(
                f"structured self-play age {age_id} calibration differs"
            )
        scale[age_id] = np.clip(numerator / denominator, 0.0, 1.0)
    return scale


def calibrated_prediction(
    prediction: object, age: object, scale: object
) -> np.ndarray:
    prediction = np.asarray(prediction, dtype=np.float32)
    age = np.asarray(age, dtype=np.int64)
    scale = np.asarray(scale, dtype=np.float32)
    if (
        prediction.ndim != 1
        or age.shape != prediction.shape
        or scale.shape != (4,)
        or not np.all(np.isin(age, (0, 1, 2, 3)))
        or not np.all(np.isfinite(prediction))
        or not np.all(np.isfinite(scale))
        or np.any(scale < 0.0)
        or np.any(scale > 1.0)
    ):
        raise StructuredSelfPlayValueError(
            "structured self-play calibrated prediction differs"
        )
    return (prediction * scale[age]).astype("<f4", copy=False)


def parameter_payload(
    parameters: Mapping[str, object], age_scale: object
) -> bytes:
    payload = b"".join(
        np.asarray(parameters[name], dtype="<f4").tobytes(order="C")
        for name in ("mean", "inverse_scale", "weight", "bias")
    )
    payload += np.asarray(age_scale, dtype="<f4").tobytes(order="C")
    if len(payload) != 16_040:
        raise StructuredSelfPlayValueError(
            "structured self-play parameter payload size differs"
        )
    return payload


def pair_mse_gain_summary(
    *,
    prediction: object,
    target: object,
    actor: object,
    age: object,
    starter_self: object,
    weights: object,
    pair_index: object,
    baselines: StructuredBaselines,
) -> dict[str, object]:
    prediction = np.asarray(prediction, dtype=np.float64)
    target = np.asarray(target, dtype=np.float64)
    actor = np.asarray(actor, dtype=np.int64)
    age = np.asarray(age, dtype=np.int64)
    starter_self = np.asarray(starter_self, dtype=np.int64)
    weights = np.asarray(weights, dtype=np.float64)
    pair_index = np.asarray(pair_index, dtype=np.int64)
    if not (
        target.shape
        == actor.shape
        == age.shape
        == starter_self.shape
        == weights.shape
        == pair_index.shape
        == prediction.shape
    ):
        raise StructuredSelfPlayValueError(
            "structured self-play pair metric arrays differ"
        )
    simple = baseline_predictions(baselines, actor, age, starter_self)
    best_name = min(
        simple,
        key=lambda name: float(
            np.dot(weights / weights.sum(), np.square(simple[name] - target))
        ),
    )
    unique = np.unique(pair_index)
    if not np.array_equal(unique, np.arange(len(unique))):
        raise StructuredSelfPlayValueError(
            "structured self-play pair indices are not dense"
        )
    gain = np.empty(len(unique), dtype=np.float64)
    for group in unique:
        selected = pair_index == group
        group_weight = weights[selected] / weights[selected].sum()
        baseline_mse = float(
            np.dot(group_weight, np.square(simple[best_name][selected] - target[selected]))
        )
        candidate_mse = float(
            np.dot(group_weight, np.square(prediction[selected] - target[selected]))
        )
        gain[group] = baseline_mse - candidate_mse
    interval = group_bootstrap_interval(
        gain, np.arange(len(gain), dtype=np.int64), len(gain)
    )
    return {
        "baseline": best_name,
        "pairs": len(gain),
        "mean_gain": float(gain.mean()),
        "minimum_gain": float(gain.min()),
        "maximum_gain": float(gain.max()),
        "positive_pairs": int(np.sum(gain > 0.0)),
        "bootstrap_95": interval,
        "gain_sha256": hashlib.sha256(
            gain.astype("<f8", copy=False).tobytes()
        ).hexdigest(),
    }


def _best_subgroup_mse(
    view: Mapping[str, object], subgroup: str, key: str
) -> float:
    return min(
        float(simple[subgroup][key]["mse"])
        for simple in view["simple"].values()
    )


def confirmation_gates(
    *,
    macro: Mapping[str, object],
    micro: Mapping[str, object],
    generations: Mapping[str, Mapping[str, object]],
    pair_gain: Mapping[str, object],
    integrity: bool,
) -> dict[str, bool]:
    macro_candidate = macro["candidate"]
    micro_candidate = micro["candidate"]
    gates = {
        "integrity": bool(integrity),
        "macro_mse": (
            macro_candidate["mse"] <= macro["best_simple_mse"] - 0.05
        ),
        "macro_auc": (
            macro_candidate["auc"] >= macro["best_simple_auc"] + 0.10
        ),
        "micro_mse": (
            micro_candidate["mse"] <= micro["best_simple_mse"] - 0.05
        ),
        "micro_auc": (
            micro_candidate["auc"] >= micro["best_simple_auc"] + 0.10
        ),
        "age_2_auc": macro_candidate["ages"]["2"]["auc"] >= 0.65,
        "age_3_auc": macro_candidate["ages"]["3"]["auc"] >= 0.75,
        "prediction_std_min": macro_candidate["standard_deviation"] >= 0.15,
        "prediction_std_max": macro_candidate["standard_deviation"] <= 0.50,
        "positive_pairs": pair_gain["positive_pairs"] >= 58,
        "pair_bootstrap": pair_gain["bootstrap_95"][0] > 0.02,
    }
    for actor in ("0", "1"):
        gates[f"actor_{actor}_mse"] = (
            macro_candidate["actors"][actor]["mse"]
            <= _best_subgroup_mse(macro, "actors", actor)
        )
        gates[f"actor_{actor}_auc"] = (
            macro_candidate["actors"][actor]["auc"] >= 0.60
        )
    for relation, label in (("0", "opponent"), ("1", "self")):
        gates[f"starter_{label}_mse"] = (
            macro_candidate["starter"][relation]["mse"]
            <= _best_subgroup_mse(macro, "starter", relation)
        )
        gates[f"starter_{label}_auc"] = (
            macro_candidate["starter"][relation]["auc"] >= 0.60
        )
    for generation in GENERATIONS:
        view = generations[str(generation)]
        gates[f"generation_{generation}_mse"] = (
            view["candidate"]["mse"] <= view["best_simple_mse"]
        )
        gates[f"generation_{generation}_auc"] = (
            view["candidate"]["auc"] >= 0.55
        )
    gates["passed"] = all(gates.values())
    return gates
