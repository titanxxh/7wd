from __future__ import annotations

import hashlib
import json
import math
from dataclasses import dataclass
from typing import Mapping

import numpy as np


CONTRACT_ID = "rapid-v23-actor-relative-structured-value-v1"
REPORT_CONTRACT_ID = "rapid-v23-actor-relative-structured-value-report-v1"
SCHEMA_VERSION = 1
OBSERVATION_SCHEMA_SHA256 = (
    "9682e9b504750786d15fa744f4b53d0914034bc915485941c7264d01d9fc67ef"
)
MATERIAL_SHA256 = "dd15a1e9076ee6dac3e33b43138774c3d7d8117fa551ce3be8a7f1fe61496a1d"

HEADER_WIDTH = 138
CORE_HEADER_WIDTH = 42
MATERIAL_COUNT = 183
PLACEMENT_WIDTH = 6
OBSERVATION_WIDTH = HEADER_WIDTH + MATERIAL_COUNT * PLACEMENT_WIDTH
NODE_KIND_COUNT = 49
MATERIAL_KIND_COUNT = 8
ZONE_COUNT = 11
OWNER_RELATION_COUNT = 3
FLAG_COUNT = 6
MATERIAL_OFFSETS = np.asarray(
    (0, 16, 107, 122, 138, 154, 170, 180, 183), dtype=np.int64
)
ACTIVE_FLAG_MASK = (1 << 1) | (1 << 2) | (1 << 3)
ALL_FLAG_MASK = sum(1 << bit for bit in range(FLAG_COUNT))
RIDGE_LAMBDA = 0.1
STANDARD_DEVIATION_FLOOR = 1.0e-6
STANDARDIZED_CLIP = 8.0
FIRST_PROGRESS_DEADLINE_SECONDS = 60
TOTAL_DEADLINE_SECONDS = 360

FEATURE_BLOCKS = (
    ("age_one_hot", 4),
    ("current_node_kind_one_hot", NODE_KIND_COUNT),
    ("current_actor_relation", 3),
    ("current_source_class", 10),
    ("starter_relations", 4),
    ("conflict_minerva", 4),
    ("coins", 6),
    ("military_tokens", 12),
    ("senate_influence", 18),
    ("senate_reserve", 3),
    ("pending", 16),
    ("zone_owner_count", ZONE_COUNT * OWNER_RELATION_COUNT),
    ("zone_owner_position_sum", ZONE_COUNT * OWNER_RELATION_COUNT),
    (
        "material_kind_zone_owner_count",
        MATERIAL_KIND_COUNT * ZONE_COUNT * OWNER_RELATION_COUNT,
    ),
    (
        "material_kind_owner_flag_count",
        MATERIAL_KIND_COUNT * OWNER_RELATION_COUNT * FLAG_COUNT,
    ),
    ("material_identity_owner", MATERIAL_COUNT * 2),
    ("material_identity_active_owner", MATERIAL_COUNT * 2),
)
FEATURE_COUNT = sum(width for _, width in FEATURE_BLOCKS)
if FEATURE_COUNT != 1_335:
    raise RuntimeError("structured outcome feature count differs")


class StructuredOutcomeValueError(RuntimeError):
    pass


def _canonical_sha256(value: object) -> str:
    payload = json.dumps(
        value, ensure_ascii=False, separators=(",", ":"), sort_keys=True
    ).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def feature_contract() -> dict[str, object]:
    offset = 0
    blocks = []
    for name, width in FEATURE_BLOCKS:
        blocks.append({"name": name, "offset": offset, "width": width})
        offset += width
    contract: dict[str, object] = {
        "contract_id": "actor-relative-observation-aggregate-v1",
        "schema_version": SCHEMA_VERSION,
        "observation_schema_sha256": OBSERVATION_SCHEMA_SHA256,
        "material_sha256": MATERIAL_SHA256,
        "observation_width": OBSERVATION_WIDTH,
        "feature_count": FEATURE_COUNT,
        "blocks": blocks,
        "node_kind_count": NODE_KIND_COUNT,
        "material_offsets": MATERIAL_OFFSETS.tolist(),
        "zone_count": ZONE_COUNT,
        "owner_relations": ["unowned", "self", "opponent"],
        "public_flag_bits": list(range(FLAG_COUNT)),
        "active_flag_mask": ACTIVE_FLAG_MASK,
        "terminal_header_fields_included": False,
        "event_history_included": False,
        "absolute_seat_included": False,
    }
    contract["contract_sha256"] = _canonical_sha256(contract)
    return contract


FEATURE_CONTRACT_SHA256 = str(feature_contract()["contract_sha256"])


def _one_hot(output: np.ndarray, offset: int, values: np.ndarray, width: int) -> int:
    if np.any(values < 0) or np.any(values >= width):
        raise StructuredOutcomeValueError("structured one-hot value is out of range")
    output[np.arange(len(output)), offset + values] = 1.0
    return offset + width


def _seat_relation(seat: np.ndarray, actor: np.ndarray, *, none: int) -> np.ndarray:
    if np.any(~np.isin(seat, (none, 0, 1))):
        raise StructuredOutcomeValueError("structured seat value is out of range")
    result = np.empty(len(actor), dtype=np.int64)
    result[seat == none] = 0
    valid = seat != none
    result[valid & (seat == actor)] = 1
    result[valid & (seat != actor)] = 2
    if np.any(~np.isin(result, (0, 1, 2))):
        raise StructuredOutcomeValueError("structured seat relation differs")
    return result


def _source_classes(source: np.ndarray) -> np.ndarray:
    result = np.zeros(len(source), dtype=np.int64)
    material = (source >= 1) & (source <= MATERIAL_COUNT)
    if np.any(material):
        material_index = source[material] - 1
        result[material] = (
            np.searchsorted(MATERIAL_OFFSETS[1:], material_index, side="right") + 1
        )
    military = (source > MATERIAL_COUNT) & (source <= MATERIAL_COUNT + 4)
    result[military] = 9
    if np.any((source < 0) | (source > MATERIAL_COUNT + 4)):
        raise StructuredOutcomeValueError("structured node source is out of range")
    return result


def extract_structured_features(
    information: object,
    actor: object,
    age: object,
) -> tuple[np.ndarray, np.ndarray]:
    information = np.asarray(information)
    actor = np.asarray(actor, dtype=np.int64)
    age = np.asarray(age, dtype=np.int64)
    if (
        information.ndim != 2
        or information.shape[1] < OBSERVATION_WIDTH
        or actor.shape != (len(information),)
        or age.shape != actor.shape
        or not len(information)
        or not np.all(np.isfinite(information[:, :OBSERVATION_WIDTH]))
        or not np.all(
            np.equal(
                information[:, :OBSERVATION_WIDTH],
                np.rint(information[:, :OBSERVATION_WIDTH]),
            )
        )
        or not np.all(np.isin(actor, (0, 1)))
        or not np.all(np.isin(age, (0, 1, 2, 3)))
    ):
        raise StructuredOutcomeValueError("structured observation batch is invalid")
    values = np.asarray(information[:, :OBSERVATION_WIDTH], dtype=np.int64)
    header = values[:, :HEADER_WIDTH]
    if (
        not np.all(header[:, 0] == 1)
        or not np.all(header[:, 1] == 11)
        or not np.array_equal(header[:, 2], actor + 1)
        or not np.array_equal(header[:, 4], actor + 5)
        or not np.array_equal(header[:, 6], age)
    ):
        raise StructuredOutcomeValueError(
            "structured viewer/actor/age header identity differs"
        )

    output = np.zeros((len(values), FEATURE_COUNT), dtype=np.float32)
    offset = 0
    offset = _one_hot(output, offset, age, 4)
    offset = _one_hot(output, offset, header[:, 3] - 1, NODE_KIND_COUNT)
    current_seat = header[:, 4] - 5
    offset = _one_hot(
        output,
        offset,
        _seat_relation(current_seat, actor, none=-2),
        3,
    )
    offset = _one_hot(output, offset, _source_classes(header[:, 5]), 10)

    game_starter = header[:, 7] - 4
    age_starter = header[:, 8] - 4
    if not np.all(np.isin(game_starter, (0, 1))) or not np.all(
        np.isin(age_starter, (0, 1))
    ):
        raise StructuredOutcomeValueError("structured starter header differs")
    game_starter_self = (game_starter == actor).astype(np.int64)
    age_starter_self = (age_starter == actor).astype(np.int64)
    offset = _one_hot(output, offset, 1 - game_starter_self, 2)
    offset = _one_hot(output, offset, 1 - age_starter_self, 2)

    actor_sign = np.where(actor == 0, 1.0, -1.0).astype(np.float32)
    conflict = header[:, 9].astype(np.float32) * actor_sign
    minerva = header[:, 11].astype(np.float32) * actor_sign
    output[:, offset : offset + 4] = np.column_stack(
        (conflict, np.abs(conflict), header[:, 10], minerva)
    )
    offset += 4

    row = np.arange(len(values))
    opponent = 1 - actor
    coins = header[:, 14:16]
    astarte = header[:, 16:18]
    self_coins = coins[row, actor]
    opponent_coins = coins[row, opponent]
    self_astarte = astarte[row, actor]
    opponent_astarte = astarte[row, opponent]
    output[:, offset : offset + 6] = np.column_stack(
        (
            self_coins,
            opponent_coins,
            self_coins - opponent_coins,
            self_astarte,
            opponent_astarte,
            self_astarte - opponent_astarte,
        )
    )
    offset += 6

    token_state = header[:, 18:22] - 1
    for token in range(4):
        offset = _one_hot(output, offset, token_state[:, token], 3)

    senate = header[:, 22:34].reshape(len(values), 2, 6)
    self_senate = senate[row, actor]
    opponent_senate = senate[row, opponent]
    output[:, offset : offset + 18] = np.concatenate(
        (self_senate, opponent_senate, self_senate - opponent_senate), axis=1
    )
    offset += 18
    reserve = header[:, 34:36]
    self_reserve = reserve[row, actor]
    opponent_reserve = reserve[row, opponent]
    output[:, offset : offset + 3] = np.column_stack(
        (self_reserve, opponent_reserve, self_reserve - opponent_reserve)
    )
    offset += 3

    output[:, offset] = header[:, 36]
    offset += 1
    pending_seat = np.where(header[:, 37] == 0, -2, header[:, 37] - 4)
    offset = _one_hot(
        output,
        offset,
        _seat_relation(pending_seat, actor, none=-2),
        3,
    )
    output[:, offset] = header[:, 38]
    offset += 1
    offset = _one_hot(output, offset, header[:, 39] - 1, 9)
    output[:, offset] = header[:, 40]
    output[:, offset + 1] = header[:, 41]
    offset += 2

    placements = values[:, HEADER_WIDTH:OBSERVATION_WIDTH].reshape(
        len(values), MATERIAL_COUNT, PLACEMENT_WIDTH
    )
    if not np.all(placements[:, :, 0] == 1):
        raise StructuredOutcomeValueError("structured placement validity differs")
    material = placements[:, :, 1]
    zone = placements[:, :, 2] - 1
    position = placements[:, :, 3]
    owner = placements[:, :, 4] - 2
    flags = placements[:, :, 5]
    if (
        np.any((material < 0) | (material > MATERIAL_COUNT))
        or np.any((zone < 0) | (zone >= ZONE_COUNT))
        or not np.all(np.isin(owner, (-1, 0, 1)))
        or np.any((flags < 0) | ((flags & ~ALL_FLAG_MASK) != 0))
    ):
        raise StructuredOutcomeValueError("structured placement domain differs")
    actor_grid = actor[:, None]
    relative_owner = np.where(
        owner == -1,
        0,
        np.where(owner == actor_grid, 1, 2),
    ).astype(np.int64)
    rows = np.repeat(np.arange(len(values)), MATERIAL_COUNT)
    zone_flat = zone.reshape(-1)
    owner_flat = relative_owner.reshape(-1)
    position_flat = position.reshape(-1).astype(np.float32)

    zone_owner_index = zone_flat * OWNER_RELATION_COUNT + owner_flat
    block = output[:, offset : offset + ZONE_COUNT * OWNER_RELATION_COUNT]
    np.add.at(block, (rows, zone_owner_index), 1.0)
    offset += ZONE_COUNT * OWNER_RELATION_COUNT
    block = output[:, offset : offset + ZONE_COUNT * OWNER_RELATION_COUNT]
    np.add.at(block, (rows, zone_owner_index), position_flat)
    offset += ZONE_COUNT * OWNER_RELATION_COUNT

    material_flat = material.reshape(-1)
    known = material_flat > 0
    known_rows = rows[known]
    known_material = material_flat[known] - 1
    known_kind = np.searchsorted(MATERIAL_OFFSETS[1:], known_material, side="right")
    known_zone = zone_flat[known]
    known_owner = owner_flat[known]
    kind_zone_owner_index = (
        known_kind * ZONE_COUNT + known_zone
    ) * OWNER_RELATION_COUNT + known_owner
    width = MATERIAL_KIND_COUNT * ZONE_COUNT * OWNER_RELATION_COUNT
    block = output[:, offset : offset + width]
    np.add.at(block, (known_rows, kind_zone_owner_index), 1.0)
    offset += width

    known_flags = flags.reshape(-1)[known]
    width = MATERIAL_KIND_COUNT * OWNER_RELATION_COUNT * FLAG_COUNT
    block = output[:, offset : offset + width]
    for bit in range(FLAG_COUNT):
        selected = (known_flags & (1 << bit)) != 0
        flag_index = (
            known_kind[selected] * OWNER_RELATION_COUNT + known_owner[selected]
        ) * FLAG_COUNT + bit
        np.add.at(block, (known_rows[selected], flag_index), 1.0)
    offset += width

    owned = known & (owner_flat != 0)
    owned_rows = rows[owned]
    owned_material = material_flat[owned] - 1
    owned_relation = owner_flat[owned] - 1
    identity_index = owned_material * 2 + owned_relation
    block = output[:, offset : offset + MATERIAL_COUNT * 2]
    np.add.at(block, (owned_rows, identity_index), 1.0)
    offset += MATERIAL_COUNT * 2

    active = owned & ((flags.reshape(-1) & ACTIVE_FLAG_MASK) != 0)
    active_index = (material_flat[active] - 1) * 2 + (owner_flat[active] - 1)
    block = output[:, offset : offset + MATERIAL_COUNT * 2]
    np.add.at(block, (rows[active], active_index), 1.0)
    offset += MATERIAL_COUNT * 2

    if offset != FEATURE_COUNT or not np.all(np.isfinite(output)):
        raise StructuredOutcomeValueError("structured feature assembly differs")
    return output, game_starter_self


@dataclass(frozen=True)
class StructuredBaselines:
    values: Mapping[str, object]

    def as_dict(self) -> dict[str, object]:
        return json.loads(json.dumps(self.values, sort_keys=True))


def _metric_arrays(
    target: object,
    actor: object,
    age: object,
    starter_self: object,
    weights: object,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    target = np.asarray(target, dtype=np.float64)
    actor = np.asarray(actor, dtype=np.int64)
    age = np.asarray(age, dtype=np.int64)
    starter_self = np.asarray(starter_self, dtype=np.int64)
    weights = np.asarray(weights, dtype=np.float64)
    if (
        target.ndim != 1
        or actor.shape != target.shape
        or age.shape != target.shape
        or starter_self.shape != target.shape
        or weights.shape != target.shape
        or not len(target)
        or not np.all(np.isin(target, (-1.0, 1.0)))
        or not np.all(np.isin(actor, (0, 1)))
        or not np.all(np.isin(age, (0, 1, 2, 3)))
        or not np.all(np.isin(starter_self, (0, 1)))
        or not np.all(np.isfinite(weights))
        or np.any(weights <= 0.0)
    ):
        raise StructuredOutcomeValueError("structured metric arrays are invalid")
    weights = weights / weights.sum()
    return target, actor, age, starter_self, weights


def _weighted_cell_mean(
    target: np.ndarray, weights: np.ndarray, selected: np.ndarray
) -> float:
    cell_weight = float(weights[selected].sum())
    if cell_weight <= 0.0:
        raise StructuredOutcomeValueError("structured baseline cell is empty")
    return float(np.dot(weights[selected], target[selected]) / cell_weight)


def fit_structured_baselines(
    target: object,
    actor: object,
    age: object,
    starter_self: object,
    weights: object,
) -> StructuredBaselines:
    target, actor, age, starter_self, weights = _metric_arrays(
        target, actor, age, starter_self, weights
    )
    values: dict[str, object] = {
        "constant": float(np.dot(weights, target)),
        "actor": [
            _weighted_cell_mean(target, weights, actor == actor_id)
            for actor_id in (0, 1)
        ],
        "age_actor": [
            [
                _weighted_cell_mean(
                    target,
                    weights,
                    (age == age_id) & (actor == actor_id),
                )
                for actor_id in (0, 1)
            ]
            for age_id in range(4)
        ],
        "starter": [
            _weighted_cell_mean(target, weights, starter_self == relation)
            for relation in (0, 1)
        ],
        "age_starter": [
            [
                _weighted_cell_mean(
                    target,
                    weights,
                    (age == age_id) & (starter_self == relation),
                )
                for relation in (0, 1)
            ]
            for age_id in range(4)
        ],
    }
    return StructuredBaselines(values)


def baseline_predictions(
    baselines: StructuredBaselines,
    actor: object,
    age: object,
    starter_self: object,
) -> dict[str, np.ndarray]:
    actor = np.asarray(actor, dtype=np.int64)
    age = np.asarray(age, dtype=np.int64)
    starter_self = np.asarray(starter_self, dtype=np.int64)
    if actor.ndim != 1 or age.shape != actor.shape or starter_self.shape != actor.shape:
        raise StructuredOutcomeValueError("structured baseline metadata is invalid")
    value = baselines.values
    return {
        "constant": np.full(len(actor), value["constant"], dtype=np.float64),
        "actor": np.asarray(
            [value["actor"][actor_id] for actor_id in actor], dtype=np.float64
        ),
        "age_actor": np.asarray(
            [
                value["age_actor"][age_id][actor_id]
                for age_id, actor_id in zip(age, actor)
            ],
            dtype=np.float64,
        ),
        "starter": np.asarray(
            [value["starter"][relation] for relation in starter_self],
            dtype=np.float64,
        ),
        "age_starter": np.asarray(
            [
                value["age_starter"][age_id][relation]
                for age_id, relation in zip(age, starter_self)
            ],
            dtype=np.float64,
        ),
    }


def weighted_auc(prediction: object, target: object, weights: object) -> float:
    prediction = np.asarray(prediction, dtype=np.float64)
    target = np.asarray(target, dtype=np.float64)
    weights = np.asarray(weights, dtype=np.float64)
    if (
        prediction.ndim != 1
        or target.shape != prediction.shape
        or weights.shape != prediction.shape
        or not len(prediction)
        or not np.all(np.isfinite(prediction))
        or not np.all(np.isin(target, (-1.0, 1.0)))
        or not np.all(np.isfinite(weights))
        or np.any(weights <= 0.0)
    ):
        raise StructuredOutcomeValueError("structured AUC arrays are invalid")
    positive = target > 0.0
    positive_weight = float(weights[positive].sum())
    negative_weight = float(weights[~positive].sum())
    if positive_weight <= 0.0 or negative_weight <= 0.0:
        raise StructuredOutcomeValueError("structured AUC requires both labels")
    order = np.argsort(prediction, kind="mergesort")
    score = prediction[order]
    labels = positive[order]
    ordered_weight = weights[order]
    negative_before = 0.0
    concordant = 0.0
    start = 0
    while start < len(score):
        stop = start + 1
        while stop < len(score) and score[stop] == score[start]:
            stop += 1
        tie_positive = float(ordered_weight[start:stop][labels[start:stop]].sum())
        tie_negative = float(ordered_weight[start:stop][~labels[start:stop]].sum())
        concordant += tie_positive * (negative_before + 0.5 * tie_negative)
        negative_before += tie_negative
        start = stop
    result = concordant / (positive_weight * negative_weight)
    if not math.isfinite(result) or not 0.0 <= result <= 1.0:
        raise StructuredOutcomeValueError("structured AUC is non-finite")
    return result


def _prediction_metrics(
    prediction: np.ndarray, target: np.ndarray, weights: np.ndarray
) -> dict[str, float]:
    normalized = weights / weights.sum()
    mean = float(np.dot(normalized, prediction))
    return {
        "mse": float(np.dot(normalized, np.square(prediction - target))),
        "sign_accuracy": float(
            np.dot(normalized, (prediction >= 0.0) == (target > 0.0))
        ),
        "auc": weighted_auc(prediction, target, normalized),
        "mean": mean,
        "standard_deviation": float(
            np.sqrt(np.dot(normalized, np.square(prediction - mean)))
        ),
    }


def evaluation_view(
    prediction: object,
    target: object,
    actor: object,
    age: object,
    starter_self: object,
    weights: object,
    baselines: StructuredBaselines,
) -> dict[str, object]:
    target, actor, age, starter_self, weights = _metric_arrays(
        target, actor, age, starter_self, weights
    )
    prediction = np.asarray(prediction, dtype=np.float64)
    if (
        prediction.shape != target.shape
        or not np.all(np.isfinite(prediction))
        or np.any(prediction < -1.0)
        or np.any(prediction > 1.0)
    ):
        raise StructuredOutcomeValueError("structured prediction is invalid")

    def metrics(values: np.ndarray) -> dict[str, object]:
        result: dict[str, object] = _prediction_metrics(values, target, weights)
        result["actors"] = {
            str(actor_id): _prediction_metrics(
                values[actor == actor_id],
                target[actor == actor_id],
                weights[actor == actor_id],
            )
            for actor_id in (0, 1)
        }
        result["ages"] = {
            str(age_id): _prediction_metrics(
                values[age == age_id],
                target[age == age_id],
                weights[age == age_id],
            )
            for age_id in range(4)
        }
        result["starter"] = {
            str(relation): _prediction_metrics(
                values[starter_self == relation],
                target[starter_self == relation],
                weights[starter_self == relation],
            )
            for relation in (0, 1)
        }
        return result

    candidate = metrics(prediction)
    simple = {
        name: metrics(values)
        for name, values in baseline_predictions(
            baselines, actor, age, starter_self
        ).items()
    }
    return {
        "samples": len(target),
        "effective_weight": float(weights.sum()),
        "positive_rate": float(np.dot(weights, target > 0.0)),
        "candidate": candidate,
        "simple": simple,
        "best_simple_mse": min(value["mse"] for value in simple.values()),
        "best_simple_auc": max(value["auc"] for value in simple.values()),
    }


def view_gates(view: Mapping[str, object], *, audit: bool) -> dict[str, bool]:
    candidate = view["candidate"]
    simple = view["simple"]
    mse_margin = 0.0025 if audit else 0.005
    auc_margin = 0.0075 if audit else 0.015
    subgroup_auc = 0.51 if audit else 0.52
    age_auc = 0.51 if audit else 0.53
    subgroup_mse_margin = 0.0 if audit else 0.001
    gates = {
        "mse": candidate["mse"] <= view["best_simple_mse"] - mse_margin,
        "global_auc": candidate["auc"] >= view["best_simple_auc"] + auc_margin,
        "actor_0_auc": candidate["actors"]["0"]["auc"] >= subgroup_auc,
        "actor_1_auc": candidate["actors"]["1"]["auc"] >= subgroup_auc,
        "starter_opponent_auc": (candidate["starter"]["0"]["auc"] >= subgroup_auc),
        "starter_self_auc": candidate["starter"]["1"]["auc"] >= subgroup_auc,
        "age_2_auc": candidate["ages"]["2"]["auc"] >= age_auc,
        "age_3_auc": candidate["ages"]["3"]["auc"] >= age_auc,
        "prediction_std_min": candidate["standard_deviation"] >= 0.03,
        "prediction_std_max": candidate["standard_deviation"] <= 0.65,
    }
    for actor_id in (0, 1):
        best = min(value["actors"][str(actor_id)]["mse"] for value in simple.values())
        gates[f"actor_{actor_id}_mse"] = (
            candidate["actors"][str(actor_id)]["mse"] <= best - subgroup_mse_margin
        )
    for relation, name in ((0, "opponent"), (1, "self")):
        best = min(value["starter"][str(relation)]["mse"] for value in simple.values())
        gates[f"starter_{name}_mse"] = (
            candidate["starter"][str(relation)]["mse"] <= best - subgroup_mse_margin
        )
    gates["passed"] = all(gates.values())
    return gates
