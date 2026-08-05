from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Mapping

import numpy as np


CONTRACT_ID = "rapid-v22-human-outcome-frozen-value-v1"
REPORT_CONTRACT_ID = "rapid-v22-human-outcome-frozen-value-report-v1"
RUN_SEED = 20260803
PARTITION_SAMPLES = {"update": 65_536, "control": 16_384, "audit": 16_384}
PARTITION_STREAMS = {
    partition: f"rapid-v22-human-outcome:{partition}"
    for partition in PARTITION_SAMPLES
}
FEATURE_BATCH_SIZE = 512
TRAIN_BATCH_SIZE = 2_048
EPOCHS = 8
ENDPOINTS = (1, 2, 4, 8)
LEARNING_RATE = 3.0e-3
ADAM_BETAS = (0.9, 0.95)
WEIGHT_DECAY = 1.0e-3
GRADIENT_CLIP = 1.0
FIRST_PROGRESS_DEADLINE_SECONDS = 60
TOTAL_DEADLINE_SECONDS = 360


class HumanOutcomeValueError(RuntimeError):
    pass


@dataclass(frozen=True)
class SimpleBaselines:
    constant: float
    actor: tuple[float, float]
    age_actor: tuple[tuple[float, float], ...]

    def as_dict(self) -> dict[str, object]:
        return {
            "constant": self.constant,
            "actor": {str(actor): self.actor[actor] for actor in (0, 1)},
            "age_actor": {
                str(age): {
                    str(actor): self.age_actor[age][actor]
                    for actor in (0, 1)
                }
                for age in range(4)
            },
        }


def _arrays(target, actor, age) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    target = np.asarray(target, dtype=np.float64)
    actor = np.asarray(actor, dtype=np.int64)
    age = np.asarray(age, dtype=np.int64)
    if (
        target.ndim != 1
        or actor.shape != target.shape
        or age.shape != target.shape
        or not len(target)
        or not np.all(np.isin(target, (-1.0, 1.0)))
        or not np.all(np.isin(actor, (0, 1)))
        or not np.all(np.isin(age, (0, 1, 2, 3)))
    ):
        raise HumanOutcomeValueError("human outcome metric arrays are invalid")
    return target, actor, age


def fit_simple_baselines(target, actor, age) -> SimpleBaselines:
    target, actor, age = _arrays(target, actor, age)
    actor_means = []
    age_actor_means = []
    for actor_id in (0, 1):
        selected = target[actor == actor_id]
        if not len(selected):
            raise HumanOutcomeValueError("human outcome actor baseline is empty")
        actor_means.append(float(selected.mean()))
    for age_id in range(4):
        means = []
        for actor_id in (0, 1):
            selected = target[(age == age_id) & (actor == actor_id)]
            if not len(selected):
                raise HumanOutcomeValueError(
                    "human outcome age-actor baseline is empty"
                )
            means.append(float(selected.mean()))
        age_actor_means.append(tuple(means))
    return SimpleBaselines(
        constant=float(target.mean()),
        actor=tuple(actor_means),
        age_actor=tuple(age_actor_means),
    )


def baseline_predictions(
    baselines: SimpleBaselines, actor, age
) -> dict[str, np.ndarray]:
    actor = np.asarray(actor, dtype=np.int64)
    age = np.asarray(age, dtype=np.int64)
    if actor.ndim != 1 or age.shape != actor.shape:
        raise HumanOutcomeValueError("human outcome baseline metadata is invalid")
    return {
        "constant": np.full(actor.shape, baselines.constant, dtype=np.float64),
        "actor": np.asarray(
            [baselines.actor[int(actor_id)] for actor_id in actor],
            dtype=np.float64,
        ),
        "age_actor": np.asarray(
            [
                baselines.age_actor[int(age_id)][int(actor_id)]
                for age_id, actor_id in zip(age, actor)
            ],
            dtype=np.float64,
        ),
    }


def roc_auc(score, target) -> float:
    score = np.asarray(score, dtype=np.float64)
    target = np.asarray(target, dtype=np.float64)
    if (
        score.ndim != 1
        or target.shape != score.shape
        or not len(score)
        or not np.all(np.isfinite(score))
        or not np.all(np.isin(target, (-1.0, 1.0)))
    ):
        raise HumanOutcomeValueError("human outcome AUC arrays are invalid")
    positives = target > 0
    positive_count = int(positives.sum())
    negative_count = len(target) - positive_count
    if not positive_count or not negative_count:
        raise HumanOutcomeValueError("human outcome AUC requires both labels")
    order = np.argsort(score, kind="mergesort")
    sorted_score = score[order]
    ranks = np.empty(len(score), dtype=np.float64)
    start = 0
    while start < len(score):
        stop = start + 1
        while stop < len(score) and sorted_score[stop] == sorted_score[start]:
            stop += 1
        ranks[order[start:stop]] = (start + 1 + stop) / 2.0
        start = stop
    positive_rank_sum = float(ranks[positives].sum())
    result = (
        positive_rank_sum - positive_count * (positive_count + 1) / 2.0
    ) / (positive_count * negative_count)
    if not math.isfinite(result) or not 0.0 <= result <= 1.0:
        raise HumanOutcomeValueError("human outcome AUC is non-finite")
    return result


def _prediction_metrics(prediction: np.ndarray, target: np.ndarray) -> dict[str, float]:
    if (
        prediction.shape != target.shape
        or not np.all(np.isfinite(prediction))
        or np.any(prediction < -1.0)
        or np.any(prediction > 1.0)
    ):
        raise HumanOutcomeValueError("human outcome predictions are invalid")
    return {
        "mse": float(np.mean(np.square(prediction - target))),
        "sign_accuracy": float(np.mean((prediction >= 0.0) == (target > 0.0))),
        "auc": roc_auc(prediction, target),
        "mean": float(prediction.mean()),
        "standard_deviation": float(prediction.std()),
    }


def evaluation_view(
    prediction,
    target,
    actor,
    age,
    baselines: SimpleBaselines,
) -> dict[str, object]:
    target, actor, age = _arrays(target, actor, age)
    prediction = np.asarray(prediction, dtype=np.float64)
    candidate = _prediction_metrics(prediction, target)
    candidate["actors"] = {
        str(actor_id): _prediction_metrics(
            prediction[actor == actor_id], target[actor == actor_id]
        )
        for actor_id in (0, 1)
    }
    candidate["ages"] = {
        str(age_id): _prediction_metrics(
            prediction[age == age_id], target[age == age_id]
        )
        for age_id in range(4)
    }
    simple = {}
    for name, values in baseline_predictions(baselines, actor, age).items():
        metrics = _prediction_metrics(values, target)
        metrics["actors"] = {
            str(actor_id): _prediction_metrics(
                values[actor == actor_id], target[actor == actor_id]
            )
            for actor_id in (0, 1)
        }
        simple[name] = metrics
    return {
        "samples": len(target),
        "positive_rate": float(np.mean(target > 0.0)),
        "candidate": candidate,
        "simple": simple,
        "best_simple_mse": min(metrics["mse"] for metrics in simple.values()),
        "best_simple_auc": max(metrics["auc"] for metrics in simple.values()),
    }


def view_gates(view: Mapping[str, object], *, audit: bool) -> dict[str, bool]:
    candidate = view["candidate"]
    simple = view["simple"]
    mse_margin = 0.005 if audit else 0.010
    auc_margin = 0.010 if audit else 0.020
    actor_auc_floor = 0.51 if audit else 0.52
    age_auc_floor = 0.51 if audit else 0.53
    actor_mse_margin = 0.0 if audit else 0.002
    gates = {
        "mse": candidate["mse"] <= view["best_simple_mse"] - mse_margin,
        "global_auc": candidate["auc"] >= view["best_simple_auc"] + auc_margin,
        "actor_0_auc": candidate["actors"]["0"]["auc"] >= actor_auc_floor,
        "actor_1_auc": candidate["actors"]["1"]["auc"] >= actor_auc_floor,
        "age_2_auc": candidate["ages"]["2"]["auc"] >= age_auc_floor,
        "age_3_auc": candidate["ages"]["3"]["auc"] >= age_auc_floor,
        "prediction_std_min": candidate["standard_deviation"] >= 0.03,
        "prediction_std_max": candidate["standard_deviation"] <= 0.50,
    }
    for actor_id in (0, 1):
        best_actor_mse = min(
            metrics["actors"][str(actor_id)]["mse"]
            for metrics in simple.values()
        )
        gates[f"actor_{actor_id}_mse"] = (
            candidate["actors"][str(actor_id)]["mse"]
            <= best_actor_mse - actor_mse_margin
        )
    gates["passed"] = all(gates.values())
    return gates
