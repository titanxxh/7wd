from __future__ import annotations

import hashlib
import math
from dataclasses import dataclass
from typing import Mapping

import numpy as np

from .split import MASK64, splitmix64


CONTRACT_ID = "rapid-v24-human-outcome-family-natural-gradient-v1"
REPORT_CONTRACT_ID = "rapid-v24-human-outcome-family-natural-gradient-report-v1"
ACTIVE_FAMILY_COUNT = 41
TOTAL_FAMILY_COUNT = 42
FISHER_RIDGE = 0.01
TARGET_UPDATE_KL = 0.002
MAXIMUM_SCALE = 64.0
BISECTION_STEPS = 64
BOOTSTRAP_SEED = 20260805
BOOTSTRAP_REPLICATES = 10_000
SPLITMIX_INCREMENT = 0x9E3779B97F4A7C15
FIRST_PROGRESS_DEADLINE_SECONDS = 60
TOTAL_DEADLINE_SECONDS = 360


class FamilyOutcomePriorError(RuntimeError):
    pass


@dataclass(frozen=True)
class AgeActorBaseline:
    means: tuple[tuple[float, float], ...]

    def as_dict(self) -> dict[str, dict[str, float]]:
        return {
            str(age): {str(actor): self.means[age][actor] for actor in (0, 1)}
            for age in range(4)
        }


def _arrays(
    target: object, actor: object, age: object, weights: object
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    target = np.asarray(target, dtype=np.float64)
    actor = np.asarray(actor, dtype=np.int64)
    age = np.asarray(age, dtype=np.int64)
    weights = np.asarray(weights, dtype=np.float64)
    if (
        target.ndim != 1
        or actor.shape != target.shape
        or age.shape != target.shape
        or weights.shape != target.shape
        or not len(target)
        or not np.all(np.isin(target, (-1.0, 1.0)))
        or not np.all(np.isin(actor, (0, 1)))
        or not np.all(np.isin(age, (0, 1, 2, 3)))
        or not np.all(np.isfinite(weights))
        or np.any(weights <= 0.0)
    ):
        raise FamilyOutcomePriorError("family outcome arrays are invalid")
    weights = weights / weights.sum()
    return target, actor, age, weights


def fit_age_actor_baseline(
    target: object, actor: object, age: object, weights: object
) -> AgeActorBaseline:
    target, actor, age, weights = _arrays(target, actor, age, weights)
    means = []
    for age_id in range(4):
        row = []
        for actor_id in (0, 1):
            selected = (age == age_id) & (actor == actor_id)
            total = float(weights[selected].sum())
            if total <= 0.0:
                raise FamilyOutcomePriorError("family outcome baseline cell is empty")
            row.append(float(np.dot(weights[selected], target[selected]) / total))
        means.append(tuple(row))
    return AgeActorBaseline(tuple(means))


def outcome_residual(
    target: object,
    actor: object,
    age: object,
    baseline: AgeActorBaseline,
) -> np.ndarray:
    target = np.asarray(target, dtype=np.float64)
    actor = np.asarray(actor, dtype=np.int64)
    age = np.asarray(age, dtype=np.int64)
    if target.ndim != 1 or actor.shape != target.shape or age.shape != target.shape:
        raise FamilyOutcomePriorError("family outcome residual metadata is invalid")
    means = np.asarray(baseline.means, dtype=np.float64)
    residual = target - means[age, actor]
    if not np.all(np.isfinite(residual)):
        raise FamilyOutcomePriorError("family outcome residual is non-finite")
    return residual


def _family_arrays(
    family_mass: object,
    chosen_family: object,
    residual: object,
    weights: object,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    family_mass = np.asarray(family_mass, dtype=np.float64)
    chosen_family = np.asarray(chosen_family, dtype=np.int64)
    residual = np.asarray(residual, dtype=np.float64)
    weights = np.asarray(weights, dtype=np.float64)
    if (
        family_mass.ndim != 2
        or family_mass.shape[1] != ACTIVE_FAMILY_COUNT
        or chosen_family.shape != (len(family_mass),)
        or residual.shape != chosen_family.shape
        or weights.shape != chosen_family.shape
        or not len(family_mass)
        or not np.all(np.isfinite(family_mass))
        or np.any(family_mass < 0.0)
        or not np.allclose(family_mass.sum(axis=1), 1.0, rtol=0.0, atol=1e-6)
        or np.any((chosen_family < 0) | (chosen_family >= ACTIVE_FAMILY_COUNT))
        or not np.all(np.isfinite(residual))
        or not np.all(np.isfinite(weights))
        or np.any(weights <= 0.0)
    ):
        raise FamilyOutcomePriorError("family sufficient statistics are invalid")
    weights = weights / weights.sum()
    return family_mass, chosen_family, residual, weights


def natural_gradient_direction(
    family_mass: object,
    chosen_family: object,
    residual: object,
    weights: object,
) -> tuple[np.ndarray, dict[str, object]]:
    family_mass, chosen_family, residual, weights = _family_arrays(
        family_mass, chosen_family, residual, weights
    )
    weighted_residual = weights * residual
    gradient = np.bincount(
        chosen_family,
        weights=weighted_residual,
        minlength=ACTIVE_FAMILY_COUNT,
    ).astype(np.float64)
    gradient -= family_mass.T @ weighted_residual
    mean_mass = weights @ family_mass
    fisher = np.diag(mean_mass) - family_mass.T @ (family_mass * weights[:, None])
    fisher = (fisher + fisher.T) * 0.5
    regularized = fisher + FISHER_RIDGE * np.eye(ACTIVE_FAMILY_COUNT, dtype=np.float64)
    try:
        factor = np.linalg.cholesky(regularized)
        direction = np.linalg.solve(factor.T, np.linalg.solve(factor, gradient))
    except np.linalg.LinAlgError as error:
        raise FamilyOutcomePriorError("family Fisher Cholesky failed") from error
    direction -= float(np.dot(mean_mass, direction))
    alignment = float(np.dot(gradient, direction))
    if (
        not np.all(np.isfinite(gradient))
        or not np.all(np.isfinite(fisher))
        or not np.all(np.isfinite(direction))
        or alignment <= 0.0
    ):
        raise FamilyOutcomePriorError("family natural direction is invalid")
    metadata = {
        "gradient_sha256": hashlib.sha256(
            gradient.astype("<f8", copy=False).tobytes()
        ).hexdigest(),
        "fisher_sha256": hashlib.sha256(
            fisher.astype("<f8", copy=False).tobytes()
        ).hexdigest(),
        "direction_sha256": hashlib.sha256(
            direction.astype("<f8", copy=False).tobytes()
        ).hexdigest(),
        "gradient_l2": float(np.linalg.norm(gradient)),
        "direction_l2": float(np.linalg.norm(direction)),
        "gradient_direction_alignment": alignment,
        "fisher_trace": float(np.trace(fisher)),
    }
    return direction, metadata


def _log_normalizer(family_mass: np.ndarray, delta: np.ndarray) -> np.ndarray:
    maximum = float(delta.max())
    normalizer = (
        np.log(np.sum(family_mass * np.exp(delta - maximum)[None, :], axis=1)) + maximum
    )
    if not np.all(np.isfinite(normalizer)):
        raise FamilyOutcomePriorError("family log normalizer is non-finite")
    return normalizer


def mean_parent_kl(family_mass: object, delta: object, weights: object) -> float:
    family_mass = np.asarray(family_mass, dtype=np.float64)
    delta = np.asarray(delta, dtype=np.float64)
    weights = np.asarray(weights, dtype=np.float64)
    if (
        family_mass.ndim != 2
        or family_mass.shape[1] != ACTIVE_FAMILY_COUNT
        or delta.shape != (ACTIVE_FAMILY_COUNT,)
        or weights.shape != (len(family_mass),)
    ):
        raise FamilyOutcomePriorError("family KL arrays are invalid")
    weights = weights / weights.sum()
    normalizer = _log_normalizer(family_mass, delta)
    kl = normalizer - family_mass @ delta
    result = float(np.dot(weights, kl))
    if not math.isfinite(result) or result < -1e-10:
        raise FamilyOutcomePriorError("family mean KL is invalid")
    return max(0.0, result)


def scale_to_trust_region(
    family_mass: object,
    direction: object,
    weights: object,
) -> tuple[np.ndarray, dict[str, float]]:
    family_mass = np.asarray(family_mass, dtype=np.float64)
    direction = np.asarray(direction, dtype=np.float64)
    weights = np.asarray(weights, dtype=np.float64)
    maximum_kl = mean_parent_kl(family_mass, MAXIMUM_SCALE * direction, weights)
    if maximum_kl < TARGET_UPDATE_KL:
        raise FamilyOutcomePriorError("family direction cannot reach target KL")
    lower = 0.0
    upper = MAXIMUM_SCALE
    for _ in range(BISECTION_STEPS):
        middle = (lower + upper) * 0.5
        if mean_parent_kl(family_mass, middle * direction, weights) <= TARGET_UPDATE_KL:
            lower = middle
        else:
            upper = middle
    delta = lower * direction
    achieved = mean_parent_kl(family_mass, delta, weights)
    if TARGET_UPDATE_KL - achieved > 1e-8:
        raise FamilyOutcomePriorError("family trust-region scale is inaccurate")
    return delta, {
        "scale": lower,
        "achieved_update_kl": achieved,
        "target_update_kl": TARGET_UPDATE_KL,
        "maximum_scale_kl": maximum_kl,
    }


def candidate_row_metrics(
    *,
    family_mass: object,
    family_max_logit: object,
    chosen_family: object,
    expert_is_family_top: object,
    parent_expert_log_probability: object,
    delta: object,
) -> dict[str, np.ndarray]:
    family_mass = np.asarray(family_mass, dtype=np.float64)
    family_max_logit = np.asarray(family_max_logit, dtype=np.float64)
    chosen_family = np.asarray(chosen_family, dtype=np.int64)
    expert_is_family_top = np.asarray(expert_is_family_top, dtype=np.bool_)
    parent_expert_log_probability = np.asarray(
        parent_expert_log_probability, dtype=np.float64
    )
    delta = np.asarray(delta, dtype=np.float64)
    if (
        family_mass.ndim != 2
        or family_mass.shape[1] != ACTIVE_FAMILY_COUNT
        or family_max_logit.shape != family_mass.shape
        or chosen_family.shape != (len(family_mass),)
        or expert_is_family_top.shape != chosen_family.shape
        or parent_expert_log_probability.shape != chosen_family.shape
        or delta.shape != (ACTIVE_FAMILY_COUNT,)
        or not np.all(np.isfinite(family_max_logit))
        or not np.all(np.isfinite(parent_expert_log_probability))
    ):
        raise FamilyOutcomePriorError("family candidate arrays are invalid")
    normalizer = _log_normalizer(family_mass, delta)
    log_probability_delta = delta[chosen_family] - normalizer
    kl = normalizer - family_mass @ delta
    parent_ordered = np.partition(family_max_logit, -2, axis=1)[:, -2:]
    if np.any(np.abs(parent_ordered[:, 1] - parent_ordered[:, 0]) <= 1e-7):
        raise FamilyOutcomePriorError("family parent argmax is tied")
    parent_top = np.argmax(family_max_logit, axis=1)
    candidate_logit = family_max_logit + delta[None, :]
    ordered = np.partition(candidate_logit, -2, axis=1)[:, -2:]
    if np.any(np.abs(ordered[:, 1] - ordered[:, 0]) <= 1e-7):
        raise FamilyOutcomePriorError("family candidate argmax is tied")
    candidate_top = np.argmax(candidate_logit, axis=1)
    return {
        "log_probability_delta": log_probability_delta,
        "parent_nll": -parent_expert_log_probability,
        "candidate_nll": -(parent_expert_log_probability + log_probability_delta),
        "kl": np.maximum(0.0, kl),
        "parent_correct": expert_is_family_top & (chosen_family == parent_top),
        "candidate_correct": expert_is_family_top & (chosen_family == candidate_top),
        "argmax_family_changed": parent_top != candidate_top,
    }


def _weighted_mean(values: np.ndarray, weights: np.ndarray) -> float:
    selected_weight = weights / weights.sum()
    result = float(np.dot(selected_weight, values))
    if not math.isfinite(result):
        raise FamilyOutcomePriorError("family weighted mean is non-finite")
    return result


def _type7(values: list[float], probability: float) -> float:
    ordered = sorted(values)
    if not ordered:
        raise FamilyOutcomePriorError("family percentile input is empty")
    position = (len(ordered) - 1) * probability
    lower = math.floor(position)
    fraction = position - lower
    upper = min(lower + 1, len(ordered) - 1)
    return ordered[lower] + fraction * (ordered[upper] - ordered[lower])


def group_bootstrap_interval(
    outcome_gain: object, group_index: object, group_count: int
) -> list[float]:
    outcome_gain = np.asarray(outcome_gain, dtype=np.float64)
    group_index = np.asarray(group_index, dtype=np.int64)
    if (
        outcome_gain.ndim != 1
        or group_index.shape != outcome_gain.shape
        or group_count < 1
        or not np.array_equal(np.unique(group_index), np.arange(group_count))
    ):
        raise FamilyOutcomePriorError("family bootstrap groups are invalid")
    group_means = np.asarray(
        [outcome_gain[group_index == group].mean() for group in range(group_count)],
        dtype=np.float64,
    )
    state = BOOTSTRAP_SEED
    means = []
    for _ in range(BOOTSTRAP_REPLICATES):
        total = 0.0
        for _ in range(group_count):
            word = splitmix64(state)
            state = (state + SPLITMIX_INCREMENT) & MASK64
            index = ((word >> 11) * group_count) >> 53
            total += float(group_means[index])
        means.append(total / group_count)
    return [_type7(means, 0.025), _type7(means, 0.975)]


def evaluation_view(
    *,
    row_metrics: Mapping[str, np.ndarray],
    target: object,
    actor: object,
    age: object,
    starter_self: object,
    weights: object,
    baseline: AgeActorBaseline,
    group_index: object | None = None,
    group_count: int | None = None,
) -> dict[str, object]:
    target, actor, age, weights = _arrays(target, actor, age, weights)
    starter_self = np.asarray(starter_self, dtype=np.int64)
    if starter_self.shape != target.shape or not np.all(np.isin(starter_self, (0, 1))):
        raise FamilyOutcomePriorError("family starter metadata is invalid")
    residual = outcome_residual(target, actor, age, baseline)
    log_delta = np.asarray(row_metrics["log_probability_delta"], dtype=np.float64)
    if log_delta.shape != target.shape:
        raise FamilyOutcomePriorError("family log-probability delta shape differs")
    gain = residual * log_delta

    def mean(name: str, selected: np.ndarray | None = None) -> float:
        values = gain if name == "outcome_gain" else np.asarray(row_metrics[name])
        if selected is None:
            return _weighted_mean(values, weights)
        return _weighted_mean(values[selected], weights[selected])

    result: dict[str, object] = {
        "samples": len(target),
        "outcome_gain": mean("outcome_gain"),
        "parent_nll": mean("parent_nll"),
        "candidate_nll": mean("candidate_nll"),
        "kl": mean("kl"),
        "parent_accuracy": mean("parent_correct"),
        "candidate_accuracy": mean("candidate_correct"),
        "argmax_family_changed": mean("argmax_family_changed"),
        "actors": {
            str(value): mean("outcome_gain", actor == value) for value in (0, 1)
        },
        "ages": {str(value): mean("outcome_gain", age == value) for value in range(4)},
        "starter": {
            str(value): mean("outcome_gain", starter_self == value) for value in (0, 1)
        },
    }
    result["nll_delta"] = result["candidate_nll"] - result["parent_nll"]
    result["accuracy_delta"] = result["candidate_accuracy"] - result["parent_accuracy"]
    if group_index is not None or group_count is not None:
        if group_index is None or group_count is None:
            raise FamilyOutcomePriorError("family bootstrap metadata is incomplete")
        result["outcome_gain_bootstrap_95"] = group_bootstrap_interval(
            gain, group_index, group_count
        )
    else:
        result["outcome_gain_bootstrap_95"] = None
    return result


def control_gates(
    macro: Mapping[str, object], micro: Mapping[str, object], *, audit: bool
) -> dict[str, bool]:
    gain_floor = 0.0005 if audit else 0.001
    ci_floor = 0.0
    nll_limit = 0.005 if audit else 0.003
    accuracy_floor = -0.005 if audit else -0.0025
    kl_limit = 0.005 if audit else 0.004
    change_min = 0.0025 if audit else 0.005
    change_max = 0.12 if audit else 0.10
    interval = macro["outcome_gain_bootstrap_95"]
    gates = {
        "macro_gain": macro["outcome_gain"] >= gain_floor,
        "macro_ci": interval[0] >= ci_floor if audit else interval[0] > ci_floor,
        "micro_gain": micro["outcome_gain"] > 0.0,
        "actor_0_gain": macro["actors"]["0"] > 0.0,
        "actor_1_gain": macro["actors"]["1"] > 0.0,
        "age_2_gain": macro["ages"]["2"] > 0.0,
        "age_3_gain": macro["ages"]["3"] > 0.0,
        "macro_nll": macro["nll_delta"] <= nll_limit,
        "micro_nll": micro["nll_delta"] <= nll_limit,
        "macro_accuracy": macro["accuracy_delta"] >= accuracy_floor,
        "micro_accuracy": micro["accuracy_delta"] >= accuracy_floor,
        "macro_kl": macro["kl"] <= kl_limit,
        "micro_kl": micro["kl"] <= kl_limit,
        "argmax_changed_min": macro["argmax_family_changed"] >= change_min,
        "argmax_changed_max": macro["argmax_family_changed"] <= change_max,
    }
    gates["passed"] = all(gates.values())
    return gates
