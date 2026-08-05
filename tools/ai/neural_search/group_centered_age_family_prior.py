from __future__ import annotations

import hashlib
import math
from typing import Mapping

import numpy as np

from .family_outcome_prior import (
    ACTIVE_FAMILY_COUNT,
    TOTAL_FAMILY_COUNT,
    group_bootstrap_interval,
    natural_gradient_direction,
)


CONTRACT_ID = "rapid-v25-group-centered-age-family-prior-v1"
REPORT_CONTRACT_ID = "rapid-v25-group-centered-age-family-prior-report-v1"
FISHER_RIDGE = 0.01
TARGET_RAW_UPDATE_KL = 0.002
MAXIMUM_SCALE = 64.0
BISECTION_STEPS = 64
ARGMAX_RESERVE = 1e-6
PARENT_TIE_TOLERANCE = 1e-7
FIRST_PROGRESS_DEADLINE_SECONDS = 60
TOTAL_DEADLINE_SECONDS = 360


class GroupCenteredAgeFamilyPriorError(RuntimeError):
    pass


def _label_arrays(
    target: object,
    actor: object,
    group_index: object,
    weights: object,
    group_count: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    target = np.asarray(target, dtype=np.float64)
    actor = np.asarray(actor, dtype=np.int64)
    group_index = np.asarray(group_index, dtype=np.int64)
    weights = np.asarray(weights, dtype=np.float64)
    if (
        target.ndim != 1
        or actor.shape != target.shape
        or group_index.shape != target.shape
        or weights.shape != target.shape
        or group_count < 1
        or not len(target)
        or not np.all(np.isin(target, (-1.0, 1.0)))
        or not np.all(np.isin(actor, (0, 1)))
        or not np.array_equal(np.unique(group_index), np.arange(group_count))
        or not np.all(np.isfinite(weights))
        or np.any(weights <= 0.0)
    ):
        raise GroupCenteredAgeFamilyPriorError(
            "group-centered label arrays are invalid"
        )
    weights = weights / weights.sum()
    return target, actor, group_index, weights


def group_actor_centered_residual(
    *,
    target: object,
    actor: object,
    group_index: object,
    weights: object,
    group_count: int,
) -> tuple[np.ndarray, np.ndarray, float]:
    target, actor, group_index, weights = _label_arrays(
        target, actor, group_index, weights, group_count
    )
    cell = group_index * 2 + actor
    cell_count = group_count * 2
    means = np.empty(cell_count, dtype=np.float64)
    maximum_error = 0.0
    for cell_id in range(cell_count):
        selected = cell == cell_id
        total = float(weights[selected].sum())
        if total <= 0.0:
            raise GroupCenteredAgeFamilyPriorError(
                "group-centered group-actor cell is empty"
            )
        means[cell_id] = float(np.dot(weights[selected], target[selected]) / total)
    residual = target - means[cell]
    for cell_id in range(cell_count):
        selected = cell == cell_id
        total = float(weights[selected].sum())
        maximum_error = max(
            maximum_error,
            abs(float(np.dot(weights[selected], residual[selected])) / total),
        )
    if not np.all(np.isfinite(residual)) or maximum_error > 1e-12:
        raise GroupCenteredAgeFamilyPriorError(
            "group-centered residual did not center every cell"
        )
    return residual, means, maximum_error


def age_family_natural_directions(
    *,
    family_mass: object,
    chosen_family: object,
    residual: object,
    age: object,
    weights: object,
) -> tuple[np.ndarray, dict[str, object]]:
    family_mass = np.asarray(family_mass, dtype=np.float64)
    chosen_family = np.asarray(chosen_family, dtype=np.int64)
    residual = np.asarray(residual, dtype=np.float64)
    age = np.asarray(age, dtype=np.int64)
    weights = np.asarray(weights, dtype=np.float64)
    if (
        family_mass.ndim != 2
        or family_mass.shape[1] != ACTIVE_FAMILY_COUNT
        or chosen_family.shape != (len(family_mass),)
        or residual.shape != chosen_family.shape
        or age.shape != chosen_family.shape
        or weights.shape != chosen_family.shape
        or not np.all(np.isin(age, (0, 1, 2, 3)))
    ):
        raise GroupCenteredAgeFamilyPriorError(
            "age-family direction arrays are invalid"
        )
    directions = np.empty((4, ACTIVE_FAMILY_COUNT), dtype=np.float64)
    metadata = {}
    for age_id in range(4):
        selected = age == age_id
        if not np.any(selected):
            raise GroupCenteredAgeFamilyPriorError(
                "age-family direction age cell is empty"
            )
        try:
            direction, detail = natural_gradient_direction(
                family_mass[selected],
                chosen_family[selected],
                residual[selected],
                weights[selected],
            )
        except RuntimeError as error:
            raise GroupCenteredAgeFamilyPriorError(
                f"age-family natural direction {age_id} failed"
            ) from error
        directions[age_id] = direction
        metadata[str(age_id)] = detail
    metadata["directions_sha256"] = hashlib.sha256(
        directions.astype("<f8", copy=False).tobytes()
    ).hexdigest()
    return directions, metadata


def _context_arrays(
    family_mass: object,
    age: object,
    delta: object,
    weights: object,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    family_mass = np.asarray(family_mass, dtype=np.float64)
    age = np.asarray(age, dtype=np.int64)
    delta = np.asarray(delta, dtype=np.float64)
    weights = np.asarray(weights, dtype=np.float64)
    if (
        family_mass.ndim != 2
        or family_mass.shape[1] != ACTIVE_FAMILY_COUNT
        or age.shape != (len(family_mass),)
        or delta.shape != (4, ACTIVE_FAMILY_COUNT)
        or weights.shape != age.shape
        or not np.all(np.isin(age, (0, 1, 2, 3)))
        or not np.all(np.isfinite(family_mass))
        or np.any(family_mass < 0.0)
        or not np.allclose(family_mass.sum(axis=1), 1.0, rtol=0.0, atol=1e-6)
        or not np.all(np.isfinite(delta))
        or not np.all(np.isfinite(weights))
        or np.any(weights <= 0.0)
    ):
        raise GroupCenteredAgeFamilyPriorError(
            "age-family contextual arrays are invalid"
        )
    weights = weights / weights.sum()
    return family_mass, age, delta, weights


def _row_log_normalizer(family_mass: np.ndarray, row_delta: np.ndarray) -> np.ndarray:
    maximum = row_delta.max(axis=1)
    normalizer = (
        np.log(
            np.sum(
                family_mass * np.exp(row_delta - maximum[:, None]),
                axis=1,
            )
        )
        + maximum
    )
    if not np.all(np.isfinite(normalizer)):
        raise GroupCenteredAgeFamilyPriorError(
            "age-family log normalizer is non-finite"
        )
    return normalizer


def contextual_mean_parent_kl(
    *, family_mass: object, age: object, delta: object, weights: object
) -> float:
    family_mass, age, delta, weights = _context_arrays(
        family_mass, age, delta, weights
    )
    row_delta = delta[age]
    normalizer = _row_log_normalizer(family_mass, row_delta)
    kl = normalizer - np.sum(family_mass * row_delta, axis=1)
    result = float(np.dot(weights, kl))
    if not math.isfinite(result) or result < -1e-10:
        raise GroupCenteredAgeFamilyPriorError(
            "age-family mean KL is invalid"
        )
    return max(0.0, result)


def scale_age_family_directions(
    *, family_mass: object, age: object, directions: object, weights: object
) -> tuple[np.ndarray, dict[str, float]]:
    directions = np.asarray(directions, dtype=np.float64)
    if directions.shape != (4, ACTIVE_FAMILY_COUNT):
        raise GroupCenteredAgeFamilyPriorError(
            "age-family direction shape is invalid"
        )

    def mean_kl(scale: float) -> float:
        return contextual_mean_parent_kl(
            family_mass=family_mass,
            age=age,
            delta=scale * directions,
            weights=weights,
        )

    maximum_kl = mean_kl(MAXIMUM_SCALE)
    if maximum_kl < TARGET_RAW_UPDATE_KL:
        raise GroupCenteredAgeFamilyPriorError(
            "age-family direction cannot reach target KL"
        )
    lower = 0.0
    upper = MAXIMUM_SCALE
    for _ in range(BISECTION_STEPS):
        middle = (lower + upper) * 0.5
        if mean_kl(middle) <= TARGET_RAW_UPDATE_KL:
            lower = middle
        else:
            upper = middle
    delta = lower * directions
    achieved = mean_kl(lower)
    if TARGET_RAW_UPDATE_KL - achieved > 1e-8:
        raise GroupCenteredAgeFamilyPriorError(
            "age-family trust-region scale is inaccurate"
        )
    return delta, {
        "scale": lower,
        "achieved_raw_update_kl": achieved,
        "target_raw_update_kl": TARGET_RAW_UPDATE_KL,
        "maximum_scale_kl": maximum_kl,
    }


def margin_preserving_row_metrics(
    *,
    family_mass: object,
    family_max_logit: object,
    chosen_family: object,
    expert_is_family_top: object,
    parent_expert_log_probability: object,
    age: object,
    delta: object,
) -> dict[str, np.ndarray]:
    family_mass = np.asarray(family_mass, dtype=np.float64)
    family_max_logit = np.asarray(family_max_logit, dtype=np.float64)
    chosen_family = np.asarray(chosen_family, dtype=np.int64)
    expert_is_family_top = np.asarray(expert_is_family_top, dtype=np.bool_)
    parent_expert_log_probability = np.asarray(
        parent_expert_log_probability, dtype=np.float64
    )
    age = np.asarray(age, dtype=np.int64)
    delta = np.asarray(delta, dtype=np.float64)
    count = len(family_mass)
    if (
        family_mass.ndim != 2
        or family_mass.shape[1] != ACTIVE_FAMILY_COUNT
        or family_max_logit.shape != family_mass.shape
        or chosen_family.shape != (count,)
        or expert_is_family_top.shape != (count,)
        or parent_expert_log_probability.shape != (count,)
        or age.shape != (count,)
        or delta.shape != (4, ACTIVE_FAMILY_COUNT)
        or not count
        or not np.all(np.isin(age, (0, 1, 2, 3)))
        or np.any((chosen_family < 0) | (chosen_family >= ACTIVE_FAMILY_COUNT))
        or not np.all(np.isfinite(family_mass))
        or not np.all(np.isfinite(family_max_logit))
        or not np.all(np.isfinite(parent_expert_log_probability))
        or not np.all(np.isfinite(delta))
    ):
        raise GroupCenteredAgeFamilyPriorError(
            "margin-preserving row arrays are invalid"
        )
    if not np.allclose(family_mass.sum(axis=1), 1.0, rtol=0.0, atol=1e-6):
        raise GroupCenteredAgeFamilyPriorError(
            "margin-preserving family mass does not sum to one"
        )
    parent_ordered = np.partition(family_max_logit, -2, axis=1)[:, -2:]
    if np.any(
        np.abs(parent_ordered[:, 1] - parent_ordered[:, 0])
        <= PARENT_TIE_TOLERANCE
    ):
        raise GroupCenteredAgeFamilyPriorError(
            "margin-preserving parent family argmax is tied"
        )

    row = np.arange(count)
    parent_top = np.argmax(family_max_logit, axis=1)
    raw_delta = delta[age]
    top_logit = family_max_logit[row, parent_top]
    top_delta = raw_delta[row, parent_top]
    alpha = np.ones(count, dtype=np.float64)
    for family in range(ACTIVE_FAMILY_COUNT):
        rising = raw_delta[:, family] > top_delta
        if not np.any(rising):
            continue
        numerator = (
            top_logit[rising]
            - family_max_logit[rising, family]
            - ARGMAX_RESERVE
        )
        bound = np.maximum(0.0, numerator) / (
            raw_delta[rising, family] - top_delta[rising]
        )
        alpha[rising] = np.minimum(alpha[rising], bound)
    alpha = np.clip(alpha, 0.0, 1.0)
    row_delta = raw_delta * alpha[:, None]
    candidate_top = np.argmax(family_max_logit + row_delta, axis=1)
    if not np.array_equal(candidate_top, parent_top):
        raise GroupCenteredAgeFamilyPriorError(
            "margin-preserving transform changed parent top family"
        )

    normalizer = _row_log_normalizer(family_mass, row_delta)
    log_probability_delta = row_delta[row, chosen_family] - normalizer
    kl = normalizer - np.sum(family_mass * row_delta, axis=1)
    parent_correct = expert_is_family_top & (chosen_family == parent_top)
    candidate_correct = expert_is_family_top & (chosen_family == candidate_top)
    if not np.array_equal(parent_correct, candidate_correct):
        raise GroupCenteredAgeFamilyPriorError(
            "margin-preserving transform changed expert correctness"
        )
    return {
        "log_probability_delta": log_probability_delta,
        "parent_nll": -parent_expert_log_probability,
        "candidate_nll": -(
            parent_expert_log_probability + log_probability_delta
        ),
        "kl": np.maximum(0.0, kl),
        "parent_correct": parent_correct,
        "candidate_correct": candidate_correct,
        "argmax_family_changed": candidate_top != parent_top,
        "alpha": alpha,
    }


def _weighted_mean(
    values: np.ndarray, weights: np.ndarray, selected: np.ndarray | None = None
) -> float:
    if selected is not None:
        values = values[selected]
        weights = weights[selected]
    normalized = weights / weights.sum()
    result = float(np.dot(normalized, values))
    if not math.isfinite(result):
        raise GroupCenteredAgeFamilyPriorError(
            "group-centered weighted mean is non-finite"
        )
    return result


def centered_evaluation_view(
    *,
    row_metrics: Mapping[str, np.ndarray],
    residual: object,
    actor: object,
    age: object,
    weights: object,
    group_index: object | None = None,
    group_count: int | None = None,
) -> dict[str, object]:
    residual = np.asarray(residual, dtype=np.float64)
    actor = np.asarray(actor, dtype=np.int64)
    age = np.asarray(age, dtype=np.int64)
    weights = np.asarray(weights, dtype=np.float64)
    if (
        residual.ndim != 1
        or actor.shape != residual.shape
        or age.shape != residual.shape
        or weights.shape != residual.shape
        or not np.all(np.isin(actor, (0, 1)))
        or not np.all(np.isin(age, (0, 1, 2, 3)))
        or not np.all(np.isfinite(residual))
        or not np.all(np.isfinite(weights))
        or np.any(weights <= 0.0)
    ):
        raise GroupCenteredAgeFamilyPriorError(
            "group-centered evaluation arrays are invalid"
        )
    log_delta = np.asarray(row_metrics["log_probability_delta"], dtype=np.float64)
    if log_delta.shape != residual.shape:
        raise GroupCenteredAgeFamilyPriorError(
            "group-centered log-probability delta shape differs"
        )
    gain = residual * log_delta

    def mean(name: str, selected: np.ndarray | None = None) -> float:
        values = gain if name == "outcome_gain" else np.asarray(row_metrics[name])
        return _weighted_mean(values, weights, selected)

    alpha = np.asarray(row_metrics["alpha"], dtype=np.float64)
    result: dict[str, object] = {
        "samples": len(residual),
        "outcome_gain": mean("outcome_gain"),
        "parent_nll": mean("parent_nll"),
        "candidate_nll": mean("candidate_nll"),
        "kl": mean("kl"),
        "parent_accuracy": mean("parent_correct"),
        "candidate_accuracy": mean("candidate_correct"),
        "argmax_family_changed": mean("argmax_family_changed"),
        "argmax_family_changed_count": int(
            np.count_nonzero(row_metrics["argmax_family_changed"])
        ),
        "alpha_mean": _weighted_mean(alpha, weights),
        "alpha_min": float(alpha.min()),
        "alpha_zero_fraction": mean("alpha_zero"),
        "alpha_capped_fraction": mean("alpha_capped"),
        "actors": {
            str(value): mean("outcome_gain", actor == value) for value in (0, 1)
        },
        "ages": {
            str(value): mean("outcome_gain", age == value) for value in range(4)
        },
    }
    result["nll_delta"] = result["candidate_nll"] - result["parent_nll"]
    result["accuracy_delta"] = (
        result["candidate_accuracy"] - result["parent_accuracy"]
    )
    if group_index is not None or group_count is not None:
        if group_index is None or group_count is None:
            raise GroupCenteredAgeFamilyPriorError(
                "group-centered bootstrap metadata is incomplete"
            )
        result["outcome_gain_bootstrap_95"] = group_bootstrap_interval(
            gain, group_index, group_count
        )
    else:
        result["outcome_gain_bootstrap_95"] = None
    return result


def add_alpha_indicators(
    row_metrics: Mapping[str, np.ndarray],
) -> dict[str, np.ndarray]:
    result = dict(row_metrics)
    alpha = np.asarray(result["alpha"], dtype=np.float64)
    result["alpha_zero"] = alpha == 0.0
    result["alpha_capped"] = alpha < 1.0
    return result


def confirmation_gates(
    macro: Mapping[str, object], micro: Mapping[str, object]
) -> dict[str, bool]:
    interval = macro["outcome_gain_bootstrap_95"]
    gates = {
        "macro_gain": macro["outcome_gain"] >= 0.0005,
        "macro_ci": interval[0] > 0.0,
        "micro_gain": micro["outcome_gain"] > 0.0,
        "actor_0_gain": macro["actors"]["0"] > 0.0,
        "actor_1_gain": macro["actors"]["1"] > 0.0,
        "age_2_gain": macro["ages"]["2"] > 0.0,
        "age_3_gain": macro["ages"]["3"] > 0.0,
        "macro_nll": macro["nll_delta"] <= 0.003,
        "micro_nll": micro["nll_delta"] <= 0.003,
        "macro_kl_min": macro["kl"] >= 0.0005,
        "micro_kl_min": micro["kl"] >= 0.0005,
        "macro_kl_max": macro["kl"] <= 0.004,
        "micro_kl_max": micro["kl"] <= 0.004,
        "macro_accuracy": macro["accuracy_delta"] == 0.0,
        "micro_accuracy": micro["accuracy_delta"] == 0.0,
        "macro_argmax": macro["argmax_family_changed_count"] == 0,
        "micro_argmax": micro["argmax_family_changed_count"] == 0,
    }
    gates["passed"] = all(gates.values())
    return gates


__all__ = [
    "ACTIVE_FAMILY_COUNT",
    "ARGMAX_RESERVE",
    "BISECTION_STEPS",
    "CONTRACT_ID",
    "FIRST_PROGRESS_DEADLINE_SECONDS",
    "FISHER_RIDGE",
    "GroupCenteredAgeFamilyPriorError",
    "MAXIMUM_SCALE",
    "REPORT_CONTRACT_ID",
    "TARGET_RAW_UPDATE_KL",
    "TOTAL_DEADLINE_SECONDS",
    "TOTAL_FAMILY_COUNT",
    "add_alpha_indicators",
    "age_family_natural_directions",
    "centered_evaluation_view",
    "confirmation_gates",
    "contextual_mean_parent_kl",
    "group_actor_centered_residual",
    "margin_preserving_row_metrics",
    "scale_age_family_directions",
]
