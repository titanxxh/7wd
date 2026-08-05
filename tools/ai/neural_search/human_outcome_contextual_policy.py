from __future__ import annotations

import copy
import hashlib
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Mapping, Sequence

import numpy as np
import torch
from torch import Tensor
from torch.nn import functional as F

from .bundle import ACTION_COUNT, INFORMATION_STATE_SIZE
from .demonstrations import DemonstrationBatch, MappedDemonstrationCorpus
from .group_centered_age_family_prior import group_actor_centered_residual
from .model import DenseResMlp, expert_policy_loss
from .outcome_values import MappedOutcomeValueIndex, OutcomeValueBatch
from .preference_distillation import _load_bundle_model
from .runtime import configure_fp32_tf32
from .split import semantic_sha256
from .warmstart import policy_parameters, semantic_state_sha256


CONTRACT_ID = "rapid-v29-human-outcome-contextual-policy-v1"
DEVELOPMENT_REPORT_CONTRACT_ID = (
    "rapid-v29-human-outcome-contextual-policy-development-report-v1"
)
SCHEMA_VERSION = 1
RUN_SEED = 20_260_805
ENDPOINTS = (1, 2, 4, 8, 16, 32)
BATCH_SIZE = 512
EVALUATION_BATCH_SIZE = 512
LEARNING_RATE = 1.0e-5
ADAM_BETAS = (0.9, 0.95)
WEIGHT_DECAY = 1.0e-4
GRADIENT_CLIP = 0.5
EXPERT_WEIGHT = 0.25
OUTCOME_WEIGHT = 0.75
REFERENCE_KL_WEIGHT = 2.0
PARTITION_COUNTS = {
    "update": {"groups": 329, "games": 984, "samples": 118_347},
    "control": {"groups": 64, "games": 226, "samples": 27_686},
    "audit": {"groups": 64, "games": 165, "samples": 19_264},
}

EXPECTED_PARENT_BUNDLE_SHA256 = (
    "a5432019bfae41c11b3376f84aba35624bbd08f5e4161432443278608ee95b31"
)
EXPECTED_PARENT_POLICY_SHA256 = (
    "9c2740f4fba26b1f2e74eb4184b6eac3cf5cb0ccbe8627e6c36365a3ed493071"
)
EXPECTED_PARENT_MODEL_STATE_SHA256 = (
    "ec1b0a5ebb9e8e6466a166bdea9d8f662ab7304e68fc22b1225724587620b9f6"
)
EXPECTED_FROZEN_VALUE_STATE_SHA256 = (
    "29a6d5c2a6c2c64b72e3f217db77f5b95962406903a42214445d0be3f53b2945"
)
EXPECTED_DEMONSTRATION_SHA256 = (
    "d60bb46b0674ad125bb521558ed80093677e89bfc441e116fa32009306bdaed1"
)
EXPECTED_OUTCOME_SHA256 = (
    "f44e7e5bff48ed22e05c63fdd5655838aff946ad61ae350693e7dc70c8f736cd"
)
EXPECTED_BGA_SPLIT_SHA256 = (
    "dcea2713d9be42063f7b19990a6fd9a9f0cd286ebb9f93c01c6d6e7c285c25dd"
)


class HumanOutcomeContextualPolicyError(RuntimeError):
    pass


def sha256_array(value: object) -> str:
    array = np.asarray(value)
    if not array.flags.c_contiguous:
        array = np.ascontiguousarray(array)
    return hashlib.sha256(memoryview(array)).hexdigest()


@dataclass(frozen=True)
class OutcomePartition:
    name: str
    rows: np.ndarray
    weights: np.ndarray
    group_index: np.ndarray
    group_positions: tuple[np.ndarray, ...]
    labels: OutcomeValueBatch
    residual: np.ndarray
    group_count: int
    games: int
    identity_sha256: str


def build_outcome_partition(
    outcome: MappedOutcomeValueIndex, name: str
) -> OutcomePartition:
    if name not in PARTITION_COUNTS:
        raise HumanOutcomeContextualPolicyError(
            "contextual outcome partition name is invalid"
        )
    games = [
        game for game in outcome.manifest["games"] if game["partition"] == name
    ]
    group_order: list[str] = []
    group_rows: dict[str, int] = {}
    for game in games:
        group_id = str(game["group_id"])
        if group_id not in group_rows:
            group_order.append(group_id)
            group_rows[group_id] = 0
        group_rows[group_id] += int(game["decisions"])
    group_to_index = {group: index for index, group in enumerate(group_order)}
    row_chunks = []
    weight_chunks = []
    group_chunks = []
    group_count = len(group_order)
    for game in games:
        start = int(game["row_start"])
        decisions = int(game["decisions"])
        group_id = str(game["group_id"])
        row_chunks.append(np.arange(start, start + decisions, dtype=np.int64))
        weight_chunks.append(
            np.full(
                decisions,
                1.0 / (group_count * group_rows[group_id]),
                dtype=np.float64,
            )
        )
        group_chunks.append(
            np.full(decisions, group_to_index[group_id], dtype=np.int64)
        )
    rows = np.concatenate(row_chunks)
    weights = np.concatenate(weight_chunks)
    group_index = np.concatenate(group_chunks)
    expected = PARTITION_COUNTS[name]
    if (
        group_count != expected["groups"]
        or len(games) != expected["games"]
        or len(rows) != expected["samples"]
        or len(np.unique(rows)) != len(rows)
        or not np.isclose(weights.sum(), 1.0, rtol=0.0, atol=1e-12)
        or not np.array_equal(np.unique(group_index), np.arange(group_count))
    ):
        raise HumanOutcomeContextualPolicyError(
            f"contextual outcome {name} partition differs"
        )
    labels = outcome.batch_rows(rows)
    residual, means, centering_error = group_actor_centered_residual(
        target=labels.target_return,
        actor=labels.actor,
        group_index=group_index,
        weights=weights,
        group_count=group_count,
    )
    if (
        not np.all(np.isfinite(residual))
        or np.any(residual < -2.0)
        or np.any(residual > 2.0)
        or centering_error > 1e-12
    ):
        raise HumanOutcomeContextualPolicyError(
            "contextual outcome residual is invalid"
        )
    group_positions = tuple(
        np.flatnonzero(group_index == index).astype(np.int64)
        for index in range(group_count)
    )
    if any(not len(positions) for positions in group_positions):
        raise HumanOutcomeContextualPolicyError(
            "contextual outcome group has no rows"
        )
    identity = {
        "name": name,
        "groups": group_count,
        "games": len(games),
        "samples": len(rows),
        "rows_sha256": sha256_array(rows.astype("<i8", copy=False)),
        "weights_sha256": sha256_array(weights.astype("<f8", copy=False)),
        "group_index_sha256": sha256_array(
            group_index.astype("<i8", copy=False)
        ),
        "target_sha256": sha256_array(
            np.asarray(labels.target_return, dtype="<f4")
        ),
        "actor_sha256": sha256_array(np.asarray(labels.actor, dtype="<i8")),
        "age_sha256": sha256_array(np.asarray(labels.age, dtype="<i8")),
        "residual_sha256": sha256_array(residual.astype("<f8", copy=False)),
        "means_sha256": sha256_array(means.astype("<f8", copy=False)),
        "centering_error": centering_error,
    }
    return OutcomePartition(
        name=name,
        rows=rows,
        weights=weights,
        group_index=group_index,
        group_positions=group_positions,
        labels=labels,
        residual=residual,
        group_count=group_count,
        games=len(games),
        identity_sha256=semantic_sha256(identity),
    )


class GroupUniformRowSampler:
    def __init__(self, partition: OutcomePartition, *, seed: int = RUN_SEED) -> None:
        if not partition.group_positions:
            raise HumanOutcomeContextualPolicyError(
                "contextual outcome sampler partition is empty"
            )
        self.partition = partition
        self.rng = np.random.Generator(np.random.PCG64(seed))
        self.rows_sampled = 0
        self.initial_state_sha256 = semantic_sha256(self.rng.bit_generator.state)

    def sample_positions(self, count: int) -> np.ndarray:
        if not isinstance(count, int) or isinstance(count, bool) or count <= 0:
            raise HumanOutcomeContextualPolicyError(
                "contextual outcome sampler count is invalid"
            )
        groups = self.rng.integers(
            0, self.partition.group_count, size=count, dtype=np.int64
        )
        positions = np.empty(count, dtype=np.int64)
        for index, group in enumerate(groups):
            candidates = self.partition.group_positions[int(group)]
            positions[index] = candidates[
                int(self.rng.integers(0, len(candidates)))
            ]
        self.rows_sampled += count
        return positions

    def final_state_sha256(self) -> str:
        return semantic_sha256(self.rng.bit_generator.state)


def demonstration_batch_rows(
    corpus: MappedDemonstrationCorpus, rows: object
) -> DemonstrationBatch:
    indices = np.asarray(rows, dtype=np.int64)
    samples = int(corpus.manifest["partition"]["samples"])
    if (
        indices.ndim != 1
        or not len(indices)
        or np.any(indices < 0)
        or np.any(indices >= samples)
    ):
        raise HumanOutcomeContextualPolicyError(
            "contextual demonstration row slice is invalid"
        )
    information = corpus.information_rows(indices, width=INFORMATION_STATE_SIZE)
    expert = np.asarray(corpus.expert_action[indices], dtype=np.int64)
    legal = np.zeros((len(indices), ACTION_COUNT), dtype=np.bool_)
    for batch_index, row in enumerate(indices):
        start = int(corpus.legal_offsets[row])
        stop = int(corpus.legal_offsets[row + 1])
        legal[batch_index, corpus.legal_actions[start:stop]] = True
    if not np.all(legal[np.arange(len(indices)), expert]):
        raise HumanOutcomeContextualPolicyError(
            "contextual demonstration expert action is illegal"
        )
    return DemonstrationBatch(information, legal, expert)


@dataclass(frozen=True)
class ContextualTrainingMetric:
    update: int
    total_loss: float
    expert_loss: float
    outcome_loss: float
    reference_kl: float
    gradient_norm: float


def contextual_policy_objective(
    *,
    logits: Tensor,
    parent_logits: Tensor,
    legal_mask: Tensor,
    expert_action: Tensor,
    advantage: Tensor,
) -> tuple[Tensor, Tensor, Tensor, Tensor]:
    if (
        logits.shape != parent_logits.shape
        or logits.shape != legal_mask.shape
        or logits.ndim != 2
        or legal_mask.dtype != torch.bool
        or expert_action.dtype != torch.long
        or expert_action.shape != advantage.shape
        or expert_action.shape != (logits.shape[0],)
        or not bool(torch.all(torch.isfinite(advantage)).item())
        or not bool(torch.all((advantage >= -2.0) & (advantage <= 2.0)).item())
        or not bool(
            torch.all(
                legal_mask.gather(1, expert_action[:, None]).squeeze(1)
            ).item()
        )
    ):
        raise HumanOutcomeContextualPolicyError(
            "contextual outcome objective tensors differ"
        )
    expert_loss = expert_policy_loss(logits, legal_mask, expert_action)
    log_probability = F.log_softmax(logits, dim=1)
    chosen_log_probability = log_probability.gather(
        1, expert_action[:, None]
    ).squeeze(1)
    outcome_loss = -(advantage * chosen_log_probability).mean()
    parent_log_probability = F.log_softmax(parent_logits, dim=1)
    reference_kl = (
        parent_log_probability.exp()
        * (parent_log_probability - log_probability)
    ).sum(dim=1).mean()
    total = (
        EXPERT_WEIGHT * expert_loss
        + OUTCOME_WEIGHT * outcome_loss
        + REFERENCE_KL_WEIGHT * reference_kl
    )
    return total, expert_loss, outcome_loss, reference_kl


def contextual_policy_step(
    *,
    model: DenseResMlp,
    parent: DenseResMlp,
    optimizer: torch.optim.AdamW,
    information: Tensor,
    legal_mask: Tensor,
    expert_action: Tensor,
    advantage: Tensor,
    update: int,
) -> ContextualTrainingMetric:
    if (
        update < 1
        or update > ENDPOINTS[-1]
        or information.shape[0] != BATCH_SIZE
        or legal_mask.shape != (BATCH_SIZE, ACTION_COUNT)
        or expert_action.shape != (BATCH_SIZE,)
        or advantage.shape != (BATCH_SIZE,)
    ):
        raise HumanOutcomeContextualPolicyError(
            "contextual outcome training batch differs"
        )
    model.train()
    parent.eval()
    optimizer.zero_grad(set_to_none=True)
    logits, value = model(information, legal_mask)
    with torch.no_grad():
        parent_logits, parent_value = parent(information, legal_mask)
    if not all(
        bool(torch.all(item == 0).item()) for item in (value, parent_value)
    ):
        raise HumanOutcomeContextualPolicyError(
            "contextual outcome value head is not frozen at zero"
        )
    total, expert_loss, outcome_loss, reference_kl = contextual_policy_objective(
        logits=logits,
        parent_logits=parent_logits,
        legal_mask=legal_mask,
        expert_action=expert_action,
        advantage=advantage,
    )
    total.backward()
    if any(parameter.grad is not None for parameter in model.value.parameters()):
        raise HumanOutcomeContextualPolicyError(
            "contextual outcome gradient reached the value head"
        )
    gradient_norm = torch.nn.utils.clip_grad_norm_(
        policy_parameters(model), GRADIENT_CLIP
    )
    values = (
        total,
        expert_loss,
        outcome_loss,
        reference_kl,
        gradient_norm,
    )
    if not all(bool(torch.isfinite(item).item()) for item in values):
        raise HumanOutcomeContextualPolicyError(
            "contextual outcome training metric is non-finite"
        )
    optimizer.step()
    return ContextualTrainingMetric(
        update=update,
        total_loss=float(total.detach().cpu()),
        expert_loss=float(expert_loss.detach().cpu()),
        outcome_loss=float(outcome_loss.detach().cpu()),
        reference_kl=float(reference_kl.detach().cpu()),
        gradient_norm=float(gradient_norm.detach().cpu()),
    )


def prepare_models(
    parent_bundle: Path, device: torch.device
) -> tuple[DenseResMlp, DenseResMlp, torch.optim.AdamW]:
    if device.type != "cuda" or not torch.cuda.is_available():
        raise HumanOutcomeContextualPolicyError(
            "contextual outcome training requires CUDA"
        )
    torch.use_deterministic_algorithms(True)
    torch.manual_seed(RUN_SEED)
    torch.cuda.manual_seed_all(RUN_SEED)
    configure_fp32_tf32()
    parent = _load_bundle_model(
        parent_bundle,
        expected_model_state_sha256=EXPECTED_PARENT_MODEL_STATE_SHA256,
    ).to(device).eval()
    for parameter in parent.parameters():
        parameter.requires_grad_(False)
    model = copy.deepcopy(parent).to(device)
    for parameter in model.parameters():
        parameter.requires_grad_(True)
    for parameter in model.value.parameters():
        parameter.requires_grad_(False)
    optimizer = torch.optim.AdamW(
        policy_parameters(model),
        lr=LEARNING_RATE,
        betas=ADAM_BETAS,
        weight_decay=WEIGHT_DECAY,
    )
    return parent, model, optimizer


def frozen_value(model: DenseResMlp) -> bool:
    return (
        semantic_state_sha256(model.value.state_dict())
        == EXPECTED_FROZEN_VALUE_STATE_SHA256
        and not any(parameter.requires_grad for parameter in model.value.parameters())
        and not any(parameter.grad is not None for parameter in model.value.parameters())
    )


def _weighted_mean(value: np.ndarray, weights: np.ndarray) -> float:
    total = float(weights.sum())
    if total <= 0.0:
        raise HumanOutcomeContextualPolicyError(
            "contextual outcome metric weights are empty"
        )
    result = float(np.dot(weights, value) / total)
    if not math.isfinite(result):
        raise HumanOutcomeContextualPolicyError(
            "contextual outcome metric is non-finite"
        )
    return result


def _evaluation_view(
    *,
    log_probability_delta: np.ndarray,
    kl: np.ndarray,
    parent_correct: np.ndarray,
    candidate_correct: np.ndarray,
    changed: np.ndarray,
    residual: np.ndarray,
    actor: np.ndarray,
    age: np.ndarray,
    weights: np.ndarray,
) -> dict[str, object]:
    outcome_gain = residual * log_probability_delta

    def metrics(selected: np.ndarray) -> dict[str, float]:
        selected_weights = weights[selected]
        return {
            "rows": int(np.count_nonzero(selected)),
            "outcome_gain": _weighted_mean(
                outcome_gain[selected], selected_weights
            ),
            "nll_delta": _weighted_mean(
                -log_probability_delta[selected], selected_weights
            ),
            "kl": _weighted_mean(kl[selected], selected_weights),
            "parent_accuracy": _weighted_mean(
                parent_correct[selected], selected_weights
            ),
            "candidate_accuracy": _weighted_mean(
                candidate_correct[selected], selected_weights
            ),
            "accuracy_delta": _weighted_mean(
                candidate_correct[selected] - parent_correct[selected],
                selected_weights,
            ),
            "argmax_changed": _weighted_mean(
                changed[selected], selected_weights
            ),
        }

    all_rows = np.ones(len(residual), dtype=np.bool_)
    return {
        **metrics(all_rows),
        "actor": {
            str(value): metrics(actor == value) for value in (0, 1)
        },
        "age": {str(value): metrics(age == value) for value in range(4)},
    }


def evaluate_partition(
    *,
    model: DenseResMlp,
    parent: DenseResMlp,
    corpus: MappedDemonstrationCorpus,
    partition: OutcomePartition,
    device: torch.device,
    batch_size: int = EVALUATION_BATCH_SIZE,
) -> dict[str, object]:
    if batch_size <= 0:
        raise HumanOutcomeContextualPolicyError(
            "contextual outcome evaluation batch is invalid"
        )
    count = len(partition.rows)
    log_probability_delta = np.empty(count, dtype=np.float64)
    kl = np.empty(count, dtype=np.float64)
    parent_correct = np.empty(count, dtype=np.float64)
    candidate_correct = np.empty(count, dtype=np.float64)
    changed = np.empty(count, dtype=np.float64)
    prediction_hash = hashlib.sha256()
    model.eval()
    parent.eval()
    with torch.inference_mode():
        for start in range(0, count, batch_size):
            stop = min(count, start + batch_size)
            batch = demonstration_batch_rows(corpus, partition.rows[start:stop])
            information = torch.from_numpy(batch.information_state).to(device)
            legal = torch.from_numpy(batch.legal_mask).to(device)
            action = torch.from_numpy(batch.expert_action).to(device)
            candidate_logits, candidate_value = model(information, legal)
            parent_logits, parent_value = parent(information, legal)
            if not all(
                bool(torch.all(value == 0).item())
                for value in (candidate_value, parent_value)
            ):
                raise HumanOutcomeContextualPolicyError(
                    "contextual outcome evaluation value is not zero"
                )
            candidate_log = F.log_softmax(candidate_logits, dim=1)
            parent_log = F.log_softmax(parent_logits, dim=1)
            candidate_chosen = candidate_log.gather(1, action[:, None]).squeeze(1)
            parent_chosen = parent_log.gather(1, action[:, None]).squeeze(1)
            batch_delta = (candidate_chosen - parent_chosen).cpu().numpy()
            batch_kl = (
                parent_log.exp() * (parent_log - candidate_log)
            ).sum(dim=1).cpu().numpy()
            parent_top = torch.argmax(parent_logits, dim=1)
            candidate_top = torch.argmax(candidate_logits, dim=1)
            log_probability_delta[start:stop] = batch_delta
            kl[start:stop] = batch_kl
            parent_correct[start:stop] = (parent_top == action).cpu().numpy()
            candidate_correct[start:stop] = (
                candidate_top == action
            ).cpu().numpy()
            changed[start:stop] = (parent_top != candidate_top).cpu().numpy()
            prediction_hash.update(
                np.stack(
                    (
                        parent_top.cpu().numpy(),
                        candidate_top.cpu().numpy(),
                    ),
                    axis=1,
                ).astype("<i8", copy=False).tobytes()
            )
    values = (
        log_probability_delta,
        kl,
        parent_correct,
        candidate_correct,
        changed,
    )
    if not all(np.all(np.isfinite(value)) for value in values) or np.any(kl < -1e-6):
        raise HumanOutcomeContextualPolicyError(
            "contextual outcome evaluation arrays are invalid"
        )
    kl = np.maximum(kl, 0.0)
    actor = np.asarray(partition.labels.actor, dtype=np.int64)
    age = np.asarray(partition.labels.age, dtype=np.int64)
    macro = _evaluation_view(
        log_probability_delta=log_probability_delta,
        kl=kl,
        parent_correct=parent_correct,
        candidate_correct=candidate_correct,
        changed=changed,
        residual=partition.residual,
        actor=actor,
        age=age,
        weights=partition.weights,
    )
    micro = _evaluation_view(
        log_probability_delta=log_probability_delta,
        kl=kl,
        parent_correct=parent_correct,
        candidate_correct=candidate_correct,
        changed=changed,
        residual=partition.residual,
        actor=actor,
        age=age,
        weights=np.ones(count, dtype=np.float64),
    )
    return {
        "partition": partition.name,
        "rows": count,
        "macro": macro,
        "micro": micro,
        "log_probability_delta_sha256": sha256_array(
            log_probability_delta.astype("<f8", copy=False)
        ),
        "kl_sha256": sha256_array(kl.astype("<f8", copy=False)),
        "prediction_sha256": prediction_hash.hexdigest(),
    }


def development_gates(
    control: Mapping[str, object],
    audit: Mapping[str, object],
    *,
    value_frozen: bool,
    parent_unchanged: bool,
) -> dict[str, bool]:
    partitions = (control, audit)
    macro_gain = [float(item["macro"]["outcome_gain"]) for item in partitions]
    combined_age = {
        age: sum(
            float(item["macro"]["age"][str(age)]["outcome_gain"])
            for item in partitions
        )
        / 2.0
        for age in (2, 3)
    }
    gates = {
        "partition_macro_positive": all(value > 0.0 for value in macro_gain),
        "combined_macro_effect": sum(macro_gain) / 2.0 >= 0.0005,
        "partition_micro_positive": all(
            float(item["micro"]["outcome_gain"]) > 0.0
            for item in partitions
        ),
        "partition_actor_0_positive": all(
            float(item["macro"]["actor"]["0"]["outcome_gain"]) > 0.0
            for item in partitions
        ),
        "partition_actor_1_positive": all(
            float(item["macro"]["actor"]["1"]["outcome_gain"]) > 0.0
            for item in partitions
        ),
        "combined_age_2_positive": combined_age[2] > 0.0,
        "combined_age_3_positive": combined_age[3] > 0.0,
        "nll_protection": all(
            float(item[view]["nll_delta"]) <= 0.003
            for item in partitions
            for view in ("macro", "micro")
        ),
        "accuracy_protection": all(
            float(item[view]["accuracy_delta"]) >= -0.0025
            for item in partitions
            for view in ("macro", "micro")
        ),
        "kl_protection": all(
            float(item[view]["kl"]) <= 0.005
            for item in partitions
            for view in ("macro", "micro")
        ),
        "argmax_changed": 0.01
        <= (
            float(control["micro"]["argmax_changed"])
            * int(control["rows"])
            + float(audit["micro"]["argmax_changed"])
            * int(audit["rows"])
        )
        / (int(control["rows"]) + int(audit["rows"]))
        <= 0.06,
        "value_frozen": value_frozen,
        "parent_unchanged": parent_unchanged,
    }
    gates["passed"] = all(gates.values())
    return gates


def select_endpoint(
    endpoints: Sequence[Mapping[str, object]],
) -> Mapping[str, object] | None:
    eligible = [endpoint for endpoint in endpoints if endpoint["gates"]["passed"]]
    if not eligible:
        return None

    def ranking(endpoint: Mapping[str, object]) -> tuple[float, float, float, int]:
        control = endpoint["control"]
        audit = endpoint["audit"]
        gains = (
            float(control["macro"]["outcome_gain"]),
            float(audit["macro"]["outcome_gain"]),
        )
        maximum_kl = max(
            float(partition[view]["kl"])
            for partition in (control, audit)
            for view in ("macro", "micro")
        )
        return (
            min(gains),
            sum(gains) / 2.0,
            -maximum_kl,
            -int(endpoint["updates"]),
        )

    return max(eligible, key=ranking)


def reproducible_scan_view(scan: Mapping[str, object]) -> dict[str, object]:
    return {
        key: value
        for key, value in scan.items()
        if key not in {"repetition", "elapsed_seconds", "peak_cuda_bytes"}
    }
