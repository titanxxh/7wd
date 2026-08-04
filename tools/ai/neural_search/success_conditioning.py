from __future__ import annotations

import time
from dataclasses import asdict, dataclass

import torch
from torch import Tensor, nn
from torch.nn import functional as F

from .demonstrations import MappedDemonstrationCorpus
from .learner import LearnerConfig
from .model import DenseResMlp, HIDDEN_SIZE, expert_policy_loss
from .multigeneration import (
    BALANCED_STREAM,
    DEMONSTRATION_ROWS_PER_UPDATE,
    EXPECTED_SELF_PLAY_SHA256,
    GENERATIONS,
    SELF_PLAY_ROWS_PER_GENERATION_PER_UPDATE,
    UPDATES,
    balanced_generation_samplers,
    balanced_references,
)
from .runtime import configure_fp32_tf32, runtime_snapshot
from .selfplay import MappedSelfPlayWindow
from .split import RUN_SEED, semantic_sha256
from .warmstart import policy_parameters, semantic_state_sha256


SUCCESS_CONDITIONING_CONTRACT_ID = "rapid-v8-success-conditioning-v1"
SUCCESS_CONDITIONING_REPORT_CONTRACT_ID = (
    "rapid-v8-success-conditioning-report-v1"
)
SUCCESS_CONDITIONING_PROFILE_ID = "success-conditioned-g1-g4-kl2"
SCREEN_EVALUATION_SET = "learner-success-conditioning-v1-screen"
SCREEN_ROOT_START = 51_840
SCREEN_ROOT_COUNT = 16
CONFIRMATION_EVALUATION_SET = "learner-success-conditioning-v1-confirmation"
CONFIRMATION_ROOT_START = 51_968
CONFIRMATION_ROOT_COUNT = 32
MAXIMUM_SECONDS = 65 * 60
FOLD_MAX_ABSOLUTE_ERROR = 5.0e-5
EXPECTED_V7_REPORT_SHA256 = (
    "5f2d93f7be6993278aae39912514228a2bf963a5f0ce179c29b43f910d904b08"
)
EXPECTED_V7_RUN_MANIFEST_SHA256 = (
    "68ed756f8b63e7e8ff53b3f1501173ecee38c2e792149f16ed3d00f6cef25107"
)


class SuccessConditioningError(RuntimeError):
    pass


@dataclass(frozen=True)
class SuccessConditioningMetric:
    total_loss: float
    demonstration_policy_loss: float
    conditioned_visit_loss: float
    deployment_reference_kl: float
    gradient_norm: float
    success_embedding_norm: float


class SuccessConditionedPolicy(nn.Module):
    def __init__(self, model: DenseResMlp) -> None:
        super().__init__()
        self.model = model
        self.success_embedding = nn.Parameter(
            torch.zeros(
                HIDDEN_SIZE,
                dtype=model.encoder.weight.dtype,
                device=model.encoder.weight.device,
            )
        )

    def conditioned_logits(
        self, information_state: Tensor, legal_mask: Tensor, condition: Tensor
    ) -> Tensor:
        if (
            condition.ndim != 1
            or condition.shape[0] != information_state.shape[0]
            or not bool(torch.all(torch.isfinite(condition)).item())
            or not bool(
                torch.all(
                    (condition == -1) | (condition == 0) | (condition == 1)
                ).item()
            )
        ):
            raise SuccessConditioningError(
                "success condition must contain finite terminal returns"
            )
        if (
            information_state.ndim != 2
            or information_state.shape[1] != self.model.information_state_size
            or legal_mask.dtype != torch.bool
            or legal_mask.shape
            != (information_state.shape[0], self.model.action_count)
        ):
            raise SuccessConditioningError(
                "success-conditioned policy input shape differs"
            )
        hidden = F.silu(
            self.model.encoder(information_state)
            + condition[:, None] * self.success_embedding[None, :]
        )
        for block in self.model.blocks:
            hidden = block(hidden)
        hidden = self.model.final_normalization(hidden)
        logits = self.model.policy(hidden)
        return torch.where(
            legal_mask,
            logits,
            torch.full_like(logits, self.model.masked_logit),
        )

    def deployment_logits(
        self, information_state: Tensor, legal_mask: Tensor
    ) -> Tensor:
        return self.conditioned_logits(
            information_state,
            legal_mask,
            torch.ones(
                information_state.shape[0],
                dtype=information_state.dtype,
                device=information_state.device,
            ),
        )


def build_success_optimizer(
    conditioned: SuccessConditionedPolicy,
) -> torch.optim.AdamW:
    return torch.optim.AdamW(
        (*policy_parameters(conditioned.model), conditioned.success_embedding),
        lr=1.0e-4,
        betas=(0.9, 0.95),
        weight_decay=1.0e-4,
    )


def success_conditioning_step(
    conditioned: SuccessConditionedPolicy,
    reference_model,
    optimizer: torch.optim.AdamW,
    demonstration_information: Tensor,
    demonstration_legal_mask: Tensor,
    expert_action: Tensor,
    self_play_information: Tensor,
    self_play_legal_mask: Tensor,
    visit_distribution: Tensor,
    terminal_return: Tensor,
) -> SuccessConditioningMetric:
    demonstration_count = demonstration_information.shape[0]
    self_play_count = self_play_information.shape[0]
    if demonstration_count < 1 or self_play_count != demonstration_count * 3:
        raise SuccessConditioningError(
            "success conditioning batch does not have the frozen 25/75 mix"
        )
    if (
        visit_distribution.shape != self_play_legal_mask.shape
        or not bool(torch.all(visit_distribution[~self_play_legal_mask] == 0).item())
        or not bool(
            torch.allclose(
                visit_distribution.sum(dim=1),
                torch.ones(self_play_count, device=visit_distribution.device),
                atol=1e-6,
                rtol=0,
            )
        )
    ):
        raise SuccessConditioningError(
            "success conditioning visit distribution is invalid"
        )

    conditioned.train()
    reference_model.eval()
    optimizer.zero_grad(set_to_none=True)
    demonstration_logits = conditioned.conditioned_logits(
        demonstration_information,
        demonstration_legal_mask,
        torch.zeros(
            demonstration_count,
            dtype=demonstration_information.dtype,
            device=demonstration_information.device,
        ),
    )
    conditioned_logits = conditioned.conditioned_logits(
        self_play_information, self_play_legal_mask, terminal_return
    )
    demonstration_policy = expert_policy_loss(
        demonstration_logits, demonstration_legal_mask, expert_action
    )
    conditioned_visit = -(
        visit_distribution * F.log_softmax(conditioned_logits, dim=1)
    ).sum(dim=1).mean()

    deployment_logits = conditioned.deployment_logits(
        self_play_information, self_play_legal_mask
    )
    with torch.no_grad():
        reference_logits, reference_value = reference_model(
            self_play_information, self_play_legal_mask
        )
        if not bool(torch.all(reference_value == 0).item()):
            raise SuccessConditioningError(
                "success conditioning reference value is not frozen zero"
            )
        reference_log_probability = F.log_softmax(reference_logits, dim=1)
        reference_probability = reference_log_probability.exp()
    deployment_log_probability = F.log_softmax(deployment_logits, dim=1)
    reference_kl = (
        reference_probability
        * (reference_log_probability - deployment_log_probability)
    ).sum(dim=1).mean()

    total = (
        0.25 * demonstration_policy
        + 0.75 * conditioned_visit
        + 2.0 * reference_kl
    )
    total.backward()
    if any(
        parameter.grad is not None
        for parameter in conditioned.model.value.parameters()
    ):
        raise SuccessConditioningError(
            "success conditioning gradient reached the frozen value head"
        )
    parameters = (
        *policy_parameters(conditioned.model),
        conditioned.success_embedding,
    )
    gradient_norm = torch.nn.utils.clip_grad_norm_(parameters, 0.5)
    values = (
        total,
        demonstration_policy,
        conditioned_visit,
        reference_kl,
        gradient_norm,
        conditioned.success_embedding.norm(),
    )
    if not all(bool(torch.isfinite(value).item()) for value in values):
        raise SuccessConditioningError(
            "success conditioning produced a non-finite metric"
        )
    optimizer.step()
    embedding_norm = conditioned.success_embedding.detach().norm()
    if not bool(torch.isfinite(embedding_norm).item()):
        raise SuccessConditioningError(
            "success conditioning embedding became non-finite"
        )
    return SuccessConditioningMetric(
        total_loss=float(total.detach().cpu()),
        demonstration_policy_loss=float(demonstration_policy.detach().cpu()),
        conditioned_visit_loss=float(conditioned_visit.detach().cpu()),
        deployment_reference_kl=float(reference_kl.detach().cpu()),
        gradient_norm=float(gradient_norm.detach().cpu()),
        success_embedding_norm=float(embedding_norm.cpu()),
    )


def fold_success_condition(
    conditioned: SuccessConditionedPolicy,
    verification_information: Tensor,
    verification_legal_mask: Tensor,
) -> tuple[DenseResMlp, float, str]:
    conditioned.eval()
    with torch.no_grad():
        before = conditioned.deployment_logits(
            verification_information, verification_legal_mask
        )
        embedding_sha256 = semantic_state_sha256(
            conditioned.success_embedding.detach()
        )
        conditioned.model.encoder.bias.add_(conditioned.success_embedding)
        after, _ = conditioned.model(
            verification_information, verification_legal_mask
        )
        legal_error = (before[verification_legal_mask] - after[verification_legal_mask]).abs()
        maximum_error = float(legal_error.max().cpu())
    if not math_is_finite(maximum_error) or maximum_error > FOLD_MAX_ABSOLUTE_ERROR:
        raise SuccessConditioningError(
            "success conditioning fold exceeds the frozen FP32 tolerance"
        )
    return conditioned.model, maximum_error, embedding_sha256


def math_is_finite(value: float) -> bool:
    return value == value and value not in (float("inf"), float("-inf"))


def create_success_conditioning_mix(
    *,
    v7_run_manifest_sha256: str,
    warm_start_checkpoint_sha256: str,
    demonstration_corpus_sha256: str,
    split_manifest_sha256: str,
    self_play_manifest_sha256: dict[int, str],
) -> dict[str, object]:
    if self_play_manifest_sha256 != EXPECTED_SELF_PLAY_SHA256:
        raise SuccessConditioningError(
            "success conditioning self-play identities differ"
        )
    digests = (
        v7_run_manifest_sha256,
        warm_start_checkpoint_sha256,
        demonstration_corpus_sha256,
        split_manifest_sha256,
        *self_play_manifest_sha256.values(),
    )
    if any(
        len(digest) != 64
        or any(character not in "0123456789abcdef" for character in digest)
        for digest in digests
    ):
        raise SuccessConditioningError(
            "success conditioning mix contains an invalid SHA256"
        )
    manifest: dict[str, object] = {
        "contract_id": SUCCESS_CONDITIONING_CONTRACT_ID,
        "schema_version": 1,
        "run_seed": RUN_SEED,
        "profile_id": SUCCESS_CONDITIONING_PROFILE_ID,
        "v7_run_manifest_sha256": v7_run_manifest_sha256,
        "warm_start_checkpoint_sha256": warm_start_checkpoint_sha256,
        "demonstration_corpus_sha256": demonstration_corpus_sha256,
        "split_manifest_sha256": split_manifest_sha256,
        "self_play": [
            {
                "generation": generation,
                "manifest_sha256": self_play_manifest_sha256[generation],
                "rows_per_update": SELF_PLAY_ROWS_PER_GENERATION_PER_UPDATE,
                "counter_start": 0,
                "counter_stop": UPDATES
                * SELF_PLAY_ROWS_PER_GENERATION_PER_UPDATE,
            }
            for generation in GENERATIONS
        ],
        "configuration": {
            **asdict(LearnerConfig()),
            "updates": UPDATES,
            "demonstration_rows_per_update": DEMONSTRATION_ROWS_PER_UPDATE,
            "balanced_stream": BALANCED_STREAM,
            "success_embedding_size": HIDDEN_SIZE,
            "success_embedding_initialization": "zero",
            "deployment_condition": 1,
            "fold_max_absolute_error": FOLD_MAX_ABSOLUTE_ERROR,
        },
        "objective": {
            "demonstration_weight": 0.25,
            "demonstration_condition": 0,
            "conditioned_visit_weight": 0.75,
            "self_play_condition": "terminal_return_actor_perspective",
            "deployment_reference_kl": "KL(pi_g0||pi_candidate_z_plus_1)",
            "deployment_reference_kl_weight": 2.0,
            "value_loss": "absent",
            "value_head": "frozen_zero",
        },
    }
    manifest["manifest_sha256"] = semantic_sha256(manifest)
    return manifest


def train_success_conditioning(
    *,
    model: DenseResMlp,
    reference_model,
    corpus: MappedDemonstrationCorpus,
    self_play: MappedSelfPlayWindow,
    device: torch.device,
) -> dict[str, object]:
    if device.type != "cuda" or not torch.cuda.is_available():
        raise SuccessConditioningError(
            "formal success conditioning training requires CUDA"
        )
    torch.use_deterministic_algorithms(True)
    configure_fp32_tf32()
    model.to(device)
    reference_model.to(device).eval()
    for parameter in reference_model.parameters():
        parameter.requires_grad_(False)
    conditioned = SuccessConditionedPolicy(model).to(device)
    optimizer = build_success_optimizer(conditioned)
    samplers = balanced_generation_samplers(self_play)
    demonstration_sampler = corpus.sampler()
    value_state_before = semantic_state_sha256(model.value.state_dict())
    metrics: list[dict[str, object]] = []
    started = time.monotonic()
    verification_information = None
    verification_legal_mask = None
    for update in range(UPDATES):
        demonstration = corpus.batch(
            demonstration_sampler.sample_batch(
                update * DEMONSTRATION_ROWS_PER_UPDATE,
                DEMONSTRATION_ROWS_PER_UPDATE,
            )
        )
        search = self_play.batch(balanced_references(samplers, update))
        self_information = torch.from_numpy(search[0]).to(device)
        self_legal_mask = torch.from_numpy(search[1]).to(device)
        metric = success_conditioning_step(
            conditioned,
            reference_model,
            optimizer,
            torch.from_numpy(demonstration.information_state).to(device),
            torch.from_numpy(demonstration.legal_mask).to(device),
            torch.from_numpy(demonstration.expert_action).to(device),
            self_information,
            self_legal_mask,
            torch.from_numpy(search[2]).to(device),
            torch.from_numpy(search[3]).to(device),
        )
        metrics.append({"update": update + 1, **asdict(metric)})
        verification_information = self_information[:64]
        verification_legal_mask = self_legal_mask[:64]
    value_state_after_training = semantic_state_sha256(model.value.state_dict())
    if value_state_after_training != value_state_before:
        raise SuccessConditioningError(
            "success conditioning training changed the value head"
        )
    folded_model, fold_error, embedding_sha256 = fold_success_condition(
        conditioned, verification_information, verification_legal_mask
    )
    value_state_after_fold = semantic_state_sha256(
        folded_model.value.state_dict()
    )
    if value_state_after_fold != value_state_before:
        raise SuccessConditioningError(
            "success conditioning fold changed the value head"
        )
    elapsed = time.monotonic() - started
    model_state_sha256 = semantic_state_sha256(folded_model.state_dict())
    checkpoint_identity: dict[str, object] = {
        "contract_id": "rapid-v8-success-conditioning-logical-checkpoint-v1",
        "schema_version": 1,
        "updates": UPDATES,
        "folded_model_state_sha256": model_state_sha256,
        "success_embedding_sha256": embedding_sha256,
        "value_state_sha256": value_state_after_fold,
        "fold_max_absolute_error": fold_error,
    }
    checkpoint_identity["checkpoint_sha256"] = semantic_sha256(
        checkpoint_identity
    )
    return {
        "model": folded_model,
        "metrics": metrics,
        "progress": {
            "updates": UPDATES,
            "demonstration_counter": UPDATES * DEMONSTRATION_ROWS_PER_UPDATE,
            "self_play_counter_by_generation": {
                str(generation): UPDATES
                * SELF_PLAY_ROWS_PER_GENERATION_PER_UPDATE
                for generation in GENERATIONS
            },
        },
        "model_state_sha256": model_state_sha256,
        "success_embedding_sha256": embedding_sha256,
        "success_embedding_norm": metrics[-1]["success_embedding_norm"],
        "fold_max_absolute_error": fold_error,
        "value_state_before_sha256": value_state_before,
        "value_state_after_training_sha256": value_state_after_training,
        "value_state_after_fold_sha256": value_state_after_fold,
        "checkpoint_identity": checkpoint_identity,
        "runtime": {
            "elapsed_seconds": elapsed,
            "updates_completed": UPDATES,
            "samples": UPDATES * LearnerConfig().batch_size,
            "samples_per_second": UPDATES * LearnerConfig().batch_size / elapsed,
            "snapshot": runtime_snapshot(),
        },
    }


def screen_passes(report: dict[str, object]) -> bool:
    try:
        summary = report["summary"]
        overall = float(summary["paired_mean_score"])
        seat_zero = float(summary["by_seat"]["0"]["mean_score"])
        seat_one = float(summary["by_seat"]["1"]["mean_score"])
    except (KeyError, TypeError, ValueError) as error:
        raise SuccessConditioningError(
            "success conditioning screen summary is invalid"
        ) from error
    return overall >= 0.50 and seat_zero >= 0.375 and seat_one >= 0.375
