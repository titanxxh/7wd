from __future__ import annotations

import copy
import time
from dataclasses import asdict
from typing import Mapping

import torch

from .crossfit_distillation import _bga_sampler
from .demonstrations import MappedDemonstrationCorpus
from .model import DenseResMlp
from .runtime import configure_fp32_tf32, runtime_snapshot
from .sampling import DemonstrationReference
from .split import RUN_SEED, semantic_sha256
from .teacher_distillation import (
    ADAM_BETAS,
    BATCH_SIZE,
    EXPECTED_FROZEN_VALUE_STATE_SHA256,
    EXPERT_BATCH_SIZE,
    GRADIENT_CLIP,
    LEARNING_RATE,
    REFERENCE_KL_WEIGHT,
    TEACHER_BATCH_SIZE,
    WEIGHT_DECAY,
    MappedTeacherCorpus,
    TeacherDistillationError,
    teacher_distillation_step,
)
from .warmstart import policy_parameters, semantic_state_sha256


HALFSTEP_CONTRACT_ID = "rapid-v11-one-step-halfstep-v1"
HALFSTEP_PROFILE_ID = "one-step-halfstep-v1"
HALFSTEP_ALPHA = 0.5
EXPECTED_V10_REPORT_SHA256 = (
    "9d63649f1efb48bce7254ddbb9d42cd3f2fe5037d705050e31d4c02428c782c9"
)
EXPECTED_V10_RUN_MANIFEST_SHA256 = (
    "6fd656aa9311c43bca658c70b1c564da9f5c6a2bb5f3954a07dccba4688f825c"
)
EXPECTED_V10_SELECTION_REPORT_SHA256 = (
    "4b760bbedf02fdfa7f92dbfc9c268f393c19316284ae42193f6c121b868abf7c"
)
EXPECTED_PAIR_SPLIT_SHA256 = (
    "cfdecca19a762e713823626a7800c716982ee2ac4e76aa86f34908a4efc119ff"
)
EXPECTED_BGA_SPLIT_SHA256 = (
    "fc7264c935e48f77d73ccd7361b7ba7e301a7e0f2ef0ead81f40ced0a13a3533"
)
EXPECTED_SIDECAR_MANIFEST_SHA256 = (
    "6c38780ac6c6e16a2cbd4ac8e3178714d8c351b4111f002474976b9b8d5f5b89"
)
EXPECTED_TEACHER_INDEX_MANIFEST_SHA256 = (
    "f5f89654963d2596315089cb04424f5ec83e6b7fdf7e080df550232cf70ff991"
)
EXPECTED_RELABEL_PARITY_REPORT_SHA256 = (
    "0adabc5475f7fc6d2cd63b4cc91395c03fd5a21831e3535b25d912119e6392c3"
)
EXPECTED_HALFSTEP_MODEL_STATE_SHA256 = (
    "bdaa8a45a2f48e10d91eb103c8b6464c967a4dcb5958922bbb576ec82e6b0a72"
)
EXPECTED_DIRECTION_OPTIMIZER_STATE_SHA256 = (
    "2e104447d36ff9cc609343b4fb55e68a876582790df1b197e355c85f6a025b05"
)
EXPECTED_FULL_STEP_MODEL_STATE_SHA256 = (
    "58b39270d0600992ac7ab11ecd667b57f0fcd04c8586e699ff7527dd11a75036"
)
EXPECTED_EXPERT_BATCH_SHA256 = (
    "def5f81ade3802d4609e947c7e4f21f43504653c10db3d10ad5f5dd5186107c5"
)
EXPECTED_TEACHER_BATCH_SHA256 = (
    "2af6009a5cdb24606dc5e1fdb0f4803ee5140951a373c9056ab08afcb3af3714"
)
SCREEN_EVALUATION_SET = "learner-one-step-halfstep-v1-screen"
SCREEN_ROOT_START = 52_608
SCREEN_ROOT_COUNT = 16
CONFIRMATION_EVALUATION_SET = "learner-one-step-halfstep-v1-confirmation"
CONFIRMATION_ROOT_START = 52_736
CONFIRMATION_ROOT_COUNT = 32
MAXIMUM_SECONDS = 65 * 60


def _reference_identity(reference: DemonstrationReference) -> dict[str, object]:
    return {
        "group_id": reference.group_id,
        "game_id": reference.game_id,
        "decision_offset": reference.decision_offset,
    }


def reference_batch_sha256(
    references: tuple[DemonstrationReference, ...],
) -> str:
    return semantic_sha256([_reference_identity(reference) for reference in references])


def interpolate_state_dict(
    base_state: Mapping[str, torch.Tensor],
    step_state: Mapping[str, torch.Tensor],
    *,
    alpha: float = HALFSTEP_ALPHA,
) -> dict[str, torch.Tensor]:
    if alpha != HALFSTEP_ALPHA:
        raise TeacherDistillationError("Rapid v11 interpolation alpha differs")
    if tuple(base_state) != tuple(step_state):
        raise TeacherDistillationError("Rapid v11 model state keys differ")
    result = {}
    for key, base in base_state.items():
        step = step_state[key]
        if not isinstance(base, torch.Tensor) or not isinstance(step, torch.Tensor):
            raise TeacherDistillationError("Rapid v11 model state is not tensor-only")
        if base.shape != step.shape or base.dtype != step.dtype:
            raise TeacherDistillationError("Rapid v11 model tensor identity differs")
        if base.is_floating_point():
            result[key] = base + alpha * (step - base)
        else:
            result[key] = step.detach().clone()
    return result


def _construction_identity(construction: dict[str, object]) -> dict[str, object]:
    return {
        key: construction[key]
        for key in (
            "alpha",
            "expert_batch",
            "teacher_batch",
            "training_metric",
            "base_model_state_sha256",
            "full_step_model_state_sha256",
            "direction_optimizer_state_sha256",
            "candidate_model_state_sha256",
            "value_state_before_sha256",
            "value_state_after_sha256",
            "interpolation",
        )
    }


def construct_halfstep_candidate(
    *,
    parent_model: DenseResMlp,
    corpus: MappedDemonstrationCorpus,
    bga_split: dict[str, object],
    teacher: MappedTeacherCorpus,
    device: torch.device,
) -> dict[str, object]:
    if device.type != "cuda" or not torch.cuda.is_available():
        raise TeacherDistillationError("formal half-step distillation requires CUDA")
    torch.use_deterministic_algorithms(True)
    configure_fp32_tf32()
    reference_model = copy.deepcopy(parent_model).to(device).eval()
    for parameter in reference_model.parameters():
        parameter.requires_grad_(False)
    model = copy.deepcopy(parent_model).to(device)
    optimizer = torch.optim.AdamW(
        policy_parameters(model),
        lr=LEARNING_RATE,
        betas=ADAM_BETAS,
        weight_decay=WEIGHT_DECAY,
    )
    bga_update = _bga_sampler(corpus, bga_split, "update")
    teacher_update = teacher.sampler(
        "update", stream="one-step-crossfit-v1-teacher-update"
    )
    expert_references = bga_update.sample_batch(0, EXPERT_BATCH_SIZE)
    teacher_references = teacher_update.sample_batch(0, TEACHER_BATCH_SIZE)
    expert = corpus.batch(expert_references)
    teacher_batch = teacher.batch(teacher_references)
    base_state = {
        key: value.detach().clone() for key, value in model.state_dict().items()
    }
    value_before = semantic_state_sha256(model.value.state_dict())
    started = time.monotonic()
    metric = teacher_distillation_step(
        model=model,
        reference_model=reference_model,
        optimizer=optimizer,
        expert_information=torch.from_numpy(expert.information_state).to(device),
        expert_legal=torch.from_numpy(expert.legal_mask).to(device),
        expert_action=torch.from_numpy(expert.expert_action).to(device),
        teacher_information=torch.from_numpy(teacher_batch.information_state).to(device),
        teacher_legal=torch.from_numpy(teacher_batch.legal_mask).to(device),
        teacher_action=torch.from_numpy(teacher_batch.teacher_action).to(device),
    )
    step_state = {
        key: value.detach().clone() for key, value in model.state_dict().items()
    }
    full_step_model_hash = semantic_state_sha256(step_state)
    optimizer_hash = semantic_state_sha256(optimizer.state_dict())
    model.load_state_dict(interpolate_state_dict(base_state, step_state))
    candidate_hash = semantic_state_sha256(model.state_dict())
    value_after = semantic_state_sha256(model.value.state_dict())
    elapsed = time.monotonic() - started
    expert_batch_hash = reference_batch_sha256(expert_references)
    teacher_batch_hash = reference_batch_sha256(teacher_references)
    construction = {
        "model": model,
        "alpha": HALFSTEP_ALPHA,
        "expert_batch": {
            "stream": "one-step-crossfit-v1-bga-update",
            "start_counter": 0,
            "samples": EXPERT_BATCH_SIZE,
            "references_sha256": expert_batch_hash,
        },
        "teacher_batch": {
            "stream": "one-step-crossfit-v1-teacher-update",
            "start_counter": 0,
            "samples": TEACHER_BATCH_SIZE,
            "references_sha256": teacher_batch_hash,
        },
        "training_metric": asdict(metric),
        "base_model_state_sha256": semantic_state_sha256(base_state),
        "full_step_model_state_sha256": full_step_model_hash,
        "direction_optimizer_state_sha256": optimizer_hash,
        "candidate_model_state_sha256": candidate_hash,
        "value_state_before_sha256": value_before,
        "value_state_after_sha256": value_after,
        "interpolation": {
            "formula": "base + alpha * (step - base)",
            "floating_tensors": "interpolated",
            "non_floating_tensors": "full_step",
            "optimizer_is_resumable_candidate_state": False,
        },
        "runtime": {
            "elapsed_seconds": elapsed,
            "samples": BATCH_SIZE,
            "samples_per_second": BATCH_SIZE / elapsed,
            "snapshot": runtime_snapshot(),
        },
    }
    if candidate_hash != EXPECTED_HALFSTEP_MODEL_STATE_SHA256:
        raise TeacherDistillationError("Rapid v11 half-step model identity differs")
    if full_step_model_hash != EXPECTED_FULL_STEP_MODEL_STATE_SHA256:
        raise TeacherDistillationError("Rapid v11 full-step model identity differs")
    if optimizer_hash != EXPECTED_DIRECTION_OPTIMIZER_STATE_SHA256:
        raise TeacherDistillationError("Rapid v11 direction optimizer identity differs")
    if (
        expert_batch_hash != EXPECTED_EXPERT_BATCH_SHA256
        or teacher_batch_hash != EXPECTED_TEACHER_BATCH_SHA256
    ):
        raise TeacherDistillationError("Rapid v11 first-batch identity differs")
    if not (
        value_before
        == value_after
        == EXPECTED_FROZEN_VALUE_STATE_SHA256
    ):
        raise TeacherDistillationError("Rapid v11 frozen value identity differs")
    return construction


def construction_identity(construction: dict[str, object]) -> dict[str, object]:
    return _construction_identity(construction)


def create_halfstep_training_mix() -> dict[str, object]:
    mix: dict[str, object] = {
        "contract_id": HALFSTEP_CONTRACT_ID,
        "schema_version": 1,
        "run_seed": RUN_SEED,
        "profile_id": HALFSTEP_PROFILE_ID,
        "inputs": {
            "rapid_v10_report_sha256": EXPECTED_V10_REPORT_SHA256,
            "rapid_v10_run_manifest_sha256": EXPECTED_V10_RUN_MANIFEST_SHA256,
            "rapid_v10_selection_report_sha256": EXPECTED_V10_SELECTION_REPORT_SHA256,
            "pair_split_manifest_sha256": EXPECTED_PAIR_SPLIT_SHA256,
            "bga_split_manifest_sha256": EXPECTED_BGA_SPLIT_SHA256,
            "sidecar_manifest_sha256": EXPECTED_SIDECAR_MANIFEST_SHA256,
            "teacher_index_manifest_sha256": EXPECTED_TEACHER_INDEX_MANIFEST_SHA256,
            "relabel_parity_report_sha256": EXPECTED_RELABEL_PARITY_REPORT_SHA256,
        },
        "configuration": {
            "optimizer": "AdamW",
            "learning_rate": LEARNING_RATE,
            "betas": list(ADAM_BETAS),
            "weight_decay": WEIGHT_DECAY,
            "gradient_clip": GRADIENT_CLIP,
            "full_updates": 1,
            "alpha": HALFSTEP_ALPHA,
            "batch_size": BATCH_SIZE,
            "expert_batch_size": EXPERT_BATCH_SIZE,
            "teacher_batch_size": TEACHER_BATCH_SIZE,
            "expert_weight": 0.5,
            "teacher_weight": 0.5,
            "reference_kl_weight": REFERENCE_KL_WEIGHT,
            "trainable": "all_policy_path_parameters",
            "value_head": "frozen_zero",
            "device": "cuda",
            "dtype": "float32",
        },
        "candidate": {
            "construction": "base + 0.5 * (full_step - base)",
            "expected_model_state_sha256": EXPECTED_HALFSTEP_MODEL_STATE_SHA256,
            "expected_full_step_model_state_sha256": (
                EXPECTED_FULL_STEP_MODEL_STATE_SHA256
            ),
            "expected_direction_optimizer_state_sha256": (
                EXPECTED_DIRECTION_OPTIMIZER_STATE_SHA256
            ),
            "expected_value_state_sha256": EXPECTED_FROZEN_VALUE_STATE_SHA256,
            "optimizer_is_resumable_candidate_state": False,
        },
        "samplers": {
            "expert_update": "one-step-crossfit-v1-bga-update",
            "teacher_update": "one-step-crossfit-v1-teacher-update",
            "start_counter": 0,
            "expert_batch_sha256": EXPECTED_EXPERT_BATCH_SHA256,
            "teacher_batch_sha256": EXPECTED_TEACHER_BATCH_SHA256,
        },
        "final_audit": {
            "teacher_nll_improvement": 0.02,
            "teacher_accuracy_improvement": 0.01,
            "maximum_bga_nll_increase": 0.005,
            "maximum_bga_accuracy_decrease": 0.0025,
            "maximum_kl": 0.02,
            "teacher_argmax_changed": [0.01, 0.10],
            "repetitions": 2,
        },
    }
    mix["manifest_sha256"] = semantic_sha256(mix)
    return mix
