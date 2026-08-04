from __future__ import annotations

import math
from collections.abc import Mapping
from pathlib import Path

import torch

from .bundle import load_bundle
from .model import DenseResMlp
from .runtime import configure_fp32_tf32
from .split import RUN_SEED, semantic_sha256
from .warmstart import semantic_state_sha256


RESIDUAL_COMPOSITION_CONTRACT_ID = "rapid-v13-orthogonal-residual-v1"
RESIDUAL_COMPOSITION_PROFILE_ID = "outcome-plus-onestep-residual-v1"
EXPECTED_G0_BUNDLE_SHA256 = (
    "41be5a08402cdf405d767783c6a3d121e88610ecbbfa5d937db8c601f0d0a776"
)
EXPECTED_G0_MODEL_STATE_SHA256 = (
    "585ca3ce7cba634bffc3683cf8a50133ce263d822c8cbb5c1b073bbd9669a569"
)
EXPECTED_OUTCOME_BUNDLE_SHA256 = (
    "a5432019bfae41c11b3376f84aba35624bbd08f5e4161432443278608ee95b31"
)
EXPECTED_OUTCOME_MODEL_STATE_SHA256 = (
    "ec1b0a5ebb9e8e6466a166bdea9d8f662ab7304e68fc22b1225724587620b9f6"
)
EXPECTED_OUTCOME_CHECKPOINT_SHA256 = (
    "0774aed8df7870355bc48da4abd43a0f9cdb59a9d2b919507342ce7980340e5b"
)
EXPECTED_V6_REPORT_SHA256 = (
    "85e9399623a5e25a945951bf075a911645ddd33af37981c8773bb6197dee908f"
)
EXPECTED_V7_REPORT_SHA256 = (
    "5f2d93f7be6993278aae39912514228a2bf963a5f0ce179c29b43f910d904b08"
)
EXPECTED_TEACHER_BUNDLE_SHA256 = (
    "379e5110f1fef15de86e98b5ef74858ff290784328536360b6e23a13798972ec"
)
EXPECTED_TEACHER_MODEL_STATE_SHA256 = (
    "bdaa8a45a2f48e10d91eb103c8b6464c967a4dcb5958922bbb576ec82e6b0a72"
)
EXPECTED_V11_CANDIDATE_LOCK_SHA256 = (
    "41ac46c72d8ec8653750496cce885cd016bcfb0324ea5fadff78c22493dec4e4"
)
EXPECTED_V11_AUDIT_REPORT_SHA256 = (
    "5f5069c95010da94ea514a675dd18c39aae01c2a6355b6c054bf94b4018c8675"
)
EXPECTED_V11_REPORT_SHA256 = (
    "a7104a27ff33858a1df27404d83d842980e6ec0ab563cc09fd41d0d293a1a9e6"
)
EXPECTED_V12_REPORT_SHA256 = (
    "96c9bdecdc44f4600449e70162526cd0929b261d7baa8c6b2aa6106f87ccf602"
)
EXPECTED_CANDIDATE_MODEL_STATE_SHA256 = (
    "6fa87c2c98500f4eb3b585d1aca58e773a2d7ff3f294a5464f67955acae12708"
)
EXPECTED_TRAINING_MIX_SHA256 = (
    "793c7f1cf339050f2d5cc00d8986d8eb27fa332e39d0035444cc6fec5ac912cc"
)
EXPECTED_LOGICAL_CHECKPOINT_SHA256 = (
    "61b8d102488f4f26d63fc39df7463b9e35c88305ad9b096e61cd434637de03ae"
)
EXPECTED_CANDIDATE_MODEL_FILE_SHA256 = (
    "6c8ece8e8e8ce5567ebf4ef046a698ebb2663b4bd1be966c304cb28a436d727e"
)
EXPECTED_CANDIDATE_BUNDLE_SHA256 = (
    "6b5313a04c2422c86fcf0b747b480f4c352f474d86316d33dfae19d3f10a9368"
)
EXPECTED_CANDIDATE_POLICY_ID = "7733546564318405320"
EXPECTED_FROZEN_VALUE_STATE_SHA256 = (
    "29a6d5c2a6c2c64b72e3f217db77f5b95962406903a42214445d0be3f53b2945"
)
SCREEN_EVALUATION_SET = "learner-residual-composition-v1-screen"
SCREEN_ROOT_START = 53_120
SCREEN_ROOT_COUNT = 16
CONFIRMATION_EVALUATION_SET = (
    "learner-residual-composition-v1-confirmation"
)
CONFIRMATION_ROOT_START = 53_248
CONFIRMATION_ROOT_COUNT = 32
MAXIMUM_SECONDS = 65 * 60


class ResidualCompositionError(RuntimeError):
    pass


def compose_state_dict(
    base: Mapping[str, torch.Tensor],
    outcome: Mapping[str, torch.Tensor],
    teacher: Mapping[str, torch.Tensor],
) -> dict[str, torch.Tensor]:
    if tuple(base) != tuple(outcome) or tuple(base) != tuple(teacher):
        raise ResidualCompositionError("residual source model keys differ")
    result = {}
    for key, base_tensor in base.items():
        outcome_tensor = outcome[key]
        teacher_tensor = teacher[key]
        if not all(
            isinstance(value, torch.Tensor)
            for value in (base_tensor, outcome_tensor, teacher_tensor)
        ):
            raise ResidualCompositionError("residual state is not tensor-only")
        if (
            base_tensor.shape != outcome_tensor.shape
            or base_tensor.shape != teacher_tensor.shape
            or base_tensor.dtype != outcome_tensor.dtype
            or base_tensor.dtype != teacher_tensor.dtype
        ):
            raise ResidualCompositionError("residual source tensor identity differs")
        if base_tensor.is_floating_point():
            value = outcome_tensor + (teacher_tensor - base_tensor)
            if not bool(torch.all(torch.isfinite(value)).item()):
                raise ResidualCompositionError("residual composition is non-finite")
            result[key] = value.detach().clone()
        else:
            if not torch.equal(base_tensor, outcome_tensor) or not torch.equal(
                base_tensor, teacher_tensor
            ):
                raise ResidualCompositionError(
                    "residual non-floating source tensor differs"
                )
            result[key] = outcome_tensor.detach().clone()
    return result


def residual_geometry(
    base: Mapping[str, torch.Tensor],
    outcome: Mapping[str, torch.Tensor],
    teacher: Mapping[str, torch.Tensor],
) -> dict[str, object]:
    outcome_values = []
    teacher_values = []
    for key, base_tensor in base.items():
        if base_tensor.is_floating_point():
            outcome_values.append((outcome[key] - base_tensor).float().flatten())
            teacher_values.append((teacher[key] - base_tensor).float().flatten())
    if not outcome_values:
        raise ResidualCompositionError("residual geometry has no floating tensors")
    outcome_delta = torch.cat(outcome_values)
    teacher_delta = torch.cat(teacher_values)
    outcome_norm = torch.linalg.vector_norm(outcome_delta)
    teacher_norm = torch.linalg.vector_norm(teacher_delta)
    dot = torch.dot(outcome_delta, teacher_delta)
    if outcome_norm <= 0 or teacher_norm <= 0:
        raise ResidualCompositionError("residual geometry has a zero direction")
    values = {
        "floating_dimensions": outcome_delta.numel(),
        "outcome_residual_l2": float(outcome_norm),
        "teacher_residual_l2": float(teacher_norm),
        "dot_product": float(dot),
        "cosine": float(dot / (outcome_norm * teacher_norm)),
        "teacher_to_outcome_norm_ratio": float(teacher_norm / outcome_norm),
    }
    if not all(
        isinstance(value, int) or math.isfinite(value) for value in values.values()
    ):
        raise ResidualCompositionError("residual geometry is non-finite")
    return values


def _load_source(
    root: Path,
    *,
    expected_bundle_sha256: str,
    expected_model_state_sha256: str,
) -> tuple[dict[str, object], Mapping[str, torch.Tensor]]:
    root = Path(root).resolve()
    manifest = load_bundle(root)
    if manifest["bundle_sha256"] != expected_bundle_sha256:
        raise ResidualCompositionError("residual source bundle identity differs")
    model_path = root / "policy.ts"
    if not model_path.is_file() or model_path.is_symlink():
        raise ResidualCompositionError("residual source model path differs")
    module = torch.jit.load(str(model_path), map_location="cpu")
    state = module.state_dict()
    if semantic_state_sha256(state) != expected_model_state_sha256:
        raise ResidualCompositionError("residual source model state differs")
    return manifest, state


def construct_residual_candidate(
    *,
    base_bundle: Path,
    outcome_bundle: Path,
    teacher_bundle: Path,
    device: torch.device,
) -> dict[str, object]:
    if device.type != "cuda" or not torch.cuda.is_available():
        raise ResidualCompositionError(
            "formal residual composition requires CUDA"
        )
    torch.use_deterministic_algorithms(True)
    configure_fp32_tf32()
    base_manifest, base = _load_source(
        base_bundle,
        expected_bundle_sha256=EXPECTED_G0_BUNDLE_SHA256,
        expected_model_state_sha256=EXPECTED_G0_MODEL_STATE_SHA256,
    )
    outcome_manifest, outcome = _load_source(
        outcome_bundle,
        expected_bundle_sha256=EXPECTED_OUTCOME_BUNDLE_SHA256,
        expected_model_state_sha256=EXPECTED_OUTCOME_MODEL_STATE_SHA256,
    )
    teacher_manifest, teacher = _load_source(
        teacher_bundle,
        expected_bundle_sha256=EXPECTED_TEACHER_BUNDLE_SHA256,
        expected_model_state_sha256=EXPECTED_TEACHER_MODEL_STATE_SHA256,
    )
    state = compose_state_dict(base, outcome, teacher)
    state_sha256 = semantic_state_sha256(state)
    if state_sha256 != EXPECTED_CANDIDATE_MODEL_STATE_SHA256:
        raise ResidualCompositionError("residual candidate model identity differs")
    value_state = {
        key.removeprefix("value."): value
        for key, value in state.items()
        if key.startswith("value.")
    }
    value_sha256 = semantic_state_sha256(value_state)
    if value_sha256 != EXPECTED_FROZEN_VALUE_STATE_SHA256:
        raise ResidualCompositionError("residual candidate value state differs")
    model = DenseResMlp()
    model.load_state_dict(state, strict=True)
    model.to(device=device, dtype=torch.float32)
    return {
        "model": model,
        "source_bundles": {
            "g0": base_manifest["bundle_sha256"],
            "outcome": outcome_manifest["bundle_sha256"],
            "teacher": teacher_manifest["bundle_sha256"],
        },
        "source_model_states": {
            "g0": semantic_state_sha256(base),
            "outcome": semantic_state_sha256(outcome),
            "teacher": semantic_state_sha256(teacher),
        },
        "formula": "outcome + (teacher - g0)",
        "non_floating": "require-all-equal-copy-outcome",
        "geometry": residual_geometry(base, outcome, teacher),
        "candidate_model_state_sha256": state_sha256,
        "value_state_sha256": value_sha256,
    }


def construction_identity(value: dict[str, object]) -> dict[str, object]:
    return {
        key: value[key]
        for key in (
            "source_bundles",
            "source_model_states",
            "formula",
            "non_floating",
            "geometry",
            "candidate_model_state_sha256",
            "value_state_sha256",
        )
    }


def create_residual_training_mix() -> dict[str, object]:
    mix: dict[str, object] = {
        "contract_id": RESIDUAL_COMPOSITION_CONTRACT_ID,
        "schema_version": 1,
        "run_seed": RUN_SEED,
        "profile_id": RESIDUAL_COMPOSITION_PROFILE_ID,
        "inputs": {
            "g0_bundle_sha256": EXPECTED_G0_BUNDLE_SHA256,
            "g0_model_state_sha256": EXPECTED_G0_MODEL_STATE_SHA256,
            "outcome_bundle_sha256": EXPECTED_OUTCOME_BUNDLE_SHA256,
            "outcome_model_state_sha256": (
                EXPECTED_OUTCOME_MODEL_STATE_SHA256
            ),
            "outcome_checkpoint_sha256": EXPECTED_OUTCOME_CHECKPOINT_SHA256,
            "rapid_v6_report_sha256": EXPECTED_V6_REPORT_SHA256,
            "rapid_v7_report_sha256": EXPECTED_V7_REPORT_SHA256,
            "teacher_bundle_sha256": EXPECTED_TEACHER_BUNDLE_SHA256,
            "teacher_model_state_sha256": (
                EXPECTED_TEACHER_MODEL_STATE_SHA256
            ),
            "rapid_v11_candidate_lock_sha256": (
                EXPECTED_V11_CANDIDATE_LOCK_SHA256
            ),
            "rapid_v11_audit_report_sha256": (
                EXPECTED_V11_AUDIT_REPORT_SHA256
            ),
            "rapid_v11_report_sha256": EXPECTED_V11_REPORT_SHA256,
            "rapid_v12_report_sha256": EXPECTED_V12_REPORT_SHA256,
        },
        "configuration": {
            "formula": "outcome + (teacher - g0)",
            "floating_tensors": "float32-elementwise",
            "non_floating_tensors": "require-all-equal-copy-outcome",
            "optimizer": None,
            "updates": 0,
            "value_head": "frozen_zero",
            "device": "cuda",
            "dtype": "float32",
        },
        "candidate": {
            "expected_model_state_sha256": (
                EXPECTED_CANDIDATE_MODEL_STATE_SHA256
            ),
            "expected_value_state_sha256": (
                EXPECTED_FROZEN_VALUE_STATE_SHA256
            ),
        },
        "root_domains": {
            SCREEN_EVALUATION_SET: [
                SCREEN_ROOT_START,
                SCREEN_ROOT_START + SCREEN_ROOT_COUNT,
            ],
            CONFIRMATION_EVALUATION_SET: [
                CONFIRMATION_ROOT_START,
                CONFIRMATION_ROOT_START + CONFIRMATION_ROOT_COUNT,
            ],
        },
    }
    mix["manifest_sha256"] = semantic_sha256(mix)
    if mix["manifest_sha256"] != EXPECTED_TRAINING_MIX_SHA256:
        raise ResidualCompositionError("residual training mix identity differs")
    return mix


def create_residual_logical_checkpoint(
    training_mix_sha256: str,
) -> dict[str, object]:
    if (
        len(training_mix_sha256) != 64
        or any(
            character not in "0123456789abcdef"
            for character in training_mix_sha256
        )
    ):
        raise ResidualCompositionError("residual training mix identity is invalid")
    checkpoint: dict[str, object] = {
        "contract_id": "rapid-v13-orthogonal-residual-checkpoint-v1",
        "schema_version": 1,
        "training_mix_sha256": training_mix_sha256,
        "formula": "outcome + (teacher - g0)",
        "model_state_sha256": EXPECTED_CANDIDATE_MODEL_STATE_SHA256,
        "value_state_sha256": EXPECTED_FROZEN_VALUE_STATE_SHA256,
        "optimizer": None,
        "resumable": False,
    }
    checkpoint["checkpoint_sha256"] = semantic_sha256(checkpoint)
    if checkpoint["checkpoint_sha256"] != EXPECTED_LOGICAL_CHECKPOINT_SHA256:
        raise ResidualCompositionError(
            "residual logical checkpoint identity differs"
        )
    return checkpoint
