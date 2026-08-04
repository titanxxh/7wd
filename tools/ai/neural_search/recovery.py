from __future__ import annotations

import math
import os
import time
from dataclasses import asdict, dataclass
from pathlib import Path

import torch
from torch import Tensor
from torch.nn import functional as F

from .bundle import create_manifest, load_bundle, write_manifest
from .demonstrations import MappedDemonstrationCorpus
from .generation import initial_progress
from .learner import (
    LearnerConfig,
    LearnerProgress,
    build_learner_optimizer,
)
from .model import DenseResMlp, expert_policy_loss, export_torchscript
from .rapid import ScoreDelta, paired_score_delta
from .runtime import configure_fp32_tf32, runtime_snapshot
from .sampling import learner_batch_composition
from .selfplay import MappedSelfPlayWindow
from .split import RUN_SEED, semantic_sha256
from .warmstart import semantic_state_sha256


RECOVERY_CONTRACT_ID = "rapid-v5-outcome-kl-recovery-v1"
RECOVERY_REPORT_CONTRACT_ID = "rapid-v5-outcome-kl-recovery-report-v1"
RECOVERY_RETRY_CONTRACT_ID = "rapid-v5-outcome-kl-recovery-v2"
RECOVERY_RETRY_REPORT_CONTRACT_ID = "rapid-v5-outcome-kl-recovery-report-v2"
SCREEN_EVALUATION_SET = "learner-recovery-v1-screen"
CONFIRMATION_EVALUATION_SET = "learner-recovery-v1-confirmation"
SCREEN_ROOT_START = 50_928
SCREEN_ROOT_COUNT = 16
CONFIRMATION_ROOT_START = 51_056
CONFIRMATION_ROOT_COUNT = 32
RETRY_SCREEN_EVALUATION_SET = "learner-recovery-v2-screen"
RETRY_CONFIRMATION_EVALUATION_SET = "learner-recovery-v2-confirmation"
RETRY_SCREEN_ROOT_START = 51_200
RETRY_SCREEN_ROOT_COUNT = 16
RETRY_CONFIRMATION_ROOT_START = 51_328
RETRY_CONFIRMATION_ROOT_COUNT = 32
MAXIMUM_SECONDS = 65 * 60
EXPECTED_V4_REPORT_SHA256 = (
    "1527991af37aaf62346cb527b76872a57f2f2997a3c0de9f63520aec5d706c7f"
)
EXPECTED_V4_RUN_MANIFEST_SHA256 = (
    "494a77ef8fd233fb57be241981d8ee13666e1af24102adc0b8c7e60a1aa49ce0"
)
EXPECTED_WARM_START_MANIFEST_SHA256 = (
    "7bbe64e005394874490e705734b996a6a2ad862d98a2d0fc0395b8a58393389f"
)
EXPECTED_WARM_START_CHECKPOINT_SHA256 = (
    "9052e1a05c639bd5ee9e2ede97ca5b18cdc13ccde2b35f181cbd3a54b3e74286"
)
EXPECTED_G0_BUNDLE_SHA256 = (
    "41be5a08402cdf405d767783c6a3d121e88610ecbbfa5d937db8c601f0d0a776"
)
EXPECTED_G1_SELF_PLAY_SHA256 = (
    "a6320892c03e11c6e0b53fbb3f0cd5b2d5ee9cb098c66c1a0b1f8827c4e540cb"
)
EXPECTED_CORPUS_SHA256 = (
    "d60bb46b0674ad125bb521558ed80093677e89bfc441e116fa32009306bdaed1"
)
EXPECTED_SPLIT_SHA256 = (
    "6018139d9dbd2dca9359db5f2f34f439563b6439ec955da9d1a66c6d271daeda"
)
EXPECTED_V1_INVALID_REPORT_SHA256 = (
    "23305c1442f1db0a3484908f9c052eddf3cbcab316e8a7bd8d79ece26e7f7e91"
)
EXPECTED_V1_RUN_MANIFEST_SHA256 = (
    "fc59c744522feaefcb8e450fe14e2aae6e5bc9a275ed93c57da8caa5f900cf50"
)
EXPECTED_V1_SCREEN_ARMED_SHA256 = (
    "a3ac662a0c98f00d76321de398da481bcce21e9dd5d28c4d75577481f6ee9b5e"
)
EXPECTED_FROZEN_VALUE_STATE_SHA256 = (
    "29a6d5c2a6c2c64b72e3f217db77f5b95962406903a42214445d0be3f53b2945"
)
EXPECTED_V1_PROFILE_REPORT_SHA256 = {
    "winner-kl1": "189c291233236e7e3e15cc402c7a357292e3a398c08d1102940bfc3265014e83",
    "signed-kl1": "cd5a059f0fff8b4559f6e8bad4beeef7b0df977344fc4b451c1db7205504943d",
    "signed-kl2": "5819a7dbc1f91440f85db349aa93ef12f0d0948b64d1ac724d78c1c39ecbdada",
}
EXPECTED_V1_PROFILE_BUNDLE_SHA256 = {
    "winner-kl1": "a1ba0880341c5255964daa9f0ba94f768d2baeeb131e5831b98439b4a8278c6f",
    "signed-kl1": "d7c0e1a1cf43a35f613e7ac2869be9e11a7bd47fd4349420e4c7f9a22dc93d7e",
    "signed-kl2": "04bb3dae423e30fa9f199a006d4c2970508d03867b924115ab17b63c4b283084",
}


class RecoveryError(RuntimeError):
    pass


@dataclass(frozen=True)
class RecoveryProfile:
    profile_id: str
    outcome_mode: str
    kl_weight: float

    def validate(self) -> None:
        expected = {profile.profile_id: profile for profile in PROFILES}
        if expected.get(self.profile_id) != self:
            raise RecoveryError("learner recovery profile differs from the frozen contract")


PROFILES = (
    RecoveryProfile("winner-kl1", "winner_only", 1.0),
    RecoveryProfile("signed-kl1", "signed_return", 1.0),
    RecoveryProfile("signed-kl2", "signed_return", 2.0),
)
PROFILE_BY_ID = {profile.profile_id: profile for profile in PROFILES}
TIE_BREAK_PRIORITY = ("signed-kl2", "winner-kl1", "signed-kl1")


@dataclass(frozen=True)
class RecoveryMetric:
    total_loss: float
    demonstration_policy_loss: float
    outcome_policy_loss: float
    reference_kl: float
    gradient_norm: float


@dataclass(frozen=True)
class RecoveryVerdict:
    verdict: str
    direct_gate: bool
    one_step_gate: bool
    one_step_delta: ScoreDelta
    reason: str


def _visit_cross_entropy(
    logits: Tensor, legal_mask: Tensor, visit_distribution: Tensor
) -> Tensor:
    if logits.shape != legal_mask.shape or logits.shape != visit_distribution.shape:
        raise RecoveryError("learner recovery policy tensors have incompatible shapes")
    if not bool(torch.all(visit_distribution[~legal_mask] == 0).item()):
        raise RecoveryError("learner recovery visits include an illegal action")
    mass = visit_distribution.sum(dim=1)
    if not bool(torch.allclose(mass, torch.ones_like(mass), atol=1e-6, rtol=0)):
        raise RecoveryError("learner recovery visit distributions do not sum to one")
    return -(visit_distribution * F.log_softmax(logits, dim=1)).sum(dim=1)


def outcome_kl_step(
    model: DenseResMlp,
    reference_model,
    optimizer: torch.optim.AdamW,
    demonstration_information: Tensor,
    demonstration_legal_mask: Tensor,
    expert_action: Tensor,
    self_play_information: Tensor,
    self_play_legal_mask: Tensor,
    visit_distribution: Tensor,
    terminal_return: Tensor,
    *,
    profile: RecoveryProfile,
) -> RecoveryMetric:
    profile.validate()
    config = LearnerConfig()
    config.validate()
    demonstration_count = demonstration_information.shape[0]
    self_play_count = self_play_information.shape[0]
    if demonstration_count < 1 or self_play_count != demonstration_count * 3:
        raise RecoveryError("learner recovery batch does not have the frozen 25/75 mix")
    if (
        terminal_return.ndim != 1
        or terminal_return.shape[0] != self_play_count
        or not bool(torch.all(torch.isfinite(terminal_return)).item())
        or not bool(
            torch.all(
                (terminal_return == -1)
                | (terminal_return == 0)
                | (terminal_return == 1)
            ).item()
        )
    ):
        raise RecoveryError("learner recovery terminal returns are invalid")

    model.train()
    reference_model.eval()
    optimizer.zero_grad(set_to_none=True)
    information = torch.cat((demonstration_information, self_play_information), dim=0)
    legal_mask = torch.cat((demonstration_legal_mask, self_play_legal_mask), dim=0)
    logits, actor_value = model(information, legal_mask)
    if not bool(torch.all(actor_value == 0).item()):
        raise RecoveryError("learner recovery candidate value output is not frozen at zero")
    demonstration_policy = expert_policy_loss(
        logits[:demonstration_count], demonstration_legal_mask, expert_action
    )
    self_play_logits = logits[demonstration_count:]
    cross_entropy = _visit_cross_entropy(
        self_play_logits, self_play_legal_mask, visit_distribution
    )
    with torch.no_grad():
        reference_logits, reference_value = reference_model(
            self_play_information, self_play_legal_mask
        )
        if not bool(torch.all(reference_value == 0).item()):
            raise RecoveryError("learner recovery reference value output is not zero")
        reference_log_probability = F.log_softmax(reference_logits, dim=1)
        reference_probability = reference_log_probability.exp()
    candidate_log_probability = F.log_softmax(self_play_logits, dim=1)
    reference_kl = (
        reference_probability
        * (reference_log_probability - candidate_log_probability)
    ).sum(dim=1).mean()

    if profile.outcome_mode == "winner_only":
        winners = terminal_return == 1
        if not bool(torch.any(winners).item()):
            raise RecoveryError("learner recovery batch has no winning decisions")
        outcome_policy = cross_entropy[winners].mean()
    elif profile.outcome_mode == "signed_return":
        outcome_policy = (terminal_return * cross_entropy).mean()
    else:  # pragma: no cover - validate() makes this unreachable
        raise RecoveryError("learner recovery outcome mode is unknown")
    total = 0.25 * demonstration_policy + 0.75 * outcome_policy + profile.kl_weight * reference_kl
    total.backward()
    if any(parameter.grad is not None for parameter in model.value.parameters()):
        raise RecoveryError("learner recovery gradient reached the frozen value head")
    gradient_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), config.gradient_clip)
    if not all(
        bool(torch.isfinite(value).item())
        for value in (total, demonstration_policy, outcome_policy, reference_kl, gradient_norm)
    ):
        raise RecoveryError("learner recovery produced a non-finite metric")
    optimizer.step()
    return RecoveryMetric(
        total_loss=float(total.detach().cpu()),
        demonstration_policy_loss=float(demonstration_policy.detach().cpu()),
        outcome_policy_loss=float(outcome_policy.detach().cpu()),
        reference_kl=float(reference_kl.detach().cpu()),
        gradient_norm=float(gradient_norm.detach().cpu()),
    )


def create_training_mix(
    *,
    profile: RecoveryProfile,
    v4_run_manifest_sha256: str,
    warm_start_checkpoint_sha256: str,
    demonstration_corpus_sha256: str,
    split_manifest_sha256: str,
    self_play_manifest_sha256: str,
) -> dict[str, object]:
    profile.validate()
    digests = (
        v4_run_manifest_sha256,
        warm_start_checkpoint_sha256,
        demonstration_corpus_sha256,
        split_manifest_sha256,
        self_play_manifest_sha256,
    )
    if any(
        len(digest) != 64
        or any(character not in "0123456789abcdef" for character in digest)
        for digest in digests
    ):
        raise RecoveryError("learner recovery training mix contains an invalid SHA256")
    manifest: dict[str, object] = {
        "contract_id": RECOVERY_CONTRACT_ID,
        "schema_version": 1,
        "run_seed": RUN_SEED,
        "profile": asdict(profile),
        "v4_run_manifest_sha256": v4_run_manifest_sha256,
        "warm_start_checkpoint_sha256": warm_start_checkpoint_sha256,
        "demonstration_corpus_sha256": demonstration_corpus_sha256,
        "split_manifest_sha256": split_manifest_sha256,
        "self_play_manifest_sha256": self_play_manifest_sha256,
        "configuration": asdict(LearnerConfig()),
        "batch_composition": {"demonstration": 512, "self_play": 1536},
        "objective": {
            "demonstration_weight": 0.25,
            "outcome_weight": 0.75,
            "outcome_mode": profile.outcome_mode,
            "reference_kl": "KL(pi_g0||pi_candidate)_legal_actions_only",
            "reference_kl_weight": profile.kl_weight,
            "value_loss": "absent",
            "value_head": "frozen_zero",
        },
    }
    manifest["manifest_sha256"] = semantic_sha256(manifest)
    return manifest


def train_profile(
    *,
    profile: RecoveryProfile,
    model: DenseResMlp,
    reference_model,
    optimizer: torch.optim.AdamW,
    corpus: MappedDemonstrationCorpus,
    self_play: MappedSelfPlayWindow,
    device: torch.device,
) -> dict[str, object]:
    profile.validate()
    if tuple(sorted(self_play.generations)) != (1,):
        raise RecoveryError("learner recovery requires only generation-1 self-play")
    if device.type != "cuda" or not torch.cuda.is_available():
        raise RecoveryError("formal learner recovery requires CUDA")
    torch.use_deterministic_algorithms(True)
    configure_fp32_tf32()
    model.to(device)
    reference_model.to(device).eval()
    for parameter in reference_model.parameters():
        parameter.requires_grad_(False)
    value_state_before = semantic_state_sha256(model.value.state_dict())
    progress = initial_progress(1)
    demonstration_sampler = corpus.sampler()
    demonstration_count, self_play_count = learner_batch_composition(
        LearnerConfig().batch_size
    )
    metrics: list[dict[str, object]] = []
    started = time.monotonic()
    while progress.update_in_generation < LearnerConfig().steps_per_generation:
        demonstration_references = demonstration_sampler.sample_batch(
            progress.demonstration_counter, demonstration_count
        )
        self_play_references = self_play.sampler.sample_batch(
            progress.self_play_counter, self_play_count
        )
        demonstration = corpus.batch(demonstration_references)
        search = self_play.batch(self_play_references)
        metric = outcome_kl_step(
            model,
            reference_model,
            optimizer,
            torch.from_numpy(demonstration.information_state).to(device),
            torch.from_numpy(demonstration.legal_mask).to(device),
            torch.from_numpy(demonstration.expert_action).to(device),
            torch.from_numpy(search[0]).to(device),
            torch.from_numpy(search[1]).to(device),
            torch.from_numpy(search[2]).to(device),
            torch.from_numpy(search[3]).to(device),
            profile=profile,
        )
        progress = LearnerProgress(
            generation=1,
            update_in_generation=progress.update_in_generation + 1,
            total_updates=progress.total_updates + 1,
            demonstration_counter=progress.demonstration_counter + demonstration_count,
            self_play_counter=progress.self_play_counter + self_play_count,
        )
        progress.validate()
        metrics.append({"update": progress.update_in_generation, **asdict(metric)})
    value_state_after = semantic_state_sha256(model.value.state_dict())
    if value_state_after != value_state_before:
        raise RecoveryError("learner recovery changed the frozen value head")
    elapsed = time.monotonic() - started
    return {
        "model": model,
        "optimizer": optimizer,
        "progress": progress,
        "metrics": metrics,
        "model_state_sha256": semantic_state_sha256(model.state_dict()),
        "optimizer_state_sha256": semantic_state_sha256(optimizer.state_dict()),
        "value_state_before_sha256": value_state_before,
        "value_state_after_sha256": value_state_after,
        "runtime": {
            "elapsed_seconds": elapsed,
            "updates_completed": len(metrics),
            "samples": len(metrics) * LearnerConfig().batch_size,
            "samples_per_second": len(metrics) * LearnerConfig().batch_size / elapsed,
            "snapshot": runtime_snapshot(),
        },
    }


def publish_recovery_bundle(
    *,
    output: Path,
    model: DenseResMlp,
    checkpoint_sha256: str,
    training_mix_sha256: str,
) -> dict[str, object]:
    output = Path(output).resolve()
    building = output.with_name(f"{output.name}.building-{os.getpid()}")
    if output.exists() or building.exists():
        raise RecoveryError("learner recovery bundle output already exists")
    building.mkdir(parents=True, mode=0o700)
    export_torchscript(model, building / "policy.ts")
    manifest = create_manifest(
        building / "policy.ts",
        generation=1,
        run_seed=RUN_SEED,
        checkpoint_sha256=checkpoint_sha256,
        training_mix_sha256=training_mix_sha256,
    )
    write_manifest(building, manifest)
    output.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
    os.rename(building, output)
    return load_bundle(output)


def _summary(report: dict[str, object]) -> tuple[float, float, float]:
    try:
        summary = report["summary"]
        overall = float(summary["paired_mean_score"])
        seat_zero = float(summary["by_seat"]["0"]["mean_score"])
        seat_one = float(summary["by_seat"]["1"]["mean_score"])
    except (KeyError, TypeError, ValueError) as error:
        raise RecoveryError("learner recovery report summary is invalid") from error
    if not all(math.isfinite(value) and 0 <= value <= 1 for value in (overall, seat_zero, seat_one)):
        raise RecoveryError("learner recovery report score is invalid")
    return overall, seat_zero, seat_one


def select_screen_profile(reports: dict[str, dict[str, object]]) -> str | None:
    if tuple(reports) != tuple(profile.profile_id for profile in PROFILES):
        raise RecoveryError("learner recovery screen reports are incomplete or reordered")
    priority = {
        profile_id: len(TIE_BREAK_PRIORITY) - index
        for index, profile_id in enumerate(TIE_BREAK_PRIORITY)
    }
    eligible: list[tuple[tuple[float, float, float, int], str]] = []
    for profile in PROFILES:
        overall, seat_zero, seat_one = _summary(reports[profile.profile_id])
        if overall >= 0.50 and seat_zero >= 0.4375 and seat_one >= 0.4375:
            eligible.append(
                (
                    (
                        overall,
                        min(seat_zero, seat_one),
                        seat_zero + seat_one,
                        priority[profile.profile_id],
                    ),
                    profile.profile_id,
                )
            )
    return max(eligible)[1] if eligible else None


def final_verdict(
    *,
    direct: dict[str, object],
    g0_vs_one_step: dict[str, object],
    selected_vs_one_step: dict[str, object],
) -> RecoveryVerdict:
    overall, seat_zero, seat_one = _summary(direct)
    direct_gate = overall >= 0.515625 and seat_zero >= 0.46875 and seat_one >= 0.46875
    try:
        delta = paired_score_delta(selected_vs_one_step, g0_vs_one_step)
    except (KeyError, TypeError, ValueError) as error:
        raise RecoveryError("learner recovery OneStep reports cannot be paired") from error
    one_step_gate = delta.overall >= 0 and all(value >= -0.03125 for value in delta.by_seat)
    passed = direct_gate and one_step_gate
    return RecoveryVerdict(
        verdict="GO" if passed else "NO-GO",
        direct_gate=direct_gate,
        one_step_gate=one_step_gate,
        one_step_delta=delta,
        reason=(
            "selected outcome/KL profile passed both confirmation gates"
            if passed
            else "valid outcome/KL recovery failed at least one confirmation gate"
        ),
    )
