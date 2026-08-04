from __future__ import annotations

import math
import os
import time
from dataclasses import asdict, dataclass
from pathlib import Path

import torch
from torch import Tensor

from .bundle import create_manifest, load_bundle, write_manifest
from .demonstrations import MappedDemonstrationCorpus
from .generation import initial_progress
from .learner import (
    LearnerConfig,
    LearnerMetric,
    LearnerProgress,
    build_learner_optimizer,
)
from .model import DenseResMlp, expert_policy_loss, export_torchscript, self_play_losses
from .rapid import ScoreDelta, paired_score_delta
from .runtime import configure_fp32_tf32, runtime_snapshot
from .sampling import learner_batch_composition
from .selfplay import MappedSelfPlayWindow
from .split import RUN_SEED, semantic_sha256
from .warmstart import semantic_state_sha256


ABLATION_CONTRACT_ID = "rapid-v3-learner-ablation-v2"
ABLATION_REPORT_CONTRACT_ID = "rapid-v3-learner-ablation-report-v2"
SCREEN_EVALUATION_SET = "learner-ablation-v2-screen"
CONFIRMATION_EVALUATION_SET = "learner-ablation-v2-confirmation"
SCREEN_ROOT_START = 50_512
SCREEN_ROOT_COUNT = 16
CONFIRMATION_ROOT_START = 50_640
CONFIRMATION_ROOT_COUNT = 32
MAXIMUM_SECONDS = 65 * 60
EXPECTED_PARENT_REPORT_SHA256 = (
    "6e4c23ae6b8001358069e5feabffc563ebbabb06718359aec654c2301927e757"
)
EXPECTED_PARENT_RUN_MANIFEST_SHA256 = (
    "22d1c40224f0ba8fbeba50e31c391ba776ab9662a34fd4c996b93158fa5972ee"
)
EXPECTED_WARM_START_MANIFEST_SHA256 = (
    "7bbe64e005394874490e705734b996a6a2ad862d98a2d0fc0395b8a58393389f"
)
EXPECTED_G0_BUNDLE_SHA256 = (
    "41be5a08402cdf405d767783c6a3d121e88610ecbbfa5d937db8c601f0d0a776"
)
EXPECTED_G1_BUNDLE_SHA256 = (
    "d0f721e015987b391f15ada23ad92e680e94ce073c5c07b81c26ca84d2156426"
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
    "2bc9f82769824ca8526e606c1c0b0ba01118597319cd60dd2c74bb1a4f1639ad"
)


class AblationError(RuntimeError):
    pass


@dataclass(frozen=True)
class AblationProfile:
    profile_id: str
    demonstration_weight: float
    self_play_weight: float
    value_weight: float

    def validate(self) -> None:
        expected = {profile.profile_id: profile for profile in PROFILES}
        if expected.get(self.profile_id) != self:
            raise AblationError("learner ablation profile differs from the frozen contract")


PROFILES = (
    AblationProfile("current", 0.25, 0.75, 1.0),
    AblationProfile("no-value", 0.25, 0.75, 0.0),
    AblationProfile("demo-heavy", 0.75, 0.25, 1.0),
    AblationProfile("demo-heavy-no-value", 0.75, 0.25, 0.0),
)
PROFILE_BY_ID = {profile.profile_id: profile for profile in PROFILES}
TIE_BREAK_PRIORITY = (
    "demo-heavy-no-value",
    "no-value",
    "demo-heavy",
)


@dataclass(frozen=True)
class AblationVerdict:
    verdict: str
    direct_gate: bool
    one_step_gate: bool
    one_step_delta: ScoreDelta
    reason: str


def _profile(profile_id: str) -> AblationProfile:
    try:
        return PROFILE_BY_ID[profile_id]
    except KeyError as error:
        raise AblationError(f"unknown learner ablation profile: {profile_id}") from error


def learner_ablation_step(
    model: DenseResMlp,
    optimizer: torch.optim.AdamW,
    demonstration_information: Tensor,
    demonstration_legal_mask: Tensor,
    expert_action: Tensor,
    self_play_information: Tensor,
    self_play_legal_mask: Tensor,
    visit_distribution: Tensor,
    terminal_return: Tensor,
    *,
    profile: AblationProfile,
) -> LearnerMetric:
    profile.validate()
    config = LearnerConfig()
    config.validate()
    demonstration_count = demonstration_information.shape[0]
    self_play_count = self_play_information.shape[0]
    if demonstration_count < 1 or self_play_count != demonstration_count * 3:
        raise AblationError("learner ablation batch does not have the frozen 25/75 mix")
    model.train()
    optimizer.zero_grad(set_to_none=True)
    information = torch.cat(
        (demonstration_information, self_play_information), dim=0
    )
    legal_mask = torch.cat(
        (demonstration_legal_mask, self_play_legal_mask), dim=0
    )
    logits, actor_value = model(information, legal_mask)
    demonstration_policy = expert_policy_loss(
        logits[:demonstration_count], demonstration_legal_mask, expert_action
    )
    self_play = self_play_losses(
        logits[demonstration_count:],
        self_play_legal_mask,
        actor_value[demonstration_count:],
        visit_distribution,
        terminal_return,
    )
    total = (
        profile.demonstration_weight * demonstration_policy
        + profile.self_play_weight * self_play.policy
        + profile.value_weight * self_play.value
    )
    total.backward()
    gradient_norm = torch.nn.utils.clip_grad_norm_(
        model.parameters(), config.gradient_clip
    )
    if not bool(torch.isfinite(total).item()) or not bool(
        torch.isfinite(gradient_norm).item()
    ):
        raise AblationError("learner ablation produced a non-finite loss or gradient")
    optimizer.step()
    return LearnerMetric(
        total_loss=float(total.detach().cpu()),
        demonstration_policy_loss=float(demonstration_policy.detach().cpu()),
        self_play_policy_loss=float(self_play.policy.detach().cpu()),
        value_loss=float(self_play.value.detach().cpu()),
        gradient_norm=float(gradient_norm.detach().cpu()),
    )


def create_training_mix(
    *,
    profile: AblationProfile,
    parent_run_manifest_sha256: str,
    demonstration_corpus_sha256: str,
    split_manifest_sha256: str,
    self_play_manifest_sha256: str,
) -> dict[str, object]:
    profile.validate()
    digests = (
        parent_run_manifest_sha256,
        demonstration_corpus_sha256,
        split_manifest_sha256,
        self_play_manifest_sha256,
    )
    if any(
        len(digest) != 64
        or any(character not in "0123456789abcdef" for character in digest)
        for digest in digests
    ):
        raise AblationError("learner ablation training mix contains an invalid SHA256")
    manifest: dict[str, object] = {
        "contract_id": ABLATION_CONTRACT_ID,
        "schema_version": 1,
        "run_seed": RUN_SEED,
        "profile": asdict(profile),
        "parent_run_manifest_sha256": parent_run_manifest_sha256,
        "demonstration_corpus_sha256": demonstration_corpus_sha256,
        "split_manifest_sha256": split_manifest_sha256,
        "self_play_manifest_sha256": self_play_manifest_sha256,
        "configuration": asdict(LearnerConfig()),
        "batch_composition": {
            "demonstration": 512,
            "self_play": 1536,
        },
    }
    manifest["manifest_sha256"] = semantic_sha256(manifest)
    return manifest


def train_profile(
    *,
    profile: AblationProfile,
    model: DenseResMlp,
    optimizer: torch.optim.AdamW,
    corpus: MappedDemonstrationCorpus,
    self_play: MappedSelfPlayWindow,
    device: torch.device,
) -> dict[str, object]:
    profile.validate()
    if tuple(sorted(self_play.generations)) != (1,):
        raise AblationError("learner ablation requires only generation-1 self-play")
    if device.type != "cuda" or not torch.cuda.is_available():
        raise AblationError("formal learner ablation requires CUDA")
    torch.use_deterministic_algorithms(True)
    configure_fp32_tf32()
    model.to(device)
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
        metric = learner_ablation_step(
            model,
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
            demonstration_counter=progress.demonstration_counter
            + demonstration_count,
            self_play_counter=progress.self_play_counter + self_play_count,
        )
        progress.validate()
        metrics.append({"update": progress.update_in_generation, **asdict(metric)})
    elapsed = time.monotonic() - started
    return {
        "model": model,
        "optimizer": optimizer,
        "progress": progress,
        "metrics": metrics,
        "model_state_sha256": semantic_state_sha256(model.state_dict()),
        "optimizer_state_sha256": semantic_state_sha256(optimizer.state_dict()),
        "runtime": {
            "elapsed_seconds": elapsed,
            "updates_completed": len(metrics),
            "samples": len(metrics) * LearnerConfig().batch_size,
            "samples_per_second": (
                len(metrics) * LearnerConfig().batch_size / elapsed
            ),
            "snapshot": runtime_snapshot(),
        },
    }


def publish_ablation_bundle(
    *,
    output: Path,
    model: DenseResMlp,
    checkpoint_sha256: str,
    training_mix_sha256: str,
) -> dict[str, object]:
    output = Path(output).resolve()
    building = output.with_name(f"{output.name}.building-{os.getpid()}")
    if output.exists() or building.exists():
        raise AblationError("learner ablation bundle output already exists")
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
        raise AblationError("learner ablation report summary is invalid") from error
    if not all(math.isfinite(value) and 0 <= value <= 1 for value in (overall, seat_zero, seat_one)):
        raise AblationError("learner ablation report score is invalid")
    return overall, seat_zero, seat_one


def select_screen_profile(reports: dict[str, dict[str, object]]) -> str | None:
    if tuple(reports) != tuple(profile.profile_id for profile in PROFILES):
        raise AblationError("learner ablation screen reports are incomplete or reordered")
    current_score, _, _ = _summary(reports["current"])
    priority = {
        profile_id: len(TIE_BREAK_PRIORITY) - index
        for index, profile_id in enumerate(TIE_BREAK_PRIORITY)
    }
    eligible: list[tuple[tuple[float, float, float, int], str]] = []
    for profile_id in TIE_BREAK_PRIORITY:
        overall, seat_zero, seat_one = _summary(reports[profile_id])
        if (
            overall > current_score
            and overall >= 0.50
            and seat_zero >= 0.4375
            and seat_one >= 0.4375
        ):
            eligible.append(
                (
                    (
                        overall,
                        min(seat_zero, seat_one),
                        seat_zero + seat_one,
                        priority[profile_id],
                    ),
                    profile_id,
                )
            )
    return max(eligible)[1] if eligible else None


def final_verdict(
    *,
    direct: dict[str, object],
    g0_vs_one_step: dict[str, object],
    selected_vs_one_step: dict[str, object],
) -> AblationVerdict:
    overall, seat_zero, seat_one = _summary(direct)
    direct_gate = (
        overall >= 0.515625
        and seat_zero >= 0.46875
        and seat_one >= 0.46875
    )
    try:
        delta = paired_score_delta(selected_vs_one_step, g0_vs_one_step)
    except (KeyError, TypeError, ValueError) as error:
        raise AblationError("learner ablation OneStep reports cannot be paired") from error
    one_step_gate = delta.overall >= 0 and all(
        value >= -0.03125 for value in delta.by_seat
    )
    passed = direct_gate and one_step_gate
    return AblationVerdict(
        verdict="GO" if passed else "NO-GO",
        direct_gate=direct_gate,
        one_step_gate=one_step_gate,
        one_step_delta=delta,
        reason=(
            "selected learner recipe passed both pre-registered confirmation gates"
            if passed
            else "valid learner ablation failed at least one confirmation gate"
        ),
    )
