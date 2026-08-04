from __future__ import annotations

import time
from dataclasses import asdict

import torch

from .demonstrations import MappedDemonstrationCorpus
from .learner import LearnerConfig
from .recovery import PROFILE_BY_ID, outcome_kl_step
from .runtime import configure_fp32_tf32, runtime_snapshot
from .sampling import SelfPlayReference, SelfPlayWindowSampler
from .selfplay import MappedSelfPlayWindow
from .split import RUN_SEED, semantic_sha256
from .warmstart import semantic_state_sha256


MULTIGENERATION_CONTRACT_ID = "rapid-v6-multigeneration-outcome-kl-v1"
MULTIGENERATION_REPORT_CONTRACT_ID = (
    "rapid-v6-multigeneration-outcome-kl-report-v1"
)
MULTIGENERATION_RETRY_CONTRACT_ID = "rapid-v6-multigeneration-outcome-kl-v2"
MULTIGENERATION_RETRY_REPORT_CONTRACT_ID = (
    "rapid-v6-multigeneration-outcome-kl-report-v2"
)
MULTIGENERATION_EVALUATION_SET = "learner-multigeneration-v1-confirmation"
MULTIGENERATION_ROOT_START = 51_456
MULTIGENERATION_ROOT_COUNT = 32
MULTIGENERATION_RETRY_EVALUATION_SET = (
    "learner-multigeneration-v2-confirmation"
)
MULTIGENERATION_RETRY_ROOT_START = 51_584
MULTIGENERATION_RETRY_ROOT_COUNT = 32
MULTIGENERATION_PROFILE_ID = "balanced-g1-g4-signed-kl2"
BALANCED_STREAM = "multi-generation-balanced-v1"
GENERATIONS = (1, 2, 3, 4)
UPDATES = 256
DEMONSTRATION_ROWS_PER_UPDATE = 512
SELF_PLAY_ROWS_PER_GENERATION_PER_UPDATE = 384
EXPECTED_V5_REPORT_SHA256 = (
    "f25c75040c79ad25418598df83a07622b9a9db45226160ab7b0eba2dcf56aa3d"
)
EXPECTED_V5_RUN_MANIFEST_SHA256 = (
    "47729bc0e3e69e27b61038b882a4295d3af270df814a88cb73b9fddd94596697"
)
EXPECTED_V1_INVALID_REPORT_SHA256 = (
    "f01fad06470dba2c102bf00adad08354d1411f7373fff67bcc24c3d44091ff6b"
)
EXPECTED_V1_RUN_MANIFEST_SHA256 = (
    "59824feb31ac1913036ca1e32b82b039fe96f00b19508ea14f536f237fa91777"
)
EXPECTED_V1_TRAINING_REPORT_SHA256 = (
    "f181b16137b7c3069dce3befe0916866cca34ed8ecb0d087c2a5b6b5b3b48c5e"
)
EXPECTED_V1_BUNDLE_SHA256 = (
    "a5432019bfae41c11b3376f84aba35624bbd08f5e4161432443278608ee95b31"
)
EXPECTED_V1_CONFIRMATION_ARMED_SHA256 = (
    "5bcb733135e802053fc5e9731a521152ce255baba1b70ba331960db00b01997a"
)
EXPECTED_SELF_PLAY_SHA256 = {
    1: "a6320892c03e11c6e0b53fbb3f0cd5b2d5ee9cb098c66c1a0b1f8827c4e540cb",
    2: "60f3472843f0e18f07cc5705b1477560b9e74ad3ba12afd2ff8d81e030ab8694",
    3: "fb7f0bc7b90a125286973962b6f271af07d92e5c11dbeb85e7fcf5266c18e24e",
    4: "e9eb08c8c2f963ffc24df230f668f5137d62446399fb7e72950812cd82c2740e",
}
EXPECTED_SELF_PLAY_ROWS = {1: 32035, 2: 31140, 3: 31461, 4: 31497}


class MultigenerationError(RuntimeError):
    pass


def balanced_generation_samplers(
    self_play: MappedSelfPlayWindow,
) -> dict[int, SelfPlayWindowSampler]:
    if tuple(sorted(self_play.generations)) != GENERATIONS:
        raise MultigenerationError("multigeneration window must contain g1 through g4")
    samplers = {}
    for generation in GENERATIONS:
        generation_manifest = self_play.generations[generation].manifest
        games = tuple(
            (int(game["row_start"]), int(game["decisions"]))
            for game in generation_manifest["training_shard"]["games"]
        )
        samplers[generation] = SelfPlayWindowSampler(
            {generation: games}, stream=BALANCED_STREAM
        )
    return samplers


def balanced_references(
    samplers: dict[int, SelfPlayWindowSampler], update: int
) -> tuple[SelfPlayReference, ...]:
    if tuple(sorted(samplers)) != GENERATIONS or update < 0 or update >= UPDATES:
        raise MultigenerationError("balanced multigeneration sampler input is invalid")
    start = update * SELF_PLAY_ROWS_PER_GENERATION_PER_UPDATE
    references = tuple(
        reference
        for generation in GENERATIONS
        for reference in samplers[generation].sample_batch(
            start, SELF_PLAY_ROWS_PER_GENERATION_PER_UPDATE
        )
    )
    counts = {
        generation: sum(reference.generation == generation for reference in references)
        for generation in GENERATIONS
    }
    if any(
        count != SELF_PLAY_ROWS_PER_GENERATION_PER_UPDATE
        for count in counts.values()
    ):
        raise MultigenerationError("multigeneration batch is not exactly balanced")
    return references


def create_multigeneration_mix(
    *,
    v5_run_manifest_sha256: str,
    warm_start_checkpoint_sha256: str,
    demonstration_corpus_sha256: str,
    split_manifest_sha256: str,
    self_play_manifest_sha256: dict[int, str],
) -> dict[str, object]:
    if self_play_manifest_sha256 != EXPECTED_SELF_PLAY_SHA256:
        raise MultigenerationError("multigeneration self-play identities differ")
    digests = (
        v5_run_manifest_sha256,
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
        raise MultigenerationError("multigeneration mix contains an invalid SHA256")
    profile = PROFILE_BY_ID["signed-kl2"]
    manifest: dict[str, object] = {
        "contract_id": MULTIGENERATION_CONTRACT_ID,
        "schema_version": 1,
        "run_seed": RUN_SEED,
        "profile_id": MULTIGENERATION_PROFILE_ID,
        "profile": asdict(profile),
        "v5_run_manifest_sha256": v5_run_manifest_sha256,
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
        },
        "objective": {
            "demonstration_weight": 0.25,
            "outcome_weight": 0.75,
            "outcome_mode": "signed_return",
            "reference_kl": "KL(pi_g0||pi_candidate)_legal_actions_only",
            "reference_kl_weight": 2.0,
            "value_loss": "absent",
            "value_head": "frozen_zero",
        },
    }
    manifest["manifest_sha256"] = semantic_sha256(manifest)
    return manifest


def train_multigeneration(
    *,
    model,
    reference_model,
    optimizer: torch.optim.AdamW,
    corpus: MappedDemonstrationCorpus,
    self_play: MappedSelfPlayWindow,
    device: torch.device,
) -> dict[str, object]:
    if device.type != "cuda" or not torch.cuda.is_available():
        raise MultigenerationError("formal multigeneration training requires CUDA")
    torch.use_deterministic_algorithms(True)
    configure_fp32_tf32()
    model.to(device)
    reference_model.to(device).eval()
    for parameter in reference_model.parameters():
        parameter.requires_grad_(False)
    samplers = balanced_generation_samplers(self_play)
    demonstration_sampler = corpus.sampler()
    value_state_before = semantic_state_sha256(model.value.state_dict())
    metrics: list[dict[str, object]] = []
    started = time.monotonic()
    for update in range(UPDATES):
        demonstration = corpus.batch(
            demonstration_sampler.sample_batch(
                update * DEMONSTRATION_ROWS_PER_UPDATE,
                DEMONSTRATION_ROWS_PER_UPDATE,
            )
        )
        search = self_play.batch(balanced_references(samplers, update))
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
            profile=PROFILE_BY_ID["signed-kl2"],
        )
        metrics.append({"update": update + 1, **asdict(metric)})
    value_state_after = semantic_state_sha256(model.value.state_dict())
    if value_state_after != value_state_before:
        raise MultigenerationError("multigeneration training changed the value head")
    elapsed = time.monotonic() - started
    model_state_sha256 = semantic_state_sha256(model.state_dict())
    optimizer_state_sha256 = semantic_state_sha256(optimizer.state_dict())
    checkpoint_identity: dict[str, object] = {
        "contract_id": "rapid-v6-multigeneration-logical-checkpoint-v1",
        "schema_version": 1,
        "updates": UPDATES,
        "model_state_sha256": model_state_sha256,
        "optimizer_state_sha256": optimizer_state_sha256,
        "value_state_sha256": value_state_after,
    }
    checkpoint_identity["checkpoint_sha256"] = semantic_sha256(
        checkpoint_identity
    )
    return {
        "model": model,
        "optimizer": optimizer,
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
        "optimizer_state_sha256": optimizer_state_sha256,
        "value_state_before_sha256": value_state_before,
        "value_state_after_sha256": value_state_after,
        "checkpoint_identity": checkpoint_identity,
        "runtime": {
            "elapsed_seconds": elapsed,
            "updates_completed": UPDATES,
            "samples": UPDATES * LearnerConfig().batch_size,
            "samples_per_second": UPDATES * LearnerConfig().batch_size / elapsed,
            "snapshot": runtime_snapshot(),
        },
    }
