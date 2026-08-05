#!/usr/bin/env python3
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import subprocess
import sys
import time
from pathlib import Path
from typing import Iterable, Mapping, Sequence

import numpy as np
import torch
from torch.nn import functional as F


ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


from tools.ai.neural_search.demonstrations import (  # noqa: E402
    MappedDemonstrationCorpus,
)
from tools.ai.neural_search.human_outcome_value import (  # noqa: E402
    ADAM_BETAS,
    CONTRACT_ID,
    ENDPOINTS,
    EPOCHS,
    FEATURE_BATCH_SIZE,
    FIRST_PROGRESS_DEADLINE_SECONDS,
    GRADIENT_CLIP,
    HumanOutcomeValueError,
    LEARNING_RATE,
    PARTITION_SAMPLES,
    PARTITION_STREAMS,
    REPORT_CONTRACT_ID,
    RUN_SEED,
    TOTAL_DEADLINE_SECONDS,
    TRAIN_BATCH_SIZE,
    WEIGHT_DECAY,
    evaluation_view,
    fit_simple_baselines,
    view_gates,
)
from tools.ai.neural_search.model import (  # noqa: E402
    MASKED_LOGIT,
    DenseResMlp,
)
from tools.ai.neural_search.outcome_values import (  # noqa: E402
    EXPECTED_DEMONSTRATION_MANIFEST_SHA256,
    MappedOutcomeValueIndex,
)
from tools.ai.neural_search.preference_distillation import (  # noqa: E402
    EXPECTED_FROZEN_VALUE_STATE_SHA256,
    EXPECTED_PARENT_BUNDLE_SHA256,
    EXPECTED_PARENT_MODEL_STATE_SHA256,
    _load_bundle_model,
)
from tools.ai.neural_search.runtime import (  # noqa: E402
    configure_fp32_tf32,
    runtime_snapshot,
)
from tools.ai.neural_search.sampling import (  # noqa: E402
    DemonstrationReference,
)
from tools.ai.neural_search.split import semantic_sha256  # noqa: E402
from tools.ai.neural_search.warmstart import (  # noqa: E402
    semantic_state_sha256,
)


PINNED_IMAGE = "seven-wonders-duel-dgx:25.11-v1"
PINNED_IMAGE_ID = (
    "sha256:5eaae3d547b5b7fcb2e3bffb47eb51b320ca3f4ea639cec9fead199c3444fa13"
)
PARENT_BUNDLE = ROOT / (
    "artifacts/ai-training/rapid-v6-multigeneration-recovery/"
    "seed-20260803-v1/training/bundle"
)
CORPUS_ROOT = ROOT / (
    "artifacts/ai-training/rapid-da-is-exit-v1/demonstration-train-index-v1"
)
OUTCOME_ROOT = ROOT / (
    "artifacts/ai-training/rapid-v22-human-outcome-value-index-v1"
)
EXPECTED_OUTCOME_MANIFEST_SHA256 = (
    "f44e7e5bff48ed22e05c63fdd5655838aff946ad61ae350693e7dc70c8f736cd"
)
EXPECTED_OUTCOME_MANIFEST_FILE_SHA256 = (
    "2ea3c1c91d9b206366dc3d6f220c5ae655afc4799809fcede1ff7d16d110c078"
)
EXPECTED_PARENT_MANIFEST_FILE_SHA256 = (
    "3ad10aa35ad097f414224ed1c0a127883fd3c53dbe9f488ea5d1800fbc1aef61"
)
EXPECTED_PARENT_POLICY_SHA256 = (
    "9c2740f4fba26b1f2e74eb4184b6eac3cf5cb0ccbe8627e6c36365a3ed493071"
)
EXPECTED_CORPUS_MANIFEST_FILE_SHA256 = (
    "7041bfca31f7a49de433916f679f6db3d3125c9ebe2d241f7c39c4a84ef66b53"
)
POLICY_PROBE_SAMPLES = 2_048


class HumanOutcomeProbeError(RuntimeError):
    pass


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as source:
        while chunk := source.read(1024 * 1024):
            digest.update(chunk)
    return digest.hexdigest()


def _write_json_once(path: Path, value: object) -> None:
    descriptor = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
    with os.fdopen(descriptor, "w", encoding="utf-8") as target:
        target.write(json.dumps(value, ensure_ascii=False, indent=2, sort_keys=True))
        target.write("\n")


def _write_bytes_once(path: Path, payload: bytes) -> None:
    descriptor = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
    with os.fdopen(descriptor, "wb") as target:
        target.write(payload)


def _source_identity() -> dict[str, object]:
    commit = subprocess.run(
        ["git", "rev-parse", "HEAD"],
        cwd=ROOT,
        check=True,
        capture_output=True,
        text=True,
    ).stdout.strip()
    dirty = bool(
        subprocess.run(
            ["git", "status", "--porcelain", "--untracked-files=all"],
            cwd=ROOT,
            check=True,
            capture_output=True,
            text=True,
        ).stdout.strip()
    )
    if dirty:
        raise HumanOutcomeProbeError("human outcome probe requires clean source")
    return {"source_commit": commit, "clean_worktree": True}


def _sealed_manifest(path: Path, expected_semantic: str, expected_file: str) -> dict:
    if _sha256_file(path) != expected_file:
        raise HumanOutcomeProbeError(f"human outcome manifest file differs: {path}")
    value = json.loads(path.read_text(encoding="utf-8"))
    claimed = value.get("manifest_sha256")
    identity = {key: item for key, item in value.items() if key != "manifest_sha256"}
    if claimed != expected_semantic or semantic_sha256(identity) != expected_semantic:
        raise HumanOutcomeProbeError(
            f"human outcome manifest semantic identity differs: {path}"
        )
    return value


def _references_hash(references: Sequence[DemonstrationReference]) -> str:
    return semantic_sha256(
        [
            {
                "group_id": reference.group_id,
                "game_id": reference.game_id,
                "decision_offset": reference.decision_offset,
            }
            for reference in references
        ]
    )


def _all_references(
    outcome: MappedOutcomeValueIndex, partition: str
) -> tuple[DemonstrationReference, ...]:
    result = tuple(
        DemonstrationReference(
            str(game["group_id"]), str(game["game_id"]), decision_offset
        )
        for game in outcome.manifest["games"]
        if game["partition"] == partition
        for decision_offset in range(int(game["decisions"]))
    )
    expected = int(outcome.manifest["counts"][partition]["samples"])
    if len(result) != expected:
        raise HumanOutcomeProbeError(
            f"human outcome {partition} micro references differ"
        )
    return result


def frozen_hidden(model: DenseResMlp, information: torch.Tensor) -> torch.Tensor:
    hidden = F.silu(model.encoder(information))
    for block in model.blocks:
        hidden = block(hidden)
    return model.final_normalization(hidden)


def _extract_hidden(
    *,
    model: DenseResMlp,
    corpus: MappedDemonstrationCorpus,
    references: Sequence[DemonstrationReference],
    device: torch.device,
) -> tuple[torch.Tensor, bool]:
    chunks = []
    pipeline_exact = True
    with torch.inference_mode():
        for offset in range(0, len(references), FEATURE_BATCH_SIZE):
            batch = corpus.batch(references[offset : offset + FEATURE_BATCH_SIZE])
            information = torch.from_numpy(batch.information_state).to(device)
            hidden = frozen_hidden(model, information)
            if offset == 0:
                legal = torch.from_numpy(batch.legal_mask).to(device)
                manual = model.policy(hidden)
                manual = torch.where(
                    legal,
                    manual,
                    torch.full_like(manual, MASKED_LOGIT),
                )
                forward, values = model(information, legal)
                pipeline_exact = bool(torch.equal(manual, forward)) and bool(
                    torch.equal(
                        torch.tanh(model.value(hidden)).squeeze(-1), values
                    )
                )
            chunks.append(hidden.detach())
    result = torch.cat(chunks)
    if result.shape != (len(references), 512):
        raise HumanOutcomeProbeError("human outcome frozen feature shape differs")
    return result, pipeline_exact


def _policy_probe(
    model: DenseResMlp,
    corpus: MappedDemonstrationCorpus,
    references: Sequence[DemonstrationReference],
    device: torch.device,
) -> torch.Tensor:
    if len(references) != POLICY_PROBE_SAMPLES:
        raise HumanOutcomeProbeError("human outcome policy probe count differs")
    logits = []
    with torch.inference_mode():
        for offset in range(0, len(references), FEATURE_BATCH_SIZE):
            batch = corpus.batch(references[offset : offset + FEATURE_BATCH_SIZE])
            information = torch.from_numpy(batch.information_state).to(device)
            legal = torch.from_numpy(batch.legal_mask).to(device)
            candidate, _ = model(information, legal)
            logits.append(candidate.cpu())
    return torch.cat(logits)


def _nonvalue_state(model: DenseResMlp) -> dict[str, torch.Tensor]:
    return {
        name: value.detach().cpu()
        for name, value in model.state_dict().items()
        if not name.startswith("value.")
    }


def _value_state(model: DenseResMlp) -> dict[str, torch.Tensor]:
    return {
        name: value.detach().cpu().clone()
        for name, value in model.value.state_dict().items()
    }


def _value_bytes(state: Mapping[str, torch.Tensor]) -> tuple[bytes, bytes]:
    weight = (
        state["weight"]
        .detach()
        .cpu()
        .numpy()
        .astype("<f4", copy=False)
        .tobytes(order="C")
    )
    bias = (
        state["bias"]
        .detach()
        .cpu()
        .numpy()
        .astype("<f4", copy=False)
        .tobytes(order="C")
    )
    if len(weight) != 512 * 4 or len(bias) != 4:
        raise HumanOutcomeProbeError("human outcome value state byte shape differs")
    return weight, bias


def _predict(head, features: torch.Tensor) -> np.ndarray:
    head.eval()
    with torch.inference_mode():
        result = torch.tanh(head(features)).squeeze(-1).cpu().numpy()
    if not np.all(np.isfinite(result)):
        raise HumanOutcomeProbeError("human outcome prediction is non-finite")
    return result.astype(np.float64)


def _view(
    head,
    features: torch.Tensor,
    labels,
    baselines,
) -> dict[str, object]:
    return evaluation_view(
        _predict(head, features),
        labels.target_return,
        labels.actor,
        labels.age,
        baselines,
    )


def _finite(values: Iterable[float]) -> bool:
    return all(math.isfinite(float(value)) for value in values)


def _run_once(
    *,
    repetition: int,
    corpus: MappedDemonstrationCorpus,
    outcome: MappedOutcomeValueIndex,
    references: Mapping[str, Sequence[DemonstrationReference]],
    labels: Mapping[str, object],
    baselines,
    device: torch.device,
    probe_started: float,
) -> tuple[dict[str, object], dict[str, torch.Tensor] | None]:
    started = time.monotonic()
    torch.manual_seed(RUN_SEED)
    torch.cuda.manual_seed_all(RUN_SEED)
    model = _load_bundle_model(PARENT_BUNDLE).to(device).eval()
    parent_state = semantic_state_sha256(model.state_dict())
    value_before = semantic_state_sha256(model.value.state_dict())
    nonvalue_before = semantic_state_sha256(_nonvalue_state(model))
    if (
        parent_state != EXPECTED_PARENT_MODEL_STATE_SHA256
        or value_before != EXPECTED_FROZEN_VALUE_STATE_SHA256
    ):
        raise HumanOutcomeProbeError("human outcome parent state differs")
    for parameter in model.parameters():
        parameter.requires_grad_(False)
    for parameter in model.value.parameters():
        parameter.requires_grad_(True)
    trainable = sum(
        parameter.numel() for parameter in model.parameters() if parameter.requires_grad
    )
    if trainable != 513:
        raise HumanOutcomeProbeError("human outcome trainable parameter count differs")

    update_features, update_pipeline = _extract_hidden(
        model=model,
        corpus=corpus,
        references=references["update"],
        device=device,
    )
    control_balanced_features, balanced_pipeline = _extract_hidden(
        model=model,
        corpus=corpus,
        references=references["control_balanced"],
        device=device,
    )
    control_micro_features, micro_pipeline = _extract_hidden(
        model=model,
        corpus=corpus,
        references=references["control_micro"],
        device=device,
    )
    pipeline_exact = update_pipeline and balanced_pipeline and micro_pipeline
    policy_references = references["control_balanced"][:POLICY_PROBE_SAMPLES]
    policy_before = _policy_probe(model, corpus, policy_references, device)

    optimizer = torch.optim.AdamW(
        model.value.parameters(),
        lr=LEARNING_RATE,
        betas=ADAM_BETAS,
        weight_decay=WEIGHT_DECAY,
    )
    target = torch.from_numpy(labels["update"].target_return).to(device)
    target01 = (target + 1.0) / 2.0
    endpoints = []
    states = {}
    epoch_training = []
    for epoch in range(1, EPOCHS + 1):
        generator = torch.Generator(device="cpu")
        generator.manual_seed(RUN_SEED + epoch - 1)
        permutation = torch.randperm(len(update_features), generator=generator)
        loss_sum = 0.0
        gradient_max = 0.0
        steps = 0
        model.value.train()
        for offset in range(0, len(permutation), TRAIN_BATCH_SIZE):
            selected = permutation[offset : offset + TRAIN_BATCH_SIZE].to(device)
            raw = model.value(update_features.index_select(0, selected)).squeeze(-1)
            loss = F.binary_cross_entropy_with_logits(
                raw, target01.index_select(0, selected)
            )
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            gradient = torch.nn.utils.clip_grad_norm_(
                model.value.parameters(), GRADIENT_CLIP
            )
            if not _finite((loss.item(), gradient.item())):
                raise HumanOutcomeProbeError("human outcome training is non-finite")
            optimizer.step()
            if any(
                not bool(torch.all(torch.isfinite(parameter)).item())
                for parameter in model.value.parameters()
            ):
                raise HumanOutcomeProbeError(
                    "human outcome value parameters are non-finite"
                )
            count = len(selected)
            loss_sum += float(loss.detach().cpu()) * count
            gradient_max = max(gradient_max, float(gradient.detach().cpu()))
            steps += 1
        epoch_training.append(
            {
                "epoch": epoch,
                "bce": loss_sum / len(permutation),
                "optimizer_steps": steps,
                "maximum_gradient_norm_before_clip": gradient_max,
            }
        )
        if epoch in ENDPOINTS:
            state = _value_state(model)
            states[epoch] = state
            balanced = _view(
                model.value,
                control_balanced_features,
                labels["control_balanced"],
                baselines,
            )
            micro = _view(
                model.value,
                control_micro_features,
                labels["control_micro"],
                baselines,
            )
            endpoints.append(
                {
                    "epoch": epoch,
                    "value_state_sha256": semantic_state_sha256(state),
                    "balanced": balanced,
                    "micro": micro,
                }
            )
            print(
                f"human outcome repetition {repetition} epoch {epoch}/{EPOCHS} "
                f"balanced_mse={balanced['candidate']['mse']:.6f} "
                f"balanced_auc={balanced['candidate']['auc']:.6f}",
                flush=True,
            )
            if (
                repetition == 1
                and epoch == 1
                and time.monotonic() - probe_started
                > FIRST_PROGRESS_DEADLINE_SECONDS
            ):
                raise HumanOutcomeProbeError(
                    "human outcome probe missed first progress deadline"
                )

    policy_after = _policy_probe(model, corpus, policy_references, device)
    nonvalue_after = semantic_state_sha256(_nonvalue_state(model))
    final_integrity = {
        "hidden_pipeline_bit_exact": pipeline_exact,
        "policy_logits_bit_exact": bool(torch.equal(policy_before, policy_after)),
        "nonvalue_state_unchanged": nonvalue_after == nonvalue_before,
        "value_state_changed": (
            semantic_state_sha256(model.value.state_dict()) != value_before
        ),
        "trainable_parameters": trainable,
    }
    final_integrity["passed"] = (
        all(
            bool(final_integrity[key])
            for key in (
                "hidden_pipeline_bit_exact",
                "policy_logits_bit_exact",
                "nonvalue_state_unchanged",
                "value_state_changed",
            )
        )
        and trainable == 513
    )
    for endpoint in endpoints:
        endpoint["gates"] = {
            "balanced": view_gates(endpoint["balanced"], audit=False),
            "micro": view_gates(endpoint["micro"], audit=False),
            "integrity": final_integrity["passed"],
        }
        endpoint["gates"]["passed"] = all(
            (
                endpoint["gates"]["balanced"]["passed"],
                endpoint["gates"]["micro"]["passed"],
                endpoint["gates"]["integrity"],
            )
        )
    eligible = [endpoint for endpoint in endpoints if endpoint["gates"]["passed"]]
    selected = None
    selected_state = None
    if eligible:
        selected_endpoint = min(
            eligible,
            key=lambda endpoint: (
                endpoint["balanced"]["candidate"]["mse"],
                endpoint["micro"]["candidate"]["mse"],
                endpoint["epoch"],
            ),
        )
        selected_state = states[selected_endpoint["epoch"]]
        weight_bytes, bias_bytes = _value_bytes(selected_state)
        selected = {
            "epoch": selected_endpoint["epoch"],
            "value_state_sha256": selected_endpoint["value_state_sha256"],
            "weight_sha256": hashlib.sha256(weight_bytes).hexdigest(),
            "bias_sha256": hashlib.sha256(bias_bytes).hexdigest(),
        }
    torch.cuda.synchronize()
    result = {
        "repetition": repetition,
        "parent_model_state_sha256": parent_state,
        "parent_nonvalue_state_sha256": nonvalue_before,
        "parent_value_state_sha256": value_before,
        "integrity": final_integrity,
        "training": epoch_training,
        "endpoints": endpoints,
        "selected": selected,
        "elapsed_seconds": time.monotonic() - started,
        "peak_cuda_bytes": torch.cuda.max_memory_allocated(),
    }
    del (
        update_features,
        control_balanced_features,
        control_micro_features,
        model,
        optimizer,
    )
    torch.cuda.empty_cache()
    return result, selected_state


def _reproducible_view(run: Mapping[str, object]) -> dict[str, object]:
    return {
        key: value
        for key, value in run.items()
        if key not in {"repetition", "elapsed_seconds", "peak_cuda_bytes"}
    }


def _audit_once(
    *,
    state: Mapping[str, torch.Tensor],
    corpus: MappedDemonstrationCorpus,
    references: Mapping[str, Sequence[DemonstrationReference]],
    labels: Mapping[str, object],
    baselines,
    device: torch.device,
) -> dict[str, object]:
    model = _load_bundle_model(PARENT_BUNDLE).to(device).eval()
    model.value.load_state_dict(state, strict=True)
    nonvalue_before = semantic_state_sha256(_nonvalue_state(model))
    balanced_features, balanced_pipeline = _extract_hidden(
        model=model,
        corpus=corpus,
        references=references["audit_balanced"],
        device=device,
    )
    micro_features, micro_pipeline = _extract_hidden(
        model=model,
        corpus=corpus,
        references=references["audit_micro"],
        device=device,
    )
    balanced = _view(
        model.value, balanced_features, labels["audit_balanced"], baselines
    )
    micro = _view(model.value, micro_features, labels["audit_micro"], baselines)
    integrity = {
        "hidden_pipeline_bit_exact": balanced_pipeline and micro_pipeline,
        "nonvalue_state_unchanged": (
            semantic_state_sha256(_nonvalue_state(model)) == nonvalue_before
        ),
    }
    integrity["passed"] = all(integrity.values())
    gates = {
        "balanced": view_gates(balanced, audit=True),
        "micro": view_gates(micro, audit=True),
        "integrity": integrity["passed"],
    }
    gates["passed"] = all(
        (gates["balanced"]["passed"], gates["micro"]["passed"], gates["integrity"])
    )
    return {
        "balanced": balanced,
        "micro": micro,
        "integrity": integrity,
        "gates": gates,
    }


def run_probe(*, output: Path) -> int:
    output = output.resolve()
    if output.exists():
        raise HumanOutcomeProbeError("human outcome probe output already exists")
    output.mkdir(parents=True, mode=0o700)
    output.chmod(0o700)
    started = time.monotonic()
    try:
        source = _source_identity()
        if not torch.cuda.is_available():
            raise HumanOutcomeProbeError("human outcome probe requires CUDA")
        torch.use_deterministic_algorithms(True)
        configure_fp32_tf32()
        if (
            _sha256_file(PARENT_BUNDLE / "manifest.json")
            != EXPECTED_PARENT_MANIFEST_FILE_SHA256
            or _sha256_file(PARENT_BUNDLE / "policy.ts")
            != EXPECTED_PARENT_POLICY_SHA256
            or _sha256_file(CORPUS_ROOT / "manifest.json")
            != EXPECTED_CORPUS_MANIFEST_FILE_SHA256
        ):
            raise HumanOutcomeProbeError("human outcome frozen parent/corpus differs")
        _sealed_manifest(
            OUTCOME_ROOT / "manifest.json",
            EXPECTED_OUTCOME_MANIFEST_SHA256,
            EXPECTED_OUTCOME_MANIFEST_FILE_SHA256,
        )
        corpus = MappedDemonstrationCorpus(CORPUS_ROOT, verify_hashes=True)
        outcome = MappedOutcomeValueIndex(
            OUTCOME_ROOT,
            expected_demonstration_manifest_sha256=(
                EXPECTED_DEMONSTRATION_MANIFEST_SHA256
            ),
            verify_hashes=True,
        )
        references = {
            "update": outcome.sampler(
                "update", stream="rapid-v22-human-outcome"
            ).sample_batch(0, PARTITION_SAMPLES["update"]),
            "control_balanced": outcome.sampler(
                "control", stream="rapid-v22-human-outcome"
            ).sample_batch(0, PARTITION_SAMPLES["control"]),
            "control_micro": _all_references(outcome, "control"),
            "audit_balanced": outcome.sampler(
                "audit", stream="rapid-v22-human-outcome"
            ).sample_batch(0, PARTITION_SAMPLES["audit"]),
            "audit_micro": _all_references(outcome, "audit"),
        }
        labels = {key: outcome.batch(value) for key, value in references.items()}
        baselines = fit_simple_baselines(
            labels["update"].target_return,
            labels["update"].actor,
            labels["update"].age,
        )
        reference_hashes = {
            key: _references_hash(value) for key, value in references.items()
        }
        device = torch.device("cuda")
        runs = []
        states = []
        for repetition in (1, 2):
            torch.cuda.reset_peak_memory_stats()
            run, state = _run_once(
                repetition=repetition,
                corpus=corpus,
                outcome=outcome,
                references=references,
                labels=labels,
                baselines=baselines,
                device=device,
                probe_started=started,
            )
            runs.append(run)
            states.append(state)
        reproducible = _reproducible_view(runs[0]) == _reproducible_view(runs[1])
        selections_match = runs[0]["selected"] == runs[1]["selected"]
        if reproducible != selections_match:
            raise HumanOutcomeProbeError(
                "human outcome reproducibility selection invariant differs"
            )
        audit = None
        audit_read = False
        if reproducible and runs[0]["selected"] is not None:
            if states[0] is None or states[1] is None:
                raise HumanOutcomeProbeError("human outcome selected state is missing")
            first_bytes = _value_bytes(states[0])
            second_bytes = _value_bytes(states[1])
            if first_bytes != second_bytes:
                reproducible = False
            else:
                audit = _audit_once(
                    state=states[0],
                    corpus=corpus,
                    references=references,
                    labels=labels,
                    baselines=baselines,
                    device=device,
                )
                audit_read = True
        if time.monotonic() - started > TOTAL_DEADLINE_SECONDS:
            raise HumanOutcomeProbeError("human outcome probe missed total deadline")
    except Exception as error:
        failure = {
            "contract_id": CONTRACT_ID,
            "schema_version": 1,
            "error_type": type(error).__name__,
            "error": str(error),
            "elapsed_seconds": time.monotonic() - started,
        }
        failure["failure_sha256"] = semantic_sha256(failure)
        _write_json_once(output / "failure.json", failure)
        raise

    if not reproducible:
        verdict = "INVALID"
        reason = "two frozen-value repetitions were not bit-exact"
    elif runs[0]["selected"] is None:
        verdict = "NO-GO"
        reason = "no endpoint passed both preregistered control views"
    elif audit is None or not audit["gates"]["passed"]:
        verdict = "NO-GO"
        reason = "selected endpoint failed preregistered audit confirmation"
    else:
        verdict = "GO"
        reason = "frozen human-outcome value head passed control and audit"

    candidate_files = None
    if verdict == "GO":
        weight_bytes, bias_bytes = _value_bytes(states[0])
        candidate_files = {
            "weight": {
                "file": "value_weight.f32",
                "bytes": len(weight_bytes),
                "sha256": hashlib.sha256(weight_bytes).hexdigest(),
            },
            "bias": {
                "file": "value_bias.f32",
                "bytes": len(bias_bytes),
                "sha256": hashlib.sha256(bias_bytes).hexdigest(),
            },
        }
        _write_bytes_once(output / "value_weight.f32", weight_bytes)
        _write_bytes_once(output / "value_bias.f32", bias_bytes)

    report: dict[str, object] = {
        "contract_id": REPORT_CONTRACT_ID,
        "schema_version": 1,
        **source,
        "runtime_identity": {
            "image": PINNED_IMAGE,
            "image_id": PINNED_IMAGE_ID,
            "torch": torch.__version__,
            "cuda": torch.version.cuda,
            "device": torch.cuda.get_device_name(0),
        },
        "inputs": {
            "parent_bundle_sha256": EXPECTED_PARENT_BUNDLE_SHA256,
            "parent_model_state_sha256": EXPECTED_PARENT_MODEL_STATE_SHA256,
            "demonstration_manifest_sha256": (
                EXPECTED_DEMONSTRATION_MANIFEST_SHA256
            ),
            "outcome_manifest_sha256": EXPECTED_OUTCOME_MANIFEST_SHA256,
            "reference_sha256": reference_hashes,
        },
        "isolation": {
            "replay_refetched": False,
            "policy_payload_modified": False,
            "audit_labels_indexed": True,
            "audit_model_outputs_read_before_selection": False,
            "audit_model_outputs_read": audit_read,
            "self_play_terminal_returns_read": False,
            "one_step_value_read": False,
            "strength_roots_read": False,
            "selection_read": False,
            "validation_read": False,
            "test_read": False,
        },
        "config": {
            "run_seed": RUN_SEED,
            "partition_samples": PARTITION_SAMPLES,
            "partition_streams": PARTITION_STREAMS,
            "feature_batch_size": FEATURE_BATCH_SIZE,
            "train_batch_size": TRAIN_BATCH_SIZE,
            "epochs": EPOCHS,
            "endpoints": list(ENDPOINTS),
            "learning_rate": LEARNING_RATE,
            "adam_betas": list(ADAM_BETAS),
            "weight_decay": WEIGHT_DECAY,
            "gradient_clip": GRADIENT_CLIP,
            "first_progress_deadline_seconds": FIRST_PROGRESS_DEADLINE_SECONDS,
            "total_deadline_seconds": TOTAL_DEADLINE_SECONDS,
            "trainable_parameters": 513,
            "objective": "binary_cross_entropy_with_logits",
            "deployment_transform": "tanh",
        },
        "baselines": baselines.as_dict(),
        "reproducible": reproducible,
        "runs": runs,
        "audit": audit,
        "candidate_files": candidate_files,
        "runtime": {
            "elapsed_seconds": time.monotonic() - started,
            "snapshot": runtime_snapshot(),
            "peak_cuda_bytes": max(run["peak_cuda_bytes"] for run in runs),
        },
        "verdict": verdict,
        "reason": reason,
    }
    report["report_sha256"] = semantic_sha256(report)
    _write_json_once(output / "report.json", report)
    print(json.dumps(report, indent=2, sort_keys=True))
    return 0


def main(argv=None) -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, required=True)
    arguments = parser.parse_args(argv)
    try:
        return run_probe(output=arguments.output)
    except (
        HumanOutcomeProbeError,
        HumanOutcomeValueError,
        OSError,
        RuntimeError,
        TypeError,
        ValueError,
    ) as error:
        print(f"human outcome probe failed: {error}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
