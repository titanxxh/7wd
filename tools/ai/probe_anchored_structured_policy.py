#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import math
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Mapping, Sequence

import torch
from torch.nn import functional as F


ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


from tools.ai.neural_search.anchored_structured import (
    MAX_RESIDUAL_SCALE,
    MODEL_ARCHITECTURE,
    AnchoredStructuredPolicy,
)
from tools.ai.neural_search.demonstrations import MappedDemonstrationCorpus
from tools.ai.neural_search.model import parameter_count
from tools.ai.neural_search.preference_distillation import (
    EXPECTED_PARENT_BUNDLE_SHA256,
    EXPECTED_PARENT_MODEL_STATE_SHA256,
    MappedPreferenceCorpus,
    _load_bundle_model,
    preference_pairwise_objective,
)
from tools.ai.neural_search.runtime import configure_fp32_tf32, runtime_snapshot
from tools.ai.neural_search.split import semantic_sha256
from tools.ai.neural_search.structured_model import (
    EXPECTED_ACTION_DESCRIPTOR_SHA256,
    create_structured_action_policy,
)
from tools.ai.neural_search.warmstart import semantic_state_sha256
from tools.ai.probe_structured_action_policy import (
    BGA_SPLIT_PATH,
    CORPUS_ROOT,
    EXPECTED_BGA_SPLIT_SHA256,
    EXPECTED_CORPUS_SHA256,
    EXPECTED_PREFERENCE_SHA256,
    PREFERENCE_ROOT,
    RUN_SEED,
    StructuredProbeError,
    _control_batches,
    _demonstration_sampler,
    _evaluate_control,
    _preference_rows,
    _sealed_json,
    _source_identity,
    _to_device,
    _write_json_once,
)

PARENT_BUNDLE = ROOT / (
    "artifacts/ai-training/rapid-v6-multigeneration-recovery/"
    "seed-20260803-v1/training/bundle"
)
PROBE_CONTRACT_ID = "rapid-v17-anchored-structured-prototype-v1"
PRETRAIN_UPDATES = 256
PRETRAIN_BATCH_SIZE = 256
PRETRAIN_LEARNING_RATE = 3.0e-4
MIXED_EXPERT_BATCH_SIZE = 128
MIXED_PREFERENCE_BATCH_SIZE = 128
PREFERENCE_ROWS_PER_GENERATION = MIXED_PREFERENCE_BATCH_SIZE // 4
RESIDUAL_UPDATES = 64
ENDPOINTS = (1, 2, 4, 8, 16, 32, 64)
RESIDUAL_LEARNING_RATE = 1.0e-4
SCALE_LEARNING_RATE = 5.0e-2
REFERENCE_KL_WEIGHT = 4.0
EXPERT_LOSS_WEIGHT = 0.5
PREFERENCE_LOSS_WEIGHT = 0.5
PREFERENCE_STREAM = "anchored-structured-prototype-v1:teacher-update"
WEIGHT_DECAY = 1.0e-4
GRADIENT_CLIP = 1.0
FIRST_PROGRESS_DEADLINE_SECONDS = 45
FIRST_RUN_DEADLINE_SECONDS = 180
TOTAL_DEADLINE_SECONDS = 480
EXPECTED_BASELINE = {
    "bga": {
        "nll": 1.0447920635342598,
        "accuracy": 0.63818359375,
        "reference_kl": 0.0,
        "argmax_changed": 0.0,
        "samples": 2_048,
    },
    "teacher": {
        "pairwise_loss": 1.0159804155772054,
        "pairwise_accuracy": 0.48966374503730353,
        "top1_accuracy": 0.22705078125,
        "reference_kl": 0.0,
        "argmax_changed": 0.0,
        "samples": 2_048,
    },
}
EXPECTED_PRETRAIN_CONTROL = {
    "bga": {
        "nll": 1.4451769590377808,
        "accuracy": 0.4541015625,
        "samples": 2_048,
    },
    "teacher": {
        "pairwise_loss": 0.8482882383304395,
        "pairwise_accuracy": 0.47017952780773636,
        "top1_accuracy": 0.23388671875,
        "samples": 2_048,
    },
}


@dataclass(frozen=True)
class AnchoredStructuredProbeRecipe:
    contract_id: str
    expert_loss_weight: float
    preference_loss_weight: float
    preference_stream: str
    verdict_subject: str
    pretrain_pairwise_accuracy_tolerance: float = 1.0e-4

    def __post_init__(self) -> None:
        if (
            not self.contract_id
            or not self.preference_stream
            or not self.verdict_subject
        ):
            raise ValueError("anchored probe recipe strings must be non-empty")
        if self.expert_loss_weight <= 0.0 or self.preference_loss_weight <= 0.0:
            raise ValueError("anchored probe loss weights must be positive")
        if self.pretrain_pairwise_accuracy_tolerance <= 0.0:
            raise ValueError("anchored pretrain tolerance must be positive")
        if not math.isclose(
            self.expert_loss_weight + self.preference_loss_weight,
            1.0,
            rel_tol=0.0,
            abs_tol=1.0e-12,
        ):
            raise ValueError("anchored probe loss weights must sum to one")


DEFAULT_PROBE_RECIPE = AnchoredStructuredProbeRecipe(
    contract_id=PROBE_CONTRACT_ID,
    expert_loss_weight=EXPERT_LOSS_WEIGHT,
    preference_loss_weight=PREFERENCE_LOSS_WEIGHT,
    preference_stream=PREFERENCE_STREAM,
    verdict_subject="anchored structured residual",
)


def _finite_metrics(value: Mapping[str, object]) -> bool:
    return all(
        math.isfinite(float(metric))
        for partition in value.values()
        for name, metric in partition.items()
        if name != "samples"
    )


def _pretrain_control_matches(
    actual: Mapping[str, object],
    *,
    pairwise_accuracy_tolerance: float = 1.0e-4,
) -> bool:
    for partition, expected in EXPECTED_PRETRAIN_CONTROL.items():
        if actual[partition]["samples"] != expected["samples"]:
            return False
        for name, value in expected.items():
            if name == "samples":
                continue
            tolerance = (
                1.0 / expected["samples"]
                if name in {"accuracy", "top1_accuracy"}
                else (
                    pairwise_accuracy_tolerance
                    if name == "pairwise_accuracy"
                    else 1.0e-4
                )
            )
            if abs(float(actual[partition][name]) - float(value)) > tolerance:
                return False
    return True


def _evaluate_baseline(
    parent,
    batches: Mapping[str, Sequence[Mapping[str, torch.Tensor]]],
) -> dict[str, object]:
    parent.eval()
    bga_loss = 0.0
    bga_correct = 0
    bga_samples = 0
    preference_loss = 0.0
    preference_accuracy = 0.0
    preference_top1 = 0
    preference_samples = 0
    with torch.inference_mode():
        for batch in batches["bga"]:
            logits, values = parent(batch["information"], batch["legal"])
            if not bool(torch.all(values == 0).item()):
                raise StructuredProbeError("anchored parent value is not zero")
            count = int(batch["action"].shape[0])
            bga_loss += float(
                F.cross_entropy(logits, batch["action"], reduction="sum").cpu()
            )
            bga_correct += int(
                (logits.argmax(dim=1) == batch["action"]).sum().item()
            )
            bga_samples += count
        for batch in batches["preference"]:
            logits, values = parent(batch["information"], batch["legal"])
            if not bool(torch.all(values == 0).item()):
                raise StructuredProbeError("anchored parent value is not zero")
            loss, accuracy = preference_pairwise_objective(
                logits,
                batch["actions"],
                batch["ranks"],
                batch["totals"],
                batch["mask"],
            )
            count = int(batch["teacher"].shape[0])
            preference_loss += float(loss.cpu()) * count
            preference_accuracy += float(accuracy.cpu()) * count
            preference_top1 += int(
                (logits.argmax(dim=1) == batch["teacher"]).sum().item()
            )
            preference_samples += count
    result = {
        "bga": {
            "nll": bga_loss / bga_samples,
            "accuracy": bga_correct / bga_samples,
            "reference_kl": 0.0,
            "argmax_changed": 0.0,
            "samples": bga_samples,
        },
        "teacher": {
            "pairwise_loss": preference_loss / preference_samples,
            "pairwise_accuracy": preference_accuracy / preference_samples,
            "top1_accuracy": preference_top1 / preference_samples,
            "reference_kl": 0.0,
            "argmax_changed": 0.0,
            "samples": preference_samples,
        },
    }
    if not _finite_metrics(result):
        raise StructuredProbeError("anchored baseline metric is non-finite")
    return result


def _reference_divergence(
    parent_logits: torch.Tensor, candidate_logits: torch.Tensor
) -> torch.Tensor:
    parent_log_probability = F.log_softmax(parent_logits, dim=1)
    candidate_log_probability = F.log_softmax(candidate_logits, dim=1)
    return (
        parent_log_probability.exp()
        * (parent_log_probability - candidate_log_probability)
    ).sum(dim=1)


def _residual_objective(
    expert_loss: torch.Tensor,
    preference_loss: torch.Tensor,
    reference_kl: torch.Tensor,
    recipe: AnchoredStructuredProbeRecipe,
) -> torch.Tensor:
    return (
        recipe.expert_loss_weight * expert_loss
        + recipe.preference_loss_weight * preference_loss
        + REFERENCE_KL_WEIGHT * reference_kl
    )


def _evaluate_candidate(
    model,
    batches: Mapping[str, Sequence[Mapping[str, torch.Tensor]]],
) -> dict[str, object]:
    model.eval()
    model.parent.eval()
    bga_loss = 0.0
    bga_correct = 0
    bga_kl = 0.0
    bga_changed = 0
    bga_samples = 0
    preference_loss = 0.0
    preference_accuracy = 0.0
    preference_top1 = 0
    preference_kl = 0.0
    preference_changed = 0
    preference_samples = 0
    with torch.inference_mode():
        for batch in batches["bga"]:
            candidate, values = model(batch["information"], batch["legal"])
            parent, parent_values = model.parent(
                batch["information"], batch["legal"]
            )
            if not bool(torch.all(values == 0).item()) or not bool(
                torch.all(parent_values == 0).item()
            ):
                raise StructuredProbeError("anchored candidate value is not zero")
            count = int(batch["action"].shape[0])
            bga_loss += float(
                F.cross_entropy(candidate, batch["action"], reduction="sum").cpu()
            )
            bga_correct += int(
                (candidate.argmax(dim=1) == batch["action"]).sum().item()
            )
            bga_kl += float(_reference_divergence(parent, candidate).sum().cpu())
            bga_changed += int(
                (candidate.argmax(dim=1) != parent.argmax(dim=1)).sum().item()
            )
            bga_samples += count
        for batch in batches["preference"]:
            candidate, values = model(batch["information"], batch["legal"])
            parent, parent_values = model.parent(
                batch["information"], batch["legal"]
            )
            if not bool(torch.all(values == 0).item()) or not bool(
                torch.all(parent_values == 0).item()
            ):
                raise StructuredProbeError("anchored candidate value is not zero")
            loss, accuracy = preference_pairwise_objective(
                candidate,
                batch["actions"],
                batch["ranks"],
                batch["totals"],
                batch["mask"],
            )
            count = int(batch["teacher"].shape[0])
            preference_loss += float(loss.cpu()) * count
            preference_accuracy += float(accuracy.cpu()) * count
            preference_top1 += int(
                (candidate.argmax(dim=1) == batch["teacher"]).sum().item()
            )
            preference_kl += float(
                _reference_divergence(parent, candidate).sum().cpu()
            )
            preference_changed += int(
                (candidate.argmax(dim=1) != parent.argmax(dim=1)).sum().item()
            )
            preference_samples += count
    result = {
        "bga": {
            "nll": bga_loss / bga_samples,
            "accuracy": bga_correct / bga_samples,
            "reference_kl": bga_kl / bga_samples,
            "argmax_changed": bga_changed / bga_samples,
            "samples": bga_samples,
        },
        "teacher": {
            "pairwise_loss": preference_loss / preference_samples,
            "pairwise_accuracy": preference_accuracy / preference_samples,
            "top1_accuracy": preference_top1 / preference_samples,
            "reference_kl": preference_kl / preference_samples,
            "argmax_changed": preference_changed / preference_samples,
            "samples": preference_samples,
        },
    }
    if not _finite_metrics(result):
        raise StructuredProbeError("anchored candidate metric is non-finite")
    return result


def _endpoint_gates(
    baseline: Mapping[str, object], endpoint: Mapping[str, object]
) -> dict[str, bool]:
    gates = {
        "teacher_pairwise_loss": endpoint["teacher"]["pairwise_loss"]
        <= baseline["teacher"]["pairwise_loss"] * 0.98,
        "teacher_pairwise_accuracy": endpoint["teacher"]["pairwise_accuracy"]
        >= baseline["teacher"]["pairwise_accuracy"] + 0.005,
        "teacher_top1_accuracy": endpoint["teacher"]["top1_accuracy"]
        >= baseline["teacher"]["top1_accuracy"],
        "bga_nll": endpoint["bga"]["nll"] <= baseline["bga"]["nll"] + 0.002,
        "bga_accuracy": endpoint["bga"]["accuracy"]
        >= baseline["bga"]["accuracy"] - 0.0025,
        "bga_reference_kl": endpoint["bga"]["reference_kl"] <= 0.02,
        "teacher_reference_kl": endpoint["teacher"]["reference_kl"] <= 0.02,
        "teacher_argmax_changed_min": endpoint["teacher"]["argmax_changed"]
        >= 0.01,
        "teacher_argmax_changed_max": endpoint["teacher"]["argmax_changed"]
        <= 0.10,
    }
    gates["passed"] = all(gates.values())
    return gates


def _run_once(
    *,
    corpus: MappedDemonstrationCorpus,
    bga_split: Mapping[str, object],
    preferences: MappedPreferenceCorpus,
    controls: Mapping[str, Sequence[Mapping[str, torch.Tensor]]],
    baseline: Mapping[str, object],
    device: torch.device,
    repetition: int,
    probe_started: float,
    recipe: AnchoredStructuredProbeRecipe,
) -> tuple[dict[str, object], AnchoredStructuredPolicy]:
    torch.manual_seed(RUN_SEED)
    torch.cuda.manual_seed_all(RUN_SEED)
    structured = create_structured_action_policy().to(device)
    compiled_structured = torch.compile(structured, fullgraph=True)
    sampler = _demonstration_sampler(
        corpus,
        bga_split,
        "update",
        stream="structured-action-prototype-v2:bga-update",
    )
    optimizer = torch.optim.AdamW(
        structured.parameters(),
        lr=PRETRAIN_LEARNING_RATE,
        betas=(0.9, 0.95),
        weight_decay=WEIGHT_DECAY,
    )
    started = time.monotonic()
    for update in range(PRETRAIN_UPDATES):
        if time.monotonic() - probe_started > TOTAL_DEADLINE_SECONDS:
            raise StructuredProbeError("anchored prototype missed total deadline")
        batch = corpus.batch(
            sampler.sample_batch(
                update * PRETRAIN_BATCH_SIZE, PRETRAIN_BATCH_SIZE
            )
        )
        information = _to_device(batch.information_state, device)
        legal = _to_device(batch.legal_mask, device)
        action = _to_device(batch.expert_action, device)
        structured.train()
        optimizer.zero_grad(set_to_none=True)
        logits, values = compiled_structured(information, legal)
        if not bool(torch.all(values == 0).item()):
            raise StructuredProbeError("anchored pretrain value is not zero")
        loss = F.cross_entropy(logits, action)
        loss.backward()
        gradient_norm = torch.nn.utils.clip_grad_norm_(
            structured.parameters(), GRADIENT_CLIP
        )
        if not bool(torch.isfinite(loss).item()) or not bool(
            torch.isfinite(gradient_norm).item()
        ):
            raise StructuredProbeError("anchored pretrain is non-finite")
        optimizer.step()
        if update + 1 in (64, 128, 192, 256):
            if (
                repetition == 1
                and update + 1 == 64
                and time.monotonic() - probe_started
                > FIRST_PROGRESS_DEADLINE_SECONDS
            ):
                raise StructuredProbeError(
                    "anchored prototype missed first progress deadline"
                )
            print(
                f"anchored prototype repetition {repetition} pretrain "
                f"{update + 1}/{PRETRAIN_UPDATES}"
            )
    pretrain_state_sha256 = semantic_state_sha256(structured.state_dict())
    pretrain_control = _evaluate_control(compiled_structured, controls)
    if not _pretrain_control_matches(
        pretrain_control,
        pairwise_accuracy_tolerance=(
            recipe.pretrain_pairwise_accuracy_tolerance
        ),
    ):
        raise StructuredProbeError(
            "anchored pretrain behavior differs: "
            + json.dumps(pretrain_control, sort_keys=True)
        )

    parent = _load_bundle_model(PARENT_BUNDLE).to(device).eval()
    model = AnchoredStructuredPolicy(parent, structured).to(device)
    compiled = torch.compile(model, fullgraph=True)
    trainable = [*model.residual.parameters(), model.raw_residual_scale]
    optimizer = torch.optim.AdamW(
        [
            {
                "params": model.residual.parameters(),
                "lr": RESIDUAL_LEARNING_RATE,
                "weight_decay": WEIGHT_DECAY,
            },
            {
                "params": [model.raw_residual_scale],
                "lr": SCALE_LEARNING_RATE,
                "weight_decay": 0.0,
            },
        ],
        betas=(0.9, 0.95),
    )
    endpoints = []
    for update in range(RESIDUAL_UPDATES):
        if time.monotonic() - probe_started > TOTAL_DEADLINE_SECONDS:
            raise StructuredProbeError("anchored prototype missed total deadline")
        expert = corpus.batch(
            sampler.sample_batch(
                PRETRAIN_UPDATES * PRETRAIN_BATCH_SIZE
                + update * MIXED_EXPERT_BATCH_SIZE,
                MIXED_EXPERT_BATCH_SIZE,
            )
        )
        rows = _preference_rows(
            preferences,
            partition="update",
            start_counter=update * PREFERENCE_ROWS_PER_GENERATION,
            rows_per_generation=PREFERENCE_ROWS_PER_GENERATION,
            stream=recipe.preference_stream,
        )
        preference = preferences.batch(rows)
        information = torch.cat(
            (
                _to_device(expert.information_state, device),
                _to_device(preference.information_state, device),
            )
        )
        legal = torch.cat(
            (
                _to_device(expert.legal_mask, device),
                _to_device(preference.legal_mask, device),
            )
        )
        model.train()
        model.parent.eval()
        optimizer.zero_grad(set_to_none=True)
        candidate, values = compiled(information, legal)
        with torch.no_grad():
            reference, reference_values = model.parent(information, legal)
        if not bool(torch.all(values == 0).item()) or not bool(
            torch.all(reference_values == 0).item()
        ):
            raise StructuredProbeError("anchored residual value is not zero")
        expert_loss = F.cross_entropy(
            candidate[:MIXED_EXPERT_BATCH_SIZE],
            _to_device(expert.expert_action, device),
        )
        preference_loss, preference_accuracy = preference_pairwise_objective(
            candidate[MIXED_EXPERT_BATCH_SIZE:],
            _to_device(preference.preference_actions, device),
            _to_device(preference.rank_ordinals, device),
            _to_device(preference.totals, device),
            _to_device(preference.preference_mask, device),
        )
        reference_kl = _reference_divergence(reference, candidate).mean()
        total = _residual_objective(
            expert_loss,
            preference_loss,
            reference_kl,
            recipe,
        )
        total.backward()
        gradient_norm = torch.nn.utils.clip_grad_norm_(
            trainable, GRADIENT_CLIP
        )
        if not all(
            bool(torch.isfinite(value).item())
            for value in (
                total,
                expert_loss,
                preference_loss,
                preference_accuracy,
                reference_kl,
                gradient_norm,
            )
        ):
            raise StructuredProbeError("anchored residual is non-finite")
        optimizer.step()
        if update + 1 in ENDPOINTS:
            metrics = _evaluate_candidate(compiled, controls)
            endpoint = {
                "update": update + 1,
                **metrics,
                "residual_scale": float(model.residual_scale().detach().cpu()),
                "gates": _endpoint_gates(baseline, metrics),
                "model_state_sha256": semantic_state_sha256(model.state_dict()),
                "last_train": {
                    "total_loss": float(total.detach().cpu()),
                    "expert_loss": float(expert_loss.detach().cpu()),
                    "preference_loss": float(preference_loss.detach().cpu()),
                    "preference_accuracy": float(preference_accuracy.detach().cpu()),
                    "reference_kl": float(reference_kl.detach().cpu()),
                },
            }
            endpoints.append(endpoint)
            print(
                f"anchored prototype repetition {repetition} residual "
                f"{update + 1}/{RESIDUAL_UPDATES} "
                f"passed={endpoint['gates']['passed']}"
            )

    eligible = [endpoint for endpoint in endpoints if endpoint["gates"]["passed"]]
    selected = None
    if eligible:
        selected_endpoint = min(
            eligible,
            key=lambda endpoint: (
                endpoint["teacher"]["pairwise_loss"],
                -endpoint["teacher"]["pairwise_accuracy"],
                endpoint["update"],
            ),
        )
        selected = {
            "update": selected_endpoint["update"],
            "residual_scale": selected_endpoint["residual_scale"],
            "model_state_sha256": selected_endpoint["model_state_sha256"],
        }
    if (
        repetition == 1
        and time.monotonic() - probe_started > FIRST_RUN_DEADLINE_SECONDS
    ):
        raise StructuredProbeError("anchored prototype missed first-run deadline")
    torch.cuda.synchronize()
    evidence = {
        "repetition": repetition,
        "pretrain_state_sha256": pretrain_state_sha256,
        "pretrain_control": pretrain_control,
        "parent_model_state_sha256": semantic_state_sha256(model.parent.state_dict()),
        "parent_parameters": parameter_count(model.parent),
        "residual_parameters": parameter_count(model.residual),
        "trainable_parameters": sum(p.numel() for p in trainable),
        "endpoints": endpoints,
        "selected": selected,
        "elapsed_seconds": time.monotonic() - started,
        "peak_cuda_bytes": torch.cuda.max_memory_allocated(),
    }
    return evidence, model


def _reproducible_view(run: Mapping[str, object]) -> dict[str, object]:
    return {
        key: value
        for key, value in run.items()
        if key not in {"repetition", "elapsed_seconds", "peak_cuda_bytes"}
    }


def run_probe(
    *,
    output: Path,
    recipe: AnchoredStructuredProbeRecipe = DEFAULT_PROBE_RECIPE,
) -> int:
    output = output.resolve()
    if output.exists():
        raise StructuredProbeError("anchored prototype output already exists")
    started = time.monotonic()
    output.mkdir(parents=True, mode=0o700)
    output.chmod(0o700)
    try:
        source = _source_identity()
        if not torch.cuda.is_available():
            raise StructuredProbeError("anchored prototype requires CUDA")
        torch.use_deterministic_algorithms(True)
        configure_fp32_tf32()
        bga_split = _sealed_json(BGA_SPLIT_PATH, EXPECTED_BGA_SPLIT_SHA256)
        _sealed_json(CORPUS_ROOT / "manifest.json", EXPECTED_CORPUS_SHA256)
        _sealed_json(PREFERENCE_ROOT / "manifest.json", EXPECTED_PREFERENCE_SHA256)
        corpus = MappedDemonstrationCorpus(CORPUS_ROOT)
        preferences = MappedPreferenceCorpus(PREFERENCE_ROOT)
        device = torch.device("cuda")
        controls = _control_batches(
            corpus=corpus,
            bga_split=bga_split,
            preferences=preferences,
            device=device,
        )
        baseline_parent = _load_bundle_model(PARENT_BUNDLE).to(device).eval()
        baseline = _evaluate_baseline(baseline_parent, controls)
        if baseline != EXPECTED_BASELINE:
            raise StructuredProbeError("anchored baseline identity differs")
        runs = []
        for repetition in (1, 2):
            torch.cuda.reset_peak_memory_stats()
            evidence, _ = _run_once(
                corpus=corpus,
                bga_split=bga_split,
                preferences=preferences,
                controls=controls,
                baseline=baseline,
                device=device,
                repetition=repetition,
                probe_started=started,
                recipe=recipe,
            )
            runs.append(evidence)
    except Exception as error:
        failure = {
            "contract_id": recipe.contract_id,
            "schema_version": 1,
            "error_type": type(error).__name__,
            "error": str(error),
            "elapsed_seconds": time.monotonic() - started,
        }
        failure["failure_sha256"] = semantic_sha256(failure)
        _write_json_once(output / "failure.json", failure)
        raise

    reproducible = _reproducible_view(runs[0]) == _reproducible_view(runs[1])
    passed = reproducible and runs[0]["selected"] is not None
    report: dict[str, object] = {
        "contract_id": recipe.contract_id,
        "schema_version": 1,
        **source,
        "inputs": {
            "demonstration_corpus_sha256": EXPECTED_CORPUS_SHA256,
            "bga_split_sha256": EXPECTED_BGA_SPLIT_SHA256,
            "preference_index_sha256": EXPECTED_PREFERENCE_SHA256,
            "parent_bundle_sha256": EXPECTED_PARENT_BUNDLE_SHA256,
            "parent_model_state_sha256": EXPECTED_PARENT_MODEL_STATE_SHA256,
            "action_descriptor_sha256": EXPECTED_ACTION_DESCRIPTOR_SHA256,
            "model_architecture": MODEL_ARCHITECTURE,
        },
        "isolation": {
            "bga_payload_partitions_read": ["update", "control"],
            "preference_payload_partitions_read": ["update", "control"],
            "partition_metadata_read": True,
            "audit_payload_read": False,
            "strength_roots_read": False,
            "selection_read": False,
            "validation_read": False,
            "test_read": False,
            "new_logical_games_generated": False,
            "replay_refetched": False,
        },
        "training": {
            "run_seed": RUN_SEED,
            "pretrain_updates": PRETRAIN_UPDATES,
            "pretrain_batch_size": PRETRAIN_BATCH_SIZE,
            "pretrain_learning_rate": PRETRAIN_LEARNING_RATE,
            "residual_updates": RESIDUAL_UPDATES,
            "mixed_expert_batch_size": MIXED_EXPERT_BATCH_SIZE,
            "mixed_preference_batch_size": MIXED_PREFERENCE_BATCH_SIZE,
            "expert_loss_weight": recipe.expert_loss_weight,
            "preference_loss_weight": recipe.preference_loss_weight,
            "preference_stream": recipe.preference_stream,
            "pretrain_pairwise_accuracy_tolerance": (
                recipe.pretrain_pairwise_accuracy_tolerance
            ),
            "residual_learning_rate": RESIDUAL_LEARNING_RATE,
            "scale_learning_rate": SCALE_LEARNING_RATE,
            "maximum_residual_scale": MAX_RESIDUAL_SCALE,
            "reference_kl_weight": REFERENCE_KL_WEIGHT,
            "weight_decay": WEIGHT_DECAY,
            "gradient_clip": GRADIENT_CLIP,
            "endpoints": list(ENDPOINTS),
            "torch_compile_fullgraph": True,
            "first_progress_deadline_seconds": FIRST_PROGRESS_DEADLINE_SECONDS,
            "first_run_deadline_seconds": FIRST_RUN_DEADLINE_SECONDS,
            "total_deadline_seconds": TOTAL_DEADLINE_SECONDS,
        },
        "baseline": baseline,
        "reproducible": reproducible,
        "runs": runs,
        "runtime": {
            "elapsed_seconds": time.monotonic() - started,
            "snapshot": runtime_snapshot(),
        },
        "verdict": "GO" if passed else "NO-GO",
        "reason": (
            f"{recipe.verdict_subject} passed historical development gates"
            if passed
            else f"{recipe.verdict_subject} failed a historical development gate"
        ),
    }
    report["report_sha256"] = semantic_sha256(report)
    _write_json_once(output / "report.json", report)
    print(json.dumps(report, indent=2, sort_keys=True))
    return 0


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, required=True)
    arguments = parser.parse_args()
    return run_probe(output=arguments.output)


if __name__ == "__main__":
    raise SystemExit(main())
