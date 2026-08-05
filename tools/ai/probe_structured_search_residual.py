#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path
from typing import Mapping, Sequence

import torch
from torch.nn import functional as F


ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


from tools.ai.neural_search.anchored_structured import (  # noqa: E402
    MAX_RESIDUAL_SCALE,
    MODEL_ARCHITECTURE,
    AnchoredStructuredPolicy,
)
from tools.ai.neural_search.demonstrations import (  # noqa: E402
    MappedDemonstrationCorpus,
)
from tools.ai.neural_search.model import parameter_count  # noqa: E402
from tools.ai.neural_search.preference_distillation import (  # noqa: E402
    EXPECTED_PARENT_BUNDLE_SHA256,
    EXPECTED_PARENT_MODEL_STATE_SHA256,
    EXPECTED_SELF_PLAY_ROWS,
    EXPECTED_SELF_PLAY_SHA256,
    EXPECTED_SOURCE_BUNDLES,
    MappedPreferenceCorpus,
    _load_bundle_model,
    preference_pairwise_objective,
)
from tools.ai.neural_search.runtime import (  # noqa: E402
    configure_fp32_tf32,
    runtime_snapshot,
)
from tools.ai.neural_search.selfplay import MappedSelfPlayWindow  # noqa: E402
from tools.ai.neural_search.split import semantic_sha256  # noqa: E402
from tools.ai.neural_search.structured_model import (  # noqa: E402
    EXPECTED_ACTION_DESCRIPTOR_SHA256,
    create_structured_action_policy,
)
from tools.ai.neural_search.structured_search_residual import (  # noqa: E402
    CONTRACT_ID,
    CONTROL_ROWS_PER_GENERATION,
    EXPERT_LOSS_WEIGHT,
    REFERENCE_KL_WEIGHT,
    REPORT_CONTRACT_ID,
    ROWS_PER_GENERATION_PER_UPDATE,
    VISIT_CONTROL_STREAM,
    VISIT_LOSS_WEIGHT,
    VISIT_UPDATE_STREAM,
    balanced_partition_references,
    endpoint_gates,
    partition_samplers,
    residual_objective,
    visit_cross_entropy,
)
from tools.ai.neural_search.warmstart import semantic_state_sha256  # noqa: E402
from tools.ai.probe_anchored_structured_policy import (  # noqa: E402
    ENDPOINTS,
    EXPECTED_BASELINE,
    EXPECTED_PRETRAIN_CONTROL,
    FIRST_PROGRESS_DEADLINE_SECONDS,
    MIXED_EXPERT_BATCH_SIZE,
    PARENT_BUNDLE,
    PRETRAIN_BATCH_SIZE,
    PRETRAIN_LEARNING_RATE,
    PRETRAIN_UPDATES,
    RESIDUAL_LEARNING_RATE,
    RESIDUAL_UPDATES,
    SCALE_LEARNING_RATE,
    WEIGHT_DECAY,
    GRADIENT_CLIP,
    _control_batches,
    _demonstration_sampler,
    _finite_metrics,
    _pretrain_control_matches,
    _reference_divergence,
)
from tools.ai.probe_structured_action_policy import (  # noqa: E402
    BGA_SPLIT_PATH,
    CORPUS_ROOT,
    EXPECTED_BGA_SPLIT_SHA256,
    EXPECTED_CORPUS_SHA256,
    EXPECTED_PREFERENCE_SHA256,
    PREFERENCE_ROOT,
    RUN_SEED,
    StructuredProbeError,
    _sealed_json,
    _source_identity,
    _to_device,
    _write_json_once,
)


SELF_PLAY_BASE = ROOT / (
    "artifacts/ai-training/rapid-da-is-exit-v2/seed-20260803-v3/generations"
)
SELF_PLAY_ROOTS = {
    generation: SELF_PLAY_BASE
    / f"generation-{generation:06d}"
    / "self-play"
    for generation in (1, 2, 3, 4)
}
CONTROL_SAMPLES = CONTROL_ROWS_PER_GENERATION * 4
CONTROL_CHUNK_SIZE = 256
TOTAL_DEADLINE_SECONDS = 600


def _deadline(started: float) -> None:
    if time.monotonic() - started > TOTAL_DEADLINE_SECONDS:
        raise StructuredProbeError(
            "structured search residual missed total deadline"
        )


def _load_self_play() -> MappedSelfPlayWindow:
    window = MappedSelfPlayWindow(
        [SELF_PLAY_ROOTS[generation] for generation in (1, 2, 3, 4)],
        verify_hashes=True,
    )
    for generation, mapped in window.generations.items():
        manifest = mapped.manifest
        if (
            manifest.get("manifest_sha256")
            != EXPECTED_SELF_PLAY_SHA256[generation]
            or manifest.get("collection_generation") != generation
            or manifest.get("source_bundle_sha256")
            != EXPECTED_SOURCE_BUNDLES[generation]
            or manifest.get("admission", {}).get("games") != 256
            or manifest.get("admission", {}).get("decisions")
            != EXPECTED_SELF_PLAY_ROWS[generation]
            or manifest.get("training_shard", {}).get("policy_target")
            != "visit_count_divided_by_256"
        ):
            raise StructuredProbeError(
                f"structured search self-play generation {generation} differs"
            )
    return window


def _search_control_batches(
    self_play: MappedSelfPlayWindow,
    *,
    device: torch.device,
) -> tuple[dict[str, torch.Tensor], ...]:
    samplers = partition_samplers(
        self_play,
        partition="control",
        stream=VISIT_CONTROL_STREAM,
    )
    references = balanced_partition_references(
        samplers,
        start_counter=0,
        rows_per_generation=CONTROL_ROWS_PER_GENERATION,
    )
    chunks = []
    for start in range(0, len(references), CONTROL_CHUNK_SIZE):
        batch = self_play.policy_batch(
            references[start : start + CONTROL_CHUNK_SIZE]
        )
        chunks.append(
            {
                "information": _to_device(batch[0], device),
                "legal": _to_device(batch[1], device),
                "visits": _to_device(batch[2], device),
            }
        )
    if sum(int(chunk["information"].shape[0]) for chunk in chunks) != CONTROL_SAMPLES:
        raise StructuredProbeError("structured search control count differs")
    return tuple(chunks)


def _evaluate(
    model,
    parent,
    batches: Mapping[str, Sequence[Mapping[str, torch.Tensor]]],
) -> dict[str, object]:
    model.eval()
    parent.eval()
    bga_loss = 0.0
    bga_correct = 0
    bga_kl = 0.0
    bga_changed = 0
    bga_samples = 0
    teacher_loss = 0.0
    teacher_accuracy = 0.0
    teacher_top1 = 0
    teacher_kl = 0.0
    teacher_changed = 0
    teacher_samples = 0
    search_loss = 0.0
    search_top1 = 0
    search_kl = 0.0
    search_changed = 0
    search_samples = 0
    with torch.inference_mode():
        for batch in batches["bga"]:
            candidate, values = model(batch["information"], batch["legal"])
            reference, reference_values = parent(
                batch["information"], batch["legal"]
            )
            if not bool(torch.all(values == 0).item()) or not bool(
                torch.all(reference_values == 0).item()
            ):
                raise StructuredProbeError(
                    "structured search BGA value is not frozen zero"
                )
            count = int(batch["action"].shape[0])
            bga_loss += float(
                F.cross_entropy(
                    candidate,
                    batch["action"],
                    reduction="sum",
                ).cpu()
            )
            bga_correct += int(
                (candidate.argmax(dim=1) == batch["action"]).sum().item()
            )
            bga_kl += float(
                _reference_divergence(reference, candidate).sum().cpu()
            )
            bga_changed += int(
                (candidate.argmax(dim=1) != reference.argmax(dim=1))
                .sum()
                .item()
            )
            bga_samples += count
        for batch in batches["preference"]:
            candidate, values = model(batch["information"], batch["legal"])
            reference, reference_values = parent(
                batch["information"], batch["legal"]
            )
            if not bool(torch.all(values == 0).item()) or not bool(
                torch.all(reference_values == 0).item()
            ):
                raise StructuredProbeError(
                    "structured search teacher value is not frozen zero"
                )
            loss, accuracy = preference_pairwise_objective(
                candidate,
                batch["actions"],
                batch["ranks"],
                batch["totals"],
                batch["mask"],
            )
            count = int(batch["teacher"].shape[0])
            teacher_loss += float(loss.cpu()) * count
            teacher_accuracy += float(accuracy.cpu()) * count
            teacher_top1 += int(
                (candidate.argmax(dim=1) == batch["teacher"]).sum().item()
            )
            teacher_kl += float(
                _reference_divergence(reference, candidate).sum().cpu()
            )
            teacher_changed += int(
                (candidate.argmax(dim=1) != reference.argmax(dim=1))
                .sum()
                .item()
            )
            teacher_samples += count
        for batch in batches["search"]:
            candidate, values = model(batch["information"], batch["legal"])
            reference, reference_values = parent(
                batch["information"], batch["legal"]
            )
            if not bool(torch.all(values == 0).item()) or not bool(
                torch.all(reference_values == 0).item()
            ):
                raise StructuredProbeError(
                    "structured search control value is not frozen zero"
                )
            count = int(batch["visits"].shape[0])
            search_loss += float(
                visit_cross_entropy(
                    candidate,
                    batch["legal"],
                    batch["visits"],
                    reduction="sum",
                ).cpu()
            )
            search_top1 += int(
                (candidate.argmax(dim=1) == batch["visits"].argmax(dim=1))
                .sum()
                .item()
            )
            search_kl += float(
                _reference_divergence(reference, candidate).sum().cpu()
            )
            search_changed += int(
                (candidate.argmax(dim=1) != reference.argmax(dim=1))
                .sum()
                .item()
            )
            search_samples += count
    result = {
        "bga": {
            "nll": bga_loss / bga_samples,
            "accuracy": bga_correct / bga_samples,
            "reference_kl": bga_kl / bga_samples,
            "argmax_changed": bga_changed / bga_samples,
            "samples": bga_samples,
        },
        "teacher": {
            "pairwise_loss": teacher_loss / teacher_samples,
            "pairwise_accuracy": teacher_accuracy / teacher_samples,
            "top1_accuracy": teacher_top1 / teacher_samples,
            "reference_kl": teacher_kl / teacher_samples,
            "argmax_changed": teacher_changed / teacher_samples,
            "samples": teacher_samples,
        },
        "search": {
            "visit_loss": search_loss / search_samples,
            "top1_accuracy": search_top1 / search_samples,
            "reference_kl": search_kl / search_samples,
            "argmax_changed": search_changed / search_samples,
            "samples": search_samples,
        },
    }
    if not _finite_metrics(result):
        raise StructuredProbeError(
            "structured search control metric is non-finite"
        )
    return result


def _expected_baseline_matches(actual: Mapping[str, object]) -> bool:
    return (
        actual["bga"] == EXPECTED_BASELINE["bga"]
        and actual["teacher"] == EXPECTED_BASELINE["teacher"]
        and actual["search"]["samples"] == CONTROL_SAMPLES
        and actual["search"]["reference_kl"] == 0.0
        and actual["search"]["argmax_changed"] == 0.0
        and math.isfinite(float(actual["search"]["visit_loss"]))
        and 0.0 <= float(actual["search"]["top1_accuracy"]) <= 1.0
    )


def _run_once(
    *,
    corpus: MappedDemonstrationCorpus,
    bga_split: Mapping[str, object],
    self_play: MappedSelfPlayWindow,
    controls: Mapping[str, Sequence[Mapping[str, torch.Tensor]]],
    baseline: Mapping[str, object],
    device: torch.device,
    repetition: int,
    probe_started: float,
) -> dict[str, object]:
    torch.manual_seed(RUN_SEED)
    torch.cuda.manual_seed_all(RUN_SEED)
    structured = create_structured_action_policy().to(device)
    compiled_structured = torch.compile(structured, fullgraph=True)
    expert_sampler = _demonstration_sampler(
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
        _deadline(probe_started)
        batch = corpus.batch(
            expert_sampler.sample_batch(
                update * PRETRAIN_BATCH_SIZE,
                PRETRAIN_BATCH_SIZE,
            )
        )
        information = _to_device(batch.information_state, device)
        legal = _to_device(batch.legal_mask, device)
        action = _to_device(batch.expert_action, device)
        structured.train()
        optimizer.zero_grad(set_to_none=True)
        logits, values = compiled_structured(information, legal)
        if not bool(torch.all(values == 0).item()):
            raise StructuredProbeError(
                "structured search pretrain value is not zero"
            )
        loss = F.cross_entropy(logits, action)
        loss.backward()
        gradient_norm = torch.nn.utils.clip_grad_norm_(
            structured.parameters(), GRADIENT_CLIP
        )
        if not bool(torch.isfinite(loss).item()) or not bool(
            torch.isfinite(gradient_norm).item()
        ):
            raise StructuredProbeError(
                "structured search pretrain is non-finite"
            )
        optimizer.step()
        if update + 1 in (64, 128, 192, 256):
            if (
                repetition == 1
                and update + 1 == 64
                and time.monotonic() - probe_started
                > FIRST_PROGRESS_DEADLINE_SECONDS
            ):
                raise StructuredProbeError(
                    "structured search missed first progress deadline"
                )
            print(
                f"structured search repetition {repetition} pretrain "
                f"{update + 1}/{PRETRAIN_UPDATES}"
            )
    pretrain_state_sha256 = semantic_state_sha256(structured.state_dict())
    pretrain_control = {
        key: value
        for key, value in _evaluate(
            compiled_structured,
            compiled_structured,
            controls,
        ).items()
        if key in {"bga", "teacher"}
    }
    pretrain_behavior = {
        "bga": {
            key: value
            for key, value in pretrain_control["bga"].items()
            if key in {"nll", "accuracy", "samples"}
        },
        "teacher": {
            key: value
            for key, value in pretrain_control["teacher"].items()
            if key
            in {
                "pairwise_loss",
                "pairwise_accuracy",
                "top1_accuracy",
                "samples",
            }
        },
    }
    if not _pretrain_control_matches(
        pretrain_behavior,
        pairwise_accuracy_tolerance=1.0 / CONTROL_SAMPLES,
    ):
        raise StructuredProbeError(
            "structured search pretrain behavior differs: "
            + json.dumps(pretrain_behavior, sort_keys=True)
        )

    parent = _load_bundle_model(PARENT_BUNDLE).to(device).eval()
    parent_state_before = semantic_state_sha256(parent.state_dict())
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
    search_samplers = partition_samplers(
        self_play,
        partition="update",
        stream=VISIT_UPDATE_STREAM,
    )
    endpoints = []
    for update in range(RESIDUAL_UPDATES):
        _deadline(probe_started)
        expert = corpus.batch(
            expert_sampler.sample_batch(
                PRETRAIN_UPDATES * PRETRAIN_BATCH_SIZE
                + update * MIXED_EXPERT_BATCH_SIZE,
                MIXED_EXPERT_BATCH_SIZE,
            )
        )
        search_references = balanced_partition_references(
            search_samplers,
            start_counter=update * ROWS_PER_GENERATION_PER_UPDATE,
            rows_per_generation=ROWS_PER_GENERATION_PER_UPDATE,
        )
        search = self_play.policy_batch(search_references)
        information = torch.cat(
            (
                _to_device(expert.information_state, device),
                _to_device(search[0], device),
            )
        )
        legal = torch.cat(
            (
                _to_device(expert.legal_mask, device),
                _to_device(search[1], device),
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
            raise StructuredProbeError(
                "structured search residual value is not zero"
            )
        expert_loss = F.cross_entropy(
            candidate[:MIXED_EXPERT_BATCH_SIZE],
            _to_device(expert.expert_action, device),
        )
        search_legal = legal[MIXED_EXPERT_BATCH_SIZE:]
        visit_loss = visit_cross_entropy(
            candidate[MIXED_EXPERT_BATCH_SIZE:],
            search_legal,
            _to_device(search[2], device),
        )
        reference_kl = _reference_divergence(reference, candidate).mean()
        total = residual_objective(expert_loss, visit_loss, reference_kl)
        total.backward()
        gradient_norm = torch.nn.utils.clip_grad_norm_(
            trainable, GRADIENT_CLIP
        )
        if not all(
            bool(torch.isfinite(value).item())
            for value in (
                total,
                expert_loss,
                visit_loss,
                reference_kl,
                gradient_norm,
            )
        ):
            raise StructuredProbeError(
                "structured search residual is non-finite"
            )
        optimizer.step()
        if update + 1 in ENDPOINTS:
            metrics = _evaluate(compiled, model.parent, controls)
            endpoint = {
                "update": update + 1,
                **metrics,
                "residual_scale": float(
                    model.residual_scale().detach().cpu()
                ),
                "gates": endpoint_gates(baseline, metrics),
                "model_state_sha256": semantic_state_sha256(
                    model.state_dict()
                ),
                "last_train": {
                    "total_loss": float(total.detach().cpu()),
                    "expert_loss": float(expert_loss.detach().cpu()),
                    "visit_loss": float(visit_loss.detach().cpu()),
                    "reference_kl": float(reference_kl.detach().cpu()),
                    "gradient_norm": float(gradient_norm.detach().cpu()),
                },
            }
            endpoints.append(endpoint)
            print(
                f"structured search repetition {repetition} residual "
                f"{update + 1}/{RESIDUAL_UPDATES} "
                f"passed={endpoint['gates']['passed']}"
            )
    if semantic_state_sha256(model.parent.state_dict()) != parent_state_before:
        raise StructuredProbeError("structured search changed the frozen parent")
    eligible = [endpoint for endpoint in endpoints if endpoint["gates"]["passed"]]
    selected = None
    if eligible:
        selected_endpoint = min(
            eligible,
            key=lambda endpoint: (
                endpoint["search"]["visit_loss"],
                -endpoint["search"]["top1_accuracy"],
                endpoint["bga"]["nll"],
                endpoint["update"],
            ),
        )
        selected = {
            "update": selected_endpoint["update"],
            "residual_scale": selected_endpoint["residual_scale"],
            "model_state_sha256": selected_endpoint["model_state_sha256"],
        }
    torch.cuda.synchronize()
    return {
        "repetition": repetition,
        "pretrain_state_sha256": pretrain_state_sha256,
        "pretrain_control": pretrain_behavior,
        "parent_model_state_sha256": parent_state_before,
        "parent_parameters": parameter_count(model.parent),
        "residual_parameters": parameter_count(model.residual),
        "trainable_parameters": sum(parameter.numel() for parameter in trainable),
        "endpoints": endpoints,
        "selected": selected,
        "elapsed_seconds": time.monotonic() - started,
        "peak_cuda_bytes": torch.cuda.max_memory_allocated(),
    }


def _reproducible_view(run: Mapping[str, object]) -> dict[str, object]:
    return {
        key: value
        for key, value in run.items()
        if key not in {"repetition", "elapsed_seconds", "peak_cuda_bytes"}
    }


def run_probe(*, output: Path) -> int:
    output = output.resolve()
    if output.exists():
        raise StructuredProbeError(
            "structured search residual output already exists"
        )
    started = time.monotonic()
    output.mkdir(parents=True, mode=0o700)
    output.chmod(0o700)
    try:
        source = _source_identity()
        if not torch.cuda.is_available():
            raise StructuredProbeError(
                "structured search residual requires CUDA"
            )
        torch.use_deterministic_algorithms(True)
        configure_fp32_tf32()
        bga_split = _sealed_json(BGA_SPLIT_PATH, EXPECTED_BGA_SPLIT_SHA256)
        _sealed_json(CORPUS_ROOT / "manifest.json", EXPECTED_CORPUS_SHA256)
        _sealed_json(PREFERENCE_ROOT / "manifest.json", EXPECTED_PREFERENCE_SHA256)
        corpus = MappedDemonstrationCorpus(CORPUS_ROOT)
        preferences = MappedPreferenceCorpus(PREFERENCE_ROOT)
        self_play = _load_self_play()
        device = torch.device("cuda")
        controls = _control_batches(
            corpus=corpus,
            bga_split=bga_split,
            preferences=preferences,
            device=device,
        )
        controls["search"] = _search_control_batches(
            self_play,
            device=device,
        )
        baseline_parent = _load_bundle_model(PARENT_BUNDLE).to(device).eval()
        baseline = _evaluate(baseline_parent, baseline_parent, controls)
        if not _expected_baseline_matches(baseline):
            raise StructuredProbeError(
                "structured search baseline identity differs"
            )
        runs = []
        for repetition in (1, 2):
            torch.cuda.reset_peak_memory_stats()
            runs.append(
                _run_once(
                    corpus=corpus,
                    bga_split=bga_split,
                    self_play=self_play,
                    controls=controls,
                    baseline=baseline,
                    device=device,
                    repetition=repetition,
                    probe_started=started,
                )
            )
        _deadline(started)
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

    reproducible = _reproducible_view(runs[0]) == _reproducible_view(runs[1])
    passed = reproducible and runs[0]["selected"] is not None
    report: dict[str, object] = {
        "contract_id": REPORT_CONTRACT_ID,
        "schema_version": 1,
        **source,
        "inputs": {
            "demonstration_corpus_sha256": EXPECTED_CORPUS_SHA256,
            "bga_split_sha256": EXPECTED_BGA_SPLIT_SHA256,
            "preference_control_sha256": EXPECTED_PREFERENCE_SHA256,
            "parent_bundle_sha256": EXPECTED_PARENT_BUNDLE_SHA256,
            "parent_model_state_sha256": EXPECTED_PARENT_MODEL_STATE_SHA256,
            "self_play_manifest_sha256": {
                str(generation): EXPECTED_SELF_PLAY_SHA256[generation]
                for generation in (1, 2, 3, 4)
            },
            "self_play_source_bundle_sha256": {
                str(generation): EXPECTED_SOURCE_BUNDLES[generation]
                for generation in (1, 2, 3, 4)
            },
            "action_descriptor_sha256": EXPECTED_ACTION_DESCRIPTOR_SHA256,
            "model_architecture": MODEL_ARCHITECTURE,
        },
        "isolation": {
            "bga_payload_partitions_read": ["update", "control"],
            "teacher_payload_partitions_read": ["control"],
            "self_play_payload_partitions_read": ["update", "control"],
            "audit_payload_read": False,
            "terminal_return_target_read": False,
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
            "mixed_visit_batch_size": ROWS_PER_GENERATION_PER_UPDATE * 4,
            "visit_rows_per_generation_per_update": (
                ROWS_PER_GENERATION_PER_UPDATE
            ),
            "expert_loss_weight": EXPERT_LOSS_WEIGHT,
            "visit_loss_weight": VISIT_LOSS_WEIGHT,
            "reference_kl_weight": REFERENCE_KL_WEIGHT,
            "visit_update_stream": VISIT_UPDATE_STREAM,
            "visit_control_stream": VISIT_CONTROL_STREAM,
            "residual_learning_rate": RESIDUAL_LEARNING_RATE,
            "scale_learning_rate": SCALE_LEARNING_RATE,
            "maximum_residual_scale": MAX_RESIDUAL_SCALE,
            "weight_decay": WEIGHT_DECAY,
            "gradient_clip": GRADIENT_CLIP,
            "endpoints": list(ENDPOINTS),
            "control_samples": CONTROL_SAMPLES,
            "torch_compile_fullgraph": True,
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
            "structured search-policy residual passed all preregistered control gates"
            if passed
            else "structured search-policy residual failed a preregistered control gate"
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
