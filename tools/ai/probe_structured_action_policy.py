#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import math
import os
import subprocess
import sys
import time
from pathlib import Path
from typing import Mapping, Sequence

import torch
from torch.nn import functional as F


ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from tools.ai.neural_search.demonstrations import (  # noqa: E402
    MappedDemonstrationCorpus,
)
from tools.ai.neural_search.model import parameter_count  # noqa: E402
from tools.ai.neural_search.preference_distillation import (  # noqa: E402
    MappedPreferenceCorpus,
    preference_pairwise_objective,
)
from tools.ai.neural_search.runtime import (  # noqa: E402
    configure_fp32_tf32,
    runtime_snapshot,
)
from tools.ai.neural_search.sampling import (  # noqa: E402
    DemonstrationGame,
    DemonstrationSampler,
    _uniform_index,
)
from tools.ai.neural_search.split import semantic_sha256  # noqa: E402
from tools.ai.neural_search.structured_model import (  # noqa: E402
    EXPECTED_ACTION_DESCRIPTOR_SHA256,
    MODEL_ARCHITECTURE,
    StructuredActionPolicy,
    create_action_descriptors,
)
from tools.ai.neural_search.warmstart import (  # noqa: E402
    semantic_state_sha256,
)


CORPUS_ROOT = ROOT / (
    "artifacts/ai-training/rapid-da-is-exit-v1/"
    "demonstration-train-index-v1"
)
BGA_SPLIT_PATH = ROOT / (
    "artifacts/ai-training/rapid-v15-one-step-preference/"
    "seed-20260803-v1/training/bga-split.json"
)
PREFERENCE_ROOT = ROOT / (
    "artifacts/ai-training/rapid-v15-one-step-preference/"
    "seed-20260803-v1/teacher/update-control-index"
)
EXPECTED_CORPUS_SHA256 = (
    "d60bb46b0674ad125bb521558ed80093677e89bfc441e116fa32009306bdaed1"
)
EXPECTED_BGA_SPLIT_SHA256 = (
    "dcea2713d9be42063f7b19990a6fd9a9f0cd286ebb9f93c01c6d6e7c285c25dd"
)
EXPECTED_PREFERENCE_SHA256 = (
    "ef063cb64283ac7cc33bd255b2d2ab863ad5fa9a213346352213deeeae826b34"
)
PROBE_CONTRACT_ID = "rapid-v17-structured-action-prototype-v2"
RUN_SEED = 20_260_805
EXPERT_BATCH_SIZE = 256
EXPERT_UPDATES = 256
MIXED_EXPERT_BATCH_SIZE = 128
MIXED_PREFERENCE_BATCH_SIZE = 128
PREFERENCE_ROWS_PER_GENERATION = MIXED_PREFERENCE_BATCH_SIZE // 4
PREFERENCE_UPDATES = 64
PREFERENCE_GENERATIONS = (1, 2, 3, 4)
ENDPOINTS = (8, 16, 32, 64)
CONTROL_SAMPLES = 2_048
CONTROL_CHUNK_SIZE = 256
EXPERT_LEARNING_RATE = 3.0e-4
PREFERENCE_LEARNING_RATE = 1.0e-4
WEIGHT_DECAY = 1.0e-4
GRADIENT_CLIP = 1.0
FIRST_PROGRESS_DEADLINE_SECONDS = 45
WARMSTART_DEADLINE_SECONDS = 180
TOTAL_DEADLINE_SECONDS = 480


class StructuredProbeError(RuntimeError):
    pass


def _sealed_json(path: Path, expected: str) -> dict[str, object]:
    value = json.loads(path.read_text(encoding="utf-8"))
    claimed = value.get("manifest_sha256")
    identity = {key: item for key, item in value.items() if key != "manifest_sha256"}
    if claimed != expected or semantic_sha256(identity) != expected:
        raise StructuredProbeError(f"prototype input identity differs: {path}")
    return value


def _write_json_once(path: Path, value: object) -> None:
    descriptor = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
    with os.fdopen(descriptor, "w", encoding="utf-8") as target:
        target.write(json.dumps(value, ensure_ascii=False, indent=2, sort_keys=True))
        target.write("\n")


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
        raise StructuredProbeError("prototype requires a clean source commit")
    return {"source_commit": commit, "clean_worktree": True}


def _to_device(value, device: torch.device) -> torch.Tensor:
    return torch.from_numpy(value).to(device)


def _demonstration_sampler(
    corpus: MappedDemonstrationCorpus,
    split: Mapping[str, object],
    partition: str,
    *,
    stream: str,
) -> DemonstrationSampler:
    groups = set(split.get(partition, []))
    if not groups:
        raise StructuredProbeError("demonstration partition is empty")
    games = [
        DemonstrationGame(
            str(game["group_id"]),
            str(game["game_id"]),
            int(game["decisions"]),
        )
        for game in corpus.manifest["games"]
        if game["group_id"] in groups
    ]
    sampler = DemonstrationSampler(games, run_seed=RUN_SEED, stream=stream)
    if sampler.group_count != len(groups):
        raise StructuredProbeError("demonstration partition group count differs")
    return sampler


def _preference_rows(
    corpus: MappedPreferenceCorpus,
    *,
    partition: str,
    start_counter: int,
    rows_per_generation: int,
    stream: str,
) -> tuple[int, ...]:
    if start_counter < 0 or rows_per_generation < 1:
        raise StructuredProbeError("preference sample range differs")
    result = []
    for generation in PREFERENCE_GENERATIONS:
        rows = corpus.branching_rows_by_generation_partition.get(
            (generation, partition), tuple()
        )
        if not rows:
            raise StructuredProbeError(
                f"preference partition lacks generation {generation}"
            )
        for counter in range(start_counter, start_counter + rows_per_generation):
            result.append(
                rows[
                    _uniform_index(
                        len(rows),
                        domain=f"{stream}:{partition}:{generation}",
                        counter=counter,
                        run_seed=RUN_SEED,
                    )
                ]
            )
    return tuple(result)


def _control_batches(
    *,
    corpus: MappedDemonstrationCorpus,
    bga_split: Mapping[str, object],
    preferences: MappedPreferenceCorpus,
    device: torch.device,
) -> dict[str, tuple[dict[str, torch.Tensor], ...]]:
    sampler = _demonstration_sampler(
        corpus,
        bga_split,
        "control",
        stream="structured-action-prototype-v2:bga-control",
    )
    references = sampler.sample_batch(0, CONTROL_SAMPLES)
    bga_chunks = []
    for start in range(0, CONTROL_SAMPLES, CONTROL_CHUNK_SIZE):
        batch = corpus.batch(references[start : start + CONTROL_CHUNK_SIZE])
        bga_chunks.append(
            {
                "information": _to_device(batch.information_state, device),
                "legal": _to_device(batch.legal_mask, device),
                "action": _to_device(batch.expert_action, device),
            }
        )
    rows = _preference_rows(
        preferences,
        partition="control",
        start_counter=0,
        rows_per_generation=CONTROL_SAMPLES // 4,
        stream="structured-action-prototype-v2:teacher-control",
    )
    preference_chunks = []
    for start in range(0, len(rows), CONTROL_CHUNK_SIZE):
        batch = preferences.batch(rows[start : start + CONTROL_CHUNK_SIZE])
        preference_chunks.append(
            {
                "information": _to_device(batch.information_state, device),
                "legal": _to_device(batch.legal_mask, device),
                "teacher": _to_device(batch.teacher_action, device),
                "actions": _to_device(batch.preference_actions, device),
                "ranks": _to_device(batch.rank_ordinals, device),
                "totals": _to_device(batch.totals, device),
                "mask": _to_device(batch.preference_mask, device),
            }
        )
    return {"bga": tuple(bga_chunks), "preference": tuple(preference_chunks)}


def _evaluate_control(
    model,
    batches: Mapping[str, Sequence[Mapping[str, torch.Tensor]]],
) -> dict[str, object]:
    model.eval()
    bga_loss = 0.0
    bga_correct = 0
    bga_samples = 0
    preference_loss = 0.0
    preference_accuracy = 0.0
    preference_top1 = 0
    preference_samples = 0
    with torch.inference_mode():
        for batch in batches["bga"]:
            logits, values = model(batch["information"], batch["legal"])
            if not bool(torch.all(values == 0).item()):
                raise StructuredProbeError("structured prototype value is not zero")
            count = int(batch["action"].shape[0])
            bga_loss += float(
                F.cross_entropy(logits, batch["action"], reduction="sum").cpu()
            )
            bga_correct += int(
                (logits.argmax(dim=1) == batch["action"]).sum().item()
            )
            bga_samples += count
        for batch in batches["preference"]:
            logits, values = model(batch["information"], batch["legal"])
            if not bool(torch.all(values == 0).item()):
                raise StructuredProbeError("structured prototype value is not zero")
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
            "samples": bga_samples,
        },
        "teacher": {
            "pairwise_loss": preference_loss / preference_samples,
            "pairwise_accuracy": preference_accuracy / preference_samples,
            "top1_accuracy": preference_top1 / preference_samples,
            "samples": preference_samples,
        },
    }
    if not all(
        math.isfinite(float(value))
        for partition in result.values()
        for name, value in partition.items()
        if name != "samples"
    ):
        raise StructuredProbeError("structured prototype metric is non-finite")
    return result


def _endpoint_gates(
    warmstart: Mapping[str, object], endpoint: Mapping[str, object]
) -> dict[str, bool]:
    gates = {
        "teacher_pairwise_loss": endpoint["teacher"]["pairwise_loss"]
        <= warmstart["teacher"]["pairwise_loss"] * 0.95,
        "teacher_pairwise_accuracy": endpoint["teacher"]["pairwise_accuracy"]
        >= warmstart["teacher"]["pairwise_accuracy"] + 0.02,
        "teacher_top1_accuracy": endpoint["teacher"]["top1_accuracy"]
        >= warmstart["teacher"]["top1_accuracy"],
        "bga_nll": endpoint["bga"]["nll"] <= warmstart["bga"]["nll"] + 0.01,
        "bga_accuracy": endpoint["bga"]["accuracy"]
        >= warmstart["bga"]["accuracy"] - 0.005,
    }
    gates["passed"] = all(gates.values())
    return gates


def _run_once(
    *,
    corpus: MappedDemonstrationCorpus,
    bga_split: Mapping[str, object],
    preferences: MappedPreferenceCorpus,
    controls: Mapping[str, Sequence[Mapping[str, torch.Tensor]]],
    device: torch.device,
    repetition: int,
    probe_started: float,
) -> dict[str, object]:
    torch.manual_seed(RUN_SEED)
    torch.cuda.manual_seed_all(RUN_SEED)
    descriptors = create_action_descriptors()
    model = StructuredActionPolicy(descriptors).to(device)
    compiled = torch.compile(model, fullgraph=True)
    expert_sampler = _demonstration_sampler(
        corpus,
        bga_split,
        "update",
        stream="structured-action-prototype-v2:bga-update",
    )
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=EXPERT_LEARNING_RATE,
        betas=(0.9, 0.95),
        weight_decay=WEIGHT_DECAY,
    )
    started = time.monotonic()
    final_expert_loss = None
    for update in range(EXPERT_UPDATES):
        if time.monotonic() - probe_started > TOTAL_DEADLINE_SECONDS:
            raise StructuredProbeError(
                "structured prototype missed total runtime deadline"
            )
        batch = corpus.batch(
            expert_sampler.sample_batch(
                update * EXPERT_BATCH_SIZE, EXPERT_BATCH_SIZE
            )
        )
        information = _to_device(batch.information_state, device)
        legal = _to_device(batch.legal_mask, device)
        action = _to_device(batch.expert_action, device)
        model.train()
        optimizer.zero_grad(set_to_none=True)
        logits, values = compiled(information, legal)
        if not bool(torch.all(values == 0).item()):
            raise StructuredProbeError("expert warm-start value is not zero")
        loss = F.cross_entropy(logits, action)
        loss.backward()
        gradient_norm = torch.nn.utils.clip_grad_norm_(
            model.parameters(), GRADIENT_CLIP
        )
        if not bool(torch.isfinite(loss).item()) or not bool(
            torch.isfinite(gradient_norm).item()
        ):
            raise StructuredProbeError("expert warm-start is non-finite")
        optimizer.step()
        final_expert_loss = float(loss.detach().cpu())
        if update + 1 in (64, 128, 192, 256):
            if (
                repetition == 1
                and update + 1 == 64
                and time.monotonic() - probe_started
                > FIRST_PROGRESS_DEADLINE_SECONDS
            ):
                raise StructuredProbeError(
                    "structured prototype missed first progress deadline"
                )
            print(
                f"structured prototype repetition {repetition} expert "
                f"{update + 1}/{EXPERT_UPDATES}"
            )
    warmstart = _evaluate_control(compiled, controls)
    if (
        repetition == 1
        and time.monotonic() - probe_started > WARMSTART_DEADLINE_SECONDS
    ):
        raise StructuredProbeError(
            "structured prototype missed warm-start feedback deadline"
        )
    warmstart["model_state_sha256"] = semantic_state_sha256(model.state_dict())
    warmstart["final_train_loss"] = final_expert_loss
    warmstart_gates = {
        "bga_nll": warmstart["bga"]["nll"] <= 1.15,
        "bga_accuracy": warmstart["bga"]["accuracy"] >= 0.60,
    }
    warmstart_gates["passed"] = all(warmstart_gates.values())

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=PREFERENCE_LEARNING_RATE,
        betas=(0.9, 0.95),
        weight_decay=WEIGHT_DECAY,
    )
    endpoints = []
    for update in range(PREFERENCE_UPDATES):
        if time.monotonic() - probe_started > TOTAL_DEADLINE_SECONDS:
            raise StructuredProbeError(
                "structured prototype missed total runtime deadline"
            )
        expert = corpus.batch(
            expert_sampler.sample_batch(
                EXPERT_UPDATES * EXPERT_BATCH_SIZE
                + update * MIXED_EXPERT_BATCH_SIZE,
                MIXED_EXPERT_BATCH_SIZE,
            )
        )
        rows = _preference_rows(
            preferences,
            partition="update",
            start_counter=update * PREFERENCE_ROWS_PER_GENERATION,
            rows_per_generation=PREFERENCE_ROWS_PER_GENERATION,
            stream="structured-action-prototype-v2:teacher-update",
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
        optimizer.zero_grad(set_to_none=True)
        logits, values = compiled(information, legal)
        if not bool(torch.all(values == 0).item()):
            raise StructuredProbeError("preference update value is not zero")
        expert_action = _to_device(expert.expert_action, device)
        expert_loss = F.cross_entropy(
            logits[:MIXED_EXPERT_BATCH_SIZE], expert_action
        )
        preference_loss, preference_accuracy = preference_pairwise_objective(
            logits[MIXED_EXPERT_BATCH_SIZE:],
            _to_device(preference.preference_actions, device),
            _to_device(preference.rank_ordinals, device),
            _to_device(preference.totals, device),
            _to_device(preference.preference_mask, device),
        )
        loss = 0.5 * expert_loss + 0.5 * preference_loss
        loss.backward()
        gradient_norm = torch.nn.utils.clip_grad_norm_(
            model.parameters(), GRADIENT_CLIP
        )
        if not all(
            bool(torch.isfinite(value).item())
            for value in (loss, expert_loss, preference_loss, gradient_norm)
        ):
            raise StructuredProbeError("preference update is non-finite")
        optimizer.step()
        if update + 1 in ENDPOINTS:
            metrics = _evaluate_control(compiled, controls)
            endpoint = {
                "update": update + 1,
                **metrics,
                "gates": _endpoint_gates(warmstart, metrics),
                "model_state_sha256": semantic_state_sha256(model.state_dict()),
                "last_train": {
                    "total_loss": float(loss.detach().cpu()),
                    "expert_loss": float(expert_loss.detach().cpu()),
                    "preference_loss": float(preference_loss.detach().cpu()),
                    "preference_accuracy": float(
                        preference_accuracy.detach().cpu()
                    ),
                },
            }
            endpoints.append(endpoint)
            print(
                f"structured prototype repetition {repetition} preference "
                f"{update + 1}/{PREFERENCE_UPDATES} "
                f"passed={endpoint['gates']['passed']}"
            )

    eligible = [endpoint for endpoint in endpoints if endpoint["gates"]["passed"]]
    selected = None
    if eligible:
        selected = min(
            eligible,
            key=lambda endpoint: (
                endpoint["teacher"]["pairwise_loss"],
                -endpoint["teacher"]["pairwise_accuracy"],
                endpoint["update"],
            ),
        )
        selected = {
            "update": selected["update"],
            "model_state_sha256": selected["model_state_sha256"],
        }
    torch.cuda.synchronize()
    return {
        "repetition": repetition,
        "descriptor_contract_sha256": descriptors.contract_sha256,
        "parameters": parameter_count(model),
        "warmstart": warmstart,
        "warmstart_gates": warmstart_gates,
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


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, required=True)
    arguments = parser.parse_args()
    output = arguments.output.resolve()
    if output.exists():
        raise StructuredProbeError("prototype output already exists")
    started = time.monotonic()
    output.mkdir(parents=True, mode=0o700)
    output.chmod(0o700)
    try:
        source = _source_identity()
        if not torch.cuda.is_available():
            raise StructuredProbeError("structured prototype requires CUDA")
        torch.use_deterministic_algorithms(True)
        configure_fp32_tf32()
        bga_split = _sealed_json(BGA_SPLIT_PATH, EXPECTED_BGA_SPLIT_SHA256)
        _sealed_json(CORPUS_ROOT / "manifest.json", EXPECTED_CORPUS_SHA256)
        _sealed_json(
            PREFERENCE_ROOT / "manifest.json", EXPECTED_PREFERENCE_SHA256
        )
        corpus = MappedDemonstrationCorpus(CORPUS_ROOT)
        preferences = MappedPreferenceCorpus(PREFERENCE_ROOT)
        device = torch.device("cuda")
        controls = _control_batches(
            corpus=corpus,
            bga_split=bga_split,
            preferences=preferences,
            device=device,
        )
        runs = []
        for repetition in (1, 2):
            torch.cuda.reset_peak_memory_stats()
            runs.append(
                _run_once(
                    corpus=corpus,
                    bga_split=bga_split,
                    preferences=preferences,
                    controls=controls,
                    device=device,
                    repetition=repetition,
                    probe_started=started,
                )
            )
        if time.monotonic() - started > TOTAL_DEADLINE_SECONDS:
            raise StructuredProbeError(
                "structured prototype missed total runtime deadline"
            )
    except Exception as error:
        failure = {
            "contract_id": PROBE_CONTRACT_ID,
            "schema_version": 1,
            "error_type": type(error).__name__,
            "error": str(error),
            "elapsed_seconds": time.monotonic() - started,
        }
        failure["failure_sha256"] = semantic_sha256(failure)
        _write_json_once(output / "failure.json", failure)
        raise
    reproducible = _reproducible_view(runs[0]) == _reproducible_view(runs[1])
    passed = (
        reproducible
        and runs[0]["warmstart_gates"]["passed"]
        and runs[0]["selected"] is not None
    )
    report: dict[str, object] = {
        "contract_id": PROBE_CONTRACT_ID,
        "schema_version": 1,
        **source,
        "inputs": {
            "demonstration_corpus_sha256": EXPECTED_CORPUS_SHA256,
            "bga_split_sha256": EXPECTED_BGA_SPLIT_SHA256,
            "preference_index_sha256": EXPECTED_PREFERENCE_SHA256,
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
            "expert_updates": EXPERT_UPDATES,
            "expert_batch_size": EXPERT_BATCH_SIZE,
            "expert_learning_rate": EXPERT_LEARNING_RATE,
            "preference_updates": PREFERENCE_UPDATES,
            "mixed_expert_batch_size": MIXED_EXPERT_BATCH_SIZE,
            "mixed_preference_batch_size": MIXED_PREFERENCE_BATCH_SIZE,
            "preference_learning_rate": PREFERENCE_LEARNING_RATE,
            "weight_decay": WEIGHT_DECAY,
            "gradient_clip": GRADIENT_CLIP,
            "endpoints": list(ENDPOINTS),
            "torch_compile_fullgraph": True,
            "first_progress_deadline_seconds": FIRST_PROGRESS_DEADLINE_SECONDS,
            "warmstart_deadline_seconds": WARMSTART_DEADLINE_SECONDS,
            "total_deadline_seconds": TOTAL_DEADLINE_SECONDS,
        },
        "control": {
            "bga_samples": CONTROL_SAMPLES,
            "preference_samples": CONTROL_SAMPLES,
            "chunk_size": CONTROL_CHUNK_SIZE,
        },
        "reproducible": reproducible,
        "runs": runs,
        "runtime": {
            "elapsed_seconds": time.monotonic() - started,
            "snapshot": runtime_snapshot(),
        },
        "verdict": "GO" if passed else "NO-GO",
        "reason": (
            "structured action representation passed the historical development probe"
            if passed
            else "structured action representation failed a historical development gate"
        ),
    }
    report["report_sha256"] = semantic_sha256(report)
    _write_json_once(output / "report.json", report)
    print(json.dumps(report, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
