#!/usr/bin/env python3
from __future__ import annotations

import argparse
import dataclasses
import hashlib
import json
import os
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import torch


ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


from tools.ai.neural_search.bundle import load_bundle  # noqa: E402
from tools.ai.neural_search.demonstrations import (  # noqa: E402
    MappedDemonstrationCorpus,
)
from tools.ai.neural_search.human_outcome_contextual_policy import (  # noqa: E402
    ADAM_BETAS,
    BATCH_SIZE,
    CONTRACT_ID,
    DEVELOPMENT_REPORT_CONTRACT_ID,
    ENDPOINTS,
    EXPECTED_BGA_SPLIT_SHA256,
    EXPECTED_DEMONSTRATION_SHA256,
    EXPECTED_FROZEN_VALUE_STATE_SHA256,
    EXPECTED_OUTCOME_SHA256,
    EXPECTED_PARENT_BUNDLE_SHA256,
    EXPECTED_PARENT_MODEL_STATE_SHA256,
    EXPECTED_PARENT_POLICY_SHA256,
    EXPERT_WEIGHT,
    GRADIENT_CLIP,
    LEARNING_RATE,
    OUTCOME_WEIGHT,
    REFERENCE_KL_WEIGHT,
    RUN_SEED,
    SCHEMA_VERSION,
    WEIGHT_DECAY,
    GroupUniformRowSampler,
    HumanOutcomeContextualPolicyError,
    build_outcome_partition,
    contextual_policy_step,
    demonstration_batch_rows,
    development_gates,
    evaluate_partition,
    frozen_value,
    prepare_models,
    reproducible_scan_view,
    select_endpoint,
    sha256_array,
)
from tools.ai.neural_search.outcome_values import (  # noqa: E402
    MappedOutcomeValueIndex,
)
from tools.ai.neural_search.runtime import runtime_snapshot  # noqa: E402
from tools.ai.neural_search.split import semantic_sha256  # noqa: E402
from tools.ai.neural_search.warmstart import (  # noqa: E402
    semantic_state_sha256,
)


PARENT_BUNDLE = ROOT / (
    "artifacts/ai-training/rapid-v6-multigeneration-recovery/"
    "seed-20260803-v1/training/bundle"
)
DEMONSTRATION_ROOT = ROOT / (
    "artifacts/ai-training/rapid-da-is-exit-v1/demonstration-train-index-v1"
)
OUTCOME_ROOT = ROOT / "artifacts/ai-training/rapid-v22-human-outcome-value-index-v1"
DEFAULT_OUTPUT = ROOT / (
    "artifacts/ai-training/rapid-v29-human-outcome-contextual-policy/"
    "development-v1"
)
PINNED_IMAGE = "seven-wonders-duel-dgx:25.11-v1"
PINNED_IMAGE_ID = (
    "sha256:5eaae3d547b5b7fcb2e3bffb47eb51b320ca3f4ea639cec9fead199c3444fa13"
)
FIRST_PROGRESS_DEADLINE_SECONDS = 60
TOTAL_DEADLINE_SECONDS = 600


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as source:
        while chunk := source.read(1024 * 1024):
            digest.update(chunk)
    return digest.hexdigest()


def _write_private_json_once(path: Path, value: object) -> None:
    descriptor = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
    with os.fdopen(descriptor, "w", encoding="utf-8") as target:
        target.write(json.dumps(value, ensure_ascii=False, indent=2, sort_keys=True))
        target.write("\n")
    path.chmod(0o600)


def _source_identity() -> dict[str, object]:
    commit = subprocess.run(
        ["git", "rev-parse", "HEAD"],
        cwd=ROOT,
        check=True,
        capture_output=True,
        text=True,
    ).stdout.strip()
    dirty = subprocess.run(
        ["git", "status", "--porcelain", "--untracked-files=all"],
        cwd=ROOT,
        check=True,
        capture_output=True,
        text=True,
    ).stdout.strip()
    if dirty:
        raise HumanOutcomeContextualPolicyError(
            "formal contextual outcome development requires clean source"
        )
    return {"source_commit": commit, "clean_worktree": True}


def _input_identity(
    demonstrations: MappedDemonstrationCorpus,
    outcome: MappedOutcomeValueIndex,
) -> dict[str, object]:
    parent = load_bundle(PARENT_BUNDLE)
    outcome_source = outcome.manifest.get("source", {})
    if (
        parent.get("bundle_sha256") != EXPECTED_PARENT_BUNDLE_SHA256
        or parent.get("model", {}).get("sha256") != EXPECTED_PARENT_POLICY_SHA256
        or _sha256_file(PARENT_BUNDLE / "policy.ts")
        != EXPECTED_PARENT_POLICY_SHA256
        or demonstrations.manifest.get("manifest_sha256")
        != EXPECTED_DEMONSTRATION_SHA256
        or outcome.manifest.get("manifest_sha256") != EXPECTED_OUTCOME_SHA256
        or outcome_source.get("demonstration_manifest_sha256")
        != EXPECTED_DEMONSTRATION_SHA256
        or outcome_source.get("bga_split_manifest_sha256")
        != EXPECTED_BGA_SPLIT_SHA256
    ):
        raise HumanOutcomeContextualPolicyError(
            "contextual outcome frozen input identity differs"
        )
    return {
        "parent_bundle_sha256": EXPECTED_PARENT_BUNDLE_SHA256,
        "parent_policy_sha256": EXPECTED_PARENT_POLICY_SHA256,
        "parent_model_state_sha256": EXPECTED_PARENT_MODEL_STATE_SHA256,
        "frozen_value_state_sha256": EXPECTED_FROZEN_VALUE_STATE_SHA256,
        "demonstration_sha256": EXPECTED_DEMONSTRATION_SHA256,
        "outcome_sha256": EXPECTED_OUTCOME_SHA256,
        "bga_split_sha256": EXPECTED_BGA_SPLIT_SHA256,
    }


def _scan_once(
    *,
    repetition: int,
    demonstrations: MappedDemonstrationCorpus,
    update_partition,
    control_partition,
    audit_partition,
    device: torch.device,
    formal_started: float,
) -> dict[str, object]:
    started = time.monotonic()
    torch.cuda.reset_peak_memory_stats()
    parent, model, optimizer = prepare_models(PARENT_BUNDLE, device)
    parent_state = semantic_state_sha256(parent.state_dict())
    if parent_state != EXPECTED_PARENT_MODEL_STATE_SHA256:
        raise HumanOutcomeContextualPolicyError(
            "contextual outcome parent state differs"
        )
    sampler = GroupUniformRowSampler(update_partition, seed=RUN_SEED)
    update_metrics = []
    endpoint_metrics = []
    sampled_rows = []
    for update in range(1, ENDPOINTS[-1] + 1):
        positions = sampler.sample_positions(BATCH_SIZE)
        rows = update_partition.rows[positions]
        sampled_rows.append(rows.copy())
        batch = demonstration_batch_rows(demonstrations, rows)
        metric = contextual_policy_step(
            model=model,
            parent=parent,
            optimizer=optimizer,
            information=torch.from_numpy(batch.information_state).to(device),
            legal_mask=torch.from_numpy(batch.legal_mask).to(device),
            expert_action=torch.from_numpy(batch.expert_action).to(device),
            advantage=torch.from_numpy(
                update_partition.residual[positions].astype(np.float32)
            ).to(device),
            update=update,
        )
        update_metrics.append(dataclasses.asdict(metric))
        if update == 1:
            elapsed = time.monotonic() - formal_started
            print(
                json.dumps(
                    {
                        "progress": "rapid-v29-development",
                        "repetition": repetition,
                        "update": update,
                        "elapsed_seconds": elapsed,
                    },
                    sort_keys=True,
                ),
                flush=True,
            )
            if repetition == 1 and elapsed >= FIRST_PROGRESS_DEADLINE_SECONDS:
                raise HumanOutcomeContextualPolicyError(
                    "contextual outcome missed first progress deadline"
                )
        if update not in ENDPOINTS:
            continue
        control = evaluate_partition(
            model=model,
            parent=parent,
            corpus=demonstrations,
            partition=control_partition,
            device=device,
        )
        audit = evaluate_partition(
            model=model,
            parent=parent,
            corpus=demonstrations,
            partition=audit_partition,
            device=device,
        )
        value_is_frozen = frozen_value(model)
        parent_unchanged = semantic_state_sha256(parent.state_dict()) == parent_state
        gates = development_gates(
            control,
            audit,
            value_frozen=value_is_frozen,
            parent_unchanged=parent_unchanged,
        )
        endpoint_metrics.append(
            {
                "updates": update,
                "control": control,
                "audit": audit,
                "model_state_sha256": semantic_state_sha256(model.state_dict()),
                "optimizer_state_sha256": semantic_state_sha256(
                    optimizer.state_dict()
                ),
                "value_state_sha256": semantic_state_sha256(
                    model.value.state_dict()
                ),
                "value_frozen": value_is_frozen,
                "parent_unchanged": parent_unchanged,
                "gates": gates,
            }
        )
    selected = select_endpoint(endpoint_metrics)
    all_sampled = np.concatenate(sampled_rows).astype("<i8", copy=False)
    return {
        "repetition": repetition,
        "recipe": {
            "run_seed": RUN_SEED,
            "endpoints": list(ENDPOINTS),
            "batch_size": BATCH_SIZE,
            "learning_rate": LEARNING_RATE,
            "adam_betas": list(ADAM_BETAS),
            "weight_decay": WEIGHT_DECAY,
            "gradient_clip": GRADIENT_CLIP,
            "objective": (
                f"{EXPERT_WEIGHT}*expert_ce+{OUTCOME_WEIGHT}*centered_outcome_pg+"
                f"{REFERENCE_KL_WEIGHT}*parent_kl"
            ),
        },
        "sampler": {
            "numpy_bit_generator": type(sampler.rng.bit_generator).__name__,
            "seed": RUN_SEED,
            "hierarchy": ["group", "decision"],
            "initial_state_sha256": sampler.initial_state_sha256,
            "final_state_sha256": sampler.final_state_sha256(),
            "rows_sampled": sampler.rows_sampled,
            "sampled_global_rows_sha256": sha256_array(all_sampled),
        },
        "update_metrics": update_metrics,
        "endpoints": endpoint_metrics,
        "selected_updates": None if selected is None else int(selected["updates"]),
        "elapsed_seconds": time.monotonic() - started,
        "peak_cuda_bytes": torch.cuda.max_memory_allocated(),
    }


def run_development(*, output: Path) -> int:
    output = Path(output).resolve()
    if output != DEFAULT_OUTPUT.resolve():
        raise HumanOutcomeContextualPolicyError(
            "contextual outcome development output differs from preregistration"
        )
    if output.exists():
        raise HumanOutcomeContextualPolicyError(
            "contextual outcome development output already exists"
        )
    if not torch.cuda.is_available():
        raise HumanOutcomeContextualPolicyError(
            "contextual outcome development requires visible CUDA"
        )
    source = _source_identity()
    started = time.monotonic()
    building = output.with_name(f"{output.name}.building-{os.getpid()}")
    if building.exists():
        raise HumanOutcomeContextualPolicyError(
            "stale contextual outcome development build root exists"
        )
    building.mkdir(parents=True, mode=0o700)
    building.chmod(0o700)
    demonstrations = MappedDemonstrationCorpus(
        DEMONSTRATION_ROOT, verify_hashes=True
    )
    outcome = MappedOutcomeValueIndex(
        OUTCOME_ROOT,
        expected_demonstration_manifest_sha256=EXPECTED_DEMONSTRATION_SHA256,
        verify_hashes=True,
    )
    inputs = _input_identity(demonstrations, outcome)
    partitions = {
        name: build_outcome_partition(outcome, name)
        for name in ("update", "control", "audit")
    }
    device = torch.device("cuda")
    scan_1 = _scan_once(
        repetition=1,
        demonstrations=demonstrations,
        update_partition=partitions["update"],
        control_partition=partitions["control"],
        audit_partition=partitions["audit"],
        device=device,
        formal_started=started,
    )
    torch.cuda.empty_cache()
    scan_2 = _scan_once(
        repetition=2,
        demonstrations=demonstrations,
        update_partition=partitions["update"],
        control_partition=partitions["control"],
        audit_partition=partitions["audit"],
        device=device,
        formal_started=started,
    )
    reproducible = reproducible_scan_view(scan_1) == reproducible_scan_view(scan_2)
    selected_updates = scan_1["selected_updates"] if reproducible else None
    if not reproducible:
        verdict = "INVALID"
    elif selected_updates is None:
        verdict = "NO-GO"
    else:
        verdict = "GO"
    elapsed = time.monotonic() - started
    if elapsed >= TOTAL_DEADLINE_SECONDS:
        raise HumanOutcomeContextualPolicyError(
            "contextual outcome development exceeded its deadline"
        )
    report = {
        "contract_id": DEVELOPMENT_REPORT_CONTRACT_ID,
        "schema_version": SCHEMA_VERSION,
        "mechanism_contract_id": CONTRACT_ID,
        **source,
        "verdict": verdict,
        "candidate_use": (
            "formal-rerun-only" if verdict == "GO" else "forbidden"
        ),
        "runtime": {
            "image": PINNED_IMAGE,
            "image_id": PINNED_IMAGE_ID,
            "device": str(device),
            "snapshot": runtime_snapshot(),
        },
        "inputs": inputs,
        "partitions": {
            name: {
                "groups": partition.group_count,
                "games": partition.games,
                "rows": len(partition.rows),
                "identity_sha256": partition.identity_sha256,
            }
            for name, partition in partitions.items()
        },
        "repetitions": [scan_1, scan_2],
        "reproducible": reproducible,
        "selected_updates": selected_updates,
        "forbidden_inputs_read": [],
        "fresh_strength_roots_read": False,
        "elapsed_seconds": elapsed,
        "deadline_seconds": TOTAL_DEADLINE_SECONDS,
    }
    report["report_sha256"] = semantic_sha256(report)
    _write_private_json_once(building / "report.json", report)
    output.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
    output.parent.chmod(0o700)
    os.rename(building, output)
    print(
        json.dumps(
            {
                "ok": True,
                "verdict": verdict,
                "output": str(output),
                "report_sha256": report["report_sha256"],
                "reproducible": reproducible,
                "selected_updates": selected_updates,
                "elapsed_seconds": elapsed,
            },
            sort_keys=True,
        ),
        flush=True,
    )
    return 0 if verdict == "GO" else 2


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Run the preregistered Rapid v29 development scan."
    )
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    arguments = parser.parse_args()
    return run_development(output=arguments.output)


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except HumanOutcomeContextualPolicyError as error:
        print(json.dumps({"ok": False, "error": str(error)}, sort_keys=True))
        raise SystemExit(1) from error

