#!/usr/bin/env python3
from __future__ import annotations

import argparse
import dataclasses
import hashlib
import json
import os
import resource
import shutil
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
from tools.ai.neural_search.elo_gap_policy import (  # noqa: E402
    CONTRACT_ID,
    DEVELOPMENT_REPORT_CONTRACT_ID,
    EXPECTED_EVIDENCE_FILE_SHA256,
    EXPECTED_GAMES_CSV_FILE_SHA256,
    EXPECTED_SELECTED_CAPTURE_IDENTITY_SHA256,
    MappedEloGapIndex,
    EloGapPolicyError,
    build_elo_gap_index,
    build_skill_partitions,
    elo_development_gates,
    evaluate_elo_partition,
    reproducible_elo_view,
    select_elo_endpoint,
)
from tools.ai.neural_search.human_outcome_contextual_policy import (  # noqa: E402
    ADAM_BETAS,
    BATCH_SIZE,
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
    contextual_policy_step,
    demonstration_batch_rows,
    frozen_value,
    prepare_models,
    sha256_array,
)
from tools.ai.neural_search.outcome_values import (  # noqa: E402
    MappedOutcomeValueIndex,
)
from tools.ai.neural_search.runtime import runtime_snapshot  # noqa: E402
from tools.ai.neural_search.split import semantic_sha256  # noqa: E402
from tools.ai.neural_search.trajectory_td_policy import (  # noqa: E402
    GameUniformRowSampler,
)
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
EVIDENCE_PATH = ROOT / (
    "artifacts/ai-training/replay-migration-v1/private-freeze-manifest.json"
)
GAMES_CSV_PATH = ROOT / "training-games/bga/alltime-elo-top100-1y/games.csv"
CAPTURE_ROOT = ROOT / "training-games/bga"
INDEX_ROOT = ROOT / "artifacts/ai-training/rapid-v31-elo-gap-index-v1"
DEFAULT_OUTPUT = ROOT / (
    "artifacts/ai-training/rapid-v31-elo-gap-policy/development-v1"
)
PINNED_IMAGE = "seven-wonders-duel-dgx:25.11-v1"
PINNED_IMAGE_ID = (
    "sha256:5eaae3d547b5b7fcb2e3bffb47eb51b320ca3f4ea639cec9fead199c3444fa13"
)
FIRST_PROGRESS_DEADLINE_SECONDS = 120
TOTAL_DEADLINE_SECONDS = 360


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
        raise EloGapPolicyError("formal Elo development requires clean source")
    return {"source_commit": commit, "clean_worktree": True}


def _input_identity(
    demonstrations: MappedDemonstrationCorpus,
    outcome: MappedOutcomeValueIndex,
) -> dict[str, object]:
    parent = load_bundle(PARENT_BUNDLE)
    outcome_source = outcome.manifest.get("source", {})
    values = {
        "parent_bundle_sha256": EXPECTED_PARENT_BUNDLE_SHA256,
        "parent_policy_sha256": EXPECTED_PARENT_POLICY_SHA256,
        "parent_model_state_sha256": EXPECTED_PARENT_MODEL_STATE_SHA256,
        "frozen_value_state_sha256": EXPECTED_FROZEN_VALUE_STATE_SHA256,
        "demonstration_sha256": EXPECTED_DEMONSTRATION_SHA256,
        "outcome_sha256": EXPECTED_OUTCOME_SHA256,
        "bga_split_sha256": EXPECTED_BGA_SPLIT_SHA256,
        "evidence_file_sha256": EXPECTED_EVIDENCE_FILE_SHA256,
        "games_csv_file_sha256": EXPECTED_GAMES_CSV_FILE_SHA256,
        "selected_capture_identity_sha256": EXPECTED_SELECTED_CAPTURE_IDENTITY_SHA256,
    }
    if (
        parent.get("bundle_sha256") != EXPECTED_PARENT_BUNDLE_SHA256
        or parent.get("model", {}).get("sha256") != EXPECTED_PARENT_POLICY_SHA256
        or _sha256_file(PARENT_BUNDLE / "policy.ts") != EXPECTED_PARENT_POLICY_SHA256
        or demonstrations.manifest.get("manifest_sha256")
        != EXPECTED_DEMONSTRATION_SHA256
        or outcome.manifest.get("manifest_sha256") != EXPECTED_OUTCOME_SHA256
        or outcome_source.get("demonstration_manifest_sha256")
        != EXPECTED_DEMONSTRATION_SHA256
        or outcome_source.get("bga_split_manifest_sha256")
        != EXPECTED_BGA_SPLIT_SHA256
        or outcome_source.get("selected_capture_identity_sha256")
        != EXPECTED_SELECTED_CAPTURE_IDENTITY_SHA256
        or _sha256_file(EVIDENCE_PATH) != EXPECTED_EVIDENCE_FILE_SHA256
        or _sha256_file(GAMES_CSV_PATH) != EXPECTED_GAMES_CSV_FILE_SHA256
    ):
        raise EloGapPolicyError("Elo frozen input identity differs")
    return values


def _build_index_twice(
    *, outcome: MappedOutcomeValueIndex, formal_started: float
) -> dict[str, object]:
    first = INDEX_ROOT.with_name(f"{INDEX_ROOT.name}.repetition-1")
    second = INDEX_ROOT.with_name(f"{INDEX_ROOT.name}.repetition-2")
    if any(path.exists() for path in (INDEX_ROOT, first, second)):
        raise EloGapPolicyError("Elo index output or repetition root exists")
    builds = []
    manifests = []
    for repetition, output in ((1, first), (2, second)):
        started = time.monotonic()
        manifest = build_elo_gap_index(
            outcome=outcome,
            evidence_path=EVIDENCE_PATH,
            games_csv_path=GAMES_CSV_PATH,
            capture_root=CAPTURE_ROOT,
            output=output,
            strict=True,
        )
        elapsed = time.monotonic() - started
        manifests.append(manifest)
        builds.append(
            {
                "repetition": repetition,
                "manifest_sha256": manifest["manifest_sha256"],
                "manifest_file_sha256": _sha256_file(output / "manifest.json"),
                "gap_file_sha256": _sha256_file(output / "elo_gap_seat0.f64"),
                "elapsed_seconds": elapsed,
            }
        )
        total_elapsed = time.monotonic() - formal_started
        print(
            json.dumps(
                {
                    "progress": "rapid-v31-elo-index",
                    "repetition": repetition,
                    "games": manifest["counts"]["games"],
                    "elapsed_seconds": total_elapsed,
                },
                sort_keys=True,
            ),
            flush=True,
        )
        if repetition == 1 and total_elapsed >= FIRST_PROGRESS_DEADLINE_SECONDS:
            raise EloGapPolicyError("Elo index missed first progress deadline")
    reproducible = bool(
        manifests[0] == manifests[1]
        and (first / "manifest.json").read_bytes()
        == (second / "manifest.json").read_bytes()
        and (first / "elo_gap_seat0.f64").read_bytes()
        == (second / "elo_gap_seat0.f64").read_bytes()
    )
    if not reproducible:
        raise EloGapPolicyError("Elo index builds are not byte exact")
    shutil.rmtree(first)
    os.rename(second, INDEX_ROOT)
    return {
        "builds": builds,
        "reproducible": reproducible,
        "manifest_sha256": manifests[1]["manifest_sha256"],
        "manifest_file_sha256": _sha256_file(INDEX_ROOT / "manifest.json"),
        "gap_file_sha256": _sha256_file(INDEX_ROOT / "elo_gap_seat0.f64"),
    }


def _scan_once(
    *,
    repetition: int,
    demonstrations: MappedDemonstrationCorpus,
    partitions,
    device: torch.device,
) -> dict[str, object]:
    started = time.monotonic()
    torch.cuda.reset_peak_memory_stats()
    parent, model, optimizer = prepare_models(PARENT_BUNDLE, device)
    parent_state = semantic_state_sha256(parent.state_dict())
    if parent_state != EXPECTED_PARENT_MODEL_STATE_SHA256:
        raise EloGapPolicyError("Elo parent state differs")
    update_partition = partitions["update"]
    sampler = GameUniformRowSampler(update_partition.trajectory, seed=RUN_SEED)
    update_metrics = []
    endpoint_metrics = []
    sampled_rows = []
    for update in range(1, ENDPOINTS[-1] + 1):
        positions = sampler.sample_positions(BATCH_SIZE)
        rows = update_partition.trajectory.rows[positions]
        sampled_rows.append(rows)
        batch = demonstration_batch_rows(demonstrations, rows)
        metric = contextual_policy_step(
            model=model,
            parent=parent,
            optimizer=optimizer,
            information=torch.from_numpy(batch.information_state).to(device),
            legal_mask=torch.from_numpy(batch.legal_mask).to(device),
            expert_action=torch.from_numpy(batch.expert_action).to(device),
            advantage=torch.from_numpy(update_partition.skill[positions]).to(device),
            update=update,
        )
        update_metrics.append(dataclasses.asdict(metric))
        if update not in ENDPOINTS:
            continue
        control = evaluate_elo_partition(
            model=model,
            parent=parent,
            corpus=demonstrations,
            partition=partitions["control"],
            device=device,
        )
        audit = evaluate_elo_partition(
            model=model,
            parent=parent,
            corpus=demonstrations,
            partition=partitions["audit"],
            device=device,
        )
        value_is_frozen = frozen_value(model)
        parent_unchanged = semantic_state_sha256(parent.state_dict()) == parent_state
        gates = elo_development_gates(
            control,
            audit,
            value_frozen=value_is_frozen,
            parent_unchanged=parent_unchanged,
            sidecar_valid=True,
        )
        endpoint_metrics.append(
            {
                "updates": update,
                "control": control,
                "audit": audit,
                "model_state_sha256": semantic_state_sha256(model.state_dict()),
                "optimizer_state_sha256": semantic_state_sha256(optimizer.state_dict()),
                "value_state_sha256": semantic_state_sha256(model.value.state_dict()),
                "value_frozen": value_is_frozen,
                "parent_unchanged": parent_unchanged,
                "gates": gates,
            }
        )
    selected = select_elo_endpoint(endpoint_metrics)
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
                f"{EXPERT_WEIGHT}*expert_ce+{OUTCOME_WEIGHT}*elo_skill_pg+"
                f"{REFERENCE_KL_WEIGHT}*parent_kl"
            ),
        },
        "sampler": {
            "numpy_bit_generator": type(sampler.rng.bit_generator).__name__,
            "seed": RUN_SEED,
            "hierarchy": ["group", "game", "decision"],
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
        raise EloGapPolicyError("Elo development output differs from preregistration")
    if output.exists():
        raise EloGapPolicyError("Elo development output exists")
    if not torch.cuda.is_available():
        raise EloGapPolicyError("Elo development requires visible CUDA")
    source = _source_identity()
    started = time.monotonic()
    building = output.with_name(f"{output.name}.building-{os.getpid()}")
    if building.exists():
        raise EloGapPolicyError("stale Elo development build root exists")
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
    index_build = _build_index_twice(outcome=outcome, formal_started=started)
    elo = MappedEloGapIndex(
        INDEX_ROOT,
        expected_outcome_sha256=EXPECTED_OUTCOME_SHA256,
        verify_hashes=True,
    )
    partitions, update_rms = build_skill_partitions(outcome, elo)
    device = torch.device("cuda")
    scan_1 = _scan_once(
        repetition=1,
        demonstrations=demonstrations,
        partitions=partitions,
        device=device,
    )
    torch.cuda.empty_cache()
    scan_2 = _scan_once(
        repetition=2,
        demonstrations=demonstrations,
        partitions=partitions,
        device=device,
    )
    reproducible = reproducible_elo_view(scan_1) == reproducible_elo_view(scan_2)
    selected_updates = scan_1["selected_updates"] if reproducible else None
    if not reproducible:
        verdict = "INVALID"
    elif selected_updates is None:
        verdict = "NO-GO"
    else:
        verdict = "GO"
    elapsed = time.monotonic() - started
    if elapsed >= TOTAL_DEADLINE_SECONDS:
        raise EloGapPolicyError("Elo development exceeded its deadline")
    report = {
        "contract_id": DEVELOPMENT_REPORT_CONTRACT_ID,
        "schema_version": SCHEMA_VERSION,
        "mechanism_contract_id": CONTRACT_ID,
        **source,
        "verdict": verdict,
        "candidate_use": "formal-rerun-only" if verdict == "GO" else "forbidden",
        "runtime": {
            "image": PINNED_IMAGE,
            "image_id": PINNED_IMAGE_ID,
            "device": str(device),
            "snapshot": runtime_snapshot(),
            "process_peak_rss_kib": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
        },
        "inputs": inputs,
        "elo_index": {
            **index_build,
            "privacy": elo.manifest["privacy"],
            "counts": elo.manifest["counts"],
            "diagnostics": elo.manifest["diagnostics"],
        },
        "update_skill_rms": update_rms,
        "partitions": {
            name: {
                "groups": value.trajectory.group_count,
                "games": value.trajectory.games,
                "rows": len(value.trajectory.rows),
                "identity_sha256": value.identity_sha256,
                "raw_skill_sha256": sha256_array(
                    value.raw_skill.astype("<f8", copy=False)
                ),
                "skill_sha256": sha256_array(value.skill),
                "skill_minimum": float(value.skill.min()),
                "skill_maximum": float(value.skill.max()),
            }
            for name, value in partitions.items()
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
        description="Run the preregistered Rapid v31 Elo-gap development scan."
    )
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    arguments = parser.parse_args()
    return run_development(output=arguments.output)


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except EloGapPolicyError as error:
        print(json.dumps({"ok": False, "error": str(error)}, sort_keys=True))
        raise SystemExit(1) from error
