#!/usr/bin/env python3
from __future__ import annotations

import argparse
import dataclasses
import hashlib
import json
import os
import resource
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
    WEIGHT_DECAY,
    contextual_policy_step,
    demonstration_batch_rows,
    development_gates,
    evaluate_partition,
    frozen_value,
    prepare_models,
    select_endpoint,
    sha256_array,
)
from tools.ai.neural_search.outcome_values import (  # noqa: E402
    MappedOutcomeValueIndex,
)
from tools.ai.neural_search.runtime import runtime_snapshot  # noqa: E402
from tools.ai.neural_search.split import semantic_sha256  # noqa: E402
from tools.ai.neural_search.trajectory_td_policy import (  # noqa: E402
    CONTRACT_ID,
    DEVELOPMENT_REPORT_CONTRACT_ID,
    FOLD_COUNT,
    FULL_MODEL_SEED,
    RUN_SEED,
    SCHEMA_VERSION,
    VALUE_PREDICTION_CLIP,
    GameUniformRowSampler,
    TrajectoryPartition,
    TrajectoryTdPolicyError,
    build_trajectory_partition,
    combined_actor_metrics,
    extract_partition_features,
    frozen_recipe,
    predict_potential,
    reproducible_development_view,
    train_potential,
    trajectory_td_credit,
    value_prerequisite_gates,
    weighted_prediction_metrics,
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
DEFAULT_OUTPUT = ROOT / (
    "artifacts/ai-training/rapid-v30-crossfit-trajectory-td-policy/"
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
        raise TrajectoryTdPolicyError(
            "formal trajectory TD development requires clean source"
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
        raise TrajectoryTdPolicyError("trajectory TD frozen input identity differs")
    return {
        "parent_bundle_sha256": EXPECTED_PARENT_BUNDLE_SHA256,
        "parent_policy_sha256": EXPECTED_PARENT_POLICY_SHA256,
        "parent_model_state_sha256": EXPECTED_PARENT_MODEL_STATE_SHA256,
        "frozen_value_state_sha256": EXPECTED_FROZEN_VALUE_STATE_SHA256,
        "demonstration_sha256": EXPECTED_DEMONSTRATION_SHA256,
        "outcome_sha256": EXPECTED_OUTCOME_SHA256,
        "bga_split_sha256": EXPECTED_BGA_SPLIT_SHA256,
    }


def _extract_features(
    *,
    demonstrations: MappedDemonstrationCorpus,
    partitions: dict[str, TrajectoryPartition],
    repetition: int,
    formal_started: float,
) -> tuple[dict[str, np.ndarray], dict[str, object]]:
    features = {}
    identities = {}
    for name in ("update", "control", "audit"):
        matrix, starter_self = extract_partition_features(
            demonstrations, partitions[name]
        )
        features[name] = matrix
        identities[name] = {
            "features_sha256": sha256_array(matrix),
            "starter_self_sha256": sha256_array(
                starter_self.astype("<i8", copy=False)
            ),
        }
        elapsed = time.monotonic() - formal_started
        print(
            json.dumps(
                {
                    "progress": "rapid-v30-structured-features",
                    "repetition": repetition,
                    "partition": name,
                    "rows": len(matrix),
                    "elapsed_seconds": elapsed,
                },
                sort_keys=True,
            ),
            flush=True,
        )
        if repetition == 1 and name == "update" and elapsed >= FIRST_PROGRESS_DEADLINE_SECONDS:
            raise TrajectoryTdPolicyError(
                "trajectory TD missed first progress deadline"
            )
    return features, identities


def _value_stage(
    *,
    partitions: dict[str, TrajectoryPartition],
    features: dict[str, np.ndarray],
    device: torch.device,
) -> dict[str, object]:
    update = partitions["update"]
    oof_prediction = np.full(len(update.rows), np.nan, dtype=np.float32)
    oof_owner = np.full(len(update.rows), -1, dtype=np.int64)
    folds = []
    exclusion_valid = True
    for fold in range(FOLD_COUNT):
        heldout_groups = update.group_fold == fold
        allowed_groups = np.flatnonzero(~heldout_groups).astype(np.int64)
        heldout_positions = np.flatnonzero(
            heldout_groups[update.group_index]
        ).astype(np.int64)
        if (
            not len(allowed_groups)
            or not len(heldout_positions)
            or np.any(update.group_fold[allowed_groups] == fold)
        ):
            raise TrajectoryTdPolicyError("trajectory OOF group exclusion differs")
        model, fit = train_potential(
            partition=update,
            features=features["update"],
            device=device,
            seed=RUN_SEED + fold,
            allowed_groups=allowed_groups,
        )
        prediction = predict_potential(
            model, features["update"][heldout_positions], device=device
        )
        if np.any(np.isfinite(oof_prediction[heldout_positions])):
            exclusion_valid = False
        oof_prediction[heldout_positions] = prediction
        oof_owner[heldout_positions] = fold
        folds.append(
            {
                "fold": fold,
                "training_groups": len(allowed_groups),
                "heldout_groups": int(np.sum(heldout_groups)),
                "heldout_games": int(
                    sum(game.fold == fold for game in update.games_index)
                ),
                "heldout_rows": len(heldout_positions),
                "heldout_global_rows_sha256": sha256_array(
                    update.rows[heldout_positions].astype("<i8", copy=False)
                ),
                "prediction_sha256": sha256_array(prediction),
                "fit": fit,
            }
        )
        del model
        torch.cuda.empty_cache()

    expected_owner = update.group_fold[update.group_index]
    exclusion_valid = bool(
        exclusion_valid
        and np.array_equal(oof_owner, expected_owner)
        and np.all(np.isfinite(oof_prediction))
    )
    full_model, full_fit = train_potential(
        partition=update,
        features=features["update"],
        device=device,
        seed=FULL_MODEL_SEED,
    )
    control_prediction = predict_potential(
        full_model, features["control"], device=device
    )
    audit_prediction = predict_potential(
        full_model, features["audit"], device=device
    )
    del full_model
    torch.cuda.empty_cache()

    update_metrics = weighted_prediction_metrics(
        oof_prediction, update.residual, update.weights
    )
    control_metrics = weighted_prediction_metrics(
        control_prediction,
        partitions["control"].residual,
        partitions["control"].weights,
    )
    audit_metrics = weighted_prediction_metrics(
        audit_prediction,
        partitions["audit"].residual,
        partitions["audit"].weights,
    )
    actor_metrics = combined_actor_metrics(
        control_prediction=control_prediction,
        control=partitions["control"],
        audit_prediction=audit_prediction,
        audit=partitions["audit"],
    )
    integrity_valid = bool(
        np.all(np.isfinite(oof_prediction))
        and np.all(np.isfinite(control_prediction))
        and np.all(np.isfinite(audit_prediction))
        and np.all(np.abs(oof_prediction) <= VALUE_PREDICTION_CLIP)
        and np.all(np.abs(control_prediction) <= VALUE_PREDICTION_CLIP)
        and np.all(np.abs(audit_prediction) <= VALUE_PREDICTION_CLIP)
    )
    gates = value_prerequisite_gates(
        update=update_metrics,
        control=control_metrics,
        audit=audit_metrics,
        combined_actor=actor_metrics,
        oof_exclusion_valid=exclusion_valid,
        integrity_valid=integrity_valid,
    )
    return {
        "folds": folds,
        "full_fit": full_fit,
        "prediction_sha256": {
            "update_oof": sha256_array(oof_prediction),
            "control": sha256_array(control_prediction),
            "audit": sha256_array(audit_prediction),
            "oof_owner": sha256_array(oof_owner.astype("<i8", copy=False)),
        },
        "metrics": {
            "update": update_metrics,
            "control": control_metrics,
            "audit": audit_metrics,
            "combined_actor": actor_metrics,
        },
        "gates": gates,
        "oof_prediction": oof_prediction,
    }


def _policy_stage(
    *,
    demonstrations: MappedDemonstrationCorpus,
    partitions: dict[str, TrajectoryPartition],
    advantage: np.ndarray,
    device: torch.device,
) -> dict[str, object]:
    parent, model, optimizer = prepare_models(PARENT_BUNDLE, device)
    parent_state = semantic_state_sha256(parent.state_dict())
    if parent_state != EXPECTED_PARENT_MODEL_STATE_SHA256:
        raise TrajectoryTdPolicyError("trajectory TD parent state differs")
    sampler = GameUniformRowSampler(partitions["update"], seed=RUN_SEED)
    update_metrics = []
    endpoint_metrics = []
    sampled_rows = []
    for update in range(1, ENDPOINTS[-1] + 1):
        positions = sampler.sample_positions(BATCH_SIZE)
        rows = partitions["update"].rows[positions]
        sampled_rows.append(rows)
        batch = demonstration_batch_rows(demonstrations, rows)
        metric = contextual_policy_step(
            model=model,
            parent=parent,
            optimizer=optimizer,
            information=torch.from_numpy(batch.information_state).to(device),
            legal_mask=torch.from_numpy(batch.legal_mask).to(device),
            expert_action=torch.from_numpy(batch.expert_action).to(device),
            advantage=torch.from_numpy(advantage[positions]).to(device),
            update=update,
        )
        update_metrics.append(dataclasses.asdict(metric))
        if update not in ENDPOINTS:
            continue
        control = evaluate_partition(
            model=model,
            parent=parent,
            corpus=demonstrations,
            partition=partitions["control"],
            device=device,
        )
        audit = evaluate_partition(
            model=model,
            parent=parent,
            corpus=demonstrations,
            partition=partitions["audit"],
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
        "recipe": {
            "endpoints": list(ENDPOINTS),
            "batch_size": BATCH_SIZE,
            "learning_rate": LEARNING_RATE,
            "adam_betas": list(ADAM_BETAS),
            "weight_decay": WEIGHT_DECAY,
            "gradient_clip": GRADIENT_CLIP,
            "objective": (
                f"{EXPERT_WEIGHT}*expert_ce+"
                f"{OUTCOME_WEIGHT}*trajectory_td_pg+"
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
    }


def _run_once(
    *,
    repetition: int,
    demonstrations: MappedDemonstrationCorpus,
    partitions: dict[str, TrajectoryPartition],
    device: torch.device,
    formal_started: float,
) -> dict[str, object]:
    started = time.monotonic()
    torch.cuda.reset_peak_memory_stats()
    features, feature_identity = _extract_features(
        demonstrations=demonstrations,
        partitions=partitions,
        repetition=repetition,
        formal_started=formal_started,
    )
    value = _value_stage(
        partitions=partitions,
        features=features,
        device=device,
    )
    oof_prediction = value.pop("oof_prediction")
    credit_report = None
    policy = None
    if value["gates"]["passed"]:
        credit = trajectory_td_credit(partitions["update"], oof_prediction)
        credit_report = {
            "raw_sha256": credit.raw_sha256,
            "normalized_clipped_sha256": credit.normalized_sha256,
            "rms": credit.rms,
            "maximum_telescoping_error": credit.maximum_telescoping_error,
            "minimum_normalized_clipped": float(credit.normalized_clipped.min()),
            "maximum_normalized_clipped": float(credit.normalized_clipped.max()),
        }
        policy = _policy_stage(
            demonstrations=demonstrations,
            partitions=partitions,
            advantage=credit.normalized_clipped,
            device=device,
        )
    del features, oof_prediction
    return {
        "repetition": repetition,
        "feature_identity": feature_identity,
        "value": value,
        "td_credit": credit_report,
        "policy": policy,
        "elapsed_seconds": time.monotonic() - started,
        "peak_cuda_bytes": torch.cuda.max_memory_allocated(),
    }


def run_development(*, output: Path) -> int:
    output = Path(output).resolve()
    if output != DEFAULT_OUTPUT.resolve():
        raise TrajectoryTdPolicyError(
            "trajectory TD development output differs from preregistration"
        )
    if output.exists():
        raise TrajectoryTdPolicyError("trajectory TD development output exists")
    if not torch.cuda.is_available():
        raise TrajectoryTdPolicyError(
            "trajectory TD development requires visible CUDA"
        )
    source = _source_identity()
    started = time.monotonic()
    building = output.with_name(f"{output.name}.building-{os.getpid()}")
    if building.exists():
        raise TrajectoryTdPolicyError(
            "stale trajectory TD development build root exists"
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
        name: build_trajectory_partition(outcome, name)
        for name in ("update", "control", "audit")
    }
    device = torch.device("cuda")
    run_1 = _run_once(
        repetition=1,
        demonstrations=demonstrations,
        partitions=partitions,
        device=device,
        formal_started=started,
    )
    torch.cuda.empty_cache()
    run_2 = _run_once(
        repetition=2,
        demonstrations=demonstrations,
        partitions=partitions,
        device=device,
        formal_started=started,
    )
    reproducible = (
        reproducible_development_view(run_1)
        == reproducible_development_view(run_2)
    )
    value_passed = bool(
        reproducible
        and run_1["value"]["gates"]["passed"]
        and run_2["value"]["gates"]["passed"]
    )
    selected_updates = None
    if value_passed:
        selected_updates = run_1["policy"]["selected_updates"]
    if not reproducible:
        verdict = "INVALID"
    elif not value_passed or selected_updates is None:
        verdict = "NO-GO"
    else:
        verdict = "GO"
    elapsed = time.monotonic() - started
    if elapsed >= TOTAL_DEADLINE_SECONDS:
        raise TrajectoryTdPolicyError(
            "trajectory TD development exceeded its deadline"
        )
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
        "recipe": frozen_recipe(),
        "partitions": {
            name: {
                "groups": partition.group_count,
                "games": partition.games,
                "rows": len(partition.rows),
                "identity_sha256": partition.identity_sha256,
                "diagnostics": partition.diagnostics,
            }
            for name, partition in partitions.items()
        },
        "repetitions": [run_1, run_2],
        "reproducible": reproducible,
        "value_prerequisite_passed": value_passed,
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
                "value_prerequisite_passed": value_passed,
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
        description="Run the preregistered Rapid v30 development scan."
    )
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    arguments = parser.parse_args()
    return run_development(output=arguments.output)


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except TrajectoryTdPolicyError as error:
        print(json.dumps({"ok": False, "error": str(error)}, sort_keys=True))
        raise SystemExit(1) from error
