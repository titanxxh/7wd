#!/usr/bin/env python3
from __future__ import annotations

import argparse
import dataclasses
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


from tools.ai.neural_search.model import export_torchscript  # noqa: E402
from tools.ai.neural_search.on_policy_value_collection import (  # noqa: E402
    CONTRACT_ID as V27_COLLECTION_CONTRACT_ID,
    root_schedule as v27_root_schedule,
)
from tools.ai.neural_search.paired_outcome_policy import (  # noqa: E402
    ADAM_BETAS,
    CANDIDATE_LOCK_CONTRACT_ID,
    CONTROL_PAIR_BOUNDS,
    EXPECTED_BGA_SPLIT_SHA256,
    EXPECTED_DEMONSTRATION_SHA256,
    EXPECTED_FROZEN_VALUE_STATE_SHA256,
    EXPECTED_PARENT_BUNDLE_SHA256,
    EXPECTED_PARENT_MODEL_STATE_SHA256,
    EXPECTED_PARENT_POLICY_SHA256,
    EXPECTED_V27_MANIFEST_FILE_SHA256,
    EXPECTED_V27_MANIFEST_SHA256,
    EXPERT_BATCH_SIZE,
    GRADIENT_CLIP,
    LEARNING_RATE,
    PAIRED_BATCH_SIZE,
    RUN_SEED,
    SCHEMA_VERSION,
    TRAINING_REPORT_CONTRACT_ID,
    UPDATES,
    UPDATE_PAIR_BOUNDS,
    WEIGHT_DECAY,
    PairedOutcomeCorpus,
    PairedOutcomePolicyError,
    PairedRowSampler,
    bga_control_batches,
    demonstration_sampler,
    evaluate_bga,
    evaluate_paired,
    frozen_value,
    load_demonstration_inputs,
    paired_policy_step,
    prepare_models,
    regression_gates,
    reproducible_training_view,
    sealed_payload,
    sha256_array,
    sha256_file,
    write_private_json_once,
)
from tools.ai.neural_search.runtime import runtime_snapshot  # noqa: E402
from tools.ai.neural_search.warmstart import semantic_state_sha256  # noqa: E402


PARENT_BUNDLE = ROOT / (
    "artifacts/ai-training/rapid-v6-multigeneration-recovery/"
    "seed-20260803-v1/training/bundle"
)
V27_COLLECTION = ROOT / (
    "artifacts/ai-training/rapid-v27-current-parent-on-policy-value/stage-a-v1"
)
DEMONSTRATION_ROOT = ROOT / (
    "artifacts/ai-training/rapid-da-is-exit-v1/demonstration-train-index-v1"
)
BGA_SPLIT_PATH = ROOT / (
    "artifacts/ai-training/rapid-v15-one-step-preference/"
    "seed-20260803-v1/training/bga-split.json"
)
DEFAULT_OUTPUT = ROOT / (
    "artifacts/ai-training/rapid-v28-paired-outcome-policy/seed-20260805-v1"
)
PINNED_IMAGE = "seven-wonders-duel-dgx:25.11-v1"
PINNED_IMAGE_ID = (
    "sha256:5eaae3d547b5b7fcb2e3bffb47eb51b320ca3f4ea639cec9fead199c3444fa13"
)
FIRST_PROGRESS_DEADLINE_SECONDS = 60
TOTAL_DEADLINE_SECONDS = 360


def source_identity() -> dict[str, object]:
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
        raise PairedOutcomePolicyError(
            "formal paired-outcome training requires clean source"
        )
    return {"source_commit": commit, "clean_worktree": True}


def train_once(
    *,
    repetition: int,
    corpus: PairedOutcomeCorpus,
    demonstrations,
    bga_split,
    controls,
    device: torch.device,
    formal_started: float,
):
    started = time.monotonic()
    torch.cuda.reset_peak_memory_stats()
    parent, model, optimizer = prepare_models(PARENT_BUNDLE, device)
    expert_sampler = demonstration_sampler(
        demonstrations,
        bga_split,
        "update",
        stream="rapid-v28-development:bga-update",
    )
    paired_sampler = PairedRowSampler(
        corpus, bounds=UPDATE_PAIR_BOUNDS, seed=RUN_SEED
    )
    parent_bga = evaluate_bga(parent, parent, controls)
    metrics = []
    sampled_rows = []
    for update_index in range(UPDATES):
        update = update_index + 1
        expert = demonstrations.batch(
            expert_sampler.sample_batch(
                update_index * EXPERT_BATCH_SIZE, EXPERT_BATCH_SIZE
            )
        )
        rows = paired_sampler.sample(PAIRED_BATCH_SIZE)
        sampled_rows.append(rows.copy())
        paired = corpus.batch(rows, device)
        metric = paired_policy_step(
            model=model,
            parent=parent,
            optimizer=optimizer,
            expert_information=torch.from_numpy(expert.information_state).to(device),
            expert_legal=torch.from_numpy(expert.legal_mask).to(device),
            expert_action=torch.from_numpy(expert.expert_action).to(device),
            paired_information=paired[0],
            paired_legal=paired[1],
            chosen_action=paired[2],
            advantage=paired[3],
            update=update,
        )
        metrics.append(dataclasses.asdict(metric))
        if update == 1:
            elapsed = time.monotonic() - formal_started
            print(
                json.dumps(
                    {
                        "progress": "rapid-v28-training",
                        "repetition": repetition,
                        "update": update,
                        "elapsed_seconds": elapsed,
                    },
                    sort_keys=True,
                ),
                flush=True,
            )
            if repetition == 1 and elapsed >= FIRST_PROGRESS_DEADLINE_SECONDS:
                raise PairedOutcomePolicyError(
                    "formal paired-outcome training missed first progress deadline"
                )
    paired_control = evaluate_paired(
        model,
        parent,
        corpus,
        bounds=CONTROL_PAIR_BOUNDS,
        device=device,
    )
    candidate_bga = evaluate_bga(model, parent, controls)
    value_is_frozen = frozen_value(model)
    gates = regression_gates(
        paired=paired_control,
        parent_bga=parent_bga,
        candidate_bga=candidate_bga,
        value_frozen=value_is_frozen,
    )
    selected = np.concatenate(sampled_rows)
    run = {
        "repetition": repetition,
        "recipe": {
            "updates": UPDATES,
            "expert_batch_size": EXPERT_BATCH_SIZE,
            "paired_batch_size": PAIRED_BATCH_SIZE,
            "learning_rate": LEARNING_RATE,
            "adam_betas": list(ADAM_BETAS),
            "weight_decay": WEIGHT_DECAY,
            "gradient_clip": GRADIENT_CLIP,
            "objective": "0.25*expert_ce+0.75*paired_chosen_action+2.0*parent_kl",
        },
        "paired_sampler": {
            "numpy_bit_generator": type(paired_sampler.rng.bit_generator).__name__,
            "seed": RUN_SEED,
            "hierarchy": ["discordant_pair", "seat_swap", "actor", "row"],
            "discordant_pairs": len(paired_sampler.discordant),
            "initial_state_sha256": paired_sampler.initial_state_sha256,
            "final_state_sha256": paired_sampler.final_state_sha256(),
            "rows_sampled": paired_sampler.rows_sampled,
            "sampled_rows_sha256": sha256_array(selected),
        },
        "metrics": metrics,
        "model_state_sha256": semantic_state_sha256(model.state_dict()),
        "optimizer_state_sha256": semantic_state_sha256(optimizer.state_dict()),
        "value_state_sha256": semantic_state_sha256(model.value.state_dict()),
        "value_frozen": value_is_frozen,
        "parent_bga": parent_bga,
        "candidate_bga": candidate_bga,
        "paired_control": paired_control,
        "regression_gates": gates,
        "elapsed_seconds": time.monotonic() - started,
        "peak_cuda_bytes": torch.cuda.max_memory_allocated(),
    }
    return run, model


def run_training(*, output: Path) -> int:
    output = Path(output).resolve()
    if output != DEFAULT_OUTPUT.resolve():
        raise PairedOutcomePolicyError(
            "paired-outcome training output differs from preregistration"
        )
    if output.exists():
        raise PairedOutcomePolicyError(
            "paired-outcome training output already exists"
        )
    source = source_identity()
    if not torch.cuda.is_available():
        raise PairedOutcomePolicyError(
            "formal paired-outcome training requires visible CUDA"
        )
    started = time.monotonic()
    building = output.with_name(f"{output.name}.building-{os.getpid()}")
    if building.exists():
        raise PairedOutcomePolicyError(
            "stale paired-outcome training build root exists"
        )
    building.mkdir(parents=True, mode=0o700)
    building.chmod(0o700)
    corpus = PairedOutcomeCorpus(
        V27_COLLECTION,
        expected_contract_id=V27_COLLECTION_CONTRACT_ID,
        expected_manifest_sha256=EXPECTED_V27_MANIFEST_SHA256,
        expected_manifest_file_sha256=EXPECTED_V27_MANIFEST_FILE_SHA256,
        expected_collection_token=27,
        expected_run_seed=RUN_SEED,
        expected_pairs=64,
        expected_schedule=v27_root_schedule("stage-a"),
    )
    if (
        len(corpus.discordant_pairs(UPDATE_PAIR_BOUNDS)) != 28
        or len(corpus.discordant_pairs(CONTROL_PAIR_BOUNDS)) != 10
    ):
        raise PairedOutcomePolicyError(
            "paired-outcome v27 discordant pair identity differs"
        )
    demonstrations, bga_split = load_demonstration_inputs(
        corpus_root=DEMONSTRATION_ROOT, split_path=BGA_SPLIT_PATH
    )
    device = torch.device("cuda")
    controls = bga_control_batches(
        corpus=demonstrations, split=bga_split, device=device
    )
    run_1, model_1 = train_once(
        repetition=1,
        corpus=corpus,
        demonstrations=demonstrations,
        bga_split=bga_split,
        controls=controls,
        device=device,
        formal_started=started,
    )
    repetition_1_root = building / "repetition-1"
    repetition_1_root.mkdir(mode=0o700)
    repetition_1_root.chmod(0o700)
    policy_1 = repetition_1_root / "policy.ts"
    export_torchscript(model_1, policy_1)
    policy_1.chmod(0o600)
    policy_1_sha256 = sha256_file(policy_1)
    del model_1
    torch.cuda.empty_cache()
    run_2, model_2 = train_once(
        repetition=2,
        corpus=corpus,
        demonstrations=demonstrations,
        bga_split=bga_split,
        controls=controls,
        device=device,
        formal_started=started,
    )
    repetition_2_root = building / "repetition-2"
    repetition_2_root.mkdir(mode=0o700)
    repetition_2_root.chmod(0o700)
    policy_2 = repetition_2_root / "policy.ts"
    export_torchscript(model_2, policy_2)
    policy_2.chmod(0o600)
    policy_2_sha256 = sha256_file(policy_2)
    reproducible = (
        reproducible_training_view(run_1) == reproducible_training_view(run_2)
        and policy_1_sha256 == policy_2_sha256
        and run_1["model_state_sha256"] == run_2["model_state_sha256"]
        and run_1["optimizer_state_sha256"] == run_2["optimizer_state_sha256"]
    )
    os.rename(policy_1, building / "policy.ts")
    elapsed = time.monotonic() - started
    if elapsed >= TOTAL_DEADLINE_SECONDS:
        raise PairedOutcomePolicyError(
            "formal paired-outcome training exceeded its deadline"
        )
    regression_passed = bool(run_1["regression_gates"]["passed"])
    verdict = "CANDIDATE-LOCKED" if reproducible and regression_passed else "NO-GO"
    report = sealed_payload(
        {
            "contract_id": TRAINING_REPORT_CONTRACT_ID,
            "schema_version": SCHEMA_VERSION,
            **source,
            "verdict": verdict,
            "candidate_use": (
                "private-provisional-audit-only"
                if verdict == "CANDIDATE-LOCKED"
                else "forbidden"
            ),
            "runtime": {
                "image": PINNED_IMAGE,
                "image_id": PINNED_IMAGE_ID,
                "device": str(device),
                "snapshot": runtime_snapshot(),
            },
            "inputs": {
                "parent_bundle_sha256": EXPECTED_PARENT_BUNDLE_SHA256,
                "parent_policy_sha256": EXPECTED_PARENT_POLICY_SHA256,
                "parent_model_state_sha256": EXPECTED_PARENT_MODEL_STATE_SHA256,
                "frozen_value_state_sha256": EXPECTED_FROZEN_VALUE_STATE_SHA256,
                "v27_collection": corpus.identity,
                "demonstration_sha256": EXPECTED_DEMONSTRATION_SHA256,
                "bga_split_sha256": EXPECTED_BGA_SPLIT_SHA256,
            },
            "repetitions": [run_1, run_2],
            "reproducible": reproducible,
            "candidate_policy_sha256": policy_1_sha256,
            "repetition_2_policy_sha256": policy_2_sha256,
            "candidate_model_state_sha256": run_1["model_state_sha256"],
            "candidate_optimizer_state_sha256": run_1[
                "optimizer_state_sha256"
            ],
            "regression_gates": run_1["regression_gates"],
            "forbidden_inputs_read": [],
            "elapsed_seconds": elapsed,
            "deadline_seconds": TOTAL_DEADLINE_SECONDS,
        },
        "report_sha256",
    )
    report_path = building / "training-report.json"
    write_private_json_once(report_path, report)
    if verdict == "CANDIDATE-LOCKED":
        candidate_lock = sealed_payload(
            {
                "contract_id": CANDIDATE_LOCK_CONTRACT_ID,
                "schema_version": SCHEMA_VERSION,
                **source,
                "run_seed": RUN_SEED,
                "selected_update": UPDATES,
                "parent_bundle_sha256": EXPECTED_PARENT_BUNDLE_SHA256,
                "parent_model_state_sha256": EXPECTED_PARENT_MODEL_STATE_SHA256,
                "v27_collection_sha256": EXPECTED_V27_MANIFEST_SHA256,
                "demonstration_sha256": EXPECTED_DEMONSTRATION_SHA256,
                "bga_split_sha256": EXPECTED_BGA_SPLIT_SHA256,
                "training_report_sha256": report["report_sha256"],
                "training_report_file_sha256": sha256_file(report_path),
                "candidate_file": "policy.ts",
                "candidate_policy_sha256": policy_1_sha256,
                "candidate_model_state_sha256": run_1[
                    "model_state_sha256"
                ],
                "candidate_optimizer_state_sha256": run_1[
                    "optimizer_state_sha256"
                ],
                "value_state_sha256": run_1["value_state_sha256"],
                "reproducible": reproducible,
                "regression_gates": run_1["regression_gates"],
                "candidate_scope": "private-provisional-audit-only-not-a-bundle",
            },
            "candidate_lock_sha256",
        )
        write_private_json_once(building / "candidate-lock.json", candidate_lock)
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
                "candidate_policy_sha256": policy_1_sha256,
                "reproducible": reproducible,
                "regression_passed": regression_passed,
                "elapsed_seconds": elapsed,
            },
            indent=2,
            sort_keys=True,
        )
    )
    return 0


def main(argv=None) -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    arguments = parser.parse_args(argv)
    try:
        return run_training(output=arguments.output)
    except (OSError, RuntimeError, TypeError, ValueError) as error:
        print(f"paired-outcome training failed: {error}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
