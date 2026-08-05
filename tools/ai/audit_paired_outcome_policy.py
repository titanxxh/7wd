#!/usr/bin/env python3
from __future__ import annotations

import argparse
import dataclasses
import json
import os
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import numpy as np
import torch


ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


from tools.ai.neural_search.model import DenseResMlp, export_torchscript  # noqa: E402
from tools.ai.neural_search.on_policy_value_collection import (  # noqa: E402
    CONTRACT_ID as V27_COLLECTION_CONTRACT_ID,
    root_schedule as v27_root_schedule,
)
from tools.ai.neural_search.paired_outcome_collection import (  # noqa: E402
    COLLECTION_TOKEN,
    CONTRACT_ID as AUDIT_CORPUS_CONTRACT_ID,
    PAIR_COUNT,
    root_schedule as audit_root_schedule,
    validate_candidate_lock,
)
from tools.ai.neural_search.paired_outcome_policy import (  # noqa: E402
    AUDIT_REPORT_CONTRACT_ID,
    EXPECTED_FROZEN_VALUE_STATE_SHA256,
    EXPECTED_PARENT_BUNDLE_SHA256,
    EXPECTED_V27_MANIFEST_FILE_SHA256,
    EXPECTED_V27_MANIFEST_SHA256,
    EXPERT_BATCH_SIZE,
    PAIRED_BATCH_SIZE,
    RUN_SEED,
    SCHEMA_VERSION,
    TRAINING_REPORT_CONTRACT_ID,
    UPDATES,
    UPDATE_PAIR_BOUNDS,
    PairedOutcomeCorpus,
    PairedOutcomePolicyError,
    PairedRowSampler,
    audit_gates,
    bga_control_batches,
    demonstration_sampler,
    evaluate_bga,
    evaluate_paired,
    frozen_value,
    load_demonstration_inputs,
    pair_bootstrap_interval,
    paired_policy_step,
    prepare_models,
    private_regular_file,
    sealed_payload,
    sha256_array,
    sha256_file,
    write_private_json_once,
)
from tools.ai.neural_search.runtime import runtime_snapshot  # noqa: E402
from tools.ai.neural_search.split import semantic_sha256  # noqa: E402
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
CANDIDATE_ROOT = ROOT / (
    "artifacts/ai-training/rapid-v28-paired-outcome-policy/seed-20260805-v1"
)
AUDIT_CORPUS = ROOT / (
    "artifacts/ai-training/rapid-v28-paired-outcome-policy/audit-corpus-v1"
)
DEFAULT_OUTPUT = ROOT / (
    "artifacts/ai-training/rapid-v28-paired-outcome-policy/audit-v1"
)
PINNED_IMAGE = "seven-wonders-duel-dgx:25.11-v1"
PINNED_IMAGE_ID = (
    "sha256:5eaae3d547b5b7fcb2e3bffb47eb51b320ca3f4ea639cec9fead199c3444fa13"
)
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
            "formal paired-outcome audit requires clean source"
        )
    return {"source_commit": commit, "clean_worktree": True}


def load_training_report(
    path: Path, *, candidate_lock, source_commit: str
) -> tuple[dict[str, object], str]:
    private_regular_file(path)
    file_sha256 = sha256_file(path)
    report = json.loads(path.read_text(encoding="utf-8"))
    claimed = report.get("report_sha256")
    identity = {
        key: value for key, value in report.items() if key != "report_sha256"
    }
    if (
        claimed != semantic_sha256(identity)
        or claimed != candidate_lock.get("training_report_sha256")
        or file_sha256 != candidate_lock.get("training_report_file_sha256")
        or report.get("contract_id") != TRAINING_REPORT_CONTRACT_ID
        or report.get("schema_version") != SCHEMA_VERSION
        or report.get("source_commit") != source_commit
        or report.get("verdict") != "CANDIDATE-LOCKED"
        or report.get("reproducible") is not True
        or report.get("regression_gates", {}).get("passed") is not True
    ):
        raise PairedOutcomePolicyError(
            "paired-outcome training report identity differs"
        )
    return report, file_sha256


def load_candidate_model(
    path: Path, *, candidate_lock
) -> DenseResMlp:
    path = Path(path).resolve()
    private_regular_file(path)
    if sha256_file(path) != candidate_lock.get("candidate_policy_sha256"):
        raise PairedOutcomePolicyError(
            "paired-outcome candidate policy bytes differ"
        )
    module = torch.jit.load(str(path), map_location="cpu")
    state = module.state_dict()
    if semantic_state_sha256(state) != candidate_lock.get(
        "candidate_model_state_sha256"
    ):
        raise PairedOutcomePolicyError(
            "paired-outcome candidate model state differs"
        )
    model = DenseResMlp()
    model.load_state_dict(state, strict=True)
    for parameter in model.value.parameters():
        parameter.requires_grad_(False)
    if not frozen_value(model):
        raise PairedOutcomePolicyError(
            "paired-outcome candidate value state differs"
        )
    return model


def recompute_candidate(
    *, corpus, demonstrations, bga_split, device
):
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
            print(
                json.dumps(
                    {"progress": "rapid-v28-audit-recompute", "update": 1},
                    sort_keys=True,
                ),
                flush=True,
            )
    rows = np.concatenate(sampled_rows)
    return model, parent, {
        "metrics": metrics,
        "model_state_sha256": semantic_state_sha256(model.state_dict()),
        "optimizer_state_sha256": semantic_state_sha256(optimizer.state_dict()),
        "value_state_sha256": semantic_state_sha256(model.value.state_dict()),
        "value_frozen": frozen_value(model),
        "sampler_initial_state_sha256": paired_sampler.initial_state_sha256,
        "sampler_final_state_sha256": paired_sampler.final_state_sha256(),
        "sampled_rows_sha256": sha256_array(rows),
    }


def run_audit(*, output: Path) -> int:
    output = Path(output).resolve()
    if output != DEFAULT_OUTPUT.resolve():
        raise PairedOutcomePolicyError(
            "paired-outcome audit output differs from preregistration"
        )
    if output.exists():
        raise PairedOutcomePolicyError(
            "paired-outcome audit output already exists"
        )
    source = source_identity()
    if not torch.cuda.is_available():
        raise PairedOutcomePolicyError(
            "formal paired-outcome audit requires visible CUDA"
        )
    started = time.monotonic()
    candidate_lock, candidate_lock_file_sha256 = validate_candidate_lock(
        CANDIDATE_ROOT / "candidate-lock.json",
        source_commit=str(source["source_commit"]),
    )
    training_report, training_report_file_sha256 = load_training_report(
        CANDIDATE_ROOT / "training-report.json",
        candidate_lock=candidate_lock,
        source_commit=str(source["source_commit"]),
    )
    candidate = load_candidate_model(
        CANDIDATE_ROOT / str(candidate_lock["candidate_file"]),
        candidate_lock=candidate_lock,
    )
    v27 = PairedOutcomeCorpus(
        V27_COLLECTION,
        expected_contract_id=V27_COLLECTION_CONTRACT_ID,
        expected_manifest_sha256=EXPECTED_V27_MANIFEST_SHA256,
        expected_manifest_file_sha256=EXPECTED_V27_MANIFEST_FILE_SHA256,
        expected_collection_token=27,
        expected_run_seed=RUN_SEED,
        expected_pairs=64,
        expected_schedule=v27_root_schedule("stage-a"),
    )
    demonstrations, bga_split = load_demonstration_inputs(
        corpus_root=DEMONSTRATION_ROOT, split_path=BGA_SPLIT_PATH
    )
    device = torch.device("cuda")
    recomputed, parent, recomputation = recompute_candidate(
        corpus=v27,
        demonstrations=demonstrations,
        bga_split=bga_split,
        device=device,
    )
    first_run = training_report["repetitions"][0]
    recomputation_matches = all(
        (
            recomputation["model_state_sha256"]
            == candidate_lock["candidate_model_state_sha256"],
            recomputation["optimizer_state_sha256"]
            == candidate_lock["candidate_optimizer_state_sha256"],
            recomputation["value_state_sha256"]
            == EXPECTED_FROZEN_VALUE_STATE_SHA256,
            recomputation["value_frozen"],
            recomputation["metrics"] == first_run["metrics"],
            recomputation["sampler_initial_state_sha256"]
            == first_run["paired_sampler"]["initial_state_sha256"],
            recomputation["sampler_final_state_sha256"]
            == first_run["paired_sampler"]["final_state_sha256"],
            recomputation["sampled_rows_sha256"]
            == first_run["paired_sampler"]["sampled_rows_sha256"],
        )
    )
    with tempfile.TemporaryDirectory(prefix="duel-v28-audit-") as temporary:
        recomputed_path = Path(temporary) / "policy.ts"
        export_torchscript(recomputed, recomputed_path)
        recomputed_policy_sha256 = sha256_file(recomputed_path)
    recomputation_matches = (
        recomputation_matches
        and recomputed_policy_sha256
        == candidate_lock["candidate_policy_sha256"]
    )
    audit_manifest_path = AUDIT_CORPUS / "manifest.json"
    private_regular_file(audit_manifest_path)
    audit_manifest_file_sha256 = sha256_file(audit_manifest_path)
    audit_manifest_preview = json.loads(
        audit_manifest_path.read_text(encoding="utf-8")
    )
    if (
        audit_manifest_preview.get("candidate_lock_sha256")
        != candidate_lock["candidate_lock_sha256"]
        or audit_manifest_preview.get("candidate_lock_file_sha256")
        != candidate_lock_file_sha256
        or audit_manifest_preview.get("source_commit") != source["source_commit"]
        or audit_manifest_preview.get("collection_policy")
        != "original-v6-parent-not-candidate"
    ):
        raise PairedOutcomePolicyError(
            "paired-outcome audit corpus lock ordering differs"
        )
    audit = PairedOutcomeCorpus(
        AUDIT_CORPUS,
        expected_contract_id=AUDIT_CORPUS_CONTRACT_ID,
        expected_manifest_sha256=audit_manifest_preview.get("manifest_sha256"),
        expected_manifest_file_sha256=audit_manifest_file_sha256,
        expected_collection_token=COLLECTION_TOKEN,
        expected_run_seed=RUN_SEED,
        expected_pairs=PAIR_COUNT,
        expected_schedule=audit_root_schedule(),
    )
    candidate = candidate.to(device).eval()
    for parameter in candidate.parameters():
        parameter.requires_grad_(False)
    parent = parent.to(device).eval()
    paired = evaluate_paired(
        candidate,
        parent,
        audit,
        bounds=(0, PAIR_COUNT),
        device=device,
        include_pair_values=True,
    )
    pair_values = paired.pop("pair_values")
    bootstrap = pair_bootstrap_interval(pair_values)
    controls = bga_control_batches(
        corpus=demonstrations, split=bga_split, device=device
    )
    parent_bga = evaluate_bga(parent, parent, controls)
    candidate_bga = evaluate_bga(candidate, parent, controls)
    identity = bool(
        recomputation_matches
        and audit.manifest.get("execution", {})
        .get("resource_gates", {})
        .get("passed")
        is True
        and audit.manifest.get("candidate_locked_before_collection") is True
        and audit.manifest.get("source_bundle_sha256")
        == EXPECTED_PARENT_BUNDLE_SHA256
        and candidate_lock.get("value_state_sha256")
        == EXPECTED_FROZEN_VALUE_STATE_SHA256
        and all(
            np.isfinite(float(value))
            for key, value in paired.items()
            if key
            in {
                "macro_gain",
                "micro_gain",
                "actor_0_gain",
                "actor_1_gain",
                "kl",
                "argmax_changed",
            }
        )
    )
    gates = audit_gates(
        paired=paired,
        bootstrap=bootstrap,
        parent_bga=parent_bga,
        candidate_bga=candidate_bga,
        identity=identity,
    )
    elapsed = time.monotonic() - started
    if elapsed >= TOTAL_DEADLINE_SECONDS:
        raise PairedOutcomePolicyError(
            "formal paired-outcome audit exceeded its deadline"
        )
    verdict = "OFFLINE-GO" if gates["passed"] else "NO-GO"
    report = sealed_payload(
        {
            "contract_id": AUDIT_REPORT_CONTRACT_ID,
            "schema_version": SCHEMA_VERSION,
            **source,
            "verdict": verdict,
            "candidate_use": (
                "eligible-for-separate-bundle-parity-performance-strength-ticket"
                if verdict == "OFFLINE-GO"
                else "forbidden"
            ),
            "runtime": {
                "image": PINNED_IMAGE,
                "image_id": PINNED_IMAGE_ID,
                "device": str(device),
                "snapshot": runtime_snapshot(),
            },
            "candidate": {
                "candidate_lock_sha256": candidate_lock[
                    "candidate_lock_sha256"
                ],
                "candidate_lock_file_sha256": candidate_lock_file_sha256,
                "training_report_sha256": training_report["report_sha256"],
                "training_report_file_sha256": training_report_file_sha256,
                "policy_sha256": candidate_lock["candidate_policy_sha256"],
                "model_state_sha256": candidate_lock[
                    "candidate_model_state_sha256"
                ],
                "value_state_sha256": candidate_lock["value_state_sha256"],
                "recomputed_policy_sha256": recomputed_policy_sha256,
                "recomputation": recomputation,
                "recomputation_matches": recomputation_matches,
            },
            "audit_corpus": {
                **audit.identity,
                "manifest_file_sha256": audit_manifest_file_sha256,
                "candidate_locked_before_collection": True,
                "resource_gates": audit.manifest["execution"][
                    "resource_gates"
                ],
            },
            "paired": paired,
            "pair_values": pair_values,
            "bootstrap": bootstrap,
            "bga_protection": {
                "parent": parent_bga,
                "candidate": candidate_bga,
                "role": "consumed-protection-only-not-selection-evidence",
            },
            "gates": gates,
            "forbidden_inputs_read": [],
            "recovery_heldout_used_for_selection": False,
            "selection_validation_test_read": False,
            "elapsed_seconds": elapsed,
            "deadline_seconds": TOTAL_DEADLINE_SECONDS,
        },
        "report_sha256",
    )
    building = output.with_name(f"{output.name}.building-{os.getpid()}")
    if building.exists():
        raise PairedOutcomePolicyError(
            "stale paired-outcome audit report build root exists"
        )
    building.mkdir(parents=True, mode=0o700)
    building.chmod(0o700)
    write_private_json_once(building / "report.json", report)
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
                "macro_gain": paired["macro_gain"],
                "bootstrap_lower": bootstrap["lower"],
                "discordant_pairs": paired["discordant_pairs"],
                "positive_discordant_pairs": paired[
                    "positive_discordant_pairs"
                ],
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
        return run_audit(output=arguments.output)
    except (OSError, RuntimeError, TypeError, ValueError) as error:
        print(f"paired-outcome audit failed: {error}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
