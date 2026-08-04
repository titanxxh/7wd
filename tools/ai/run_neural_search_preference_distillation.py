#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import subprocess
import sys
from datetime import datetime, timedelta, timezone
from pathlib import Path

import torch


ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from tools.ai.neural_search.bundle import BundleError, load_bundle  # noqa: E402
from tools.ai.neural_search.demonstrations import (  # noqa: E402
    DemonstrationCorpusError,
    MappedDemonstrationCorpus,
)
from tools.ai.neural_search.preference_distillation import (  # noqa: E402
    AUDIT_PAIRS_PER_GENERATION,
    CHECKPOINT_UPDATES,
    CONTROL_PAIRS_PER_GENERATION,
    ENDPOINT_ALPHAS,
    EXPECTED_CORPUS_SHA256,
    EXPECTED_FROZEN_VALUE_STATE_SHA256,
    EXPECTED_PARENT_BUNDLE_SHA256,
    EXPECTED_PARENT_CHECKPOINT_SHA256,
    EXPECTED_PARENT_MODEL_STATE_SHA256,
    EXPECTED_SELF_PLAY_ROWS,
    EXPECTED_SELF_PLAY_SHA256,
    EXPECTED_SOURCE_BUNDLES,
    GENERATIONS,
    PREFERENCE_CONTRACT_ID,
    PREFERENCE_POLICY_HASH,
    UPDATE_PAIRS_PER_GENERATION,
    MappedPreferenceCorpus,
    PreferenceDistillationError,
    audit_gates,
    build_preference_index,
    control_gates,
    create_preference_bga_split,
    create_preference_pair_split,
    evaluate_endpoint,
    interpolate_endpoint,
    relabel_preference_sidecars,
    select_endpoint,
    train_preference_direction,
    _load_bundle_model,
)
from tools.ai.neural_search.rapid import RapidError, write_json_once  # noqa: E402
from tools.ai.neural_search.recovery import (  # noqa: E402
    RecoveryError,
    publish_recovery_bundle,
)
from tools.ai.neural_search.selfplay import (  # noqa: E402
    MappedSelfPlayGeneration,
    SelfPlayError,
)
from tools.ai.neural_search.split import RUN_SEED, semantic_sha256  # noqa: E402
from tools.ai.neural_search.warmstart import semantic_state_sha256  # noqa: E402
from tools.ai.run_neural_search_multigeneration import (  # noqa: E402
    _file_sha256,
    _git,
    _sealed,
)


PARENT_ROOT = ROOT / "artifacts/ai-training/rapid-da-is-exit-v2/seed-20260803-v3"
DEFAULT_CORPUS = (
    ROOT / "artifacts/ai-training/rapid-da-is-exit-v1/demonstration-train-index-v1"
)
V6_ROOT = (
    ROOT / "artifacts/ai-training/rapid-v6-multigeneration-recovery/seed-20260803-v1"
)
DEFAULT_OUTPUT = (
    ROOT / "artifacts/ai-training/rapid-v15-one-step-preference/seed-20260803-v1"
)
REPORT_CONTRACT_ID = "rapid-v15-one-step-preference-offline-report-v1"
MAXIMUM_SECONDS = 55 * 60


def parser() -> argparse.ArgumentParser:
    result = argparse.ArgumentParser()
    result.add_argument("--runner", type=Path, required=True)
    result.add_argument("--parent-root", type=Path, default=PARENT_ROOT)
    result.add_argument("--corpus", type=Path, default=DEFAULT_CORPUS)
    result.add_argument("--v6-root", type=Path, default=V6_ROOT)
    result.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    result.add_argument("--relabel-workers", type=int, default=4)
    return result


def _generation_root(parent_root: Path, generation: int) -> Path:
    return parent_root / "generations" / f"generation-{generation:06d}" / "self-play"


def _deadline(started: datetime) -> None:
    if (datetime.now(timezone.utc) - started).total_seconds() > MAXIMUM_SECONDS:
        raise PreferenceDistillationError(
            "Rapid v15 offline stage exceeded the 55-minute deadline"
        )


def _terminal(
    output: Path,
    *,
    started: datetime,
    manifest_sha256: str | None,
    verdict: str,
    reason: str,
    evidence: dict[str, object],
) -> dict[str, object]:
    finished = datetime.now(timezone.utc)
    report: dict[str, object] = {
        "contract_id": REPORT_CONTRACT_ID,
        "schema_version": 1,
        "verdict": verdict,
        "reason": reason,
        "started_at": started.isoformat(),
        "finished_at": finished.isoformat(),
        "elapsed_seconds": (finished - started).total_seconds(),
        "maximum_seconds": MAXIMUM_SECONDS,
        "run_manifest_sha256": manifest_sha256,
        "evidence": evidence,
    }
    report["report_sha256"] = semantic_sha256(report)
    output.mkdir(parents=True, exist_ok=True, mode=0o700)
    write_json_once(output / "rapid-v15-offline-report.json", report)
    return report


def _validate_inputs(arguments: argparse.Namespace) -> dict[str, object]:
    parent_root = arguments.parent_root.resolve()
    runner = arguments.runner.resolve()
    corpus = MappedDemonstrationCorpus(arguments.corpus.resolve(), verify_hashes=True)
    generations = {
        generation: MappedSelfPlayGeneration(
            _generation_root(parent_root, generation), verify_hashes=True
        )
        for generation in GENERATIONS
    }
    v6_root = arguments.v6_root.resolve()
    v6_bundle = load_bundle(v6_root / "training/bundle")
    v6_checkpoint = _sealed(
        v6_root / "training/logical-checkpoint.json", "checkpoint_sha256"
    )
    v6_training = _sealed(v6_root / "training/training-report.json", "report_sha256")
    if (
        not runner.is_file()
        or runner.is_symlink()
        or corpus.manifest.get("manifest_sha256") != EXPECTED_CORPUS_SHA256
        or v6_bundle.get("bundle_sha256") != EXPECTED_PARENT_BUNDLE_SHA256
        or v6_checkpoint.get("checkpoint_sha256") != EXPECTED_PARENT_CHECKPOINT_SHA256
        or v6_checkpoint.get("model_state_sha256") != EXPECTED_PARENT_MODEL_STATE_SHA256
        or v6_checkpoint.get("value_state_sha256") != EXPECTED_FROZEN_VALUE_STATE_SHA256
        or v6_training.get("model_state_sha256") != EXPECTED_PARENT_MODEL_STATE_SHA256
    ):
        raise PreferenceDistillationError("Rapid v15 frozen input identity differs")
    for generation, mapped in generations.items():
        manifest = mapped.manifest
        if (
            manifest.get("manifest_sha256") != EXPECTED_SELF_PLAY_SHA256[generation]
            or manifest.get("source_bundle_sha256")
            != EXPECTED_SOURCE_BUNDLES[generation]
            or manifest.get("admission", {}).get("decisions")
            != EXPECTED_SELF_PLAY_ROWS[generation]
        ):
            raise PreferenceDistillationError(
                f"Rapid v15 generation {generation} differs"
            )
    return {
        "runner_sha256": _file_sha256(runner),
        "corpus": corpus,
        "generations": generations,
        "generation_roots": {
            generation: _generation_root(parent_root, generation)
            for generation in GENERATIONS
        },
        "v6_bundle": v6_bundle,
        "v6_checkpoint": v6_checkpoint,
        "v6_training": v6_training,
    }


def _snapshot_hashes(training: dict[str, object]) -> dict[str, str]:
    return {
        str(update): semantic_state_sha256(state)
        for update, state in training["snapshots"].items()
    }


def _training_identity(training: dict[str, object]) -> dict[str, object]:
    return {
        "metrics": training["metrics"],
        "model_state_sha256": training["model_state_sha256"],
        "optimizer_state_sha256": training["optimizer_state_sha256"],
        "value_state_before_sha256": training["value_state_before_sha256"],
        "value_state_after_sha256": training["value_state_after_sha256"],
        "snapshot_state_sha256": _snapshot_hashes(training),
    }


def _run(arguments: argparse.Namespace) -> int:
    started = datetime.now(timezone.utc)
    output = arguments.output.resolve()
    manifest_sha256: str | None = None
    try:
        if output.exists():
            raise PreferenceDistillationError("Rapid v15 output root already exists")
        if arguments.relabel_workers != 4:
            raise PreferenceDistillationError(
                "formal Rapid v15 requires four relabel workers"
            )
        if _git("status", "--porcelain"):
            raise PreferenceDistillationError(
                "formal Rapid v15 requires a clean worktree"
            )
        inputs = _validate_inputs(arguments)
        pair_split = create_preference_pair_split(
            {
                generation: mapped.manifest
                for generation, mapped in inputs["generations"].items()
            }
        )
        bga_split = create_preference_bga_split(inputs["corpus"].manifest)
        output.mkdir(parents=True, mode=0o700)
        run_manifest: dict[str, object] = {
            "contract_id": PREFERENCE_CONTRACT_ID,
            "schema_version": 1,
            "source_commit": _git("rev-parse", "HEAD"),
            "clean_worktree": True,
            "run_seed": RUN_SEED,
            "runtime": {
                "image": "seven-wonders-duel-dgx:25.11-v1",
                "training_device": "cuda",
                "relabel_device": "cpu",
                "evaluation_device": "cuda",
            },
            "wall_clock": {
                "started_at": started.isoformat(),
                "deadline": (started + timedelta(seconds=MAXIMUM_SECONDS)).isoformat(),
                "maximum_seconds": MAXIMUM_SECONDS,
            },
            "inputs": {
                "parent_bundle_sha256": EXPECTED_PARENT_BUNDLE_SHA256,
                "parent_model_state_sha256": (EXPECTED_PARENT_MODEL_STATE_SHA256),
                "parent_checkpoint_sha256": (EXPECTED_PARENT_CHECKPOINT_SHA256),
                "demonstration_corpus_sha256": EXPECTED_CORPUS_SHA256,
                "self_play_manifest_sha256": EXPECTED_SELF_PLAY_SHA256,
                "source_bundle_sha256": EXPECTED_SOURCE_BUNDLES,
                "evaluation_runner_sha256": inputs["runner_sha256"],
                "teacher_policy_hash": PREFERENCE_POLICY_HASH,
            },
            "data_contract": {
                "pair_split_manifest_sha256": pair_split["manifest_sha256"],
                "bga_split_manifest_sha256": bga_split["manifest_sha256"],
                "pairs_per_generation": {
                    "update": UPDATE_PAIRS_PER_GENERATION,
                    "control": CONTROL_PAIRS_PER_GENERATION,
                    "audit": AUDIT_PAIRS_PER_GENERATION,
                },
                "checkpoint_updates": list(CHECKPOINT_UPDATES),
                "endpoint_alphas": list(ENDPOINT_ALPHAS),
            },
            "orchestration": {
                "relabel_workers": arguments.relabel_workers,
                "training_repetitions": 2,
                "audit_repetitions": 2,
            },
            "isolation": {
                "replay_refetched": False,
                "new_self_play_generated": False,
                "source_actions_changed": False,
                "terminal_payload_used_for_training": False,
                "source_search_visits_used_for_training": False,
                "audit_mapped_before_candidate_lock": False,
                "strength_roots_read": False,
                "bga_supervised_heldout_read": False,
                "selection_read": False,
                "validation_read": False,
                "test_v1_read": False,
            },
        }
        run_manifest["manifest_sha256"] = semantic_sha256(run_manifest)
        manifest_sha256 = str(run_manifest["manifest_sha256"])
        write_json_once(output / "run-manifest.json", run_manifest)
        write_json_once(output / "teacher/pair-split.json", pair_split)
        write_json_once(output / "training/bga-split.json", bga_split)

        def progress(completed: int, total: int) -> None:
            if completed == total or completed % 16 == 0:
                print(
                    json.dumps(
                        {
                            "stage": "preference-relabel",
                            "completed_games": completed,
                            "total_games": total,
                        },
                        sort_keys=True,
                    ),
                    flush=True,
                )

        sidecars = relabel_preference_sidecars(
            runner=arguments.runner.resolve(),
            source_roots=inputs["generation_roots"],
            split=pair_split,
            output=output / "teacher/sidecars",
            workers=arguments.relabel_workers,
            progress=progress,
        )
        _deadline(started)
        control_index = build_preference_index(
            source_roots=inputs["generation_roots"],
            sidecar_root=output / "teacher/sidecars",
            output=output / "teacher/update-control-index",
            partitions=("update", "control"),
        )
        audit_index = build_preference_index(
            source_roots=inputs["generation_roots"],
            sidecar_root=output / "teacher/sidecars",
            output=output / "teacher/audit-index",
            partitions=("audit",),
        )
        _deadline(started)

        preferences = MappedPreferenceCorpus(
            output / "teacher/update-control-index", verify_hashes=True
        )
        parent_model = _load_bundle_model(
            arguments.v6_root.resolve() / "training/bundle"
        )
        first = train_preference_direction(
            parent_model=parent_model,
            corpus=inputs["corpus"],
            bga_split=bga_split,
            preferences=preferences,
            device=torch.device("cuda"),
        )
        second = train_preference_direction(
            parent_model=parent_model,
            corpus=inputs["corpus"],
            bga_split=bga_split,
            preferences=preferences,
            device=torch.device("cuda"),
        )
        first_identity = _training_identity(first)
        second_identity = _training_identity(second)
        if first_identity != second_identity:
            raise PreferenceDistillationError("Rapid v15 training repetition differs")
        training_report: dict[str, object] = {
            "contract_id": "rapid-v15-one-step-preference-training-v1",
            "schema_version": 1,
            "run_manifest_sha256": manifest_sha256,
            "pair_split_manifest_sha256": pair_split["manifest_sha256"],
            "bga_split_manifest_sha256": bga_split["manifest_sha256"],
            "sidecar_manifest_sha256": sidecars["manifest_sha256"],
            "control_index_manifest_sha256": control_index["manifest_sha256"],
            "audit_index_manifest_sha256": audit_index["manifest_sha256"],
            **first_identity,
            "runtime": first["runtime"],
            "reproducibility": {
                "training_repetitions": 2,
                "identical": True,
            },
        }
        training_report["report_sha256"] = semantic_sha256(training_report)
        write_json_once(output / "training/training-report.json", training_report)

        parent_model = parent_model.to(torch.device("cuda"))
        control_baseline = evaluate_endpoint(
            parent_model=parent_model,
            candidate_model=parent_model,
            corpus=inputs["corpus"],
            bga_split=bga_split,
            preferences=preferences,
            partition="control",
            device=torch.device("cuda"),
        )
        endpoints = []
        for update in CHECKPOINT_UPDATES:
            for alpha in ENDPOINT_ALPHAS:
                candidate = interpolate_endpoint(
                    parent_model=parent_model,
                    direction_state=first["snapshots"][update],
                    alpha=alpha,
                    device=torch.device("cuda"),
                )
                metric = evaluate_endpoint(
                    parent_model=parent_model,
                    candidate_model=candidate,
                    corpus=inputs["corpus"],
                    bga_split=bga_split,
                    preferences=preferences,
                    partition="control",
                    device=torch.device("cuda"),
                )
                endpoints.append(
                    {
                        "update": update,
                        "alpha": alpha,
                        "candidate": metric,
                        "gates": control_gates(control_baseline, metric),
                    }
                )
        selected = select_endpoint(endpoints)
        selection_report: dict[str, object] = {
            "contract_id": "rapid-v15-one-step-preference-selection-v1",
            "schema_version": 1,
            "run_manifest_sha256": manifest_sha256,
            "training_report_sha256": training_report["report_sha256"],
            "baseline": control_baseline,
            "endpoints": endpoints,
            "selected": selected,
        }
        selection_report["report_sha256"] = semantic_sha256(selection_report)
        write_json_once(output / "training/selection-report.json", selection_report)
        _deadline(started)
        if selected is None:
            report = _terminal(
                output,
                started=started,
                manifest_sha256=manifest_sha256,
                verdict="NO-GO",
                reason="full-action preference trajectory produced no eligible endpoint",
                evidence={
                    "sidecar_manifest_sha256": sidecars["manifest_sha256"],
                    "control_index_manifest_sha256": control_index["manifest_sha256"],
                    "audit_index_manifest_sha256": audit_index["manifest_sha256"],
                    "training_report_sha256": training_report["report_sha256"],
                    "selection_report_sha256": selection_report["report_sha256"],
                    "audit_read": False,
                    "strength_roots_read": False,
                },
            )
            print(json.dumps(report, sort_keys=True), flush=True)
            return 0

        selected_model = interpolate_endpoint(
            parent_model=parent_model,
            direction_state=first["snapshots"][selected["update"]],
            alpha=float(selected["alpha"]),
            device=torch.device("cuda"),
        )
        training_mix: dict[str, object] = {
            "contract_id": PREFERENCE_CONTRACT_ID,
            "schema_version": 1,
            "run_seed": RUN_SEED,
            "parent_bundle_sha256": EXPECTED_PARENT_BUNDLE_SHA256,
            "pair_split_manifest_sha256": pair_split["manifest_sha256"],
            "bga_split_manifest_sha256": bga_split["manifest_sha256"],
            "sidecar_manifest_sha256": sidecars["manifest_sha256"],
            "control_index_manifest_sha256": control_index["manifest_sha256"],
            "audit_index_manifest_sha256": audit_index["manifest_sha256"],
            "selection_report_sha256": selection_report["report_sha256"],
            "selected_update": selected["update"],
            "selected_alpha": selected["alpha"],
            "objective": ("0.5*BGA_CE+0.5*normalized_pairwise+4*KL(parent||candidate)"),
        }
        training_mix["manifest_sha256"] = semantic_sha256(training_mix)
        checkpoint: dict[str, object] = {
            "contract_id": "rapid-v15-one-step-preference-logical-checkpoint-v1",
            "schema_version": 1,
            "training_mix_sha256": training_mix["manifest_sha256"],
            "model_state_sha256": semantic_state_sha256(selected_model.state_dict()),
            "direction_optimizer_state_sha256": first["optimizer_state_sha256"],
            "selected_update": selected["update"],
            "selected_alpha": selected["alpha"],
            "value_state_sha256": EXPECTED_FROZEN_VALUE_STATE_SHA256,
        }
        checkpoint["checkpoint_sha256"] = semantic_sha256(checkpoint)
        write_json_once(output / "training/training-mix.json", training_mix)
        write_json_once(output / "training/logical-checkpoint.json", checkpoint)
        candidate_lock: dict[str, object] = {
            "contract_id": "rapid-v15-one-step-preference-candidate-lock-v1",
            "schema_version": 1,
            "run_manifest_sha256": manifest_sha256,
            "training_report_sha256": training_report["report_sha256"],
            "selection_report_sha256": selection_report["report_sha256"],
            "training_mix_sha256": training_mix["manifest_sha256"],
            "checkpoint_sha256": checkpoint["checkpoint_sha256"],
            "model_state_sha256": checkpoint["model_state_sha256"],
            "value_state_sha256": EXPECTED_FROZEN_VALUE_STATE_SHA256,
            "audit_status": "unread",
            "strength_status": "unread",
        }
        candidate_lock["lock_sha256"] = semantic_sha256(candidate_lock)
        write_json_once(output / "training/candidate-lock.json", candidate_lock)

        audit_preferences = MappedPreferenceCorpus(
            output / "teacher/audit-index", verify_hashes=True
        )
        audit_baseline = evaluate_endpoint(
            parent_model=parent_model,
            candidate_model=parent_model,
            corpus=inputs["corpus"],
            bga_split=bga_split,
            preferences=audit_preferences,
            partition="audit",
            device=torch.device("cuda"),
        )
        first_audit = evaluate_endpoint(
            parent_model=parent_model,
            candidate_model=selected_model,
            corpus=inputs["corpus"],
            bga_split=bga_split,
            preferences=audit_preferences,
            partition="audit",
            device=torch.device("cuda"),
        )
        second_audit = evaluate_endpoint(
            parent_model=parent_model,
            candidate_model=selected_model,
            corpus=inputs["corpus"],
            bga_split=bga_split,
            preferences=audit_preferences,
            partition="audit",
            device=torch.device("cuda"),
        )
        if first_audit != second_audit:
            raise PreferenceDistillationError("Rapid v15 audit repetition differs")
        gates = audit_gates(audit_baseline, first_audit)
        audit_report: dict[str, object] = {
            "contract_id": "rapid-v15-one-step-preference-audit-v1",
            "schema_version": 1,
            "run_manifest_sha256": manifest_sha256,
            "candidate_lock_sha256": candidate_lock["lock_sha256"],
            "checkpoint_sha256": checkpoint["checkpoint_sha256"],
            "baseline": audit_baseline,
            "candidate": first_audit,
            "qualification_gates": gates,
            "reproducibility": {"audit_repetitions": 2, "identical": True},
        }
        audit_report["report_sha256"] = semantic_sha256(audit_report)
        write_json_once(output / "training/audit-report.json", audit_report)
        _deadline(started)
        if not gates["passed"]:
            report = _terminal(
                output,
                started=started,
                manifest_sha256=manifest_sha256,
                verdict="NO-GO",
                reason="selected full-action preference endpoint failed fresh audit",
                evidence={
                    "sidecar_manifest_sha256": sidecars["manifest_sha256"],
                    "training_report_sha256": training_report["report_sha256"],
                    "selection_report_sha256": selection_report["report_sha256"],
                    "candidate_lock_sha256": candidate_lock["lock_sha256"],
                    "audit_report_sha256": audit_report["report_sha256"],
                    "strength_roots_read": False,
                },
            )
            print(json.dumps(report, sort_keys=True), flush=True)
            return 0

        bundle = publish_recovery_bundle(
            output=output / "training/bundle",
            model=selected_model,
            checkpoint_sha256=checkpoint["checkpoint_sha256"],
            training_mix_sha256=training_mix["manifest_sha256"],
        )
        report = _terminal(
            output,
            started=started,
            manifest_sha256=manifest_sha256,
            verdict="GO",
            reason="full-action preference candidate passed offline qualification",
            evidence={
                "sidecar_manifest_sha256": sidecars["manifest_sha256"],
                "control_index_manifest_sha256": control_index["manifest_sha256"],
                "audit_index_manifest_sha256": audit_index["manifest_sha256"],
                "training_report_sha256": training_report["report_sha256"],
                "selection_report_sha256": selection_report["report_sha256"],
                "candidate_lock_sha256": candidate_lock["lock_sha256"],
                "audit_report_sha256": audit_report["report_sha256"],
                "checkpoint_sha256": checkpoint["checkpoint_sha256"],
                "candidate_bundle_sha256": bundle["bundle_sha256"],
                "strength_roots_read": False,
            },
        )
        print(json.dumps(report, sort_keys=True), flush=True)
        return 0
    except (
        BundleError,
        DemonstrationCorpusError,
        PreferenceDistillationError,
        RapidError,
        RecoveryError,
        SelfPlayError,
        subprocess.CalledProcessError,
    ) as error:
        report = _terminal(
            output,
            started=started,
            manifest_sha256=manifest_sha256,
            verdict="INVALID",
            reason=str(error),
            evidence={"strength_roots_read": False},
        )
        print(json.dumps(report, sort_keys=True), flush=True)
        return 2


def main() -> int:
    return _run(parser().parse_args())


if __name__ == "__main__":
    raise SystemExit(main())
