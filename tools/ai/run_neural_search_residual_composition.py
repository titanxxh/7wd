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
from tools.ai.neural_search.crossfit_distillation import (  # noqa: E402
    audit_gates,
    create_crossfit_bga_split,
    create_crossfit_pair_split,
    evaluate_crossfit_audit,
)
from tools.ai.neural_search.demonstrations import (  # noqa: E402
    DemonstrationCorpusError,
)
from tools.ai.neural_search.rapid import RapidError, write_json_once  # noqa: E402
from tools.ai.neural_search.recovery import (  # noqa: E402
    RecoveryError,
    final_verdict,
    publish_recovery_bundle,
)
from tools.ai.neural_search.residual_composition import (  # noqa: E402
    CONFIRMATION_EVALUATION_SET,
    CONFIRMATION_ROOT_COUNT,
    CONFIRMATION_ROOT_START,
    EXPECTED_CANDIDATE_MODEL_STATE_SHA256,
    EXPECTED_CANDIDATE_BUNDLE_SHA256,
    EXPECTED_CANDIDATE_MODEL_FILE_SHA256,
    EXPECTED_CANDIDATE_POLICY_ID,
    EXPECTED_FROZEN_VALUE_STATE_SHA256,
    EXPECTED_G0_BUNDLE_SHA256,
    EXPECTED_G0_MODEL_STATE_SHA256,
    EXPECTED_OUTCOME_BUNDLE_SHA256,
    EXPECTED_OUTCOME_CHECKPOINT_SHA256,
    EXPECTED_OUTCOME_MODEL_STATE_SHA256,
    EXPECTED_TEACHER_BUNDLE_SHA256,
    EXPECTED_TEACHER_MODEL_STATE_SHA256,
    EXPECTED_V11_AUDIT_REPORT_SHA256,
    EXPECTED_V11_CANDIDATE_LOCK_SHA256,
    EXPECTED_V11_REPORT_SHA256,
    EXPECTED_V12_REPORT_SHA256,
    EXPECTED_V6_REPORT_SHA256,
    EXPECTED_V7_REPORT_SHA256,
    MAXIMUM_SECONDS,
    RESIDUAL_COMPOSITION_CONTRACT_ID,
    RESIDUAL_COMPOSITION_PROFILE_ID,
    SCREEN_EVALUATION_SET,
    SCREEN_ROOT_COUNT,
    SCREEN_ROOT_START,
    ResidualCompositionError,
    construct_residual_candidate,
    construction_identity,
    create_residual_logical_checkpoint,
    create_residual_training_mix,
)
from tools.ai.neural_search.selfplay import SelfPlayError  # noqa: E402
from tools.ai.neural_search.split import RUN_SEED, semantic_sha256  # noqa: E402
from tools.ai.neural_search.success_conditioning import screen_passes  # noqa: E402
from tools.ai.neural_search.teacher_distillation import (  # noqa: E402
    EXPECTED_CORPUS_SHA256,
    EXPECTED_WARM_START_MANIFEST_SHA256,
    MappedTeacherCorpus,
    TeacherDistillationError,
)
from tools.ai.neural_search.warmstart import (  # noqa: E402
    WarmStartError,
    WarmStartProgress,
    load_checkpoint as load_warm_start_checkpoint,
    semantic_state_sha256,
)
from tools.ai.ppo.evaluation import EvaluationError  # noqa: E402
from tools.ai.run_neural_search_halfstep_distillation import (  # noqa: E402
    V10_ROOT,
    _validate_v10,
)
from tools.ai.run_neural_search_seat_router import (  # noqa: E402
    PINNED_IMAGE,
    PINNED_IMAGE_ID,
    _evaluate,
    _file_sha256,
    _git,
    _sealed,
)
from tools.ai.run_neural_search_teacher_distillation import (  # noqa: E402
    DEFAULT_CORPUS,
    PARENT_ROOT,
    _validate_inputs,
)


V6_V1_ROOT = (
    ROOT
    / "artifacts/ai-training/rapid-v6-multigeneration-recovery/seed-20260803-v1"
)
V6_V2_ROOT = (
    ROOT
    / "artifacts/ai-training/rapid-v6-multigeneration-recovery/seed-20260803-v2"
)
V7_ROOT = (
    ROOT
    / "artifacts/ai-training/rapid-v7-multigeneration-replication/seed-20260803-v1"
)
V11_ROOT = (
    ROOT
    / "artifacts/ai-training/rapid-v11-one-step-halfstep/seed-20260803-v1"
)
V12_ROOT = (
    ROOT / "artifacts/ai-training/rapid-v12-seat-router/seed-20260803-v1"
)
DEFAULT_OUTPUT = (
    ROOT
    / "artifacts/ai-training/rapid-v13-residual-composition/seed-20260803-v1"
)
REPORT_CONTRACT_ID = "rapid-v13-orthogonal-residual-report-v1"


def parser() -> argparse.ArgumentParser:
    result = argparse.ArgumentParser()
    result.add_argument("--runner", type=Path, required=True)
    result.add_argument("--parent-root", type=Path, default=PARENT_ROOT)
    result.add_argument("--corpus", type=Path, default=DEFAULT_CORPUS)
    result.add_argument("--v6-v1-root", type=Path, default=V6_V1_ROOT)
    result.add_argument("--v6-v2-root", type=Path, default=V6_V2_ROOT)
    result.add_argument("--v7-root", type=Path, default=V7_ROOT)
    result.add_argument("--v10-root", type=Path, default=V10_ROOT)
    result.add_argument("--v11-root", type=Path, default=V11_ROOT)
    result.add_argument("--v12-root", type=Path, default=V12_ROOT)
    result.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    result.add_argument("--evaluation-workers", type=int, default=2)
    return result


def _deadline(started: datetime) -> None:
    if (datetime.now(timezone.utc) - started).total_seconds() > MAXIMUM_SECONDS:
        raise ResidualCompositionError(
            "Rapid v13 exceeded the 65-minute deadline"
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
    write_json_once(output / "rapid-v13-report.json", report)
    return report


def _validate_sources(arguments: argparse.Namespace) -> dict[str, object]:
    v6_v1 = arguments.v6_v1_root.resolve()
    v6_v2 = arguments.v6_v2_root.resolve()
    v7_root = arguments.v7_root.resolve()
    v11_root = arguments.v11_root.resolve()
    v12_root = arguments.v12_root.resolve()
    outcome_bundle = load_bundle(v6_v1 / "training/bundle")
    outcome_checkpoint = _sealed(
        v6_v1 / "training/logical-checkpoint.json", "checkpoint_sha256"
    )
    outcome_training = _sealed(
        v6_v1 / "training/training-report.json", "report_sha256"
    )
    v6_report = _sealed(v6_v2 / "rapid-v6-report.json", "report_sha256")
    v7_report = _sealed(v7_root / "rapid-v7-report.json", "report_sha256")
    teacher_bundle = load_bundle(v11_root / "training/bundle")
    v11_lock = _sealed(
        v11_root / "training/candidate-lock.json", "lock_sha256"
    )
    v11_audit = _sealed(
        v11_root / "training/audit-report.json", "report_sha256"
    )
    v11_report = _sealed(v11_root / "rapid-v11-report.json", "report_sha256")
    v12_report = _sealed(v12_root / "rapid-v12-report.json", "report_sha256")
    if (
        outcome_bundle.get("bundle_sha256") != EXPECTED_OUTCOME_BUNDLE_SHA256
        or outcome_checkpoint.get("checkpoint_sha256")
        != EXPECTED_OUTCOME_CHECKPOINT_SHA256
        or outcome_checkpoint.get("model_state_sha256")
        != EXPECTED_OUTCOME_MODEL_STATE_SHA256
        or outcome_training.get("model_state_sha256")
        != EXPECTED_OUTCOME_MODEL_STATE_SHA256
        or outcome_training.get("value_state_after_sha256")
        != EXPECTED_FROZEN_VALUE_STATE_SHA256
        or v6_report.get("report_sha256") != EXPECTED_V6_REPORT_SHA256
        or v6_report.get("verdict") != "GO"
        or v6_report.get("evidence", {}).get("candidate_bundle_sha256")
        != EXPECTED_OUTCOME_BUNDLE_SHA256
        or v7_report.get("report_sha256") != EXPECTED_V7_REPORT_SHA256
        or v7_report.get("verdict") != "NO-GO"
        or v7_report.get("evidence", {}).get("candidate_bundle_sha256")
        != EXPECTED_OUTCOME_BUNDLE_SHA256
        or v7_report.get("evidence", {}).get("gates")
        != {"direct": False, "one_step": True}
        or teacher_bundle.get("bundle_sha256")
        != EXPECTED_TEACHER_BUNDLE_SHA256
        or v11_lock.get("lock_sha256")
        != EXPECTED_V11_CANDIDATE_LOCK_SHA256
        or v11_audit.get("report_sha256")
        != EXPECTED_V11_AUDIT_REPORT_SHA256
        or v11_audit.get("qualification_gates", {}).get("passed") is not True
        or v11_report.get("report_sha256") != EXPECTED_V11_REPORT_SHA256
        or v11_report.get("verdict") != "NO-GO"
        or v12_report.get("report_sha256") != EXPECTED_V12_REPORT_SHA256
        or v12_report.get("verdict") != "NO-GO"
        or v12_report.get("evidence", {}).get("gates", {}).get("direct")
        is not False
        or v12_report.get("evidence", {}).get("gates", {}).get("one_step")
        is not True
    ):
        raise ResidualCompositionError("Rapid v13 frozen source evidence differs")
    return {
        "outcome_bundle": outcome_bundle,
        "outcome_checkpoint": outcome_checkpoint,
        "outcome_training": outcome_training,
        "v6_report": v6_report,
        "v7_report": v7_report,
        "teacher_bundle": teacher_bundle,
        "v11_lock": v11_lock,
        "v11_audit": v11_audit,
        "v11_report": v11_report,
        "v12_report": v12_report,
    }


def _run(arguments: argparse.Namespace) -> int:
    started = datetime.now(timezone.utc)
    output = arguments.output.resolve()
    manifest_sha256: str | None = None
    try:
        if arguments.evaluation_workers != 2:
            raise ResidualCompositionError(
                "formal Rapid v13 requires 2 evaluation workers"
            )
        if output.exists():
            raise ResidualCompositionError("Rapid v13 output root already exists")
        if _git("status", "--porcelain"):
            raise ResidualCompositionError(
                "formal Rapid v13 requires a clean worktree"
            )
        runner = arguments.runner.resolve()
        parent_root = arguments.parent_root.resolve()
        v10_root = arguments.v10_root.resolve()
        inputs = _validate_inputs(
            parent_root=parent_root,
            corpus_root=arguments.corpus.resolve(),
            runner=runner,
        )
        v10 = _validate_v10(v10_root)
        if create_crossfit_pair_split(inputs["generation"].manifest) != v10[
            "pair_split"
        ]:
            raise ResidualCompositionError("v13 teacher split recomputation differs")
        if create_crossfit_bga_split(inputs["corpus"].manifest) != v10[
            "bga_split"
        ]:
            raise ResidualCompositionError("v13 BGA split recomputation differs")
        _validate_sources(arguments)
        mix = create_residual_training_mix()
        checkpoint = create_residual_logical_checkpoint(mix["manifest_sha256"])
        output.mkdir(parents=True, mode=0o700)
        run_manifest: dict[str, object] = {
            "contract_id": RESIDUAL_COMPOSITION_CONTRACT_ID,
            "schema_version": 1,
            "source_commit": _git("rev-parse", "HEAD"),
            "clean_worktree": True,
            "run_seed": RUN_SEED,
            "runtime": {
                "image": PINNED_IMAGE,
                "image_id": PINNED_IMAGE_ID,
                "construction_device": "cuda",
                "evaluation_device": "cpu",
            },
            "wall_clock": {
                "started_at": started.isoformat(),
                "deadline": (
                    started + timedelta(seconds=MAXIMUM_SECONDS)
                ).isoformat(),
                "maximum_seconds": MAXIMUM_SECONDS,
            },
            "inputs": {
                "g0_bundle_sha256": EXPECTED_G0_BUNDLE_SHA256,
                "g0_model_state_sha256": EXPECTED_G0_MODEL_STATE_SHA256,
                "outcome_bundle_sha256": EXPECTED_OUTCOME_BUNDLE_SHA256,
                "outcome_model_state_sha256": (
                    EXPECTED_OUTCOME_MODEL_STATE_SHA256
                ),
                "outcome_checkpoint_sha256": (
                    EXPECTED_OUTCOME_CHECKPOINT_SHA256
                ),
                "rapid_v6_report_sha256": EXPECTED_V6_REPORT_SHA256,
                "rapid_v7_report_sha256": EXPECTED_V7_REPORT_SHA256,
                "teacher_bundle_sha256": EXPECTED_TEACHER_BUNDLE_SHA256,
                "teacher_model_state_sha256": (
                    EXPECTED_TEACHER_MODEL_STATE_SHA256
                ),
                "rapid_v11_candidate_lock_sha256": (
                    EXPECTED_V11_CANDIDATE_LOCK_SHA256
                ),
                "rapid_v11_audit_report_sha256": (
                    EXPECTED_V11_AUDIT_REPORT_SHA256
                ),
                "rapid_v11_report_sha256": EXPECTED_V11_REPORT_SHA256,
                "rapid_v12_report_sha256": EXPECTED_V12_REPORT_SHA256,
                "demonstration_corpus_sha256": EXPECTED_CORPUS_SHA256,
                "pair_split_manifest_sha256": v10["pair_split"][
                    "manifest_sha256"
                ],
                "bga_split_manifest_sha256": v10["bga_split"][
                    "manifest_sha256"
                ],
                "evaluation_runner_sha256": _file_sha256(runner),
            },
            "candidate": {
                "profile_id": RESIDUAL_COMPOSITION_PROFILE_ID,
                "formula": "outcome + (teacher - g0)",
                "model_state_sha256": EXPECTED_CANDIDATE_MODEL_STATE_SHA256,
                "value_state_sha256": EXPECTED_FROZEN_VALUE_STATE_SHA256,
                "training_mix_sha256": mix["manifest_sha256"],
                "checkpoint_sha256": checkpoint["checkpoint_sha256"],
            },
            "orchestration": {
                "construction_repetitions": 2,
                "audit_repetitions": 2,
                "evaluation_workers": arguments.evaluation_workers,
                "root_batch_size": 1,
            },
            "root_domains": mix["root_domains"],
            "isolation": {
                "replay_refetched": False,
                "sidecars_relabelled": False,
                "new_logical_games_generated": False,
                "source_models_retrained": False,
                "historical_game_payloads_read": False,
                "prior_strength_roots_reused": False,
                "formula_selected_from_audit": False,
                "bga_supervised_heldout_read": False,
                "selection_read": False,
                "validation_read": False,
                "test_v1_read": False,
            },
        }
        run_manifest["manifest_sha256"] = semantic_sha256(run_manifest)
        manifest_sha256 = str(run_manifest["manifest_sha256"])
        write_json_once(output / "run-manifest.json", run_manifest)
        write_json_once(output / "training/training-mix.json", mix)
        write_json_once(output / "training/logical-checkpoint.json", checkpoint)

        base_bundle = parent_root / "warm-start/bundle"
        outcome_bundle = arguments.v6_v1_root.resolve() / "training/bundle"
        teacher_bundle = arguments.v11_root.resolve() / "training/bundle"
        first = construct_residual_candidate(
            base_bundle=base_bundle,
            outcome_bundle=outcome_bundle,
            teacher_bundle=teacher_bundle,
            device=torch.device("cuda"),
        )
        second = construct_residual_candidate(
            base_bundle=base_bundle,
            outcome_bundle=outcome_bundle,
            teacher_bundle=teacher_bundle,
            device=torch.device("cuda"),
        )
        if construction_identity(first) != construction_identity(second):
            raise ResidualCompositionError("v13 candidate reconstruction differs")
        construction: dict[str, object] = {
            "contract_id": "rapid-v13-orthogonal-residual-construction-v1",
            "schema_version": 1,
            "run_manifest_sha256": manifest_sha256,
            "training_mix_sha256": mix["manifest_sha256"],
            "checkpoint_sha256": checkpoint["checkpoint_sha256"],
            **construction_identity(first),
            "reproducibility": {
                "construction_repetitions": 2,
                "identical": True,
            },
        }
        construction["report_sha256"] = semantic_sha256(construction)
        write_json_once(
            output / "training/construction-report.json", construction
        )
        candidate_lock: dict[str, object] = {
            "contract_id": "rapid-v13-orthogonal-residual-candidate-lock-v1",
            "schema_version": 1,
            "run_manifest_sha256": manifest_sha256,
            "construction_report_sha256": construction["report_sha256"],
            "training_mix_sha256": mix["manifest_sha256"],
            "checkpoint_sha256": checkpoint["checkpoint_sha256"],
            "model_state_sha256": EXPECTED_CANDIDATE_MODEL_STATE_SHA256,
            "value_state_sha256": EXPECTED_FROZEN_VALUE_STATE_SHA256,
            "audit_status": "unread",
            "strength_status": "unread",
        }
        candidate_lock["lock_sha256"] = semantic_sha256(candidate_lock)
        write_json_once(output / "training/candidate-lock.json", candidate_lock)
        _deadline(started)

        parent_model, _, progress = load_warm_start_checkpoint(
            parent_root / "warm-start/checkpoint-000256",
            device=torch.device("cuda"),
            run_manifest_sha256=EXPECTED_WARM_START_MANIFEST_SHA256,
        )
        if (
            not isinstance(progress, WarmStartProgress)
            or progress.step != 256
            or semantic_state_sha256(parent_model.state_dict())
            != EXPECTED_G0_MODEL_STATE_SHA256
        ):
            raise ResidualCompositionError("v13 g0 checkpoint identity differs")
        teacher = MappedTeacherCorpus(
            v10_root / "teacher/index", verify_hashes=True
        )
        first_audit = evaluate_crossfit_audit(
            parent_model=parent_model,
            candidate_model=first["model"],
            corpus=inputs["corpus"],
            bga_split=v10["bga_split"],
            teacher=teacher,
            pair_split=v10["pair_split"],
            device=torch.device("cuda"),
        )
        second_audit = evaluate_crossfit_audit(
            parent_model=parent_model,
            candidate_model=second["model"],
            corpus=inputs["corpus"],
            bga_split=v10["bga_split"],
            teacher=teacher,
            pair_split=v10["pair_split"],
            device=torch.device("cuda"),
        )
        if first_audit != second_audit:
            raise ResidualCompositionError("v13 fixed audit rerun differs")
        gates = audit_gates(first_audit)
        if gates != first_audit["qualification_gates"]:
            raise ResidualCompositionError("v13 audit gate replay differs")
        audit: dict[str, object] = {
            "contract_id": "rapid-v13-orthogonal-residual-audit-v1",
            "schema_version": 1,
            "run_manifest_sha256": manifest_sha256,
            "candidate_lock_sha256": candidate_lock["lock_sha256"],
            "checkpoint_sha256": checkpoint["checkpoint_sha256"],
            **first_audit,
            "reproducibility": {"audit_repetitions": 2, "identical": True},
        }
        audit["report_sha256"] = semantic_sha256(audit)
        write_json_once(output / "training/audit-report.json", audit)
        _deadline(started)
        if not gates["passed"]:
            report = _terminal(
                output,
                started=started,
                manifest_sha256=manifest_sha256,
                verdict="NO-GO",
                reason="fixed residual candidate failed qualification audit",
                evidence={
                    "construction_report_sha256": construction[
                        "report_sha256"
                    ],
                    "candidate_lock_sha256": candidate_lock["lock_sha256"],
                    "audit_report_sha256": audit["report_sha256"],
                    "qualification_gates": gates,
                    "strength_roots_read": False,
                },
            )
            print(json.dumps(report, indent=2, sort_keys=True))
            return 0

        bundle = publish_recovery_bundle(
            output=output / "training/bundle",
            model=first["model"],
            checkpoint_sha256=checkpoint["checkpoint_sha256"],
            training_mix_sha256=mix["manifest_sha256"],
        )
        if (
            bundle["bundle_sha256"] != EXPECTED_CANDIDATE_BUNDLE_SHA256
            or bundle["policy_id"] != EXPECTED_CANDIDATE_POLICY_ID
            or bundle["model"]["sha256"]
            != EXPECTED_CANDIDATE_MODEL_FILE_SHA256
        ):
            raise ResidualCompositionError(
                "published residual bundle identity differs"
            )
        screen_armed: dict[str, object] = {
            "contract_id": "rapid-v13-residual-screen-read-once-v1",
            "schema_version": 1,
            "run_manifest_sha256": manifest_sha256,
            "candidate_bundle_sha256": bundle["bundle_sha256"],
            "candidate_lock_sha256": candidate_lock["lock_sha256"],
            "audit_report_sha256": audit["report_sha256"],
            "evaluation_set": SCREEN_EVALUATION_SET,
            "root_start": SCREEN_ROOT_START,
            "root_count": SCREEN_ROOT_COUNT,
            "armed_at": datetime.now(timezone.utc).isoformat(),
        }
        screen_armed["armed_sha256"] = semantic_sha256(screen_armed)
        write_json_once(output / "screen/armed.json", screen_armed)
        screen = _evaluate(
            runner=runner,
            candidate=output / "training/bundle",
            opponent=base_bundle,
            evaluation_set=SCREEN_EVALUATION_SET,
            root_start=SCREEN_ROOT_START,
            root_count=SCREEN_ROOT_COUNT,
            output=output / "evaluations/screen/report.json",
            scratch=output / "evaluations/screen/scratch",
            workers=arguments.evaluation_workers,
            started=started,
        )
        if not screen_passes(screen):
            report = _terminal(
                output,
                started=started,
                manifest_sha256=manifest_sha256,
                verdict="NO-GO",
                reason="qualified residual candidate failed the screen",
                evidence={
                    "candidate_bundle_sha256": bundle["bundle_sha256"],
                    "candidate_lock_sha256": candidate_lock["lock_sha256"],
                    "audit_report_sha256": audit["report_sha256"],
                    "screen_armed_sha256": screen_armed["armed_sha256"],
                    "screen_report_sha256": screen["report_sha256"],
                    "confirmation_armed": False,
                },
            )
            print(json.dumps(report, indent=2, sort_keys=True))
            return 0

        confirmation_armed: dict[str, object] = {
            "contract_id": "rapid-v13-residual-confirmation-read-once-v1",
            "schema_version": 1,
            "run_manifest_sha256": manifest_sha256,
            "candidate_bundle_sha256": bundle["bundle_sha256"],
            "screen_report_sha256": screen["report_sha256"],
            "evaluation_set": CONFIRMATION_EVALUATION_SET,
            "root_start": CONFIRMATION_ROOT_START,
            "root_count": CONFIRMATION_ROOT_COUNT,
            "order": [
                "candidate-vs-g0",
                "g0-vs-one-step",
                "candidate-vs-one-step",
            ],
            "seat_control": "same-root-double-seat",
            "armed_at": datetime.now(timezone.utc).isoformat(),
        }
        confirmation_armed["armed_sha256"] = semantic_sha256(
            confirmation_armed
        )
        write_json_once(output / "confirmation/armed.json", confirmation_armed)
        direct = _evaluate(
            runner=runner,
            candidate=output / "training/bundle",
            opponent=base_bundle,
            evaluation_set=CONFIRMATION_EVALUATION_SET,
            root_start=CONFIRMATION_ROOT_START,
            root_count=CONFIRMATION_ROOT_COUNT,
            output=output / "evaluations/confirmation/candidate-vs-g0/report.json",
            scratch=output / "evaluations/confirmation/candidate-vs-g0/scratch",
            workers=arguments.evaluation_workers,
            started=started,
        )
        g0_one_step = _evaluate(
            runner=runner,
            candidate=base_bundle,
            opponent="one_step:v1",
            evaluation_set=CONFIRMATION_EVALUATION_SET,
            root_start=CONFIRMATION_ROOT_START,
            root_count=CONFIRMATION_ROOT_COUNT,
            output=output / "evaluations/confirmation/g0-vs-one-step/report.json",
            scratch=output / "evaluations/confirmation/g0-vs-one-step/scratch",
            workers=arguments.evaluation_workers,
            started=started,
        )
        candidate_one_step = _evaluate(
            runner=runner,
            candidate=output / "training/bundle",
            opponent="one_step:v1",
            evaluation_set=CONFIRMATION_EVALUATION_SET,
            root_start=CONFIRMATION_ROOT_START,
            root_count=CONFIRMATION_ROOT_COUNT,
            output=output
            / "evaluations/confirmation/candidate-vs-one-step/report.json",
            scratch=output
            / "evaluations/confirmation/candidate-vs-one-step/scratch",
            workers=arguments.evaluation_workers,
            started=started,
        )
        verdict = final_verdict(
            direct=direct,
            g0_vs_one_step=g0_one_step,
            selected_vs_one_step=candidate_one_step,
        )
        report = _terminal(
            output,
            started=started,
            manifest_sha256=manifest_sha256,
            verdict=verdict.verdict,
            reason=(
                "orthogonal residual candidate passed both confirmation gates"
                if verdict.verdict == "GO"
                else "valid residual candidate failed a confirmation gate"
            ),
            evidence={
                "construction_report_sha256": construction["report_sha256"],
                "candidate_lock_sha256": candidate_lock["lock_sha256"],
                "audit_report_sha256": audit["report_sha256"],
                "candidate_bundle_sha256": bundle["bundle_sha256"],
                "screen_armed_sha256": screen_armed["armed_sha256"],
                "screen_report_sha256": screen["report_sha256"],
                "confirmation_armed_sha256": confirmation_armed[
                    "armed_sha256"
                ],
                "confirmation_reports": {
                    "candidate_vs_g0": direct["report_sha256"],
                    "g0_vs_one_step": g0_one_step["report_sha256"],
                    "candidate_vs_one_step": candidate_one_step[
                        "report_sha256"
                    ],
                },
                "gates": {
                    "qualification": gates,
                    "screen": True,
                    "direct": verdict.direct_gate,
                    "one_step": verdict.one_step_gate,
                    "performance_and_resources": True,
                },
                "one_step_delta": {
                    "overall": verdict.one_step_delta.overall,
                    "by_seat": list(verdict.one_step_delta.by_seat),
                },
            },
        )
        print(json.dumps(report, indent=2, sort_keys=True))
        return 0
    except (
        BundleError,
        DemonstrationCorpusError,
        EvaluationError,
        OSError,
        RapidError,
        RecoveryError,
        ResidualCompositionError,
        RuntimeError,
        SelfPlayError,
        subprocess.CalledProcessError,
        TeacherDistillationError,
        ValueError,
        WarmStartError,
    ) as error:
        if output.exists() and not (output / "rapid-v13-report.json").exists():
            report = _terminal(
                output,
                started=started,
                manifest_sha256=manifest_sha256,
                verdict="INVALID",
                reason=str(error),
                evidence={},
            )
            print(json.dumps(report, indent=2, sort_keys=True), file=sys.stderr)
        else:
            print(f"Rapid v13 failed: {error}", file=sys.stderr)
        return 1


def main(argv: list[str] | None = None) -> int:
    return _run(parser().parse_args(argv))


if __name__ == "__main__":
    raise SystemExit(main())
