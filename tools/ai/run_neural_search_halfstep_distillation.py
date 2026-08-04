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

from tools.ai.neural_search.bundle import BundleError  # noqa: E402
from tools.ai.neural_search.crossfit_distillation import (  # noqa: E402
    audit_gates,
    create_crossfit_bga_split,
    create_crossfit_pair_split,
    evaluate_crossfit_audit,
)
from tools.ai.neural_search.demonstrations import (  # noqa: E402
    DemonstrationCorpusError,
)
from tools.ai.neural_search.halfstep_distillation import (  # noqa: E402
    CONFIRMATION_EVALUATION_SET,
    CONFIRMATION_ROOT_COUNT,
    CONFIRMATION_ROOT_START,
    EXPECTED_BGA_SPLIT_SHA256,
    EXPECTED_DIRECTION_OPTIMIZER_STATE_SHA256,
    EXPECTED_HALFSTEP_MODEL_STATE_SHA256,
    EXPECTED_PAIR_SPLIT_SHA256,
    EXPECTED_RELABEL_PARITY_REPORT_SHA256,
    EXPECTED_SIDECAR_MANIFEST_SHA256,
    EXPECTED_TEACHER_INDEX_MANIFEST_SHA256,
    EXPECTED_V10_REPORT_SHA256,
    EXPECTED_V10_RUN_MANIFEST_SHA256,
    EXPECTED_V10_SELECTION_REPORT_SHA256,
    HALFSTEP_ALPHA,
    HALFSTEP_CONTRACT_ID,
    HALFSTEP_PROFILE_ID,
    MAXIMUM_SECONDS,
    SCREEN_EVALUATION_SET,
    SCREEN_ROOT_COUNT,
    SCREEN_ROOT_START,
    construct_halfstep_candidate,
    construction_identity,
    create_halfstep_training_mix,
)
from tools.ai.neural_search.rapid import RapidError, write_json_once  # noqa: E402
from tools.ai.neural_search.recovery import (  # noqa: E402
    RecoveryError,
    final_verdict,
    publish_recovery_bundle,
)
from tools.ai.neural_search.selfplay import SelfPlayError  # noqa: E402
from tools.ai.neural_search.split import RUN_SEED, semantic_sha256  # noqa: E402
from tools.ai.neural_search.success_conditioning import screen_passes  # noqa: E402
from tools.ai.neural_search.teacher_distillation import (  # noqa: E402
    EXPECTED_CORPUS_SHA256,
    EXPECTED_FROZEN_VALUE_STATE_SHA256,
    EXPECTED_G0_BUNDLE_SHA256,
    EXPECTED_G1_SELF_PLAY_SHA256,
    EXPECTED_WARM_START_CHECKPOINT_SHA256,
    EXPECTED_WARM_START_MANIFEST_SHA256,
    TEACHER_POLICY,
    TEACHER_POLICY_HASH,
    MappedTeacherCorpus,
    TeacherDistillationError,
)
from tools.ai.neural_search.warmstart import (  # noqa: E402
    WarmStartError,
    WarmStartProgress,
    load_checkpoint as load_warm_start_checkpoint,
)
from tools.ai.ppo.evaluation import EvaluationError  # noqa: E402
from tools.ai.run_neural_search_multigeneration import (  # noqa: E402
    _evaluate,
    _git,
    _sealed,
)
from tools.ai.run_neural_search_teacher_distillation import (  # noqa: E402
    DEFAULT_CORPUS,
    PARENT_ROOT,
    _validate_inputs,
)


V10_ROOT = ROOT / "artifacts/ai-training/rapid-v10-one-step-crossfit/seed-20260803-v1"
DEFAULT_OUTPUT = (
    ROOT / "artifacts/ai-training/rapid-v11-one-step-halfstep/seed-20260803-v1"
)
REPORT_CONTRACT_ID = "rapid-v11-one-step-halfstep-report-v1"


def parser() -> argparse.ArgumentParser:
    result = argparse.ArgumentParser()
    result.add_argument("--runner", type=Path, required=True)
    result.add_argument("--parent-root", type=Path, default=PARENT_ROOT)
    result.add_argument("--corpus", type=Path, default=DEFAULT_CORPUS)
    result.add_argument("--v10-root", type=Path, default=V10_ROOT)
    result.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    result.add_argument("--evaluation-workers", type=int, default=2)
    return result


def _deadline(started: datetime) -> None:
    if (datetime.now(timezone.utc) - started).total_seconds() > MAXIMUM_SECONDS:
        raise TeacherDistillationError("Rapid v11 exceeded the 65-minute deadline")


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
    write_json_once(output / "rapid-v11-report.json", report)
    return report


def _validate_v10(v10_root: Path) -> dict[str, dict[str, object]]:
    evidence = {
        "report": _sealed(v10_root / "rapid-v10-report.json", "report_sha256"),
        "run": _sealed(v10_root / "run-manifest.json", "manifest_sha256"),
        "selection": _sealed(
            v10_root / "training/selection-report.json", "report_sha256"
        ),
        "pair_split": _sealed(
            v10_root / "teacher/pair-split.json", "manifest_sha256"
        ),
        "bga_split": _sealed(
            v10_root / "training/bga-split.json", "manifest_sha256"
        ),
        "sidecars": _sealed(
            v10_root / "teacher/sidecars/manifest.json", "manifest_sha256"
        ),
        "index": _sealed(
            v10_root / "teacher/index/manifest.json", "manifest_sha256"
        ),
        "parity": _sealed(
            v10_root / "preflight/relabel-parity/report.json", "report_sha256"
        ),
    }
    report = evidence["report"]
    run = evidence["run"]
    selection = evidence["selection"]
    pair_split = evidence["pair_split"]
    bga_split = evidence["bga_split"]
    sidecars = evidence["sidecars"]
    index = evidence["index"]
    parity = evidence["parity"]
    if (
        report.get("report_sha256") != EXPECTED_V10_REPORT_SHA256
        or report.get("verdict") != "NO-GO"
        or report.get("evidence", {}).get("audit_read") is not False
        or report.get("evidence", {}).get("strength_roots_read") is not False
        or run.get("manifest_sha256") != EXPECTED_V10_RUN_MANIFEST_SHA256
        or selection.get("report_sha256")
        != EXPECTED_V10_SELECTION_REPORT_SHA256
        or selection.get("selected_update") is not None
        or selection.get("eligible_updates") != []
        or pair_split.get("manifest_sha256") != EXPECTED_PAIR_SPLIT_SHA256
        or bga_split.get("manifest_sha256") != EXPECTED_BGA_SPLIT_SHA256
        or sidecars.get("manifest_sha256") != EXPECTED_SIDECAR_MANIFEST_SHA256
        or sidecars.get("split_manifest_sha256") != EXPECTED_PAIR_SPLIT_SHA256
        or index.get("manifest_sha256")
        != EXPECTED_TEACHER_INDEX_MANIFEST_SHA256
        or parity.get("report_sha256")
        != EXPECTED_RELABEL_PARITY_REPORT_SHA256
        or parity.get("identical") is not True
    ):
        raise TeacherDistillationError("Rapid v10 frozen evidence differs")
    partition = index.get("partition", {})
    if (
        partition.get("update_rows") != 7_920
        or partition.get("diagnostic_rows") != 7_924
        or partition.get("terminal_payload_in_index") is not False
        or partition.get("search_visit_payload_in_index") is not False
    ):
        raise TeacherDistillationError("Rapid v10 private index isolation differs")
    return evidence


def _run(arguments: argparse.Namespace) -> int:
    started = datetime.now(timezone.utc)
    output = arguments.output.resolve()
    manifest_sha256: str | None = None
    try:
        if arguments.evaluation_workers != 2:
            raise TeacherDistillationError(
                "formal Rapid v11 requires 2 evaluation workers"
            )
        if output.exists():
            raise TeacherDistillationError("Rapid v11 output root already exists")
        if _git("status", "--porcelain"):
            raise TeacherDistillationError("formal Rapid v11 requires a clean worktree")
        inputs = _validate_inputs(
            parent_root=arguments.parent_root.resolve(),
            corpus_root=arguments.corpus.resolve(),
            runner=arguments.runner.resolve(),
        )
        v10_root = arguments.v10_root.resolve()
        v10 = _validate_v10(v10_root)
        if create_crossfit_pair_split(inputs["generation"].manifest) != v10["pair_split"]:
            raise TeacherDistillationError("Rapid v10 teacher split recomputation differs")
        if create_crossfit_bga_split(inputs["corpus"].manifest) != v10["bga_split"]:
            raise TeacherDistillationError("Rapid v10 BGA split recomputation differs")
        teacher = MappedTeacherCorpus(v10_root / "teacher/index", verify_hashes=True)
        mix = create_halfstep_training_mix()
        output.mkdir(parents=True, mode=0o700)
        output.chmod(0o700)
        run_manifest: dict[str, object] = {
            "contract_id": HALFSTEP_CONTRACT_ID,
            "schema_version": 1,
            "source_commit": _git("rev-parse", "HEAD"),
            "run_seed": RUN_SEED,
            "wall_clock": {
                "started_at": started.isoformat(),
                "deadline": (
                    started + timedelta(seconds=MAXIMUM_SECONDS)
                ).isoformat(),
                "maximum_seconds": MAXIMUM_SECONDS,
            },
            "inputs": {
                "warm_start_manifest_sha256": EXPECTED_WARM_START_MANIFEST_SHA256,
                "warm_start_checkpoint_sha256": EXPECTED_WARM_START_CHECKPOINT_SHA256,
                "g0_bundle_sha256": EXPECTED_G0_BUNDLE_SHA256,
                "demonstration_corpus_sha256": EXPECTED_CORPUS_SHA256,
                "g0_self_play_manifest_sha256": EXPECTED_G1_SELF_PLAY_SHA256,
                "rapid_v10_report_sha256": EXPECTED_V10_REPORT_SHA256,
                "rapid_v10_run_manifest_sha256": EXPECTED_V10_RUN_MANIFEST_SHA256,
                "rapid_v10_selection_report_sha256": (
                    EXPECTED_V10_SELECTION_REPORT_SHA256
                ),
                "pair_split_manifest_sha256": EXPECTED_PAIR_SPLIT_SHA256,
                "bga_split_manifest_sha256": EXPECTED_BGA_SPLIT_SHA256,
                "sidecar_manifest_sha256": EXPECTED_SIDECAR_MANIFEST_SHA256,
                "teacher_index_manifest_sha256": (
                    EXPECTED_TEACHER_INDEX_MANIFEST_SHA256
                ),
                "relabel_parity_report_sha256": (
                    EXPECTED_RELABEL_PARITY_REPORT_SHA256
                ),
                "teacher_policy": TEACHER_POLICY,
                "teacher_policy_hash": TEACHER_POLICY_HASH,
                "evaluation_runner_sha256": inputs["runner_sha256"],
            },
            "candidate": HALFSTEP_PROFILE_ID,
            "orchestration": {
                "construction_repetitions": 2,
                "audit_repetitions": 2,
                "evaluation_workers": arguments.evaluation_workers,
                "root_batch_size": 1,
            },
            "root_domains": {
                SCREEN_EVALUATION_SET: [
                    SCREEN_ROOT_START,
                    SCREEN_ROOT_START + SCREEN_ROOT_COUNT,
                ],
                CONFIRMATION_EVALUATION_SET: [
                    CONFIRMATION_ROOT_START,
                    CONFIRMATION_ROOT_START + CONFIRMATION_ROOT_COUNT,
                ],
            },
            "isolation": {
                "replay_refetched": False,
                "sidecars_relabelled": False,
                "new_logical_self_play_generated": False,
                "source_trajectory_actions_changed": False,
                "v10_control_payload_read": False,
                "audit_read_before_candidate_lock": False,
                "terminal_payload_used_for_training": False,
                "search_visits_used_for_training": False,
                "replay_supervised_heldout_read": False,
                "v10_strength_roots_read": False,
                "prior_evaluation_payloads_read": False,
                "selection_read": False,
                "validation_read": False,
                "test_v1_read": False,
            },
        }
        run_manifest["manifest_sha256"] = semantic_sha256(run_manifest)
        manifest_sha256 = str(run_manifest["manifest_sha256"])
        write_json_once(output / "run-manifest.json", run_manifest)
        write_json_once(output / "training/training-mix.json", mix)
        parent_model, _, progress = load_warm_start_checkpoint(
            arguments.parent_root.resolve() / "warm-start/checkpoint-000256",
            device=torch.device("cuda"),
            run_manifest_sha256=EXPECTED_WARM_START_MANIFEST_SHA256,
        )
        if not isinstance(progress, WarmStartProgress) or progress.step != 256:
            raise TeacherDistillationError("g0 warm-start checkpoint is incomplete")
        first = construct_halfstep_candidate(
            parent_model=parent_model,
            corpus=inputs["corpus"],
            bga_split=v10["bga_split"],
            teacher=teacher,
            device=torch.device("cuda"),
        )
        second = construct_halfstep_candidate(
            parent_model=parent_model,
            corpus=inputs["corpus"],
            bga_split=v10["bga_split"],
            teacher=teacher,
            device=torch.device("cuda"),
        )
        if construction_identity(first) != construction_identity(second):
            raise TeacherDistillationError("Rapid v11 candidate reconstruction differs")
        construction_report: dict[str, object] = {
            "contract_id": "rapid-v11-one-step-halfstep-construction-v1",
            "schema_version": 1,
            "run_manifest_sha256": manifest_sha256,
            "training_mix_sha256": mix["manifest_sha256"],
            **construction_identity(first),
            "runtime": first["runtime"],
            "reproducibility": {
                "construction_repetitions": 2,
                "identical": True,
                "second_candidate_model_state_sha256": second[
                    "candidate_model_state_sha256"
                ],
                "second_direction_optimizer_state_sha256": second[
                    "direction_optimizer_state_sha256"
                ],
            },
        }
        construction_report["report_sha256"] = semantic_sha256(construction_report)
        write_json_once(
            output / "training/construction-report.json", construction_report
        )
        _deadline(started)
        candidate_identity: dict[str, object] = {
            "contract_id": "rapid-v11-one-step-halfstep-logical-checkpoint-v1",
            "schema_version": 1,
            "training_mix_sha256": mix["manifest_sha256"],
            "construction_report_sha256": construction_report["report_sha256"],
            "alpha": HALFSTEP_ALPHA,
            "model_state_sha256": first["candidate_model_state_sha256"],
            "direction_optimizer_state_sha256": first[
                "direction_optimizer_state_sha256"
            ],
            "optimizer_is_resumable_candidate_state": False,
            "value_state_sha256": first["value_state_after_sha256"],
        }
        candidate_identity["checkpoint_sha256"] = semantic_sha256(candidate_identity)
        write_json_once(
            output / "training/logical-checkpoint.json", candidate_identity
        )
        candidate_lock: dict[str, object] = {
            "contract_id": "rapid-v11-one-step-halfstep-candidate-lock-v1",
            "schema_version": 1,
            "run_manifest_sha256": manifest_sha256,
            "construction_report_sha256": construction_report["report_sha256"],
            "checkpoint_sha256": candidate_identity["checkpoint_sha256"],
            "model_state_sha256": EXPECTED_HALFSTEP_MODEL_STATE_SHA256,
            "direction_optimizer_state_sha256": (
                EXPECTED_DIRECTION_OPTIMIZER_STATE_SHA256
            ),
            "audit_status": "unread",
            "strength_status": "unread",
        }
        candidate_lock["lock_sha256"] = semantic_sha256(candidate_lock)
        write_json_once(output / "training/candidate-lock.json", candidate_lock)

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
            raise TeacherDistillationError("Rapid v11 final-audit rerun differs")
        gates = audit_gates(first_audit)
        if gates != first_audit["qualification_gates"]:
            raise TeacherDistillationError("Rapid v11 audit gate replay differs")
        audit_report: dict[str, object] = {
            "contract_id": "rapid-v11-one-step-halfstep-audit-v1",
            "schema_version": 1,
            "run_manifest_sha256": manifest_sha256,
            "candidate_lock_sha256": candidate_lock["lock_sha256"],
            "checkpoint_sha256": candidate_identity["checkpoint_sha256"],
            **first_audit,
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
                reason="fixed half-step candidate failed fresh final-audit",
                evidence={
                    "construction_report_sha256": construction_report[
                        "report_sha256"
                    ],
                    "candidate_lock_sha256": candidate_lock["lock_sha256"],
                    "checkpoint_sha256": candidate_identity["checkpoint_sha256"],
                    "audit_report_sha256": audit_report["report_sha256"],
                    "qualification_gates": gates,
                    "strength_roots_read": False,
                },
            )
            print(json.dumps(report, indent=2, sort_keys=True))
            return 0

        bundle = publish_recovery_bundle(
            output=output / "training/bundle",
            model=first["model"],
            checkpoint_sha256=candidate_identity["checkpoint_sha256"],
            training_mix_sha256=mix["manifest_sha256"],
        )
        if first["value_state_after_sha256"] != EXPECTED_FROZEN_VALUE_STATE_SHA256:
            raise TeacherDistillationError("published half-step value identity differs")
        screen_armed: dict[str, object] = {
            "contract_id": "rapid-v11-one-step-halfstep-screen-read-once-v1",
            "schema_version": 1,
            "run_manifest_sha256": manifest_sha256,
            "candidate_bundle_sha256": bundle["bundle_sha256"],
            "audit_report_sha256": audit_report["report_sha256"],
            "evaluation_set": SCREEN_EVALUATION_SET,
            "root_start": SCREEN_ROOT_START,
            "root_count": SCREEN_ROOT_COUNT,
            "armed_at": datetime.now(timezone.utc).isoformat(),
        }
        screen_armed["armed_sha256"] = semantic_sha256(screen_armed)
        write_json_once(output / "screen/armed.json", screen_armed)
        screen = _evaluate(
            runner=arguments.runner.resolve(),
            candidate=output / "training/bundle",
            opponent=arguments.parent_root.resolve() / "warm-start/bundle",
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
                reason="qualified half-step candidate failed the catastrophic screen",
                evidence={
                    "audit_report_sha256": audit_report["report_sha256"],
                    "candidate_bundle_sha256": bundle["bundle_sha256"],
                    "screen_armed_sha256": screen_armed["armed_sha256"],
                    "screen_report_sha256": screen["report_sha256"],
                    "confirmation_armed": False,
                },
            )
            print(json.dumps(report, indent=2, sort_keys=True))
            return 0

        confirmation_armed: dict[str, object] = {
            "contract_id": "rapid-v11-one-step-halfstep-confirmation-read-once-v1",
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
        confirmation_armed["armed_sha256"] = semantic_sha256(confirmation_armed)
        write_json_once(output / "confirmation/armed.json", confirmation_armed)
        direct = _evaluate(
            runner=arguments.runner.resolve(),
            candidate=output / "training/bundle",
            opponent=arguments.parent_root.resolve() / "warm-start/bundle",
            evaluation_set=CONFIRMATION_EVALUATION_SET,
            root_start=CONFIRMATION_ROOT_START,
            root_count=CONFIRMATION_ROOT_COUNT,
            output=output / "evaluations/confirmation/candidate-vs-g0/report.json",
            scratch=output / "evaluations/confirmation/candidate-vs-g0/scratch",
            workers=arguments.evaluation_workers,
            started=started,
        )
        g0_one_step = _evaluate(
            runner=arguments.runner.resolve(),
            candidate=arguments.parent_root.resolve() / "warm-start/bundle",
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
            runner=arguments.runner.resolve(),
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
                "fixed half-step candidate passed both confirmation gates"
                if verdict.verdict == "GO"
                else "valid fixed half-step candidate failed a confirmation gate"
            ),
            evidence={
                "construction_report_sha256": construction_report["report_sha256"],
                "candidate_lock_sha256": candidate_lock["lock_sha256"],
                "audit_report_sha256": audit_report["report_sha256"],
                "candidate_bundle_sha256": bundle["bundle_sha256"],
                "screen_armed_sha256": screen_armed["armed_sha256"],
                "screen_report_sha256": screen["report_sha256"],
                "confirmation_armed_sha256": confirmation_armed["armed_sha256"],
                "confirmation_reports": {
                    "candidate_vs_g0": direct["report_sha256"],
                    "g0_vs_one_step": g0_one_step["report_sha256"],
                    "candidate_vs_one_step": candidate_one_step["report_sha256"],
                },
                "gates": {
                    "qualification": gates,
                    "direct": verdict.direct_gate,
                    "one_step": verdict.one_step_gate,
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
        RuntimeError,
        SelfPlayError,
        subprocess.CalledProcessError,
        TeacherDistillationError,
        ValueError,
        WarmStartError,
    ) as error:
        if output.exists() and not (output / "rapid-v11-report.json").exists():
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
            print(f"Rapid v11 failed: {error}", file=sys.stderr)
        return 1


def main(argv: list[str] | None = None) -> int:
    return _run(parser().parse_args(argv))


if __name__ == "__main__":
    raise SystemExit(main())
