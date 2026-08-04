#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import subprocess
import sys
from datetime import datetime, timedelta, timezone
from pathlib import Path


ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from tools.ai.neural_search.bundle import BundleError, load_bundle  # noqa: E402
from tools.ai.neural_search.preference_strength import (  # noqa: E402
    CONFIRMATION_EVALUATION_SET,
    CONFIRMATION_ROOT_COUNT,
    CONFIRMATION_ROOT_START,
    EXPECTED_RUNNER_SHA256,
    MAXIMUM_SECONDS,
    REPORT_CONTRACT_ID,
    RUN_CONTRACT_ID,
    SCREEN_EVALUATION_SET,
    SCREEN_ROOT_COUNT,
    SCREEN_ROOT_START,
    PreferenceStrengthError,
    screen_passes,
    validate_offline_evidence,
)
from tools.ai.neural_search.rapid import RapidError, write_json_once  # noqa: E402
from tools.ai.neural_search.recovery import (  # noqa: E402
    RecoveryError,
    final_verdict,
)
from tools.ai.neural_search.split import RUN_SEED, semantic_sha256  # noqa: E402
from tools.ai.ppo.evaluation import EvaluationError  # noqa: E402
from tools.ai.run_neural_search_seat_router import (  # noqa: E402
    PINNED_IMAGE,
    PINNED_IMAGE_ID,
    _evaluate,
    _file_sha256,
    _git,
    _sealed,
)


V6_ROOT = (
    ROOT
    / "artifacts/ai-training/rapid-v6-multigeneration-recovery/seed-20260803-v1"
)
OFFLINE_ROOT = (
    ROOT
    / "artifacts/ai-training/rapid-v15-one-step-preference/seed-20260803-v1"
)
DEFAULT_OUTPUT = (
    ROOT
    / "artifacts/ai-training/rapid-v15-one-step-preference-strength/seed-20260803-v1"
)


def parser() -> argparse.ArgumentParser:
    result = argparse.ArgumentParser()
    result.add_argument("--runner", type=Path, required=True)
    result.add_argument("--v6-root", type=Path, default=V6_ROOT)
    result.add_argument("--offline-root", type=Path, default=OFFLINE_ROOT)
    result.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    result.add_argument("--evaluation-workers", type=int, default=2)
    return result


def _deadline(started: datetime) -> None:
    if (datetime.now(timezone.utc) - started).total_seconds() > MAXIMUM_SECONDS:
        raise PreferenceStrengthError("Rapid v15 strength exceeded 45 minutes")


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
    write_json_once(output / "rapid-v15-strength-report.json", report)
    return report


def _run(arguments: argparse.Namespace) -> int:
    started = datetime.now(timezone.utc)
    output = arguments.output.resolve()
    manifest_sha256: str | None = None
    try:
        if output.exists():
            raise PreferenceStrengthError("Rapid v15 strength output root exists")
        if arguments.evaluation_workers != 2:
            raise PreferenceStrengthError(
                "formal Rapid v15 strength requires 2 evaluation workers"
            )
        if _git("status", "--porcelain"):
            raise PreferenceStrengthError(
                "formal Rapid v15 strength requires a clean worktree"
            )
        runner = arguments.runner.resolve()
        if (
            not runner.is_file()
            or runner.is_symlink()
            or _file_sha256(runner) != EXPECTED_RUNNER_SHA256
        ):
            raise PreferenceStrengthError("Rapid v15 evaluation runner identity differs")
        v6_root = arguments.v6_root.resolve()
        offline_root = arguments.offline_root.resolve()
        parent_path = v6_root / "training/bundle"
        candidate_path = offline_root / "training/bundle"
        parent_bundle = load_bundle(parent_path)
        candidate_bundle = load_bundle(candidate_path)
        offline_manifest = _sealed(
            offline_root / "run-manifest.json", "manifest_sha256"
        )
        offline_report = _sealed(
            offline_root / "rapid-v15-offline-report.json", "report_sha256"
        )
        candidate_lock = _sealed(
            offline_root / "training/candidate-lock.json", "lock_sha256"
        )
        audit_report = _sealed(
            offline_root / "training/audit-report.json", "report_sha256"
        )
        checkpoint = _sealed(
            offline_root / "training/logical-checkpoint.json", "checkpoint_sha256"
        )
        frozen = validate_offline_evidence(
            run_manifest=offline_manifest,
            report=offline_report,
            candidate_lock=candidate_lock,
            audit_report=audit_report,
            checkpoint=checkpoint,
            parent_bundle=parent_bundle,
            candidate_bundle=candidate_bundle,
        )
        output.mkdir(parents=True, mode=0o700)
        run_manifest: dict[str, object] = {
            "contract_id": RUN_CONTRACT_ID,
            "schema_version": 1,
            "source_commit": _git("rev-parse", "HEAD"),
            "clean_worktree": True,
            "run_seed": RUN_SEED,
            "runtime": {
                "image": PINNED_IMAGE,
                "image_id": PINNED_IMAGE_ID,
                "evaluation_device": "cpu",
            },
            "wall_clock": {
                "started_at": started.isoformat(),
                "deadline": (
                    started + timedelta(seconds=MAXIMUM_SECONDS)
                ).isoformat(),
                "maximum_seconds": MAXIMUM_SECONDS,
            },
            "inputs": {**frozen, "evaluation_runner_sha256": EXPECTED_RUNNER_SHA256},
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
            "orchestration": {
                "evaluation_workers": arguments.evaluation_workers,
                "root_batch_size": 1,
                "seat_control": "same-root-double-seat",
                "confirmation_order": [
                    "candidate-vs-parent",
                    "parent-vs-one-step",
                    "candidate-vs-one-step",
                ],
            },
            "gates": {
                "screen": {"overall": 0.5625, "by_seat": 0.5},
                "direct": {"overall": 0.515625, "by_seat": 0.46875},
                "one_step_delta": {"overall": 0.0, "by_seat": -0.03125},
                "decision_p95_ms": 500.0,
                "peak_rss_bytes_strictly_less_than": 4 * 1024**3,
            },
            "isolation": {
                "offline_artifacts_mutated": False,
                "prior_strength_roots_reused": False,
                "replication_read": False,
                "selection_read": False,
                "validation_read": False,
                "test_v1_read": False,
            },
        }
        run_manifest["manifest_sha256"] = semantic_sha256(run_manifest)
        manifest_sha256 = str(run_manifest["manifest_sha256"])
        write_json_once(output / "run-manifest.json", run_manifest)

        screen_armed: dict[str, object] = {
            "contract_id": "rapid-v15-one-step-preference-screen-read-once-v1",
            "schema_version": 1,
            "run_manifest_sha256": manifest_sha256,
            "offline_report_sha256": frozen["offline_report_sha256"],
            "candidate_lock_sha256": frozen["candidate_lock_sha256"],
            "audit_report_sha256": frozen["audit_report_sha256"],
            "candidate_bundle_sha256": frozen["candidate_bundle_sha256"],
            "evaluation_set": SCREEN_EVALUATION_SET,
            "root_start": SCREEN_ROOT_START,
            "root_count": SCREEN_ROOT_COUNT,
            "armed_at": datetime.now(timezone.utc).isoformat(),
        }
        screen_armed["armed_sha256"] = semantic_sha256(screen_armed)
        write_json_once(output / "screen/armed.json", screen_armed)
        screen = _evaluate(
            runner=runner,
            candidate=candidate_path,
            opponent=parent_path,
            evaluation_set=SCREEN_EVALUATION_SET,
            root_start=SCREEN_ROOT_START,
            root_count=SCREEN_ROOT_COUNT,
            output=output / "evaluations/screen/report.json",
            scratch=output / "evaluations/screen/scratch",
            workers=arguments.evaluation_workers,
            started=started,
        )
        _deadline(started)
        if not screen_passes(screen):
            report = _terminal(
                output,
                started=started,
                manifest_sha256=manifest_sha256,
                verdict="NO-GO",
                reason="qualified preference candidate failed the frozen screen",
                evidence={
                    **frozen,
                    "screen_armed_sha256": screen_armed["armed_sha256"],
                    "screen_report_sha256": screen["report_sha256"],
                    "confirmation_armed": False,
                    "replication_read": False,
                },
            )
            print(json.dumps(report, indent=2, sort_keys=True), flush=True)
            return 0

        confirmation_armed: dict[str, object] = {
            "contract_id": (
                "rapid-v15-one-step-preference-confirmation-read-once-v1"
            ),
            "schema_version": 1,
            "run_manifest_sha256": manifest_sha256,
            "candidate_bundle_sha256": frozen["candidate_bundle_sha256"],
            "screen_report_sha256": screen["report_sha256"],
            "evaluation_set": CONFIRMATION_EVALUATION_SET,
            "root_start": CONFIRMATION_ROOT_START,
            "root_count": CONFIRMATION_ROOT_COUNT,
            "order": run_manifest["orchestration"]["confirmation_order"],
            "seat_control": "same-root-double-seat",
            "armed_at": datetime.now(timezone.utc).isoformat(),
        }
        confirmation_armed["armed_sha256"] = semantic_sha256(confirmation_armed)
        write_json_once(output / "confirmation/armed.json", confirmation_armed)
        direct = _evaluate(
            runner=runner,
            candidate=candidate_path,
            opponent=parent_path,
            evaluation_set=CONFIRMATION_EVALUATION_SET,
            root_start=CONFIRMATION_ROOT_START,
            root_count=CONFIRMATION_ROOT_COUNT,
            output=(
                output / "evaluations/confirmation/candidate-vs-parent/report.json"
            ),
            scratch=(
                output / "evaluations/confirmation/candidate-vs-parent/scratch"
            ),
            workers=arguments.evaluation_workers,
            started=started,
        )
        _deadline(started)
        parent_one_step = _evaluate(
            runner=runner,
            candidate=parent_path,
            opponent="one_step:v1",
            evaluation_set=CONFIRMATION_EVALUATION_SET,
            root_start=CONFIRMATION_ROOT_START,
            root_count=CONFIRMATION_ROOT_COUNT,
            output=(
                output / "evaluations/confirmation/parent-vs-one-step/report.json"
            ),
            scratch=(
                output / "evaluations/confirmation/parent-vs-one-step/scratch"
            ),
            workers=arguments.evaluation_workers,
            started=started,
        )
        _deadline(started)
        candidate_one_step = _evaluate(
            runner=runner,
            candidate=candidate_path,
            opponent="one_step:v1",
            evaluation_set=CONFIRMATION_EVALUATION_SET,
            root_start=CONFIRMATION_ROOT_START,
            root_count=CONFIRMATION_ROOT_COUNT,
            output=(
                output / "evaluations/confirmation/candidate-vs-one-step/report.json"
            ),
            scratch=(
                output / "evaluations/confirmation/candidate-vs-one-step/scratch"
            ),
            workers=arguments.evaluation_workers,
            started=started,
        )
        _deadline(started)
        verdict = final_verdict(
            direct=direct,
            g0_vs_one_step=parent_one_step,
            selected_vs_one_step=candidate_one_step,
        )
        report = _terminal(
            output,
            started=started,
            manifest_sha256=manifest_sha256,
            verdict=verdict.verdict,
            reason=(
                "preference candidate passed frozen strength qualification"
                if verdict.verdict == "GO"
                else "valid preference candidate failed a confirmation gate"
            ),
            evidence={
                **frozen,
                "screen_armed_sha256": screen_armed["armed_sha256"],
                "screen_report_sha256": screen["report_sha256"],
                "confirmation_armed_sha256": confirmation_armed["armed_sha256"],
                "confirmation_reports": {
                    "candidate_vs_parent": direct["report_sha256"],
                    "parent_vs_one_step": parent_one_step["report_sha256"],
                    "candidate_vs_one_step": candidate_one_step["report_sha256"],
                },
                "gates": {
                    "offline": True,
                    "screen": True,
                    "direct": verdict.direct_gate,
                    "one_step": verdict.one_step_gate,
                    "performance_and_resources": True,
                },
                "one_step_delta": {
                    "overall": verdict.one_step_delta.overall,
                    "by_seat": list(verdict.one_step_delta.by_seat),
                },
                "replication_read": False,
            },
        )
        print(json.dumps(report, indent=2, sort_keys=True), flush=True)
        return 0
    except (
        BundleError,
        EvaluationError,
        OSError,
        PreferenceStrengthError,
        RapidError,
        RecoveryError,
        RuntimeError,
        subprocess.CalledProcessError,
        subprocess.TimeoutExpired,
        ValueError,
    ) as error:
        if output.exists() and not (
            output / "rapid-v15-strength-report.json"
        ).exists():
            report = _terminal(
                output,
                started=started,
                manifest_sha256=manifest_sha256,
                verdict="INVALID",
                reason=str(error),
                evidence={"replication_read": False},
            )
            print(json.dumps(report, indent=2, sort_keys=True), file=sys.stderr)
        else:
            print(f"Rapid v15 strength failed: {error}", file=sys.stderr)
        return 1


def main(argv: list[str] | None = None) -> int:
    return _run(parser().parse_args(argv))


if __name__ == "__main__":
    raise SystemExit(main())
