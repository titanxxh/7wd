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
from tools.ai.neural_search.multigeneration import (  # noqa: E402
    MULTIGENERATION_PROFILE_ID,
    MULTIGENERATION_RETRY_REPORT_CONTRACT_ID,
)
from tools.ai.neural_search.multigeneration_replication import (  # noqa: E402
    EXPECTED_CANDIDATE_BUNDLE_SHA256,
    EXPECTED_G0_BUNDLE_SHA256,
    EXPECTED_V6_ARMED_SHA256,
    EXPECTED_V6_CANDIDATE_ONE_STEP_REPORT_SHA256,
    EXPECTED_V6_DIRECT_REPORT_SHA256,
    EXPECTED_V6_G0_ONE_STEP_REPORT_SHA256,
    EXPECTED_V6_REPORT_SHA256,
    EXPECTED_V6_RUN_MANIFEST_SHA256,
    MAXIMUM_SECONDS,
    REPLICATION_CONTRACT_ID,
    REPLICATION_EVALUATION_SET,
    REPLICATION_REPORT_CONTRACT_ID,
    REPLICATION_ROOT_COUNT,
    REPLICATION_ROOT_START,
    MultigenerationReplicationError,
    replication_verdict,
)
from tools.ai.neural_search.rapid import RapidError, write_json_once  # noqa: E402
from tools.ai.neural_search.split import RUN_SEED, semantic_sha256  # noqa: E402
from tools.ai.ppo.evaluation import EvaluationError  # noqa: E402
from tools.ai.run_neural_search_multigeneration import (  # noqa: E402
    _evaluate,
    _file_sha256,
    _git,
    _sealed,
)


V6_ROOT = ROOT / "artifacts/ai-training/rapid-v6-multigeneration-recovery/seed-20260803-v2"
V6_TRAINING_ROOT = ROOT / "artifacts/ai-training/rapid-v6-multigeneration-recovery/seed-20260803-v1"
G0_ROOT = ROOT / "artifacts/ai-training/rapid-da-is-exit-v2/seed-20260803-v3"
DEFAULT_OUTPUT = ROOT / "artifacts/ai-training/rapid-v7-multigeneration-replication/seed-20260803-v1"


def parser() -> argparse.ArgumentParser:
    result = argparse.ArgumentParser()
    result.add_argument("--runner", type=Path, required=True)
    result.add_argument("--v6-root", type=Path, default=V6_ROOT)
    result.add_argument("--v6-training-root", type=Path, default=V6_TRAINING_ROOT)
    result.add_argument("--g0-root", type=Path, default=G0_ROOT)
    result.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    result.add_argument("--workers", type=int, default=3)
    return result


def _validate_inputs(
    *,
    v6_root: Path,
    v6_training_root: Path,
    g0_root: Path,
    runner: Path,
) -> dict[str, object]:
    v6_report = _sealed(v6_root / "rapid-v6-report.json", "report_sha256")
    evidence = v6_report.get("evidence", {})
    expected_reports = {
        "candidate_vs_g0": EXPECTED_V6_DIRECT_REPORT_SHA256,
        "g0_vs_one_step": EXPECTED_V6_G0_ONE_STEP_REPORT_SHA256,
        "candidate_vs_one_step": EXPECTED_V6_CANDIDATE_ONE_STEP_REPORT_SHA256,
    }
    if (
        v6_report.get("contract_id")
        != MULTIGENERATION_RETRY_REPORT_CONTRACT_ID
        or v6_report.get("report_sha256") != EXPECTED_V6_REPORT_SHA256
        or v6_report.get("verdict") != "GO"
        or evidence.get("gates") != {"direct": True, "one_step": True}
        or evidence.get("confirmation_reports") != expected_reports
        or evidence.get("candidate_bundle_sha256")
        != EXPECTED_CANDIDATE_BUNDLE_SHA256
    ):
        raise MultigenerationReplicationError(
            "Rapid v6 report is not the frozen valid GO"
        )
    v6_manifest = _sealed(v6_root / "run-manifest.json", "manifest_sha256")
    if (
        v6_manifest.get("manifest_sha256") != EXPECTED_V6_RUN_MANIFEST_SHA256
        or v6_manifest.get("isolation", {}).get("test_v1_read")
    ):
        raise MultigenerationReplicationError(
            "Rapid v6 manifest differs or read Test"
        )
    armed = _sealed(v6_root / "confirmation/armed.json", "armed_sha256")
    if armed.get("armed_sha256") != EXPECTED_V6_ARMED_SHA256:
        raise MultigenerationReplicationError(
            "Rapid v6 confirmation marker differs"
        )

    candidate_path = v6_training_root / "training/bundle"
    g0_path = g0_root / "warm-start/bundle"
    candidate = load_bundle(candidate_path)
    g0 = load_bundle(g0_path)
    if (
        candidate.get("bundle_sha256") != EXPECTED_CANDIDATE_BUNDLE_SHA256
        or g0.get("bundle_sha256") != EXPECTED_G0_BUNDLE_SHA256
    ):
        raise MultigenerationReplicationError(
            "replication candidate or g0 bundle differs"
        )
    if not runner.is_file() or runner.is_symlink():
        raise MultigenerationReplicationError(
            "replication evaluation runner is missing or symlinked"
        )
    return {
        "candidate_path": candidate_path,
        "g0_path": g0_path,
        "runner_sha256": _file_sha256(runner),
    }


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
        "contract_id": REPLICATION_REPORT_CONTRACT_ID,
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
    write_json_once(output / "rapid-v7-report.json", report)
    return report


def main(argv: list[str] | None = None) -> int:
    arguments = parser().parse_args(argv)
    started = datetime.now(timezone.utc)
    output = arguments.output.resolve()
    manifest_sha256: str | None = None
    if output.exists():
        print("multigeneration replication output root already exists", file=sys.stderr)
        return 1
    try:
        if arguments.workers != 3:
            raise MultigenerationReplicationError(
                "formal multigeneration replication requires exactly 3 workers"
            )
        if _git("status", "--porcelain"):
            raise MultigenerationReplicationError(
                "formal multigeneration replication requires a clean worktree"
            )
        inputs = _validate_inputs(
            v6_root=arguments.v6_root.resolve(),
            v6_training_root=arguments.v6_training_root.resolve(),
            g0_root=arguments.g0_root.resolve(),
            runner=arguments.runner.resolve(),
        )
        output.mkdir(parents=True, mode=0o700)
        output.chmod(0o700)
        run_manifest: dict[str, object] = {
            "contract_id": REPLICATION_CONTRACT_ID,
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
                "v6_report_sha256": EXPECTED_V6_REPORT_SHA256,
                "v6_run_manifest_sha256": EXPECTED_V6_RUN_MANIFEST_SHA256,
                "v6_armed_sha256": EXPECTED_V6_ARMED_SHA256,
                "v6_direct_report_sha256": EXPECTED_V6_DIRECT_REPORT_SHA256,
                "v6_g0_one_step_report_sha256": (
                    EXPECTED_V6_G0_ONE_STEP_REPORT_SHA256
                ),
                "v6_candidate_one_step_report_sha256": (
                    EXPECTED_V6_CANDIDATE_ONE_STEP_REPORT_SHA256
                ),
                "candidate_bundle_sha256": EXPECTED_CANDIDATE_BUNDLE_SHA256,
                "g0_bundle_sha256": EXPECTED_G0_BUNDLE_SHA256,
                "evaluation_runner_sha256": inputs["runner_sha256"],
            },
            "candidate": MULTIGENERATION_PROFILE_ID,
            "evaluation": {
                "set": REPLICATION_EVALUATION_SET,
                "root_start": REPLICATION_ROOT_START,
                "root_count": REPLICATION_ROOT_COUNT,
                "root_batch_size": 1,
                "workers": 3,
                "order": [
                    "candidate-vs-g0",
                    "g0-vs-one-step",
                    "candidate-vs-one-step",
                ],
                "seat_control": "same-root-double-seat",
            },
            "isolation": {
                "replay_refetched": False,
                "training_run": False,
                "self_play_generated": False,
                "v6_evaluation_payloads_read": False,
                "replay_heldout_read": False,
                "selection_read": False,
                "validation_read": False,
                "test_v1_read": False,
            },
        }
        run_manifest["manifest_sha256"] = semantic_sha256(run_manifest)
        manifest_sha256 = str(run_manifest["manifest_sha256"])
        write_json_once(output / "run-manifest.json", run_manifest)

        armed: dict[str, object] = {
            "contract_id": "rapid-v7-multigeneration-replication-read-once-v1",
            "schema_version": 1,
            "run_manifest_sha256": manifest_sha256,
            "candidate_bundle_sha256": EXPECTED_CANDIDATE_BUNDLE_SHA256,
            "evaluation_set": REPLICATION_EVALUATION_SET,
            "root_start": REPLICATION_ROOT_START,
            "root_count": REPLICATION_ROOT_COUNT,
            "order": [
                "candidate-vs-g0",
                "g0-vs-one-step",
                "candidate-vs-one-step",
            ],
            "first_player_control": "same-root-double-seat",
            "armed_at": datetime.now(timezone.utc).isoformat(),
        }
        armed["armed_sha256"] = semantic_sha256(armed)
        write_json_once(output / "armed.json", armed)

        direct = _evaluate(
            runner=arguments.runner.resolve(),
            candidate=inputs["candidate_path"],
            opponent=inputs["g0_path"],
            evaluation_set=REPLICATION_EVALUATION_SET,
            root_start=REPLICATION_ROOT_START,
            root_count=REPLICATION_ROOT_COUNT,
            output=output / "evaluations/candidate-vs-g0/report.json",
            scratch=output / "evaluations/candidate-vs-g0/scratch",
            workers=arguments.workers,
            started=started,
        )
        g0_one_step = _evaluate(
            runner=arguments.runner.resolve(),
            candidate=inputs["g0_path"],
            opponent="one_step:v1",
            evaluation_set=REPLICATION_EVALUATION_SET,
            root_start=REPLICATION_ROOT_START,
            root_count=REPLICATION_ROOT_COUNT,
            output=output / "evaluations/g0-vs-one-step/report.json",
            scratch=output / "evaluations/g0-vs-one-step/scratch",
            workers=arguments.workers,
            started=started,
        )
        candidate_one_step = _evaluate(
            runner=arguments.runner.resolve(),
            candidate=inputs["candidate_path"],
            opponent="one_step:v1",
            evaluation_set=REPLICATION_EVALUATION_SET,
            root_start=REPLICATION_ROOT_START,
            root_count=REPLICATION_ROOT_COUNT,
            output=output / "evaluations/candidate-vs-one-step/report.json",
            scratch=output / "evaluations/candidate-vs-one-step/scratch",
            workers=arguments.workers,
            started=started,
        )
        verdict = replication_verdict(
            direct=direct,
            g0_vs_one_step=g0_one_step,
            candidate_vs_one_step=candidate_one_step,
        )
        report = _terminal(
            output,
            started=started,
            manifest_sha256=manifest_sha256,
            verdict=verdict.verdict,
            reason=verdict.reason,
            evidence={
                "armed_sha256": armed["armed_sha256"],
                "candidate_bundle_sha256": EXPECTED_CANDIDATE_BUNDLE_SHA256,
                "reports": {
                    "candidate_vs_g0": direct["report_sha256"],
                    "g0_vs_one_step": g0_one_step["report_sha256"],
                    "candidate_vs_one_step": candidate_one_step["report_sha256"],
                },
                "gates": {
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
        EvaluationError,
        MultigenerationReplicationError,
        OSError,
        RapidError,
        RuntimeError,
        subprocess.CalledProcessError,
        ValueError,
    ) as error:
        if output.exists() and not (output / "rapid-v7-report.json").exists():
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
            print(f"multigeneration replication failed: {error}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
