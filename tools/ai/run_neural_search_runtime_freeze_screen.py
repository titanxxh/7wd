#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
from datetime import datetime, timedelta, timezone
from pathlib import Path


ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from tools.ai.neural_search.bundle import BundleError, load_bundle  # noqa: E402
from tools.ai.neural_search.frozen_strength import (  # noqa: E402
    performance_passes,
    screen_passes,
)
from tools.ai.neural_search.rapid import (  # noqa: E402
    RapidError,
    seal_evaluation_report,
    validate_strength_report,
    write_json_once,
)
from tools.ai.neural_search.runtime_freeze import (  # noqa: E402
    EXPECTED_RUNNER_SHA256,
    SCREEN_EVALUATION_SET,
    SCREEN_ROOT_COUNT,
    SCREEN_ROOT_START,
    STRENGTH_ROOT_DOMAINS,
    RuntimeFreezeError,
    validate_formal_evidence,
)
from tools.ai.neural_search.split import semantic_sha256  # noqa: E402
from tools.ai.ppo.evaluation import (  # noqa: E402
    EvaluationError,
    run_validation,
)
from tools.ai.run_neural_search_seat_router import (  # noqa: E402
    PINNED_IMAGE,
    PINNED_IMAGE_ID,
    _file_sha256,
    _git,
    _sealed,
)


RUN_CONTRACT_ID = "rapid-v20-runtime-freeze-screen-v1"
REPORT_CONTRACT_ID = "rapid-v20-runtime-freeze-screen-report-v1"
MAXIMUM_SECONDS = 45 * 60
V6_ROOT = (
    ROOT
    / "artifacts/ai-training/rapid-v6-multigeneration-recovery/seed-20260803-v1"
)
V7_ROOT = ROOT / "artifacts/ai-training/rapid-v18-formal/seed-20260805-v7"
FORMAL_ROOT = (
    ROOT / "artifacts/ai-training/rapid-v20-runtime-freeze/seed-20260805-v1"
)
DEFAULT_OUTPUT = (
    ROOT / "artifacts/ai-training/rapid-v20-strength/seed-20260805-v1/screen"
)


def parser() -> argparse.ArgumentParser:
    result = argparse.ArgumentParser()
    result.add_argument("--runner", type=Path, required=True)
    result.add_argument("--v6-root", type=Path, default=V6_ROOT)
    result.add_argument("--v7-root", type=Path, default=V7_ROOT)
    result.add_argument("--formal-root", type=Path, default=FORMAL_ROOT)
    result.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    result.add_argument("--evaluation-workers", type=int, default=2)
    return result


def _deadline(started: datetime) -> None:
    if (datetime.now(timezone.utc) - started).total_seconds() > MAXIMUM_SECONDS:
        raise RuntimeFreezeError("Rapid v20 Screen exceeded 45 minutes")


def _evaluate(
    *,
    runner: Path,
    candidate: Path,
    opponent: Path,
    output: Path,
    scratch: Path,
    workers: int,
    started: datetime,
) -> dict[str, object]:
    _deadline(started)
    last_progress = 0

    def progress(completed: int, total: int, elapsed: float) -> None:
        nonlocal last_progress
        now = time.monotonic_ns()
        if completed == total or now - last_progress >= 30_000_000_000:
            print(
                f"{SCREEN_EVALUATION_SET} progress {completed}/{total} "
                f"elapsed={elapsed:.1f}s",
                file=sys.stderr,
                flush=True,
            )
            last_progress = now

    payload = run_validation(
        runner,
        candidate,
        None,
        opponent,
        None,
        evaluation_set=SCREEN_EVALUATION_SET,
        root_start=SCREEN_ROOT_START,
        root_count=SCREEN_ROOT_COUNT,
        root_batch_size=1,
        workers=workers,
        scratch_dir=scratch,
        progress=progress,
    )
    report = seal_evaluation_report(payload)
    output.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
    write_json_once(output, report)
    _deadline(started)
    return report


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
    write_json_once(output / "rapid-v20-screen-report.json", report)
    return report


def _run(arguments: argparse.Namespace) -> int:
    started = datetime.now(timezone.utc)
    output = arguments.output.resolve()
    manifest_sha256: str | None = None
    try:
        if output.exists():
            raise RuntimeFreezeError("Rapid v20 Screen output root exists")
        if arguments.evaluation_workers != 2:
            raise RuntimeFreezeError(
                "formal Rapid v20 Screen requires 2 evaluation workers"
            )
        if _git("status", "--porcelain"):
            raise RuntimeFreezeError(
                "formal Rapid v20 Screen requires a clean worktree"
            )
        runner = arguments.runner.resolve()
        if (
            not runner.is_file()
            or runner.is_symlink()
            or _file_sha256(runner) != EXPECTED_RUNNER_SHA256
        ):
            raise RuntimeFreezeError(
                "Rapid v20 Screen evaluation runner identity differs"
            )
        parent_path = arguments.v6_root.resolve() / "training/bundle"
        candidate_path = arguments.v7_root.resolve() / "bundle"
        parent_bundle = load_bundle(parent_path)
        candidate_bundle = load_bundle(candidate_path)
        formal_root = arguments.formal_root.resolve()
        frozen = validate_formal_evidence(
            report=_sealed(formal_root / "report.json", "report_sha256"),
            runtime_lock=_sealed(
                formal_root / "runtime-lock.json", "lock_sha256"
            ),
            parity=_sealed(
                formal_root / "parity-report.json", "report_sha256"
            ),
            benchmark=_sealed(
                formal_root / "benchmark-report.json", "report_sha256"
            ),
            runner_report=_sealed(
                formal_root / "runner-report.json", "report_sha256"
            ),
            parent_bundle=parent_bundle,
            candidate_bundle=candidate_bundle,
        )
        output.mkdir(parents=True, mode=0o700)
        run_manifest: dict[str, object] = {
            "contract_id": RUN_CONTRACT_ID,
            "schema_version": 1,
            "source_commit": _git("rev-parse", "HEAD"),
            "clean_worktree": True,
            "run_seed": 20260805,
            "runtime": {
                "image": PINNED_IMAGE,
                "image_id": PINNED_IMAGE_ID,
                "evaluation_device": "cpu",
                "candidate_model_transform": "torch-jit-freeze-v1",
                "parent_model_transform": "none-v1",
            },
            "wall_clock": {
                "started_at": started.isoformat(),
                "deadline": (
                    started + timedelta(seconds=MAXIMUM_SECONDS)
                ).isoformat(),
                "maximum_seconds": MAXIMUM_SECONDS,
            },
            "inputs": frozen,
            "root_domains": {
                evaluation_set: [root_start, root_start + root_count]
                for evaluation_set, root_start, root_count in STRENGTH_ROOT_DOMAINS
            },
            "evaluation": {
                "set": SCREEN_EVALUATION_SET,
                "root_start": SCREEN_ROOT_START,
                "root_count": SCREEN_ROOT_COUNT,
                "root_batch_size": 1,
                "workers": arguments.evaluation_workers,
                "seat_control": "same-root-double-seat",
            },
            "gates": {
                "outcome": {"overall": 0.5625, "by_seat": 0.5},
                "decision_p95_ms": 500.0,
                "peak_rss_bytes_strictly_less_than": 4 * 1024**3,
            },
            "isolation": {
                "formal_artifacts_mutated": False,
                "prior_strength_roots_reused": False,
                "confirmation_read": False,
                "replication_read": False,
                "selection_read": False,
                "validation_read": False,
                "test_read": False,
            },
        }
        run_manifest["manifest_sha256"] = semantic_sha256(run_manifest)
        manifest_sha256 = str(run_manifest["manifest_sha256"])
        write_json_once(output / "run-manifest.json", run_manifest)
        armed: dict[str, object] = {
            "contract_id": "rapid-v20-runtime-freeze-screen-read-once-v1",
            "schema_version": 1,
            "run_manifest_sha256": manifest_sha256,
            "formal_report_sha256": frozen["formal_report_sha256"],
            "runtime_lock_sha256": frozen["runtime_lock_sha256"],
            "candidate_bundle_sha256": frozen["candidate_bundle_sha256"],
            "candidate_policy_id": frozen["candidate_policy_id"],
            "evaluation_set": SCREEN_EVALUATION_SET,
            "root_start": SCREEN_ROOT_START,
            "root_count": SCREEN_ROOT_COUNT,
            "armed_at": datetime.now(timezone.utc).isoformat(),
        }
        armed["armed_sha256"] = semantic_sha256(armed)
        write_json_once(output / "armed.json", armed)
        screen = _evaluate(
            runner=runner,
            candidate=candidate_path,
            opponent=parent_path,
            output=output / "evaluation/report.json",
            scratch=output / "evaluation/scratch",
            workers=arguments.evaluation_workers,
            started=started,
        )
        try:
            validate_strength_report(
                screen,
                evaluation_set=SCREEN_EVALUATION_SET,
                root_start=SCREEN_ROOT_START,
                root_count=SCREEN_ROOT_COUNT,
            )
        except RapidError:
            if performance_passes(screen):
                raise
            report = _terminal(
                output,
                started=started,
                manifest_sha256=manifest_sha256,
                verdict="NO-GO",
                reason="Rapid v20 Screen failed performance or resource gates",
                evidence={
                    **frozen,
                    "armed_sha256": armed["armed_sha256"],
                    "screen_report_sha256": screen["report_sha256"],
                    "outcome_gate": screen_passes(screen),
                    "performance_and_resources": False,
                    "confirmation_read": False,
                    "replication_read": False,
                },
            )
            print(json.dumps(report, indent=2, sort_keys=True), flush=True)
            return 0
        outcome_gate = screen_passes(screen)
        report = _terminal(
            output,
            started=started,
            manifest_sha256=manifest_sha256,
            verdict="GO" if outcome_gate else "NO-GO",
            reason=(
                "identity-preserving candidate passed Rapid v20 Screen"
                if outcome_gate
                else "valid runtime-frozen candidate failed the outcome gate"
            ),
            evidence={
                **frozen,
                "armed_sha256": armed["armed_sha256"],
                "screen_report_sha256": screen["report_sha256"],
                "outcome_gate": outcome_gate,
                "performance_and_resources": True,
                "confirmation_read": False,
                "replication_read": False,
            },
        )
        print(json.dumps(report, indent=2, sort_keys=True), flush=True)
        return 0
    except (
        BundleError,
        EvaluationError,
        OSError,
        RapidError,
        RuntimeError,
        RuntimeFreezeError,
        subprocess.CalledProcessError,
        subprocess.TimeoutExpired,
        ValueError,
    ) as error:
        if output.exists() and not (
            output / "rapid-v20-screen-report.json"
        ).exists():
            report = _terminal(
                output,
                started=started,
                manifest_sha256=manifest_sha256,
                verdict="INVALID",
                reason=str(error),
                evidence={
                    "confirmation_read": False,
                    "replication_read": False,
                },
            )
            print(json.dumps(report, indent=2, sort_keys=True), file=sys.stderr)
        else:
            print(f"Rapid v20 Screen failed: {error}", file=sys.stderr)
        return 1


def main(argv: list[str] | None = None) -> int:
    return _run(parser().parse_args(argv))


if __name__ == "__main__":
    raise SystemExit(main())
