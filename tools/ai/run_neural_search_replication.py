#!/usr/bin/env python3
from __future__ import annotations

import argparse
import hashlib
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
from tools.ai.neural_search.rapid import (  # noqa: E402
    RapidError,
    seal_evaluation_report,
    validate_strength_report,
    write_json_once,
)
from tools.ai.neural_search.replication import (  # noqa: E402
    EXPECTED_CANDIDATE_BUNDLE_SHA256,
    EXPECTED_G0_BUNDLE_SHA256,
    EXPECTED_V3_CANDIDATE_ONE_STEP_REPORT_SHA256,
    EXPECTED_V3_DIRECT_REPORT_SHA256,
    EXPECTED_V3_G0_ONE_STEP_REPORT_SHA256,
    EXPECTED_V3_REPORT_SHA256,
    EXPECTED_V3_RUN_MANIFEST_SHA256,
    EXPECTED_V3_SCREEN_SHA256,
    MAXIMUM_SECONDS,
    REPLICATION_CONTRACT_ID,
    REPLICATION_EVALUATION_SET,
    REPLICATION_REPORT_CONTRACT_ID,
    REPLICATION_ROOT_COUNT,
    REPLICATION_ROOT_START,
    ReplicationError,
    replication_verdict,
)
from tools.ai.neural_search.split import semantic_sha256  # noqa: E402
from tools.ai.ppo.evaluation import EvaluationError, run_validation  # noqa: E402


V3_ROOT = (
    ROOT
    / "artifacts/ai-training/rapid-v3-learner-ablation/seed-20260803-v2"
)
G0_ROOT = (
    ROOT
    / "artifacts/ai-training/rapid-da-is-exit-v2/seed-20260803-v3"
)
DEFAULT_OUTPUT = (
    ROOT
    / "artifacts/ai-training/rapid-v4-demo-heavy-replication/seed-20260803-v1"
)


def parser() -> argparse.ArgumentParser:
    result = argparse.ArgumentParser()
    result.add_argument("--runner", type=Path, required=True)
    result.add_argument("--v3-root", type=Path, default=V3_ROOT)
    result.add_argument("--g0-root", type=Path, default=G0_ROOT)
    result.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    result.add_argument("--workers", type=int, default=3)
    return result


def _file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as source:
        while chunk := source.read(1024 * 1024):
            digest.update(chunk)
    return digest.hexdigest()


def _json(path: Path) -> dict[str, object]:
    if not path.is_file() or path.is_symlink():
        raise ReplicationError(f"replication input is missing: {path}")
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as error:
        raise ReplicationError(f"replication input is invalid JSON: {path}") from error


def _sealed(path: Path, field: str) -> dict[str, object]:
    value = _json(path)
    claimed = value.get(field)
    identity = {key: item for key, item in value.items() if key != field}
    if claimed != semantic_sha256(identity):
        raise ReplicationError(f"replication input {field} differs: {path}")
    return value


def _git(*arguments: str) -> str:
    return subprocess.run(
        ["git", *arguments],
        cwd=ROOT,
        check=True,
        capture_output=True,
        text=True,
    ).stdout.strip()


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
    write_json_once(output / "rapid-v4-report.json", report)
    return report


def _evaluate(
    *,
    runner: Path,
    candidate: Path | str,
    opponent: Path | str,
    output: Path,
    scratch: Path,
    workers: int,
    started: datetime,
) -> dict[str, object]:
    if (datetime.now(timezone.utc) - started).total_seconds() >= MAXIMUM_SECONDS:
        raise ReplicationError("replication exceeded the 65-minute deadline")
    last_progress = 0

    def progress(completed: int, total: int, elapsed: float) -> None:
        nonlocal last_progress
        now = time.monotonic_ns()
        if completed == total or now - last_progress >= 30_000_000_000:
            print(
                f"{REPLICATION_EVALUATION_SET} progress {completed}/{total} "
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
        evaluation_set=REPLICATION_EVALUATION_SET,
        root_start=REPLICATION_ROOT_START,
        root_count=REPLICATION_ROOT_COUNT,
        root_batch_size=1,
        workers=workers,
        scratch_dir=scratch,
        progress=progress,
    )
    report = seal_evaluation_report(payload)
    validate_strength_report(
        report,
        evaluation_set=REPLICATION_EVALUATION_SET,
        root_start=REPLICATION_ROOT_START,
        root_count=REPLICATION_ROOT_COUNT,
    )
    if (datetime.now(timezone.utc) - started).total_seconds() > MAXIMUM_SECONDS:
        raise ReplicationError("replication exceeded the 65-minute deadline")
    write_json_once(output, report)
    return report


def _validate_inputs(
    *, v3_root: Path, g0_root: Path, runner: Path
) -> dict[str, object]:
    v3_report = _sealed(v3_root / "rapid-v3-report.json", "report_sha256")
    evidence = v3_report.get("evidence", {})
    if (
        v3_report["report_sha256"] != EXPECTED_V3_REPORT_SHA256
        or v3_report.get("verdict") != "NO-GO"
        or evidence.get("selected_profile") != "demo-heavy"
        or evidence.get("gates") != {"direct": True, "one_step": False}
        or evidence.get("screen_sha256") != EXPECTED_V3_SCREEN_SHA256
    ):
        raise ReplicationError("Rapid v3 report differs from the frozen NO-GO")
    expected_reports = {
        "selected_vs_g0": EXPECTED_V3_DIRECT_REPORT_SHA256,
        "g0_vs_one_step": EXPECTED_V3_G0_ONE_STEP_REPORT_SHA256,
        "selected_vs_one_step": EXPECTED_V3_CANDIDATE_ONE_STEP_REPORT_SHA256,
    }
    if evidence.get("confirmation_reports") != expected_reports:
        raise ReplicationError("Rapid v3 confirmation identities differ")
    candidate_evidence = evidence.get("training", {}).get("demo-heavy", {})
    if candidate_evidence.get("bundle_sha256") != EXPECTED_CANDIDATE_BUNDLE_SHA256:
        raise ReplicationError("Rapid v3 selected bundle identity differs")

    v3_manifest = _sealed(v3_root / "run-manifest.json", "manifest_sha256")
    if (
        v3_manifest["manifest_sha256"] != EXPECTED_V3_RUN_MANIFEST_SHA256
        or v3_manifest.get("isolation", {}).get("test_v1_read")
    ):
        raise ReplicationError("Rapid v3 run manifest differs or read Test")
    candidate_path = v3_root / "profiles/demo-heavy/bundle"
    g0_path = g0_root / "warm-start/bundle"
    candidate = load_bundle(candidate_path)
    g0 = load_bundle(g0_path)
    if (
        candidate["bundle_sha256"] != EXPECTED_CANDIDATE_BUNDLE_SHA256
        or g0["bundle_sha256"] != EXPECTED_G0_BUNDLE_SHA256
    ):
        raise ReplicationError("replication candidate or g0 bundle differs")
    if not runner.is_file() or runner.is_symlink():
        raise ReplicationError("replication evaluation runner is missing or symlinked")
    return {
        "candidate_path": candidate_path,
        "g0_path": g0_path,
        "runner_sha256": _file_sha256(runner),
    }


def main(argv: list[str] | None = None) -> int:
    arguments = parser().parse_args(argv)
    started = datetime.now(timezone.utc)
    output = arguments.output.resolve()
    manifest_sha256: str | None = None
    if output.exists():
        print("replication output root already exists", file=sys.stderr)
        return 1
    try:
        if arguments.workers != 3:
            raise ReplicationError("formal replication requires exactly 3 workers")
        if _git("status", "--porcelain"):
            raise ReplicationError("formal replication requires a clean worktree")
        source_commit = _git("rev-parse", "HEAD")
        inputs = _validate_inputs(
            v3_root=arguments.v3_root.resolve(),
            g0_root=arguments.g0_root.resolve(),
            runner=arguments.runner.resolve(),
        )
        output.mkdir(parents=True, mode=0o700)
        output.chmod(0o700)
        run_manifest: dict[str, object] = {
            "contract_id": REPLICATION_CONTRACT_ID,
            "schema_version": 1,
            "source_commit": source_commit,
            "run_seed": 20260803,
            "wall_clock": {
                "started_at": started.isoformat(),
                "deadline": (started + timedelta(seconds=MAXIMUM_SECONDS)).isoformat(),
                "maximum_seconds": MAXIMUM_SECONDS,
            },
            "inputs": {
                "v3_report_sha256": EXPECTED_V3_REPORT_SHA256,
                "v3_run_manifest_sha256": EXPECTED_V3_RUN_MANIFEST_SHA256,
                "v3_screen_sha256": EXPECTED_V3_SCREEN_SHA256,
                "v3_direct_report_sha256": EXPECTED_V3_DIRECT_REPORT_SHA256,
                "v3_g0_one_step_report_sha256": (
                    EXPECTED_V3_G0_ONE_STEP_REPORT_SHA256
                ),
                "v3_candidate_one_step_report_sha256": (
                    EXPECTED_V3_CANDIDATE_ONE_STEP_REPORT_SHA256
                ),
                "candidate_bundle_sha256": EXPECTED_CANDIDATE_BUNDLE_SHA256,
                "g0_bundle_sha256": EXPECTED_G0_BUNDLE_SHA256,
                "evaluation_runner_sha256": inputs["runner_sha256"],
            },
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
            },
            "isolation": {
                "replay_heldout_read": False,
                "rapid_v2_evaluation_payloads_read": False,
                "rapid_v3_evaluation_payloads_read": False,
                "selection_read": False,
                "validation_read": False,
                "test_v1_read": False,
            },
        }
        run_manifest["manifest_sha256"] = semantic_sha256(run_manifest)
        manifest_sha256 = str(run_manifest["manifest_sha256"])
        write_json_once(output / "run-manifest.json", run_manifest)

        armed: dict[str, object] = {
            "contract_id": "rapid-v4-demo-heavy-replication-read-once-v1",
            "schema_version": 1,
            "run_manifest_sha256": manifest_sha256,
            "evaluation_set": REPLICATION_EVALUATION_SET,
            "root_start": REPLICATION_ROOT_START,
            "root_count": REPLICATION_ROOT_COUNT,
            "armed_at": datetime.now(timezone.utc).isoformat(),
        }
        armed["armed_sha256"] = semantic_sha256(armed)
        write_json_once(output / "armed.json", armed)

        direct = _evaluate(
            runner=arguments.runner.resolve(),
            candidate=inputs["candidate_path"],
            opponent=inputs["g0_path"],
            output=output / "evaluations/candidate-vs-g0/report.json",
            scratch=output / "evaluations/candidate-vs-g0/scratch",
            workers=arguments.workers,
            started=started,
        )
        g0_one_step = _evaluate(
            runner=arguments.runner.resolve(),
            candidate=inputs["g0_path"],
            opponent="one_step:v1",
            output=output / "evaluations/g0-vs-one-step/report.json",
            scratch=output / "evaluations/g0-vs-one-step/scratch",
            workers=arguments.workers,
            started=started,
        )
        candidate_one_step = _evaluate(
            runner=arguments.runner.resolve(),
            candidate=inputs["candidate_path"],
            opponent="one_step:v1",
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
        OSError,
        RapidError,
        ReplicationError,
        RuntimeError,
        subprocess.CalledProcessError,
        ValueError,
    ) as error:
        if output.exists() and not (output / "rapid-v4-report.json").exists():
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
            print(f"replication failed: {error}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
