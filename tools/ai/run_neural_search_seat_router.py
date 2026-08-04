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
from tools.ai.neural_search.recovery import (  # noqa: E402
    RecoveryError,
    final_verdict,
)
from tools.ai.neural_search.seat_router import (  # noqa: E402
    CONFIRMATION_EVALUATION_SET,
    CONFIRMATION_ROOT_COUNT,
    CONFIRMATION_ROOT_START,
    EXPECTED_G0_BUNDLE_SHA256,
    EXPECTED_ROUTER_BUNDLE_SHA256,
    EXPECTED_ROUTER_POLICY_ID,
    EXPECTED_V11_BUNDLE_SHA256,
    EXPECTED_V11_CANDIDATE_LOCK_SHA256,
    EXPECTED_V11_REPORT_SHA256,
    MAXIMUM_SECONDS,
    SCREEN_EVALUATION_SET,
    SCREEN_ROOT_COUNT,
    SCREEN_ROOT_START,
    create_seat_router_manifest,
    publish_seat_router_bundle,
)
from tools.ai.neural_search.split import semantic_sha256  # noqa: E402
from tools.ai.neural_search.success_conditioning import screen_passes  # noqa: E402
from tools.ai.ppo.evaluation import EvaluationError, run_validation  # noqa: E402


PARENT_ROOT = (
    ROOT / "artifacts/ai-training/rapid-da-is-exit-v2/seed-20260803-v3"
)
V11_ROOT = (
    ROOT
    / "artifacts/ai-training/rapid-v11-one-step-halfstep/seed-20260803-v1"
)
DEFAULT_OUTPUT = (
    ROOT / "artifacts/ai-training/rapid-v12-seat-router/seed-20260803-v1"
)
EXPECTED_V11_AUDIT_REPORT_SHA256 = (
    "5f5069c95010da94ea514a675dd18c39aae01c2a6355b6c054bf94b4018c8675"
)
REPORT_CONTRACT_ID = "rapid-v12-absolute-seat-router-report-v1"
RUN_CONTRACT_ID = "rapid-v12-absolute-seat-router-v1"
PINNED_IMAGE = "seven-wonders-duel-dgx:25.11-v1"
PINNED_IMAGE_ID = (
    "sha256:5eaae3d547b5b7fcb2e3bffb47eb51b320ca3f4ea639cec9fead199c3444fa13"
)


class SeatRouterRunError(RuntimeError):
    pass


def parser() -> argparse.ArgumentParser:
    result = argparse.ArgumentParser()
    result.add_argument("--runner", type=Path, required=True)
    result.add_argument("--parent-root", type=Path, default=PARENT_ROOT)
    result.add_argument("--v11-root", type=Path, default=V11_ROOT)
    result.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    result.add_argument("--evaluation-workers", type=int, default=2)
    return result


def _file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as source:
        while chunk := source.read(1024 * 1024):
            digest.update(chunk)
    return digest.hexdigest()


def _git(*arguments: str) -> str:
    return subprocess.run(
        ["git", *arguments],
        cwd=ROOT,
        check=True,
        capture_output=True,
        text=True,
    ).stdout.strip()


def _sealed(path: Path, field: str) -> dict[str, object]:
    if not path.is_file() or path.is_symlink():
        raise SeatRouterRunError(f"sealed input is missing: {path}")
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as error:
        raise SeatRouterRunError(f"sealed input is invalid JSON: {path}") from error
    if not isinstance(value, dict):
        raise SeatRouterRunError(f"sealed input is not an object: {path}")
    claimed = value.get(field)
    identity = {key: item for key, item in value.items() if key != field}
    if claimed != semantic_sha256(identity):
        raise SeatRouterRunError(f"sealed input {field} differs: {path}")
    return value


def _deadline(started: datetime) -> None:
    if (datetime.now(timezone.utc) - started).total_seconds() > MAXIMUM_SECONDS:
        raise SeatRouterRunError("Rapid v12 exceeded the 65-minute deadline")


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
    write_json_once(output / "rapid-v12-report.json", report)
    return report


def _validate_inputs(
    *, parent_root: Path, v11_root: Path, runner: Path
) -> dict[str, object]:
    if not runner.is_file() or runner.is_symlink():
        raise SeatRouterRunError("Rapid v12 evaluation runner is missing")
    g0 = load_bundle(parent_root / "warm-start/bundle")
    v11_bundle = load_bundle(v11_root / "training/bundle")
    v11_report = _sealed(v11_root / "rapid-v11-report.json", "report_sha256")
    v11_lock = _sealed(
        v11_root / "training/candidate-lock.json", "lock_sha256"
    )
    v11_audit = _sealed(
        v11_root / "training/audit-report.json", "report_sha256"
    )
    evidence = v11_report.get("evidence", {})
    if (
        g0.get("bundle_sha256") != EXPECTED_G0_BUNDLE_SHA256
        or v11_bundle.get("bundle_sha256") != EXPECTED_V11_BUNDLE_SHA256
        or v11_report.get("report_sha256") != EXPECTED_V11_REPORT_SHA256
        or v11_report.get("verdict") != "NO-GO"
        or evidence.get("candidate_bundle_sha256")
        != EXPECTED_V11_BUNDLE_SHA256
        or evidence.get("candidate_lock_sha256")
        != EXPECTED_V11_CANDIDATE_LOCK_SHA256
        or evidence.get("audit_report_sha256")
        != EXPECTED_V11_AUDIT_REPORT_SHA256
        or evidence.get("gates", {}).get("direct") is not False
        or evidence.get("gates", {}).get("one_step") is not True
        or v11_lock.get("lock_sha256")
        != EXPECTED_V11_CANDIDATE_LOCK_SHA256
        or v11_lock.get("audit_status") != "unread"
        or v11_lock.get("strength_status") != "unread"
        or v11_audit.get("report_sha256")
        != EXPECTED_V11_AUDIT_REPORT_SHA256
        or v11_audit.get("qualification_gates", {}).get("passed") is not True
    ):
        raise SeatRouterRunError("Rapid v12 frozen input identity differs")
    return {
        "g0": g0,
        "v11_bundle": v11_bundle,
        "v11_report": v11_report,
        "v11_lock": v11_lock,
        "v11_audit": v11_audit,
        "runner_sha256": _file_sha256(runner),
    }


def _run_contract(runner: Path, bundle: Path) -> dict[str, object]:
    completed = subprocess.run(
        [
            str(runner),
            "--mode",
            "seat-router-contract",
            "--policy-bundle",
            str(bundle),
        ],
        check=True,
        capture_output=True,
        text=True,
    )
    try:
        report = json.loads(completed.stdout)
    except json.JSONDecodeError as error:
        raise SeatRouterRunError("seat router contract output is invalid") from error
    if (
        not isinstance(report, dict)
        or report.get("ok") is not True
        or report.get("contract_id") != "seat-routed-neural-search-v1"
        or report.get("router_policy_id") != EXPECTED_ROUTER_POLICY_ID
        or report.get("router_policy_hash") != EXPECTED_ROUTER_BUNDLE_SHA256
        or report.get("invalid_seats_rejected") != [-1, 2]
        or report.get("begin_end_reset_exact") is not True
        or len(report.get("cycles", [])) != 2
    ):
        raise SeatRouterRunError("seat router contract evidence differs")
    for cycle in report["cycles"]:
        seats = cycle.get("seats", [])
        if (
            [item.get("seat") for item in seats] != [0, 1]
            or any(item.get("direct_child_exact") is not True for item in seats)
        ):
            raise SeatRouterRunError("seat router route evidence differs")
    return report


def _seal_and_write(path: Path, payload: dict[str, object]) -> dict[str, object]:
    report = dict(payload)
    report["report_sha256"] = semantic_sha256(report)
    write_json_once(path, report)
    return report


def _artifact_evidence(
    bundle_root: Path, manifest: dict[str, object]
) -> dict[str, object]:
    root = bundle_root.resolve()
    identity = {
        key: value
        for key, value in manifest.items()
        if key not in ("bundle_sha256", "policy_id")
    }
    children = []
    for seat in (0, 1):
        directory = root / f"seat-{seat}"
        child_manifest_path = directory / "manifest.json"
        child_model_path = directory / "policy.ts"
        child = load_bundle(directory)
        if (
            directory.is_symlink()
            or child_manifest_path.is_symlink()
            or child_model_path.is_symlink()
            or not directory.is_dir()
            or not child_manifest_path.is_file()
            or not child_model_path.is_file()
            or not directory.resolve().is_relative_to(root)
        ):
            raise SeatRouterRunError("seat router child containment differs")
        children.append(
            {
                "seat": seat,
                "directory": f"seat-{seat}",
                "bundle_sha256": child["bundle_sha256"],
                "manifest_file_sha256": _file_sha256(child_manifest_path),
                "model_file_sha256": _file_sha256(child_model_path),
                "regular_non_symlink": True,
                "contained": True,
            }
        )
    manifest_path = root / "manifest.json"
    return {
        "root": str(root),
        "outer_manifest_file_sha256": _file_sha256(manifest_path),
        "canonical_identity_bytes": json.dumps(
            identity, sort_keys=True, separators=(",", ":")
        ),
        "router_bundle_sha256": manifest["bundle_sha256"],
        "router_policy_id": manifest["policy_id"],
        "outer_regular_non_symlink": (
            root.is_dir()
            and not root.is_symlink()
            and manifest_path.is_file()
            and not manifest_path.is_symlink()
        ),
        "children": children,
    }


def _evaluate(
    *,
    runner: Path,
    candidate: Path | str,
    opponent: Path | str,
    evaluation_set: str,
    root_start: int,
    root_count: int,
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
                f"{evaluation_set} progress {completed}/{total} "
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
        evaluation_set=evaluation_set,
        root_start=root_start,
        root_count=root_count,
        root_batch_size=1,
        workers=workers,
        scratch_dir=scratch,
        progress=progress,
    )
    report = seal_evaluation_report(payload)
    validate_strength_report(
        report,
        evaluation_set=evaluation_set,
        root_start=root_start,
        root_count=root_count,
    )
    _deadline(started)
    output.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
    write_json_once(output, report)
    return report


def _run(arguments: argparse.Namespace) -> int:
    started = datetime.now(timezone.utc)
    output = arguments.output.resolve()
    manifest_sha256: str | None = None
    try:
        if arguments.evaluation_workers != 2:
            raise SeatRouterRunError(
                "formal Rapid v12 requires 2 evaluation workers"
            )
        if output.exists():
            raise SeatRouterRunError("Rapid v12 output root already exists")
        if _git("status", "--porcelain"):
            raise SeatRouterRunError("formal Rapid v12 requires a clean worktree")
        runner = arguments.runner.resolve()
        parent_root = arguments.parent_root.resolve()
        v11_root = arguments.v11_root.resolve()
        inputs = _validate_inputs(
            parent_root=parent_root, v11_root=v11_root, runner=runner
        )
        output.mkdir(parents=True, mode=0o700)
        run_manifest: dict[str, object] = {
            "contract_id": RUN_CONTRACT_ID,
            "schema_version": 1,
            "source_commit": _git("rev-parse", "HEAD"),
            "clean_worktree": True,
            "run_seed": 20260803,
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
            "inputs": {
                "g0_bundle_sha256": EXPECTED_G0_BUNDLE_SHA256,
                "rapid_v11_bundle_sha256": EXPECTED_V11_BUNDLE_SHA256,
                "rapid_v11_candidate_lock_sha256": (
                    EXPECTED_V11_CANDIDATE_LOCK_SHA256
                ),
                "rapid_v11_audit_report_sha256": (
                    EXPECTED_V11_AUDIT_REPORT_SHA256
                ),
                "rapid_v11_terminal_report_sha256": EXPECTED_V11_REPORT_SHA256,
                "evaluation_runner_sha256": inputs["runner_sha256"],
            },
            "candidate": {
                "contract_id": "seat-routed-neural-search-v1",
                "routing": "absolute-acting-seat-v1",
                "bundle_sha256": EXPECTED_ROUTER_BUNDLE_SHA256,
                "policy_id": EXPECTED_ROUTER_POLICY_ID,
            },
            "orchestration": {
                "route_equivalence_repetitions": 2,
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
                "new_logical_games_generated": False,
                "child_model_rewritten": False,
                "v11_game_payloads_read": False,
                "v11_strength_roots_reused": False,
                "bga_supervised_heldout_read": False,
                "selection_read": False,
                "validation_read": False,
                "test_v1_read": False,
            },
        }
        run_manifest["manifest_sha256"] = semantic_sha256(run_manifest)
        manifest_sha256 = str(run_manifest["manifest_sha256"])
        write_json_once(output / "run-manifest.json", run_manifest)

        router_root = output / "router/bundle"
        router = publish_seat_router_bundle(
            output=router_root,
            seat_zero_bundle=parent_root / "warm-start/bundle",
            seat_one_bundle=v11_root / "training/bundle",
        )
        if router != create_seat_router_manifest():
            raise SeatRouterRunError("published seat router manifest differs")
        artifact = _artifact_evidence(router_root, router)
        if artifact["outer_regular_non_symlink"] is not True:
            raise SeatRouterRunError("seat router outer path is not regular")

        first_raw = _run_contract(runner, router_root)
        first = _seal_and_write(
            output / "equivalence/first.json", first_raw
        )
        router_first_hash = first["report_sha256"]
        second_raw = _run_contract(runner, router_root)
        second = _seal_and_write(
            output / "equivalence/second.json", second_raw
        )
        if first_raw != second_raw:
            raise SeatRouterRunError("seat router equivalence rerun differs")
        equivalence: dict[str, object] = {
            "contract_id": "rapid-v12-seat-router-equivalence-v1",
            "schema_version": 1,
            "run_manifest_sha256": manifest_sha256,
            "router_bundle_sha256": router["bundle_sha256"],
            "runner_sha256": inputs["runner_sha256"],
            "repetitions": 2,
            "first_report_sha256": router_first_hash,
            "second_report_sha256": second["report_sha256"],
            "identical": True,
            "route_contract": {
                "seat_0_direct_child_exact": True,
                "seat_1_direct_child_exact": True,
                "invalid_seats_rejected": [-1, 2],
                "begin_end_reset_exact": True,
            },
        }
        equivalence["report_sha256"] = semantic_sha256(equivalence)
        write_json_once(output / "equivalence/report.json", equivalence)

        router_lock: dict[str, object] = {
            "contract_id": "rapid-v12-absolute-seat-router-lock-v1",
            "schema_version": 1,
            "run_manifest_sha256": manifest_sha256,
            "router_bundle_sha256": router["bundle_sha256"],
            "router_policy_id": router["policy_id"],
            "equivalence_report_sha256": equivalence["report_sha256"],
            "artifact": artifact,
            "strength_status": "unread",
        }
        router_lock["lock_sha256"] = semantic_sha256(router_lock)
        write_json_once(output / "router/lock.json", router_lock)
        _deadline(started)

        screen_armed: dict[str, object] = {
            "contract_id": "rapid-v12-seat-router-screen-read-once-v1",
            "schema_version": 1,
            "run_manifest_sha256": manifest_sha256,
            "router_lock_sha256": router_lock["lock_sha256"],
            "evaluation_set": SCREEN_EVALUATION_SET,
            "root_start": SCREEN_ROOT_START,
            "root_count": SCREEN_ROOT_COUNT,
            "armed_at": datetime.now(timezone.utc).isoformat(),
        }
        screen_armed["armed_sha256"] = semantic_sha256(screen_armed)
        write_json_once(output / "screen/armed.json", screen_armed)
        screen = _evaluate(
            runner=runner,
            candidate=router_root,
            opponent=parent_root / "warm-start/bundle",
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
                reason="seat router failed the catastrophic screen",
                evidence={
                    "router_bundle_sha256": router["bundle_sha256"],
                    "router_lock_sha256": router_lock["lock_sha256"],
                    "equivalence_report_sha256": equivalence["report_sha256"],
                    "screen_armed_sha256": screen_armed["armed_sha256"],
                    "screen_report_sha256": screen["report_sha256"],
                    "confirmation_armed": False,
                },
            )
            print(json.dumps(report, indent=2, sort_keys=True))
            return 0

        confirmation_armed: dict[str, object] = {
            "contract_id": "rapid-v12-seat-router-confirmation-read-once-v1",
            "schema_version": 1,
            "run_manifest_sha256": manifest_sha256,
            "router_lock_sha256": router_lock["lock_sha256"],
            "screen_report_sha256": screen["report_sha256"],
            "evaluation_set": CONFIRMATION_EVALUATION_SET,
            "root_start": CONFIRMATION_ROOT_START,
            "root_count": CONFIRMATION_ROOT_COUNT,
            "order": [
                "router-vs-g0",
                "g0-vs-one-step",
                "router-vs-one-step",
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
            candidate=router_root,
            opponent=parent_root / "warm-start/bundle",
            evaluation_set=CONFIRMATION_EVALUATION_SET,
            root_start=CONFIRMATION_ROOT_START,
            root_count=CONFIRMATION_ROOT_COUNT,
            output=output / "evaluations/confirmation/router-vs-g0/report.json",
            scratch=output / "evaluations/confirmation/router-vs-g0/scratch",
            workers=arguments.evaluation_workers,
            started=started,
        )
        g0_one_step = _evaluate(
            runner=runner,
            candidate=parent_root / "warm-start/bundle",
            opponent="one_step:v1",
            evaluation_set=CONFIRMATION_EVALUATION_SET,
            root_start=CONFIRMATION_ROOT_START,
            root_count=CONFIRMATION_ROOT_COUNT,
            output=output / "evaluations/confirmation/g0-vs-one-step/report.json",
            scratch=output / "evaluations/confirmation/g0-vs-one-step/scratch",
            workers=arguments.evaluation_workers,
            started=started,
        )
        router_one_step = _evaluate(
            runner=runner,
            candidate=router_root,
            opponent="one_step:v1",
            evaluation_set=CONFIRMATION_EVALUATION_SET,
            root_start=CONFIRMATION_ROOT_START,
            root_count=CONFIRMATION_ROOT_COUNT,
            output=output
            / "evaluations/confirmation/router-vs-one-step/report.json",
            scratch=output
            / "evaluations/confirmation/router-vs-one-step/scratch",
            workers=arguments.evaluation_workers,
            started=started,
        )
        verdict = final_verdict(
            direct=direct,
            g0_vs_one_step=g0_one_step,
            selected_vs_one_step=router_one_step,
        )
        report = _terminal(
            output,
            started=started,
            manifest_sha256=manifest_sha256,
            verdict=verdict.verdict,
            reason=(
                "absolute-seat router passed both confirmation gates"
                if verdict.verdict == "GO"
                else "valid absolute-seat router failed a confirmation gate"
            ),
            evidence={
                "router_bundle_sha256": router["bundle_sha256"],
                "router_lock_sha256": router_lock["lock_sha256"],
                "equivalence_report_sha256": equivalence["report_sha256"],
                "screen_armed_sha256": screen_armed["armed_sha256"],
                "screen_report_sha256": screen["report_sha256"],
                "confirmation_armed_sha256": confirmation_armed["armed_sha256"],
                "confirmation_reports": {
                    "router_vs_g0": direct["report_sha256"],
                    "g0_vs_one_step": g0_one_step["report_sha256"],
                    "router_vs_one_step": router_one_step["report_sha256"],
                },
                "gates": {
                    "route_equivalence": True,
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
        EvaluationError,
        OSError,
        RapidError,
        RecoveryError,
        SeatRouterRunError,
        subprocess.CalledProcessError,
        ValueError,
    ) as error:
        if output.exists() and not (output / "rapid-v12-report.json").exists():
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
            print(f"Rapid v12 failed: {error}", file=sys.stderr)
        return 1


def main(argv: list[str] | None = None) -> int:
    return _run(parser().parse_args(argv))


if __name__ == "__main__":
    raise SystemExit(main())
