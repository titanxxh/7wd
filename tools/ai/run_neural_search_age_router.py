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

from tools.ai.neural_search.age_router import (  # noqa: E402
    AGE_ROUTER_CONTRACT_ID,
    CONFIRMATION_EVALUATION_SET,
    CONFIRMATION_ROOT_COUNT,
    CONFIRMATION_ROOT_START,
    EXPECTED_AGE_BOUNDARY_REPORT_SHA256,
    EXPECTED_EARLY_BUNDLE_SHA256,
    EXPECTED_EARLY_MODEL_SHA256,
    EXPECTED_LATE_POLICY_HASH,
    EXPECTED_RAPID_V6_REPORT_SHA256,
    EXPECTED_RAPID_V7_REPORT_SHA256,
    EXPECTED_ROUTER_BUNDLE_SHA256,
    EXPECTED_ROUTER_POLICY_ID,
    SCREEN_CONFIRMATION_MAXIMUM_SECONDS,
    SCREEN_EVALUATION_SET,
    SCREEN_ROOT_COUNT,
    SCREEN_ROOT_START,
    create_age_router_manifest,
    publish_age_router_bundle,
    resources_pass,
    screen_passes,
    strength_summary,
)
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
from tools.ai.neural_search.split import semantic_sha256  # noqa: E402
from tools.ai.ppo.evaluation import EvaluationError, run_validation  # noqa: E402


EARLY_BUNDLE = (
    ROOT
    / "artifacts/ai-training/rapid-v6-multigeneration-recovery"
    / "seed-20260803-v1/training/bundle"
)
DEFAULT_OUTPUT = (
    ROOT / "artifacts/ai-training/rapid-v16-age-router/seed-20260803-v1"
)
RAPID_V6_REPORT = (
    ROOT
    / "docs/reports/ai-training/2026-08-04-rapid-v6-v2-multigeneration-go.md"
)
RAPID_V7_REPORT = (
    ROOT
    / "docs/reports/ai-training/2026-08-04-rapid-v7-multigeneration-replication.md"
)
AGE_BOUNDARY_REPORT = (
    ROOT
    / "docs/reports/ai-training/2026-08-05-rapid-v16-public-age-boundary-probe.md"
)
REPORT_CONTRACT_ID = "rapid-v16-public-age-router-report-v1"
RUN_CONTRACT_ID = "rapid-v16-public-age-router-v1"
PINNED_IMAGE = "seven-wonders-duel-dgx:25.11-v1"
PINNED_IMAGE_ID = (
    "sha256:5eaae3d547b5b7fcb2e3bffb47eb51b320ca3f4ea639cec9fead199c3444fa13"
)


class AgeRouterRunError(RuntimeError):
    pass


def parser() -> argparse.ArgumentParser:
    result = argparse.ArgumentParser()
    result.add_argument("--runner", type=Path, required=True)
    result.add_argument("--early-bundle", type=Path, default=EARLY_BUNDLE)
    result.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    result.add_argument("--evaluation-workers", type=int, default=2)
    return result


def _file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for chunk in iter(lambda: source.read(1024 * 1024), b""):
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


def _deadline(started: datetime) -> None:
    if (
        datetime.now(timezone.utc) - started
    ).total_seconds() > SCREEN_CONFIRMATION_MAXIMUM_SECONDS:
        raise AgeRouterRunError("Rapid v16 exceeded the 45-minute deadline")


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
        "maximum_seconds": SCREEN_CONFIRMATION_MAXIMUM_SECONDS,
        "run_manifest_sha256": manifest_sha256,
        "evidence": evidence,
    }
    report["report_sha256"] = semantic_sha256(report)
    write_json_once(output / "rapid-v16-report.json", report)
    return report


def _validate_inputs(*, early_bundle: Path, runner: Path) -> dict[str, object]:
    if not runner.is_file() or runner.is_symlink():
        raise AgeRouterRunError("Rapid v16 evaluation runner is missing")
    early = load_bundle(early_bundle)
    model_path = early_bundle / "policy.ts"
    checks = {
        "rapid_v6_report_sha256": (RAPID_V6_REPORT, EXPECTED_RAPID_V6_REPORT_SHA256),
        "rapid_v7_report_sha256": (RAPID_V7_REPORT, EXPECTED_RAPID_V7_REPORT_SHA256),
        "age_boundary_report_sha256": (
            AGE_BOUNDARY_REPORT,
            EXPECTED_AGE_BOUNDARY_REPORT_SHA256,
        ),
    }
    observed: dict[str, str] = {}
    for name, (path, expected) in checks.items():
        if not path.is_file() or path.is_symlink():
            raise AgeRouterRunError(f"Rapid v16 source report is missing: {path}")
        observed[name] = _file_sha256(path)
        if observed[name] != expected:
            raise AgeRouterRunError(f"Rapid v16 source report differs: {path}")
    if (
        early.get("bundle_sha256") != EXPECTED_EARLY_BUNDLE_SHA256
        or not model_path.is_file()
        or model_path.is_symlink()
        or _file_sha256(model_path) != EXPECTED_EARLY_MODEL_SHA256
    ):
        raise AgeRouterRunError("Rapid v16 early bundle identity differs")
    return {
        "early": early,
        "runner_sha256": _file_sha256(runner),
        **observed,
    }


def _run_contract(runner: Path, bundle: Path) -> dict[str, object]:
    completed = subprocess.run(
        [
            str(runner),
            "--mode",
            "age-router-contract",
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
        raise AgeRouterRunError("age router contract output is invalid") from error
    if (
        not isinstance(report, dict)
        or report.get("ok") is not True
        or report.get("contract_id") != AGE_ROUTER_CONTRACT_ID
        or report.get("router_policy_id") != EXPECTED_ROUTER_POLICY_ID
        or report.get("router_policy_hash") != EXPECTED_ROUTER_BUNDLE_SHA256
        or report.get("early_policy_hash") != EXPECTED_EARLY_BUNDLE_SHA256
        or report.get("late_policy_hash") != EXPECTED_LATE_POLICY_HASH
        or report.get("invalid_seats_rejected") != [-1, 2]
        or report.get("begin_end_reset_exact") is not True
        or len(report.get("cycles", [])) != 2
    ):
        raise AgeRouterRunError("age router contract evidence differs")
    cycle_hashes = []
    for cycle in report["cycles"]:
        actors = cycle.get("actors", [])
        cycle_hashes.append(cycle.get("cycle_sha256"))
        if [item.get("actor") for item in actors] != [0, 1]:
            raise AgeRouterRunError("age router actor coverage differs")
        for actor in actors:
            steps = actor.get("steps", [])
            if (
                [step.get("public_age") for step in steps] != [0, 1, 2, 3]
                or [step.get("route") for step in steps]
                != [
                    "early-neural",
                    "early-neural",
                    "early-neural",
                    "late-one-step",
                ]
                or any(step.get("direct_child_exact") is not True for step in steps)
                or actor.get("public_age_regression_rejected") is not True
            ):
                raise AgeRouterRunError("age router route evidence differs")
    if len(set(cycle_hashes)) != 1:
        raise AgeRouterRunError("age router reset cycle differs")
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
    child_root = root / "early-neural"
    manifest_path = root / "manifest.json"
    child_manifest = child_root / "manifest.json"
    child_model = child_root / "policy.ts"
    if (
        root.is_symlink()
        or child_root.is_symlink()
        or manifest_path.is_symlink()
        or child_manifest.is_symlink()
        or child_model.is_symlink()
        or not root.is_dir()
        or not child_root.is_dir()
        or not manifest_path.is_file()
        or not child_manifest.is_file()
        or not child_model.is_file()
        or not child_root.resolve().is_relative_to(root)
    ):
        raise AgeRouterRunError("age router artifact containment differs")
    identity = {
        key: value
        for key, value in manifest.items()
        if key not in ("bundle_sha256", "policy_id")
    }
    return {
        "root": str(root),
        "outer_manifest_file_sha256": _file_sha256(manifest_path),
        "canonical_identity_bytes": json.dumps(
            identity, sort_keys=True, separators=(",", ":")
        ),
        "router_bundle_sha256": manifest["bundle_sha256"],
        "router_policy_id": manifest["policy_id"],
        "outer_regular_non_symlink": True,
        "early_child": {
            "directory": "early-neural",
            "bundle_sha256": load_bundle(child_root)["bundle_sha256"],
            "manifest_file_sha256": _file_sha256(child_manifest),
            "model_file_sha256": _file_sha256(child_model),
            "regular_non_symlink": True,
            "contained": True,
        },
        "late_child": {
            "policy": "one_step:v1",
            "policy_hash": EXPECTED_LATE_POLICY_HASH,
            "builtin": True,
        },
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
            raise AgeRouterRunError(
                "formal Rapid v16 requires 2 evaluation workers"
            )
        if output.exists():
            raise AgeRouterRunError("Rapid v16 output root already exists")
        if _git("status", "--porcelain"):
            raise AgeRouterRunError("formal Rapid v16 requires a clean worktree")
        runner = arguments.runner.resolve()
        early_bundle = arguments.early_bundle.resolve()
        inputs = _validate_inputs(early_bundle=early_bundle, runner=runner)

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
                    started
                    + timedelta(seconds=SCREEN_CONFIRMATION_MAXIMUM_SECONDS)
                ).isoformat(),
                "maximum_seconds": SCREEN_CONFIRMATION_MAXIMUM_SECONDS,
            },
            "inputs": {
                "early_bundle_sha256": EXPECTED_EARLY_BUNDLE_SHA256,
                "early_model_sha256": EXPECTED_EARLY_MODEL_SHA256,
                "late_policy": "one_step:v1",
                "late_policy_hash": EXPECTED_LATE_POLICY_HASH,
                "rapid_v6_report_sha256": inputs["rapid_v6_report_sha256"],
                "rapid_v7_report_sha256": inputs["rapid_v7_report_sha256"],
                "age_boundary_report_sha256": inputs[
                    "age_boundary_report_sha256"
                ],
                "evaluation_runner_sha256": inputs["runner_sha256"],
            },
            "candidate": {
                "contract_id": AGE_ROUTER_CONTRACT_ID,
                "routing": "Age 0-2 early-neural; Age 3 late-one-step",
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
                "training_run": False,
                "early_model_rewritten": False,
                "historical_strength_payloads_read": False,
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
        router = publish_age_router_bundle(
            output=router_root,
            early_bundle=early_bundle,
        )
        if router != create_age_router_manifest():
            raise AgeRouterRunError("published age router manifest differs")
        artifact = _artifact_evidence(router_root, router)

        first_raw = _run_contract(runner, router_root)
        first = _seal_and_write(output / "equivalence/first.json", first_raw)
        second_raw = _run_contract(runner, router_root)
        second = _seal_and_write(output / "equivalence/second.json", second_raw)
        if first_raw != second_raw:
            raise AgeRouterRunError("age router equivalence rerun differs")
        equivalence: dict[str, object] = {
            "contract_id": "rapid-v16-age-router-equivalence-v1",
            "schema_version": 1,
            "run_manifest_sha256": manifest_sha256,
            "router_bundle_sha256": router["bundle_sha256"],
            "runner_sha256": inputs["runner_sha256"],
            "repetitions": 2,
            "first_report_sha256": first["report_sha256"],
            "second_report_sha256": second["report_sha256"],
            "identical": True,
            "route_contract": {
                "age_0_direct_v6_exact": True,
                "age_1_direct_v6_exact": True,
                "age_2_direct_v6_exact": True,
                "age_3_direct_one_step_exact": True,
                "actors": [0, 1],
                "invalid_seats_rejected": [-1, 2],
                "public_age_regression_rejected": True,
                "begin_end_reset_exact": True,
            },
        }
        equivalence["report_sha256"] = semantic_sha256(equivalence)
        write_json_once(output / "equivalence/report.json", equivalence)

        router_lock: dict[str, object] = {
            "contract_id": "rapid-v16-public-age-router-lock-v1",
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
            "contract_id": "rapid-v16-age-router-screen-read-once-v1",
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
            opponent=early_bundle,
            evaluation_set=SCREEN_EVALUATION_SET,
            root_start=SCREEN_ROOT_START,
            root_count=SCREEN_ROOT_COUNT,
            output=output / "evaluations/screen/report.json",
            scratch=output / "evaluations/screen/scratch",
            workers=arguments.evaluation_workers,
            started=started,
        )
        screen_strength = screen_passes(screen)
        screen_resources = resources_pass(screen)
        if not screen_strength or not screen_resources:
            report = _terminal(
                output,
                started=started,
                manifest_sha256=manifest_sha256,
                verdict="NO-GO",
                reason="public-age router failed the preregistered screen",
                evidence={
                    "router_bundle_sha256": router["bundle_sha256"],
                    "router_lock_sha256": router_lock["lock_sha256"],
                    "equivalence_report_sha256": equivalence["report_sha256"],
                    "screen_armed_sha256": screen_armed["armed_sha256"],
                    "screen_report_sha256": screen["report_sha256"],
                    "screen_score": list(strength_summary(screen)),
                    "gates": {
                        "route_equivalence": True,
                        "screen_strength": screen_strength,
                        "screen_resources": screen_resources,
                    },
                    "confirmation_armed": False,
                },
            )
            print(json.dumps(report, indent=2, sort_keys=True))
            return 0

        confirmation_armed: dict[str, object] = {
            "contract_id": "rapid-v16-age-router-confirmation-read-once-v1",
            "schema_version": 1,
            "run_manifest_sha256": manifest_sha256,
            "router_lock_sha256": router_lock["lock_sha256"],
            "screen_report_sha256": screen["report_sha256"],
            "evaluation_set": CONFIRMATION_EVALUATION_SET,
            "root_start": CONFIRMATION_ROOT_START,
            "root_count": CONFIRMATION_ROOT_COUNT,
            "order": [
                "router-vs-v6",
                "v6-vs-one-step",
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
            opponent=early_bundle,
            evaluation_set=CONFIRMATION_EVALUATION_SET,
            root_start=CONFIRMATION_ROOT_START,
            root_count=CONFIRMATION_ROOT_COUNT,
            output=output / "evaluations/confirmation/router-vs-v6/report.json",
            scratch=output / "evaluations/confirmation/router-vs-v6/scratch",
            workers=arguments.evaluation_workers,
            started=started,
        )
        v6_one_step = _evaluate(
            runner=runner,
            candidate=early_bundle,
            opponent="one_step:v1",
            evaluation_set=CONFIRMATION_EVALUATION_SET,
            root_start=CONFIRMATION_ROOT_START,
            root_count=CONFIRMATION_ROOT_COUNT,
            output=output / "evaluations/confirmation/v6-vs-one-step/report.json",
            scratch=output / "evaluations/confirmation/v6-vs-one-step/scratch",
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
            g0_vs_one_step=v6_one_step,
            selected_vs_one_step=router_one_step,
        )
        confirmation_resources = all(
            resources_pass(report)
            for report in (direct, v6_one_step, router_one_step)
        )
        passed = verdict.verdict == "GO" and confirmation_resources
        report = _terminal(
            output,
            started=started,
            manifest_sha256=manifest_sha256,
            verdict="GO" if passed else "NO-GO",
            reason=(
                "public-age router passed confirmation and resource gates"
                if passed
                else "valid public-age router failed a confirmation gate"
            ),
            evidence={
                "router_bundle_sha256": router["bundle_sha256"],
                "router_lock_sha256": router_lock["lock_sha256"],
                "equivalence_report_sha256": equivalence["report_sha256"],
                "screen_armed_sha256": screen_armed["armed_sha256"],
                "screen_report_sha256": screen["report_sha256"],
                "confirmation_armed_sha256": confirmation_armed["armed_sha256"],
                "confirmation_reports": {
                    "router_vs_v6": direct["report_sha256"],
                    "v6_vs_one_step": v6_one_step["report_sha256"],
                    "router_vs_one_step": router_one_step["report_sha256"],
                },
                "gates": {
                    "route_equivalence": True,
                    "screen_strength": True,
                    "screen_resources": True,
                    "direct": verdict.direct_gate,
                    "one_step": verdict.one_step_gate,
                    "confirmation_resources": confirmation_resources,
                },
                "direct_score": list(strength_summary(direct)),
                "one_step_delta": {
                    "overall": verdict.one_step_delta.overall,
                    "by_seat": list(verdict.one_step_delta.by_seat),
                },
                "replication_armed": False,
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
        AgeRouterRunError,
        subprocess.CalledProcessError,
        ValueError,
    ) as error:
        if output.exists() and not (output / "rapid-v16-report.json").exists():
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
            print(f"Rapid v16 failed: {error}", file=sys.stderr)
        return 1


def main(argv: list[str] | None = None) -> int:
    return _run(parser().parse_args(argv))


if __name__ == "__main__":
    raise SystemExit(main())
