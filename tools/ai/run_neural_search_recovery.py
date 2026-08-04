#!/usr/bin/env python3
from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
import sys
import time
from dataclasses import asdict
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
from tools.ai.neural_search.generation import learner_from_warm_start  # noqa: E402
from tools.ai.neural_search.learner import (  # noqa: E402
    LearnerError,
    save_learner_checkpoint,
)
from tools.ai.neural_search.rapid import (  # noqa: E402
    RapidError,
    seal_evaluation_report,
    validate_strength_report,
    write_json_once,
)
from tools.ai.neural_search.recovery import (  # noqa: E402
    CONFIRMATION_EVALUATION_SET,
    CONFIRMATION_ROOT_COUNT,
    CONFIRMATION_ROOT_START,
    EXPECTED_CORPUS_SHA256,
    EXPECTED_FROZEN_VALUE_STATE_SHA256,
    EXPECTED_G0_BUNDLE_SHA256,
    EXPECTED_G1_SELF_PLAY_SHA256,
    EXPECTED_SPLIT_SHA256,
    EXPECTED_V4_REPORT_SHA256,
    EXPECTED_V4_RUN_MANIFEST_SHA256,
    EXPECTED_V1_INVALID_REPORT_SHA256,
    EXPECTED_V1_PROFILE_BUNDLE_SHA256,
    EXPECTED_V1_PROFILE_REPORT_SHA256,
    EXPECTED_V1_RUN_MANIFEST_SHA256,
    EXPECTED_V1_SCREEN_ARMED_SHA256,
    EXPECTED_WARM_START_CHECKPOINT_SHA256,
    EXPECTED_WARM_START_MANIFEST_SHA256,
    MAXIMUM_SECONDS,
    PROFILES,
    RECOVERY_CONTRACT_ID,
    RECOVERY_REPORT_CONTRACT_ID,
    RECOVERY_RETRY_CONTRACT_ID,
    RECOVERY_RETRY_REPORT_CONTRACT_ID,
    RETRY_CONFIRMATION_EVALUATION_SET,
    RETRY_CONFIRMATION_ROOT_COUNT,
    RETRY_CONFIRMATION_ROOT_START,
    RETRY_SCREEN_EVALUATION_SET,
    RETRY_SCREEN_ROOT_COUNT,
    RETRY_SCREEN_ROOT_START,
    SCREEN_EVALUATION_SET,
    SCREEN_ROOT_COUNT,
    SCREEN_ROOT_START,
    RecoveryError,
    create_training_mix,
    final_verdict,
    publish_recovery_bundle,
    select_screen_profile,
    train_profile,
)
from tools.ai.neural_search.selfplay import (  # noqa: E402
    MappedSelfPlayGeneration,
    MappedSelfPlayWindow,
    SelfPlayError,
)
from tools.ai.neural_search.split import semantic_sha256  # noqa: E402
from tools.ai.neural_search.warmstart import (  # noqa: E402
    WarmStartError,
    WarmStartProgress,
    load_checkpoint as load_warm_start_checkpoint,
)
from tools.ai.ppo.evaluation import EvaluationError, run_validation  # noqa: E402


PARENT_ROOT = ROOT / "artifacts/ai-training/rapid-da-is-exit-v2/seed-20260803-v3"
V4_ROOT = ROOT / "artifacts/ai-training/rapid-v4-demo-heavy-replication/seed-20260803-v1"
DEFAULT_CORPUS = ROOT / "artifacts/ai-training/rapid-da-is-exit-v1/demonstration-train-index-v1"
DEFAULT_OUTPUT = ROOT / "artifacts/ai-training/rapid-v5-outcome-kl-recovery/seed-20260803-v1"
DEFAULT_RETRY_OUTPUT = ROOT / "artifacts/ai-training/rapid-v5-outcome-kl-recovery/seed-20260803-v2"


def parser() -> argparse.ArgumentParser:
    result = argparse.ArgumentParser()
    result.add_argument("--runner", type=Path, required=True)
    result.add_argument("--parent-root", type=Path, default=PARENT_ROOT)
    result.add_argument("--v4-root", type=Path, default=V4_ROOT)
    result.add_argument("--corpus", type=Path, default=DEFAULT_CORPUS)
    result.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    result.add_argument("--workers", type=int, default=3)
    result.add_argument("--retry-v2", action="store_true")
    result.add_argument(
        "--training-worker-profile",
        choices=tuple(profile.profile_id for profile in PROFILES),
    )
    return result


def _file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as source:
        while chunk := source.read(1024 * 1024):
            digest.update(chunk)
    return digest.hexdigest()


def _json(path: Path) -> dict[str, object]:
    if not path.is_file() or path.is_symlink():
        raise RecoveryError(f"learner recovery input is missing: {path}")
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as error:
        raise RecoveryError(f"learner recovery input is invalid JSON: {path}") from error


def _sealed(path: Path, field: str) -> dict[str, object]:
    value = _json(path)
    claimed = value.get(field)
    identity = {key: item for key, item in value.items() if key != field}
    if claimed != semantic_sha256(identity):
        raise RecoveryError(f"learner recovery input {field} differs: {path}")
    return value


def _git(*arguments: str) -> str:
    return subprocess.run(
        ["git", *arguments],
        cwd=ROOT,
        check=True,
        capture_output=True,
        text=True,
    ).stdout.strip()


def _iso_now() -> str:
    return datetime.now(timezone.utc).isoformat()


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
        "contract_id": RECOVERY_REPORT_CONTRACT_ID,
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
    write_json_once(output / "rapid-v5-report.json", report)
    return report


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
    if (datetime.now(timezone.utc) - started).total_seconds() >= MAXIMUM_SECONDS:
        raise RecoveryError("learner recovery exceeded the 65-minute deadline")
    last_progress = 0

    def progress(completed: int, total: int, elapsed: float) -> None:
        nonlocal last_progress
        now = time.monotonic_ns()
        if completed == total or now - last_progress >= 30_000_000_000:
            print(
                f"{evaluation_set} progress {completed}/{total} elapsed={elapsed:.1f}s",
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
    if (datetime.now(timezone.utc) - started).total_seconds() > MAXIMUM_SECONDS:
        raise RecoveryError("learner recovery exceeded the 65-minute deadline")
    output.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
    write_json_once(output, report)
    return report


def _validate_inputs(
    *, parent_root: Path, v4_root: Path, corpus_root: Path, runner: Path
) -> dict[str, object]:
    v4_report = _sealed(v4_root / "rapid-v4-report.json", "report_sha256")
    if (
        v4_report.get("report_sha256") != EXPECTED_V4_REPORT_SHA256
        or v4_report.get("verdict") != "NO-GO"
        or v4_report.get("evidence", {}).get("gates")
        != {"direct": False, "one_step": False}
    ):
        raise RecoveryError("Rapid v4 report is not the frozen valid NO-GO")
    v4_manifest = _sealed(v4_root / "run-manifest.json", "manifest_sha256")
    if (
        v4_manifest.get("manifest_sha256") != EXPECTED_V4_RUN_MANIFEST_SHA256
        or v4_manifest.get("isolation", {}).get("test_v1_read")
    ):
        raise RecoveryError("Rapid v4 manifest differs or read Test")
    warm_manifest = _sealed(
        parent_root / "warm-start/run-manifest.json", "manifest_sha256"
    )
    if (
        warm_manifest.get("manifest_sha256") != EXPECTED_WARM_START_MANIFEST_SHA256
        or warm_manifest.get("corpus_manifest_sha256") != EXPECTED_CORPUS_SHA256
    ):
        raise RecoveryError("warm-start manifest differs from the frozen input")
    checkpoint = _sealed(
        parent_root / "warm-start/checkpoint-000256/manifest.json",
        "checkpoint_sha256",
    )
    if (
        checkpoint.get("checkpoint_sha256") != EXPECTED_WARM_START_CHECKPOINT_SHA256
        or checkpoint.get("run_manifest_sha256") != EXPECTED_WARM_START_MANIFEST_SHA256
        or checkpoint.get("progress") != {"sample_counter": 524288, "step": 256}
    ):
        raise RecoveryError("warm-start checkpoint differs from the frozen input")
    g0 = load_bundle(parent_root / "warm-start/bundle")
    if g0.get("bundle_sha256") != EXPECTED_G0_BUNDLE_SHA256:
        raise RecoveryError("g0 bundle differs from the frozen input")
    self_play_root = parent_root / "generations/generation-000001/self-play"
    self_play = MappedSelfPlayGeneration(self_play_root, verify_hashes=True)
    if (
        self_play.manifest.get("manifest_sha256") != EXPECTED_G1_SELF_PLAY_SHA256
        or self_play.manifest.get("training_shard", {}).get("rows") != 32035
        or self_play.manifest.get("admission", {}).get("games") != 256
    ):
        raise RecoveryError("generation-1 self-play shard differs")
    corpus = MappedDemonstrationCorpus(corpus_root, verify_hashes=True)
    if (
        corpus.manifest.get("manifest_sha256") != EXPECTED_CORPUS_SHA256
        or corpus.manifest.get("source", {}).get("split_manifest_sha256")
        != EXPECTED_SPLIT_SHA256
    ):
        raise RecoveryError("demonstration corpus or split differs")
    if not runner.is_file() or runner.is_symlink():
        raise RecoveryError("evaluation runner is missing or symlinked")
    return {
        "v4_report": v4_report,
        "v4_manifest": v4_manifest,
        "warm_manifest": warm_manifest,
        "checkpoint": checkpoint,
        "g0": g0,
        "self_play_root": self_play_root,
        "corpus": corpus,
        "runner_sha256": _file_sha256(runner),
    }


def _run_training_worker(arguments: argparse.Namespace) -> int:
    if _git("status", "--porcelain"):
        raise RecoveryError("formal learner recovery requires a clean worktree")
    output = arguments.output.resolve()
    run_manifest = _sealed(output / "run-manifest.json", "manifest_sha256")
    if (
        run_manifest.get("contract_id") != RECOVERY_CONTRACT_ID
        or run_manifest.get("source_commit") != _git("rev-parse", "HEAD")
    ):
        raise RecoveryError("learner recovery worker run manifest differs")
    inputs = _validate_inputs(
        parent_root=arguments.parent_root.resolve(),
        v4_root=arguments.v4_root.resolve(),
        corpus_root=arguments.corpus.resolve(),
        runner=arguments.runner.resolve(),
    )
    profile = next(
        item for item in PROFILES if item.profile_id == arguments.training_worker_profile
    )
    profile_root = output / "profiles" / profile.profile_id
    if profile_root.exists():
        raise RecoveryError("learner recovery profile output already exists")
    profile_root.mkdir(parents=True, mode=0o700)
    device = torch.device("cuda")
    model, _, warm_progress = load_warm_start_checkpoint(
        arguments.parent_root.resolve() / "warm-start/checkpoint-000256",
        device=device,
        run_manifest_sha256=EXPECTED_WARM_START_MANIFEST_SHA256,
    )
    if not isinstance(warm_progress, WarmStartProgress) or warm_progress.step != 256:
        raise RecoveryError("warm-start checkpoint is incomplete")
    optimizer = learner_from_warm_start(model)
    reference_model = torch.jit.load(
        str(arguments.parent_root.resolve() / "warm-start/bundle/policy.ts"),
        map_location=device,
    )
    trained = train_profile(
        profile=profile,
        model=model,
        reference_model=reference_model,
        optimizer=optimizer,
        corpus=inputs["corpus"],
        self_play=MappedSelfPlayWindow(
            [inputs["self_play_root"]], verify_hashes=True
        ),
        device=device,
    )
    mix = create_training_mix(
        profile=profile,
        v4_run_manifest_sha256=EXPECTED_V4_RUN_MANIFEST_SHA256,
        warm_start_checkpoint_sha256=EXPECTED_WARM_START_CHECKPOINT_SHA256,
        demonstration_corpus_sha256=EXPECTED_CORPUS_SHA256,
        split_manifest_sha256=EXPECTED_SPLIT_SHA256,
        self_play_manifest_sha256=EXPECTED_G1_SELF_PLAY_SHA256,
    )
    checkpoints = profile_root / "checkpoints"
    checkpoints.mkdir(mode=0o700)
    checkpoint_root = save_learner_checkpoint(
        checkpoints,
        model=trained["model"],
        optimizer=trained["optimizer"],
        progress=trained["progress"],
        training_mix_sha256=mix["manifest_sha256"],
    )
    checkpoint_manifest = _json(checkpoint_root / "manifest.json")
    bundle = publish_recovery_bundle(
        output=profile_root / "bundle",
        model=trained["model"],
        checkpoint_sha256=checkpoint_manifest["checkpoint_sha256"],
        training_mix_sha256=mix["manifest_sha256"],
    )
    profile_report: dict[str, object] = {
        "contract_id": RECOVERY_CONTRACT_ID,
        "schema_version": 1,
        "profile": asdict(profile),
        "training_mix": mix,
        "model_state_sha256": trained["model_state_sha256"],
        "optimizer_state_sha256": trained["optimizer_state_sha256"],
        "value_state_before_sha256": trained["value_state_before_sha256"],
        "value_state_after_sha256": trained["value_state_after_sha256"],
        "checkpoint_sha256": checkpoint_manifest["checkpoint_sha256"],
        "bundle_sha256": bundle["bundle_sha256"],
        "progress": asdict(trained["progress"]),
        "metrics": trained["metrics"],
        "runtime": trained["runtime"],
    }
    profile_report["report_sha256"] = semantic_sha256(profile_report)
    write_json_once(profile_root / "training-report.json", profile_report)
    print(
        json.dumps(
            {
                "profile": profile.profile_id,
                "report_sha256": profile_report["report_sha256"],
                "process_peak_rss_kb": trained["runtime"]["snapshot"][
                    "process_peak_rss_kb"
                ],
            },
            sort_keys=True,
        ),
        flush=True,
    )
    return 0


def _retry_terminal(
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
        "contract_id": RECOVERY_RETRY_REPORT_CONTRACT_ID,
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
    write_json_once(output / "rapid-v5-report.json", report)
    return report


def _validate_retry_inputs(
    *, v1_root: Path, parent_root: Path, runner: Path
) -> dict[str, object]:
    v1_report = _sealed(v1_root / "rapid-v5-report.json", "report_sha256")
    if (
        v1_report.get("report_sha256") != EXPECTED_V1_INVALID_REPORT_SHA256
        or v1_report.get("verdict") != "INVALID"
        or v1_report.get("reason")
        != "strength report opponent exceeded the 500 ms decision P95"
    ):
        raise RecoveryError("Rapid v5 v1 is not the frozen resource INVALID")
    v1_manifest = _sealed(v1_root / "run-manifest.json", "manifest_sha256")
    if (
        v1_manifest.get("manifest_sha256") != EXPECTED_V1_RUN_MANIFEST_SHA256
        or v1_manifest.get("isolation", {}).get("test_v1_read")
    ):
        raise RecoveryError("Rapid v5 v1 manifest differs or read Test")
    screen_armed = _sealed(v1_root / "screen/armed.json", "armed_sha256")
    if (
        screen_armed.get("armed_sha256") != EXPECTED_V1_SCREEN_ARMED_SHA256
        or screen_armed.get("evaluation_set") != SCREEN_EVALUATION_SET
        or screen_armed.get("root_start") != SCREEN_ROOT_START
        or screen_armed.get("root_count") != SCREEN_ROOT_COUNT
    ):
        raise RecoveryError("Rapid v5 v1 screen marker differs")
    g0 = load_bundle(parent_root / "warm-start/bundle")
    if g0.get("bundle_sha256") != EXPECTED_G0_BUNDLE_SHA256:
        raise RecoveryError("g0 bundle differs from the frozen retry input")
    bundles: dict[str, Path] = {}
    profile_evidence: dict[str, object] = {}
    for profile in PROFILES:
        profile_root = v1_root / "profiles" / profile.profile_id
        training_report = _sealed(
            profile_root / "training-report.json", "report_sha256"
        )
        bundle_root = profile_root / "bundle"
        bundle = load_bundle(bundle_root)
        if (
            training_report.get("report_sha256")
            != EXPECTED_V1_PROFILE_REPORT_SHA256[profile.profile_id]
            or training_report.get("contract_id") != RECOVERY_CONTRACT_ID
            or training_report.get("profile") != asdict(profile)
            or training_report.get("bundle_sha256")
            != EXPECTED_V1_PROFILE_BUNDLE_SHA256[profile.profile_id]
            or bundle.get("bundle_sha256")
            != EXPECTED_V1_PROFILE_BUNDLE_SHA256[profile.profile_id]
            or training_report.get("value_state_before_sha256")
            != EXPECTED_FROZEN_VALUE_STATE_SHA256
            or training_report.get("value_state_after_sha256")
            != EXPECTED_FROZEN_VALUE_STATE_SHA256
        ):
            raise RecoveryError("Rapid v5 v1 profile differs from the frozen retry input")
        bundles[profile.profile_id] = bundle_root
        profile_evidence[profile.profile_id] = {
            "training_report_sha256": training_report["report_sha256"],
            "bundle_sha256": bundle["bundle_sha256"],
            "value_state_sha256": EXPECTED_FROZEN_VALUE_STATE_SHA256,
        }
    if not runner.is_file() or runner.is_symlink():
        raise RecoveryError("evaluation runner is missing or symlinked")
    return {
        "v1_report": v1_report,
        "v1_manifest": v1_manifest,
        "v1_screen_armed": screen_armed,
        "g0": g0,
        "bundles": bundles,
        "profile_evidence": profile_evidence,
        "runner_sha256": _file_sha256(runner),
    }


def _run_retry_v2(arguments: argparse.Namespace) -> int:
    started = datetime.now(timezone.utc)
    output = (
        DEFAULT_RETRY_OUTPUT
        if arguments.output.resolve() == DEFAULT_OUTPUT.resolve()
        else arguments.output.resolve()
    )
    manifest_sha256: str | None = None
    try:
        if arguments.training_worker_profile is not None:
            raise RecoveryError("resource retry cannot run a training worker")
        if arguments.workers != 2:
            raise RecoveryError("formal learner recovery retry requires exactly 2 workers")
        if output.exists():
            print("learner recovery retry output root already exists", file=sys.stderr)
            return 1
        if _git("status", "--porcelain"):
            raise RecoveryError("formal learner recovery retry requires a clean worktree")
        source_commit = _git("rev-parse", "HEAD")
        v1_root = DEFAULT_OUTPUT.resolve()
        inputs = _validate_retry_inputs(
            v1_root=v1_root,
            parent_root=arguments.parent_root.resolve(),
            runner=arguments.runner.resolve(),
        )
        output.mkdir(parents=True, mode=0o700)
        output.chmod(0o700)
        run_manifest: dict[str, object] = {
            "contract_id": RECOVERY_RETRY_CONTRACT_ID,
            "schema_version": 1,
            "source_commit": source_commit,
            "run_seed": 20260803,
            "wall_clock": {
                "started_at": started.isoformat(),
                "deadline": (started + timedelta(seconds=MAXIMUM_SECONDS)).isoformat(),
                "maximum_seconds": MAXIMUM_SECONDS,
            },
            "inputs": {
                "v1_invalid_report_sha256": EXPECTED_V1_INVALID_REPORT_SHA256,
                "v1_run_manifest_sha256": EXPECTED_V1_RUN_MANIFEST_SHA256,
                "v1_screen_armed_sha256": EXPECTED_V1_SCREEN_ARMED_SHA256,
                "g0_bundle_sha256": EXPECTED_G0_BUNDLE_SHA256,
                "profiles": inputs["profile_evidence"],
                "evaluation_runner_sha256": inputs["runner_sha256"],
            },
            "orchestration": {
                "training": "reuse-sealed-v1-bundles-without-training",
                "workers": 2,
                "root_batch_size": 1,
            },
            "root_domains": {
                RETRY_SCREEN_EVALUATION_SET: [
                    RETRY_SCREEN_ROOT_START,
                    RETRY_SCREEN_ROOT_START + RETRY_SCREEN_ROOT_COUNT,
                ],
                RETRY_CONFIRMATION_EVALUATION_SET: [
                    RETRY_CONFIRMATION_ROOT_START,
                    RETRY_CONFIRMATION_ROOT_START
                    + RETRY_CONFIRMATION_ROOT_COUNT,
                ],
            },
            "isolation": {
                "replay_refetched": False,
                "training_run": False,
                "self_play_generated": False,
                "v1_evaluation_payloads_read": False,
                "replay_heldout_read": False,
                "selection_read": False,
                "validation_read": False,
                "test_v1_read": False,
            },
        }
        run_manifest["manifest_sha256"] = semantic_sha256(run_manifest)
        manifest_sha256 = str(run_manifest["manifest_sha256"])
        write_json_once(output / "run-manifest.json", run_manifest)

        screen_root = output / "screen"
        screen_root.mkdir(mode=0o700)
        screen_armed: dict[str, object] = {
            "contract_id": "rapid-v5-outcome-kl-screen-read-once-v2",
            "schema_version": 1,
            "run_manifest_sha256": manifest_sha256,
            "evaluation_set": RETRY_SCREEN_EVALUATION_SET,
            "root_start": RETRY_SCREEN_ROOT_START,
            "root_count": RETRY_SCREEN_ROOT_COUNT,
            "profile_order": [profile.profile_id for profile in PROFILES],
            "armed_at": _iso_now(),
        }
        screen_armed["armed_sha256"] = semantic_sha256(screen_armed)
        write_json_once(screen_root / "armed.json", screen_armed)
        screen_reports: dict[str, dict[str, object]] = {}
        for profile in PROFILES:
            profile_id = profile.profile_id
            screen_reports[profile_id] = _evaluate(
                runner=arguments.runner.resolve(),
                candidate=inputs["bundles"][profile_id],
                opponent=arguments.parent_root.resolve() / "warm-start/bundle",
                evaluation_set=RETRY_SCREEN_EVALUATION_SET,
                root_start=RETRY_SCREEN_ROOT_START,
                root_count=RETRY_SCREEN_ROOT_COUNT,
                output=output / "evaluations/screen" / profile_id / "report.json",
                scratch=output / "evaluations/screen" / profile_id / "scratch",
                workers=arguments.workers,
                started=started,
            )
        selected = select_screen_profile(screen_reports)
        screen: dict[str, object] = {
            "contract_id": "rapid-v5-outcome-kl-screen-v2",
            "schema_version": 1,
            "armed_sha256": screen_armed["armed_sha256"],
            "selected_profile": selected,
            "reports": {
                profile_id: report["report_sha256"]
                for profile_id, report in screen_reports.items()
            },
        }
        screen["screen_sha256"] = semantic_sha256(screen)
        write_json_once(output / "screen.json", screen)
        if selected is None:
            report = _retry_terminal(
                output,
                started=started,
                manifest_sha256=manifest_sha256,
                verdict="NO-GO",
                reason="no outcome/KL profile passed the pre-registered retry screen",
                evidence={
                    "profiles": inputs["profile_evidence"],
                    "screen_armed_sha256": screen_armed["armed_sha256"],
                    "screen_sha256": screen["screen_sha256"],
                    "confirmation_armed": False,
                },
            )
            print(json.dumps(report, indent=2, sort_keys=True))
            return 0

        confirmation_root = output / "confirmation"
        confirmation_root.mkdir(mode=0o700)
        confirmation_armed: dict[str, object] = {
            "contract_id": "rapid-v5-outcome-kl-confirmation-read-once-v2",
            "schema_version": 1,
            "run_manifest_sha256": manifest_sha256,
            "selected_profile": selected,
            "screen_sha256": screen["screen_sha256"],
            "evaluation_set": RETRY_CONFIRMATION_EVALUATION_SET,
            "root_start": RETRY_CONFIRMATION_ROOT_START,
            "root_count": RETRY_CONFIRMATION_ROOT_COUNT,
            "order": [
                "selected-vs-g0",
                "g0-vs-one-step",
                "selected-vs-one-step",
            ],
            "armed_at": _iso_now(),
        }
        confirmation_armed["armed_sha256"] = semantic_sha256(confirmation_armed)
        write_json_once(confirmation_root / "armed.json", confirmation_armed)
        direct = _evaluate(
            runner=arguments.runner.resolve(),
            candidate=inputs["bundles"][selected],
            opponent=arguments.parent_root.resolve() / "warm-start/bundle",
            evaluation_set=RETRY_CONFIRMATION_EVALUATION_SET,
            root_start=RETRY_CONFIRMATION_ROOT_START,
            root_count=RETRY_CONFIRMATION_ROOT_COUNT,
            output=output / "evaluations/confirmation/selected-vs-g0/report.json",
            scratch=output / "evaluations/confirmation/selected-vs-g0/scratch",
            workers=arguments.workers,
            started=started,
        )
        g0_one_step = _evaluate(
            runner=arguments.runner.resolve(),
            candidate=arguments.parent_root.resolve() / "warm-start/bundle",
            opponent="one_step:v1",
            evaluation_set=RETRY_CONFIRMATION_EVALUATION_SET,
            root_start=RETRY_CONFIRMATION_ROOT_START,
            root_count=RETRY_CONFIRMATION_ROOT_COUNT,
            output=output / "evaluations/confirmation/g0-vs-one-step/report.json",
            scratch=output / "evaluations/confirmation/g0-vs-one-step/scratch",
            workers=arguments.workers,
            started=started,
        )
        selected_one_step = _evaluate(
            runner=arguments.runner.resolve(),
            candidate=inputs["bundles"][selected],
            opponent="one_step:v1",
            evaluation_set=RETRY_CONFIRMATION_EVALUATION_SET,
            root_start=RETRY_CONFIRMATION_ROOT_START,
            root_count=RETRY_CONFIRMATION_ROOT_COUNT,
            output=output
            / "evaluations/confirmation/selected-vs-one-step/report.json",
            scratch=output
            / "evaluations/confirmation/selected-vs-one-step/scratch",
            workers=arguments.workers,
            started=started,
        )
        verdict = final_verdict(
            direct=direct,
            g0_vs_one_step=g0_one_step,
            selected_vs_one_step=selected_one_step,
        )
        report = _retry_terminal(
            output,
            started=started,
            manifest_sha256=manifest_sha256,
            verdict=verdict.verdict,
            reason=verdict.reason,
            evidence={
                "profiles": inputs["profile_evidence"],
                "screen_armed_sha256": screen_armed["armed_sha256"],
                "screen_sha256": screen["screen_sha256"],
                "selected_profile": selected,
                "confirmation_armed_sha256": confirmation_armed["armed_sha256"],
                "confirmation_reports": {
                    "selected_vs_g0": direct["report_sha256"],
                    "g0_vs_one_step": g0_one_step["report_sha256"],
                    "selected_vs_one_step": selected_one_step["report_sha256"],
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
        RecoveryError,
        RuntimeError,
        ValueError,
    ) as error:
        if output.exists() and not (output / "rapid-v5-report.json").exists():
            report = _retry_terminal(
                output,
                started=started,
                manifest_sha256=manifest_sha256,
                verdict="INVALID",
                reason=str(error),
                evidence={},
            )
            print(json.dumps(report, indent=2, sort_keys=True), file=sys.stderr)
        else:
            print(f"learner recovery retry failed: {error}", file=sys.stderr)
        return 1


def main(argv: list[str] | None = None) -> int:
    arguments = parser().parse_args(argv)
    if arguments.retry_v2:
        return _run_retry_v2(arguments)
    started = datetime.now(timezone.utc)
    output = arguments.output.resolve()
    manifest_sha256: str | None = None
    try:
        if arguments.workers != 3:
            raise RecoveryError("formal learner recovery requires exactly 3 workers")
        if arguments.training_worker_profile is not None:
            return _run_training_worker(arguments)
        if output.exists():
            print("learner recovery output root already exists", file=sys.stderr)
            return 1
        if _git("status", "--porcelain"):
            raise RecoveryError("formal learner recovery requires a clean worktree")
        source_commit = _git("rev-parse", "HEAD")
        inputs = _validate_inputs(
            parent_root=arguments.parent_root.resolve(),
            v4_root=arguments.v4_root.resolve(),
            corpus_root=arguments.corpus.resolve(),
            runner=arguments.runner.resolve(),
        )
        output.mkdir(parents=True, mode=0o700)
        output.chmod(0o700)
        run_manifest: dict[str, object] = {
            "contract_id": RECOVERY_CONTRACT_ID,
            "schema_version": 1,
            "source_commit": source_commit,
            "run_seed": 20260803,
            "wall_clock": {
                "started_at": started.isoformat(),
                "deadline": (started + timedelta(seconds=MAXIMUM_SECONDS)).isoformat(),
                "maximum_seconds": MAXIMUM_SECONDS,
            },
            "inputs": {
                "v4_report_sha256": EXPECTED_V4_REPORT_SHA256,
                "v4_run_manifest_sha256": EXPECTED_V4_RUN_MANIFEST_SHA256,
                "warm_start_manifest_sha256": EXPECTED_WARM_START_MANIFEST_SHA256,
                "warm_start_checkpoint_sha256": EXPECTED_WARM_START_CHECKPOINT_SHA256,
                "g0_bundle_sha256": EXPECTED_G0_BUNDLE_SHA256,
                "g1_self_play_manifest_sha256": EXPECTED_G1_SELF_PLAY_SHA256,
                "demonstration_corpus_sha256": EXPECTED_CORPUS_SHA256,
                "split_manifest_sha256": EXPECTED_SPLIT_SHA256,
                "evaluation_runner_sha256": inputs["runner_sha256"],
            },
            "profiles": [asdict(profile) for profile in PROFILES],
            "orchestration": {
                "training_process": "one-fresh-child-per-profile",
                "evaluation_process": "low-water-parent-spawns-runner",
                "resource_accounting": "runner-ru_maxrss-without-training-history",
                "workers": 3,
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
                "self_play_generated": False,
                "replay_heldout_read": False,
                "rapid_v3_evaluation_payloads_read": False,
                "rapid_v4_evaluation_payloads_read": False,
                "selection_read": False,
                "validation_read": False,
                "test_v1_read": False,
            },
        }
        run_manifest["manifest_sha256"] = semantic_sha256(run_manifest)
        manifest_sha256 = str(run_manifest["manifest_sha256"])
        write_json_once(output / "run-manifest.json", run_manifest)

        bundles: dict[str, Path] = {}
        training_evidence: dict[str, object] = {}
        for profile in PROFILES:
            subprocess.run(
                [
                    sys.executable,
                    str(Path(__file__).resolve()),
                    "--runner",
                    str(arguments.runner.resolve()),
                    "--parent-root",
                    str(arguments.parent_root.resolve()),
                    "--v4-root",
                    str(arguments.v4_root.resolve()),
                    "--corpus",
                    str(arguments.corpus.resolve()),
                    "--output",
                    str(output),
                    "--workers",
                    str(arguments.workers),
                    "--training-worker-profile",
                    profile.profile_id,
                ],
                cwd=ROOT,
                check=True,
            )
            profile_root = output / "profiles" / profile.profile_id
            bundle_path = profile_root / "bundle"
            bundles[profile.profile_id] = bundle_path
            profile_report = _sealed(
                profile_root / "training-report.json", "report_sha256"
            )
            bundle_manifest = load_bundle(bundle_path)
            if (
                profile_report.get("contract_id") != RECOVERY_CONTRACT_ID
                or profile_report.get("profile") != asdict(profile)
                or profile_report.get("bundle_sha256")
                != bundle_manifest["bundle_sha256"]
                or profile_report.get("value_state_before_sha256")
                != profile_report.get("value_state_after_sha256")
            ):
                raise RecoveryError("training worker report differs")
            training_evidence[profile.profile_id] = {
                "report_sha256": profile_report["report_sha256"],
                "bundle_sha256": bundle_manifest["bundle_sha256"],
                "value_state_sha256": profile_report["value_state_after_sha256"],
                "training_process_peak_rss_kb": profile_report["runtime"][
                    "snapshot"
                ]["process_peak_rss_kb"],
            }

        screen_root = output / "screen"
        screen_root.mkdir(mode=0o700)
        screen_armed: dict[str, object] = {
            "contract_id": "rapid-v5-outcome-kl-screen-read-once-v1",
            "schema_version": 1,
            "run_manifest_sha256": manifest_sha256,
            "evaluation_set": SCREEN_EVALUATION_SET,
            "root_start": SCREEN_ROOT_START,
            "root_count": SCREEN_ROOT_COUNT,
            "profile_order": [profile.profile_id for profile in PROFILES],
            "armed_at": _iso_now(),
        }
        screen_armed["armed_sha256"] = semantic_sha256(screen_armed)
        write_json_once(screen_root / "armed.json", screen_armed)
        screen_reports: dict[str, dict[str, object]] = {}
        for profile in PROFILES:
            profile_id = profile.profile_id
            screen_reports[profile_id] = _evaluate(
                runner=arguments.runner.resolve(),
                candidate=bundles[profile_id],
                opponent=arguments.parent_root.resolve() / "warm-start/bundle",
                evaluation_set=SCREEN_EVALUATION_SET,
                root_start=SCREEN_ROOT_START,
                root_count=SCREEN_ROOT_COUNT,
                output=output / "evaluations/screen" / profile_id / "report.json",
                scratch=output / "evaluations/screen" / profile_id / "scratch",
                workers=arguments.workers,
                started=started,
            )
        selected = select_screen_profile(screen_reports)
        screen: dict[str, object] = {
            "contract_id": "rapid-v5-outcome-kl-screen-v1",
            "schema_version": 1,
            "armed_sha256": screen_armed["armed_sha256"],
            "selected_profile": selected,
            "reports": {
                profile_id: report["report_sha256"]
                for profile_id, report in screen_reports.items()
            },
        }
        screen["screen_sha256"] = semantic_sha256(screen)
        write_json_once(output / "screen.json", screen)
        if selected is None:
            report = _terminal(
                output,
                started=started,
                manifest_sha256=manifest_sha256,
                verdict="NO-GO",
                reason="no outcome/KL profile passed the pre-registered screen",
                evidence={
                    "training": training_evidence,
                    "screen_armed_sha256": screen_armed["armed_sha256"],
                    "screen_sha256": screen["screen_sha256"],
                    "confirmation_armed": False,
                },
            )
            print(json.dumps(report, indent=2, sort_keys=True))
            return 0

        confirmation_root = output / "confirmation"
        confirmation_root.mkdir(mode=0o700)
        confirmation_armed: dict[str, object] = {
            "contract_id": "rapid-v5-outcome-kl-confirmation-read-once-v1",
            "schema_version": 1,
            "run_manifest_sha256": manifest_sha256,
            "selected_profile": selected,
            "screen_sha256": screen["screen_sha256"],
            "evaluation_set": CONFIRMATION_EVALUATION_SET,
            "root_start": CONFIRMATION_ROOT_START,
            "root_count": CONFIRMATION_ROOT_COUNT,
            "order": [
                "selected-vs-g0",
                "g0-vs-one-step",
                "selected-vs-one-step",
            ],
            "armed_at": _iso_now(),
        }
        confirmation_armed["armed_sha256"] = semantic_sha256(confirmation_armed)
        write_json_once(confirmation_root / "armed.json", confirmation_armed)
        direct = _evaluate(
            runner=arguments.runner.resolve(),
            candidate=bundles[selected],
            opponent=arguments.parent_root.resolve() / "warm-start/bundle",
            evaluation_set=CONFIRMATION_EVALUATION_SET,
            root_start=CONFIRMATION_ROOT_START,
            root_count=CONFIRMATION_ROOT_COUNT,
            output=output / "evaluations/confirmation/selected-vs-g0/report.json",
            scratch=output / "evaluations/confirmation/selected-vs-g0/scratch",
            workers=arguments.workers,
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
            workers=arguments.workers,
            started=started,
        )
        selected_one_step = _evaluate(
            runner=arguments.runner.resolve(),
            candidate=bundles[selected],
            opponent="one_step:v1",
            evaluation_set=CONFIRMATION_EVALUATION_SET,
            root_start=CONFIRMATION_ROOT_START,
            root_count=CONFIRMATION_ROOT_COUNT,
            output=output
            / "evaluations/confirmation/selected-vs-one-step/report.json",
            scratch=output
            / "evaluations/confirmation/selected-vs-one-step/scratch",
            workers=arguments.workers,
            started=started,
        )
        verdict = final_verdict(
            direct=direct,
            g0_vs_one_step=g0_one_step,
            selected_vs_one_step=selected_one_step,
        )
        report = _terminal(
            output,
            started=started,
            manifest_sha256=manifest_sha256,
            verdict=verdict.verdict,
            reason=verdict.reason,
            evidence={
                "training": training_evidence,
                "screen_armed_sha256": screen_armed["armed_sha256"],
                "screen_sha256": screen["screen_sha256"],
                "selected_profile": selected,
                "confirmation_armed_sha256": confirmation_armed["armed_sha256"],
                "confirmation_reports": {
                    "selected_vs_g0": direct["report_sha256"],
                    "g0_vs_one_step": g0_one_step["report_sha256"],
                    "selected_vs_one_step": selected_one_step["report_sha256"],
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
        DemonstrationCorpusError,
        EvaluationError,
        LearnerError,
        OSError,
        RapidError,
        RecoveryError,
        RuntimeError,
        SelfPlayError,
        subprocess.CalledProcessError,
        ValueError,
        WarmStartError,
    ) as error:
        if arguments.training_worker_profile is not None:
            print(f"learner recovery training worker failed: {error}", file=sys.stderr)
            return 1
        if output.exists() and not (output / "rapid-v5-report.json").exists():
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
            print(f"learner recovery failed: {error}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
