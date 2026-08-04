#!/usr/bin/env python3
from __future__ import annotations

import argparse
import hashlib
import json
import os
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

from tools.ai.neural_search.ablation import (  # noqa: E402
    ABLATION_CONTRACT_ID,
    ABLATION_REPORT_CONTRACT_ID,
    CONFIRMATION_EVALUATION_SET,
    CONFIRMATION_ROOT_COUNT,
    CONFIRMATION_ROOT_START,
    EXPECTED_CORPUS_SHA256,
    EXPECTED_G0_BUNDLE_SHA256,
    EXPECTED_G1_BUNDLE_SHA256,
    EXPECTED_G1_SELF_PLAY_SHA256,
    EXPECTED_PARENT_REPORT_SHA256,
    EXPECTED_PARENT_RUN_MANIFEST_SHA256,
    EXPECTED_SPLIT_SHA256,
    EXPECTED_V1_INVALID_REPORT_SHA256,
    EXPECTED_WARM_START_MANIFEST_SHA256,
    MAXIMUM_SECONDS,
    PROFILES,
    SCREEN_EVALUATION_SET,
    SCREEN_ROOT_COUNT,
    SCREEN_ROOT_START,
    AblationError,
    create_training_mix,
    final_verdict,
    publish_ablation_bundle,
    select_screen_profile,
    train_profile,
)
from tools.ai.neural_search.bundle import BundleError, load_bundle  # noqa: E402
from tools.ai.neural_search.demonstrations import (  # noqa: E402
    DemonstrationCorpusError,
    MappedDemonstrationCorpus,
)
from tools.ai.neural_search.generation import learner_from_warm_start  # noqa: E402
from tools.ai.neural_search.learner import (  # noqa: E402
    LearnerError,
    load_learner_checkpoint,
    save_learner_checkpoint,
)
from tools.ai.neural_search.rapid import (  # noqa: E402
    RapidError,
    seal_evaluation_report,
    validate_strength_report,
    write_json_once,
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
    semantic_state_sha256,
)
from tools.ai.ppo.evaluation import EvaluationError, run_validation  # noqa: E402


PARENT_ROOT = (
    ROOT
    / "artifacts/ai-training/rapid-da-is-exit-v2/seed-20260803-v3"
)
DEFAULT_OUTPUT = (
    ROOT
    / "artifacts/ai-training/rapid-v3-learner-ablation/seed-20260803-v2"
)
FAILED_V1_ROOT = (
    ROOT
    / "artifacts/ai-training/rapid-v3-learner-ablation/seed-20260803-v1"
)
DEFAULT_CORPUS = (
    ROOT
    / "artifacts/ai-training/rapid-da-is-exit-v1/demonstration-train-index-v1"
)


def parser() -> argparse.ArgumentParser:
    result = argparse.ArgumentParser()
    result.add_argument("--runner", type=Path, required=True)
    result.add_argument("--parent-root", type=Path, default=PARENT_ROOT)
    result.add_argument("--corpus", type=Path, default=DEFAULT_CORPUS)
    result.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    result.add_argument("--workers", type=int, default=3)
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
        raise AblationError(f"learner ablation input is missing: {path}")
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as error:
        raise AblationError(f"learner ablation input is invalid JSON: {path}") from error


def _sealed(path: Path, field: str) -> dict[str, object]:
    value = _json(path)
    claimed = value.get(field)
    identity = {key: item for key, item in value.items() if key != field}
    if claimed != semantic_sha256(identity):
        raise AblationError(f"learner ablation input {field} differs: {path}")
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
        "contract_id": ABLATION_REPORT_CONTRACT_ID,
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
    write_json_once(output / "rapid-v3-report.json", report)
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
        raise AblationError("learner ablation exceeded the 65-minute deadline")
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
    if (datetime.now(timezone.utc) - started).total_seconds() > MAXIMUM_SECONDS:
        raise AblationError("learner ablation exceeded the 65-minute deadline")
    output.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
    write_json_once(output, report)
    return report


def _validate_inputs(
    *, parent_root: Path, corpus_root: Path, runner: Path
) -> dict[str, object]:
    failed_v1 = _sealed(FAILED_V1_ROOT / "rapid-v3-report.json", "report_sha256")
    if (
        failed_v1["report_sha256"] != EXPECTED_V1_INVALID_REPORT_SHA256
        or failed_v1.get("verdict") != "INVALID"
        or failed_v1.get("reason") != "strength report exceeded the 4 GiB RSS limit"
    ):
        raise AblationError("Rapid v3 v1 failure report differs from the frozen input")
    parent_report = _sealed(parent_root / "rapid-report.json", "report_sha256")
    if (
        parent_report["report_sha256"] != EXPECTED_PARENT_REPORT_SHA256
        or parent_report.get("verdict") != "NO-GO"
    ):
        raise AblationError("parent Rapid v2 report is not the frozen valid NO-GO")
    parent_manifest = _sealed(parent_root / "run-manifest.json", "manifest_sha256")
    if (
        parent_manifest["manifest_sha256"]
        != EXPECTED_PARENT_RUN_MANIFEST_SHA256
        or parent_manifest.get("schedule", {})
        .get("test_v1", {})
        .get("read_during_rapid")
    ):
        raise AblationError("parent Rapid v2 manifest differs or read Test")
    warm_start_manifest = _sealed(
        parent_root / "warm-start/run-manifest.json", "manifest_sha256"
    )
    if (
        warm_start_manifest["manifest_sha256"]
        != EXPECTED_WARM_START_MANIFEST_SHA256
        or warm_start_manifest.get("rapid_run_manifest_sha256")
        != EXPECTED_PARENT_RUN_MANIFEST_SHA256
        or warm_start_manifest.get("corpus_manifest_sha256")
        != EXPECTED_CORPUS_SHA256
    ):
        raise AblationError("parent warm-start manifest differs from the frozen input")
    g0 = load_bundle(parent_root / "warm-start/bundle")
    g1 = load_bundle(parent_root / "generations/generation-000001/bundle")
    if (
        g0["bundle_sha256"] != EXPECTED_G0_BUNDLE_SHA256
        or g1["bundle_sha256"] != EXPECTED_G1_BUNDLE_SHA256
    ):
        raise AblationError("parent g0/g1 bundle differs from the frozen input")
    self_play_root = parent_root / "generations/generation-000001/self-play"
    self_play_generation = MappedSelfPlayGeneration(
        self_play_root, verify_hashes=True
    )
    if self_play_generation.manifest["manifest_sha256"] != EXPECTED_G1_SELF_PLAY_SHA256:
        raise AblationError("generation-1 self-play manifest differs")
    corpus = MappedDemonstrationCorpus(corpus_root, verify_hashes=True)
    if (
        corpus.manifest["manifest_sha256"] != EXPECTED_CORPUS_SHA256
        or corpus.manifest["source"]["split_manifest_sha256"]
        != EXPECTED_SPLIT_SHA256
    ):
        raise AblationError("demonstration corpus or split differs")
    if not runner.is_file() or runner.is_symlink():
        raise AblationError("evaluation runner is missing or symlinked")
    return {
        "failed_v1": failed_v1,
        "parent_report": parent_report,
        "parent_manifest": parent_manifest,
        "warm_start_manifest": warm_start_manifest,
        "g0": g0,
        "g1": g1,
        "self_play_root": self_play_root,
        "corpus": corpus,
        "runner_sha256": _file_sha256(runner),
    }


def _run_training_worker(arguments: argparse.Namespace) -> int:
    if _git("status", "--porcelain"):
        raise AblationError("formal learner ablation requires a clean worktree")
    output = arguments.output.resolve()
    run_manifest = _sealed(output / "run-manifest.json", "manifest_sha256")
    if (
        run_manifest.get("contract_id") != ABLATION_CONTRACT_ID
        or run_manifest.get("source_commit") != _git("rev-parse", "HEAD")
    ):
        raise AblationError("training worker run manifest differs")
    inputs = _validate_inputs(
        parent_root=arguments.parent_root.resolve(),
        corpus_root=arguments.corpus.resolve(),
        runner=arguments.runner.resolve(),
    )
    profile = next(
        item
        for item in PROFILES
        if item.profile_id == arguments.training_worker_profile
    )
    profile_root = output / "profiles" / profile.profile_id
    if profile_root.exists():
        raise AblationError("learner ablation profile output already exists")
    profile_root.mkdir(parents=True, mode=0o700)

    model, _, warm_progress = load_warm_start_checkpoint(
        arguments.parent_root.resolve() / "warm-start/checkpoint-000256",
        device=torch.device("cuda"),
        run_manifest_sha256=EXPECTED_WARM_START_MANIFEST_SHA256,
    )
    if not isinstance(warm_progress, WarmStartProgress) or warm_progress.step != 256:
        raise AblationError("warm-start checkpoint is incomplete")
    optimizer = learner_from_warm_start(model)
    trained = train_profile(
        profile=profile,
        model=model,
        optimizer=optimizer,
        corpus=inputs["corpus"],
        self_play=MappedSelfPlayWindow(
            [inputs["self_play_root"]], verify_hashes=True
        ),
        device=torch.device("cuda"),
    )
    mix = create_training_mix(
        profile=profile,
        parent_run_manifest_sha256=EXPECTED_PARENT_RUN_MANIFEST_SHA256,
        demonstration_corpus_sha256=EXPECTED_CORPUS_SHA256,
        split_manifest_sha256=EXPECTED_SPLIT_SHA256,
        self_play_manifest_sha256=EXPECTED_G1_SELF_PLAY_SHA256,
    )
    if profile.profile_id == "current":
        reference_checkpoint = (
            arguments.parent_root.resolve()
            / "generations/generation-000001/learner/checkpoints"
            / "generation-000001-update-064"
        )
        reference_checkpoint_manifest = _json(
            reference_checkpoint / "manifest.json"
        )
        reference_model, reference_optimizer, reference_progress = (
            load_learner_checkpoint(
                reference_checkpoint,
                device=torch.device("cuda"),
                expected_training_mix_sha256=reference_checkpoint_manifest[
                    "training_mix_sha256"
                ],
            )
        )
        if (
            trained["model_state_sha256"]
            != semantic_state_sha256(reference_model.state_dict())
            or trained["optimizer_state_sha256"]
            != semantic_state_sha256(reference_optimizer.state_dict())
            or trained["progress"] != reference_progress
        ):
            raise AblationError(
                "current profile did not exactly reproduce the v2 g1 state"
            )
        bundle_manifest = inputs["g1"]
        checkpoint_sha256 = reference_checkpoint_manifest["checkpoint_sha256"]
    else:
        checkpoints = profile_root / "checkpoints"
        checkpoints.mkdir(mode=0o700)
        checkpoint = save_learner_checkpoint(
            checkpoints,
            model=trained["model"],
            optimizer=trained["optimizer"],
            progress=trained["progress"],
            training_mix_sha256=mix["manifest_sha256"],
        )
        checkpoint_manifest = _json(checkpoint / "manifest.json")
        checkpoint_sha256 = checkpoint_manifest["checkpoint_sha256"]
        bundle_manifest = publish_ablation_bundle(
            output=profile_root / "bundle",
            model=trained["model"],
            checkpoint_sha256=checkpoint_sha256,
            training_mix_sha256=mix["manifest_sha256"],
        )
    profile_report: dict[str, object] = {
        "contract_id": ABLATION_CONTRACT_ID,
        "schema_version": 1,
        "profile": asdict(profile),
        "training_mix": mix,
        "model_state_sha256": trained["model_state_sha256"],
        "optimizer_state_sha256": trained["optimizer_state_sha256"],
        "checkpoint_sha256": checkpoint_sha256,
        "bundle_sha256": bundle_manifest["bundle_sha256"],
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


def main(argv: list[str] | None = None) -> int:
    arguments = parser().parse_args(argv)
    started = datetime.now(timezone.utc)
    output = arguments.output.resolve()
    manifest_sha256: str | None = None
    try:
        if arguments.workers != 3:
            raise AblationError("formal learner ablation requires exactly 3 workers")
        if arguments.training_worker_profile is not None:
            return _run_training_worker(arguments)
        if output.exists():
            print("learner ablation output root already exists", file=sys.stderr)
            return 1
        if _git("status", "--porcelain"):
            raise AblationError("formal learner ablation requires a clean worktree")
        source_commit = _git("rev-parse", "HEAD")
        inputs = _validate_inputs(
            parent_root=arguments.parent_root.resolve(),
            corpus_root=arguments.corpus.resolve(),
            runner=arguments.runner.resolve(),
        )
        output.mkdir(parents=True, mode=0o700)
        output.chmod(0o700)
        run_manifest: dict[str, object] = {
            "contract_id": ABLATION_CONTRACT_ID,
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
                "parent_report_sha256": EXPECTED_PARENT_REPORT_SHA256,
                "parent_run_manifest_sha256": EXPECTED_PARENT_RUN_MANIFEST_SHA256,
                "warm_start_manifest_sha256": EXPECTED_WARM_START_MANIFEST_SHA256,
                "g0_bundle_sha256": EXPECTED_G0_BUNDLE_SHA256,
                "g1_bundle_sha256": EXPECTED_G1_BUNDLE_SHA256,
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
                "replay_heldout_read": False,
                "rapid_v2_evaluation_payloads_read": False,
                "learner_ablation_v1_terminal_report_read": True,
                "learner_ablation_v1_evaluation_payloads_read": False,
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
            if profile.profile_id == "current":
                bundle_path = (
                    arguments.parent_root.resolve()
                    / "generations/generation-000001/bundle"
                )
            else:
                bundle_path = profile_root / "bundle"
            bundles[profile.profile_id] = bundle_path
            profile_report = _sealed(
                profile_root / "training-report.json", "report_sha256"
            )
            bundle_manifest = load_bundle(bundle_path)
            if (
                profile_report.get("contract_id") != ABLATION_CONTRACT_ID
                or profile_report.get("profile") != asdict(profile)
                or profile_report.get("bundle_sha256")
                != bundle_manifest["bundle_sha256"]
            ):
                raise AblationError("training worker report differs")
            if (
                profile.profile_id == "current"
                and bundle_manifest["bundle_sha256"] != EXPECTED_G1_BUNDLE_SHA256
            ):
                raise AblationError("current profile bundle differs from v2 g1")
            training_evidence[profile.profile_id] = {
                "report_sha256": profile_report["report_sha256"],
                "bundle_sha256": bundle_manifest["bundle_sha256"],
                "training_process_peak_rss_kb": profile_report["runtime"][
                    "snapshot"
                ]["process_peak_rss_kb"],
            }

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
            "contract_id": "rapid-v3-learner-ablation-screen-v2",
            "schema_version": 1,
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
                reason="no ablation profile passed the pre-registered screen",
                evidence={
                    "training": training_evidence,
                    "screen_sha256": screen["screen_sha256"],
                    "confirmation_armed": False,
                },
            )
            print(json.dumps(report, indent=2, sort_keys=True))
            return 0

        armed: dict[str, object] = {
            "contract_id": "rapid-v3-learner-ablation-confirmation-read-once-v2",
            "schema_version": 1,
            "selected_profile": selected,
            "screen_sha256": screen["screen_sha256"],
            "evaluation_set": CONFIRMATION_EVALUATION_SET,
            "root_start": CONFIRMATION_ROOT_START,
            "root_count": CONFIRMATION_ROOT_COUNT,
            "armed_at": _iso_now(),
        }
        armed["armed_sha256"] = semantic_sha256(armed)
        confirmation_root = output / "confirmation"
        confirmation_root.mkdir(mode=0o700)
        write_json_once(confirmation_root / "armed.json", armed)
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
            output=(
                output / "evaluations/confirmation/selected-vs-one-step/report.json"
            ),
            scratch=(
                output / "evaluations/confirmation/selected-vs-one-step/scratch"
            ),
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
                "screen_sha256": screen["screen_sha256"],
                "selected_profile": selected,
                "confirmation_armed_sha256": armed["armed_sha256"],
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
        AblationError,
        BundleError,
        DemonstrationCorpusError,
        EvaluationError,
        LearnerError,
        OSError,
        RapidError,
        RuntimeError,
        SelfPlayError,
        subprocess.CalledProcessError,
        ValueError,
        WarmStartError,
    ) as error:
        if arguments.training_worker_profile is not None:
            print(f"learner ablation training worker failed: {error}", file=sys.stderr)
            return 1
        if output.exists() and not (output / "rapid-v3-report.json").exists():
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
            print(f"learner ablation failed: {error}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
