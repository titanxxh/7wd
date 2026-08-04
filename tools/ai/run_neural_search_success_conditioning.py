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
from tools.ai.neural_search.demonstrations import (  # noqa: E402
    DemonstrationCorpusError,
    MappedDemonstrationCorpus,
)
from tools.ai.neural_search.multigeneration import (  # noqa: E402
    EXPECTED_SELF_PLAY_ROWS,
    EXPECTED_SELF_PLAY_SHA256,
    GENERATIONS,
)
from tools.ai.neural_search.multigeneration_replication import (  # noqa: E402
    REPLICATION_REPORT_CONTRACT_ID,
)
from tools.ai.neural_search.rapid import RapidError, write_json_once  # noqa: E402
from tools.ai.neural_search.recovery import (  # noqa: E402
    EXPECTED_CORPUS_SHA256,
    EXPECTED_FROZEN_VALUE_STATE_SHA256,
    EXPECTED_G0_BUNDLE_SHA256,
    EXPECTED_SPLIT_SHA256,
    EXPECTED_WARM_START_CHECKPOINT_SHA256,
    EXPECTED_WARM_START_MANIFEST_SHA256,
    RecoveryError,
    final_verdict,
    publish_recovery_bundle,
)
from tools.ai.neural_search.selfplay import (  # noqa: E402
    MappedSelfPlayGeneration,
    MappedSelfPlayWindow,
    SelfPlayError,
)
from tools.ai.neural_search.split import RUN_SEED, semantic_sha256  # noqa: E402
from tools.ai.neural_search.success_conditioning import (  # noqa: E402
    CONFIRMATION_EVALUATION_SET,
    CONFIRMATION_ROOT_COUNT,
    CONFIRMATION_ROOT_START,
    EXPECTED_V7_REPORT_SHA256,
    EXPECTED_V7_RUN_MANIFEST_SHA256,
    FOLD_MAX_ABSOLUTE_ERROR,
    MAXIMUM_SECONDS,
    SCREEN_EVALUATION_SET,
    SCREEN_ROOT_COUNT,
    SCREEN_ROOT_START,
    SUCCESS_CONDITIONING_CONTRACT_ID,
    SUCCESS_CONDITIONING_PROFILE_ID,
    SUCCESS_CONDITIONING_REPORT_CONTRACT_ID,
    SuccessConditioningError,
    create_success_conditioning_mix,
    screen_passes,
    train_success_conditioning,
)
from tools.ai.neural_search.warmstart import (  # noqa: E402
    WarmStartError,
    WarmStartProgress,
    load_checkpoint as load_warm_start_checkpoint,
)
from tools.ai.ppo.evaluation import EvaluationError  # noqa: E402
from tools.ai.run_neural_search_multigeneration import (  # noqa: E402
    _evaluate,
    _file_sha256,
    _git,
    _sealed,
)


PARENT_ROOT = ROOT / "artifacts/ai-training/rapid-da-is-exit-v2/seed-20260803-v3"
V7_ROOT = ROOT / "artifacts/ai-training/rapid-v7-multigeneration-replication/seed-20260803-v1"
DEFAULT_CORPUS = ROOT / "artifacts/ai-training/rapid-da-is-exit-v1/demonstration-train-index-v1"
DEFAULT_OUTPUT = ROOT / "artifacts/ai-training/rapid-v8-success-conditioning/seed-20260803-v1"


def parser() -> argparse.ArgumentParser:
    result = argparse.ArgumentParser()
    result.add_argument("--runner", type=Path, required=True)
    result.add_argument("--parent-root", type=Path, default=PARENT_ROOT)
    result.add_argument("--v7-root", type=Path, default=V7_ROOT)
    result.add_argument("--corpus", type=Path, default=DEFAULT_CORPUS)
    result.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    result.add_argument("--workers", type=int, default=2)
    result.add_argument("--training-worker", action="store_true")
    return result


def _generation_root(parent_root: Path, generation: int) -> Path:
    return (
        parent_root
        / "generations"
        / f"generation-{generation:06d}"
        / "self-play"
    )


def _validate_inputs(
    *,
    parent_root: Path,
    v7_root: Path,
    corpus_root: Path,
    runner: Path,
) -> dict[str, object]:
    v7_report = _sealed(v7_root / "rapid-v7-report.json", "report_sha256")
    if (
        v7_report.get("contract_id") != REPLICATION_REPORT_CONTRACT_ID
        or v7_report.get("report_sha256") != EXPECTED_V7_REPORT_SHA256
        or v7_report.get("verdict") != "NO-GO"
        or v7_report.get("evidence", {}).get("gates")
        != {"direct": False, "one_step": True}
    ):
        raise SuccessConditioningError(
            "Rapid v7 is not the frozen valid NO-GO"
        )
    v7_manifest = _sealed(v7_root / "run-manifest.json", "manifest_sha256")
    if (
        v7_manifest.get("manifest_sha256") != EXPECTED_V7_RUN_MANIFEST_SHA256
        or v7_manifest.get("isolation", {}).get("test_v1_read")
    ):
        raise SuccessConditioningError("Rapid v7 manifest differs or read Test")

    warm_manifest = _sealed(
        parent_root / "warm-start/run-manifest.json", "manifest_sha256"
    )
    if (
        warm_manifest.get("manifest_sha256")
        != EXPECTED_WARM_START_MANIFEST_SHA256
        or warm_manifest.get("corpus_manifest_sha256") != EXPECTED_CORPUS_SHA256
    ):
        raise SuccessConditioningError("warm-start manifest differs")
    checkpoint = _sealed(
        parent_root / "warm-start/checkpoint-000256/manifest.json",
        "checkpoint_sha256",
    )
    if (
        checkpoint.get("checkpoint_sha256")
        != EXPECTED_WARM_START_CHECKPOINT_SHA256
        or checkpoint.get("run_manifest_sha256")
        != EXPECTED_WARM_START_MANIFEST_SHA256
    ):
        raise SuccessConditioningError("warm-start checkpoint differs")
    g0 = load_bundle(parent_root / "warm-start/bundle")
    if g0.get("bundle_sha256") != EXPECTED_G0_BUNDLE_SHA256:
        raise SuccessConditioningError("g0 bundle differs")

    generation_roots = {
        generation: _generation_root(parent_root, generation)
        for generation in GENERATIONS
    }
    for generation, generation_root in generation_roots.items():
        mapped = MappedSelfPlayGeneration(generation_root, verify_hashes=True)
        if (
            mapped.manifest.get("collection_generation") != generation
            or mapped.manifest.get("manifest_sha256")
            != EXPECTED_SELF_PLAY_SHA256[generation]
            or mapped.manifest.get("training_shard", {}).get("rows")
            != EXPECTED_SELF_PLAY_ROWS[generation]
            or mapped.manifest.get("admission", {}).get("games") != 256
        ):
            raise SuccessConditioningError(
                f"generation-{generation} self-play shard differs"
            )
    corpus = MappedDemonstrationCorpus(corpus_root, verify_hashes=True)
    if (
        corpus.manifest.get("manifest_sha256") != EXPECTED_CORPUS_SHA256
        or corpus.manifest.get("source", {}).get("split_manifest_sha256")
        != EXPECTED_SPLIT_SHA256
    ):
        raise SuccessConditioningError("demonstration corpus or split differs")
    if not runner.is_file() or runner.is_symlink():
        raise SuccessConditioningError("evaluation runner is missing or symlinked")
    return {
        "v7_report": v7_report,
        "v7_manifest": v7_manifest,
        "warm_manifest": warm_manifest,
        "checkpoint": checkpoint,
        "g0": g0,
        "generation_roots": generation_roots,
        "corpus": corpus,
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
        "contract_id": SUCCESS_CONDITIONING_REPORT_CONTRACT_ID,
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
    write_json_once(output / "rapid-v8-report.json", report)
    return report


def _run_training_worker(arguments: argparse.Namespace) -> int:
    if _git("status", "--porcelain"):
        raise SuccessConditioningError(
            "formal success conditioning requires a clean worktree"
        )
    output = arguments.output.resolve()
    run_manifest = _sealed(output / "run-manifest.json", "manifest_sha256")
    if (
        run_manifest.get("contract_id") != SUCCESS_CONDITIONING_CONTRACT_ID
        or run_manifest.get("source_commit") != _git("rev-parse", "HEAD")
    ):
        raise SuccessConditioningError("success conditioning worker manifest differs")
    inputs = _validate_inputs(
        parent_root=arguments.parent_root.resolve(),
        v7_root=arguments.v7_root.resolve(),
        corpus_root=arguments.corpus.resolve(),
        runner=arguments.runner.resolve(),
    )
    training_root = output / "training"
    if training_root.exists():
        raise SuccessConditioningError("success conditioning output already exists")
    training_root.mkdir(parents=True, mode=0o700)
    device = torch.device("cuda")
    model, _, warm_progress = load_warm_start_checkpoint(
        arguments.parent_root.resolve() / "warm-start/checkpoint-000256",
        device=device,
        run_manifest_sha256=EXPECTED_WARM_START_MANIFEST_SHA256,
    )
    if not isinstance(warm_progress, WarmStartProgress) or warm_progress.step != 256:
        raise SuccessConditioningError("warm-start checkpoint is incomplete")
    reference_model = torch.jit.load(
        str(arguments.parent_root.resolve() / "warm-start/bundle/policy.ts"),
        map_location=device,
    )
    self_play = MappedSelfPlayWindow(
        [inputs["generation_roots"][generation] for generation in GENERATIONS],
        verify_hashes=True,
    )
    trained = train_success_conditioning(
        model=model,
        reference_model=reference_model,
        corpus=inputs["corpus"],
        self_play=self_play,
        device=device,
    )
    mix = create_success_conditioning_mix(
        v7_run_manifest_sha256=EXPECTED_V7_RUN_MANIFEST_SHA256,
        warm_start_checkpoint_sha256=EXPECTED_WARM_START_CHECKPOINT_SHA256,
        demonstration_corpus_sha256=EXPECTED_CORPUS_SHA256,
        split_manifest_sha256=EXPECTED_SPLIT_SHA256,
        self_play_manifest_sha256=EXPECTED_SELF_PLAY_SHA256.copy(),
    )
    write_json_once(training_root / "training-mix.json", mix)
    write_json_once(
        training_root / "logical-checkpoint.json", trained["checkpoint_identity"]
    )
    bundle = publish_recovery_bundle(
        output=training_root / "bundle",
        model=trained["model"],
        checkpoint_sha256=trained["checkpoint_identity"]["checkpoint_sha256"],
        training_mix_sha256=mix["manifest_sha256"],
    )
    training_report: dict[str, object] = {
        "contract_id": SUCCESS_CONDITIONING_CONTRACT_ID,
        "schema_version": 1,
        "profile_id": SUCCESS_CONDITIONING_PROFILE_ID,
        "training_mix": mix,
        "model_state_sha256": trained["model_state_sha256"],
        "success_embedding_sha256": trained["success_embedding_sha256"],
        "success_embedding_norm": trained["success_embedding_norm"],
        "fold_max_absolute_error": trained["fold_max_absolute_error"],
        "value_state_before_sha256": trained["value_state_before_sha256"],
        "value_state_after_training_sha256": trained[
            "value_state_after_training_sha256"
        ],
        "value_state_after_fold_sha256": trained[
            "value_state_after_fold_sha256"
        ],
        "checkpoint_identity": trained["checkpoint_identity"],
        "bundle_sha256": bundle["bundle_sha256"],
        "progress": trained["progress"],
        "metrics": trained["metrics"],
        "runtime": trained["runtime"],
    }
    training_report["report_sha256"] = semantic_sha256(training_report)
    write_json_once(training_root / "training-report.json", training_report)
    print(
        json.dumps(
            {
                "profile": SUCCESS_CONDITIONING_PROFILE_ID,
                "training_report_sha256": training_report["report_sha256"],
                "bundle_sha256": bundle["bundle_sha256"],
                "elapsed_seconds": trained["runtime"]["elapsed_seconds"],
                "fold_max_absolute_error": trained["fold_max_absolute_error"],
            },
            sort_keys=True,
        ),
        flush=True,
    )
    return 0


def _run(arguments: argparse.Namespace) -> int:
    started = datetime.now(timezone.utc)
    output = arguments.output.resolve()
    manifest_sha256: str | None = None
    try:
        if arguments.workers != 2:
            raise SuccessConditioningError(
                "formal success conditioning requires exactly 2 workers"
            )
        if arguments.training_worker:
            return _run_training_worker(arguments)
        if output.exists():
            print("success conditioning output root already exists", file=sys.stderr)
            return 1
        if _git("status", "--porcelain"):
            raise SuccessConditioningError(
                "formal success conditioning requires a clean worktree"
            )
        inputs = _validate_inputs(
            parent_root=arguments.parent_root.resolve(),
            v7_root=arguments.v7_root.resolve(),
            corpus_root=arguments.corpus.resolve(),
            runner=arguments.runner.resolve(),
        )
        output.mkdir(parents=True, mode=0o700)
        output.chmod(0o700)
        run_manifest: dict[str, object] = {
            "contract_id": SUCCESS_CONDITIONING_CONTRACT_ID,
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
                "v7_report_sha256": EXPECTED_V7_REPORT_SHA256,
                "v7_run_manifest_sha256": EXPECTED_V7_RUN_MANIFEST_SHA256,
                "warm_start_manifest_sha256": EXPECTED_WARM_START_MANIFEST_SHA256,
                "warm_start_checkpoint_sha256": EXPECTED_WARM_START_CHECKPOINT_SHA256,
                "g0_bundle_sha256": EXPECTED_G0_BUNDLE_SHA256,
                "demonstration_corpus_sha256": EXPECTED_CORPUS_SHA256,
                "split_manifest_sha256": EXPECTED_SPLIT_SHA256,
                "self_play_manifest_sha256": {
                    str(generation): EXPECTED_SELF_PLAY_SHA256[generation]
                    for generation in GENERATIONS
                },
                "evaluation_runner_sha256": inputs["runner_sha256"],
            },
            "candidate": SUCCESS_CONDITIONING_PROFILE_ID,
            "orchestration": {
                "training_process": "one-fresh-child",
                "evaluation_process": "detached-user-systemd-service",
                "workers": 2,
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
                "v7_evaluation_payloads_read": False,
                "replay_heldout_read": False,
                "selection_read": False,
                "validation_read": False,
                "test_v1_read": False,
            },
        }
        run_manifest["manifest_sha256"] = semantic_sha256(run_manifest)
        manifest_sha256 = str(run_manifest["manifest_sha256"])
        write_json_once(output / "run-manifest.json", run_manifest)
        subprocess.run(
            [
                sys.executable,
                str(Path(__file__).resolve()),
                "--runner",
                str(arguments.runner.resolve()),
                "--parent-root",
                str(arguments.parent_root.resolve()),
                "--v7-root",
                str(arguments.v7_root.resolve()),
                "--corpus",
                str(arguments.corpus.resolve()),
                "--output",
                str(output),
                "--workers",
                str(arguments.workers),
                "--training-worker",
            ],
            cwd=ROOT,
            check=True,
        )
        training_report = _sealed(
            output / "training/training-report.json", "report_sha256"
        )
        bundle_root = output / "training/bundle"
        bundle = load_bundle(bundle_root)
        expected_progress = {
            "updates": 256,
            "demonstration_counter": 131_072,
            "self_play_counter_by_generation": {
                str(generation): 98_304 for generation in GENERATIONS
            },
        }
        value_hashes = {
            training_report.get("value_state_before_sha256"),
            training_report.get("value_state_after_training_sha256"),
            training_report.get("value_state_after_fold_sha256"),
        }
        if (
            training_report.get("contract_id")
            != SUCCESS_CONDITIONING_CONTRACT_ID
            or training_report.get("profile_id")
            != SUCCESS_CONDITIONING_PROFILE_ID
            or training_report.get("progress") != expected_progress
            or training_report.get("bundle_sha256") != bundle["bundle_sha256"]
            or value_hashes != {EXPECTED_FROZEN_VALUE_STATE_SHA256}
            or float(training_report.get("fold_max_absolute_error", float("inf")))
            > FOLD_MAX_ABSOLUTE_ERROR
        ):
            raise SuccessConditioningError(
                "success conditioning training report differs"
            )

        screen_root = output / "screen"
        screen_root.mkdir(mode=0o700)
        screen_armed: dict[str, object] = {
            "contract_id": "rapid-v8-success-conditioning-screen-read-once-v1",
            "schema_version": 1,
            "run_manifest_sha256": manifest_sha256,
            "candidate_bundle_sha256": bundle["bundle_sha256"],
            "evaluation_set": SCREEN_EVALUATION_SET,
            "root_start": SCREEN_ROOT_START,
            "root_count": SCREEN_ROOT_COUNT,
            "armed_at": datetime.now(timezone.utc).isoformat(),
        }
        screen_armed["armed_sha256"] = semantic_sha256(screen_armed)
        write_json_once(screen_root / "armed.json", screen_armed)
        screen = _evaluate(
            runner=arguments.runner.resolve(),
            candidate=bundle_root,
            opponent=arguments.parent_root.resolve() / "warm-start/bundle",
            evaluation_set=SCREEN_EVALUATION_SET,
            root_start=SCREEN_ROOT_START,
            root_count=SCREEN_ROOT_COUNT,
            output=output / "evaluations/screen/report.json",
            scratch=output / "evaluations/screen/scratch",
            workers=arguments.workers,
            started=started,
        )
        if not screen_passes(screen):
            report = _terminal(
                output,
                started=started,
                manifest_sha256=manifest_sha256,
                verdict="NO-GO",
                reason="success-conditioned candidate failed the catastrophic screen",
                evidence={
                    "training_report_sha256": training_report["report_sha256"],
                    "candidate_bundle_sha256": bundle["bundle_sha256"],
                    "screen_armed_sha256": screen_armed["armed_sha256"],
                    "screen_report_sha256": screen["report_sha256"],
                    "confirmation_armed": False,
                },
            )
            print(json.dumps(report, indent=2, sort_keys=True))
            return 0

        confirmation_root = output / "confirmation"
        confirmation_root.mkdir(mode=0o700)
        confirmation_armed: dict[str, object] = {
            "contract_id": (
                "rapid-v8-success-conditioning-confirmation-read-once-v1"
            ),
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
        write_json_once(confirmation_root / "armed.json", confirmation_armed)
        direct = _evaluate(
            runner=arguments.runner.resolve(),
            candidate=bundle_root,
            opponent=arguments.parent_root.resolve() / "warm-start/bundle",
            evaluation_set=CONFIRMATION_EVALUATION_SET,
            root_start=CONFIRMATION_ROOT_START,
            root_count=CONFIRMATION_ROOT_COUNT,
            output=output / "evaluations/confirmation/candidate-vs-g0/report.json",
            scratch=output / "evaluations/confirmation/candidate-vs-g0/scratch",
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
        candidate_one_step = _evaluate(
            runner=arguments.runner.resolve(),
            candidate=bundle_root,
            opponent="one_step:v1",
            evaluation_set=CONFIRMATION_EVALUATION_SET,
            root_start=CONFIRMATION_ROOT_START,
            root_count=CONFIRMATION_ROOT_COUNT,
            output=output
            / "evaluations/confirmation/candidate-vs-one-step/report.json",
            scratch=output
            / "evaluations/confirmation/candidate-vs-one-step/scratch",
            workers=arguments.workers,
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
                "success-conditioned candidate passed both confirmation gates"
                if verdict.verdict == "GO"
                else "valid success-conditioned candidate failed at least one confirmation gate"
            ),
            evidence={
                "training_report_sha256": training_report["report_sha256"],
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
        SuccessConditioningError,
        ValueError,
        WarmStartError,
    ) as error:
        if arguments.training_worker:
            print(f"success conditioning training worker failed: {error}", file=sys.stderr)
            return 1
        if output.exists() and not (output / "rapid-v8-report.json").exists():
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
            print(f"success conditioning failed: {error}", file=sys.stderr)
        return 1


def main(argv: list[str] | None = None) -> int:
    return _run(parser().parse_args(argv))


if __name__ == "__main__":
    raise SystemExit(main())
