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
from tools.ai.neural_search.rapid import RapidError, write_json_once  # noqa: E402
from tools.ai.neural_search.recovery import (  # noqa: E402
    RecoveryError,
    final_verdict,
    publish_recovery_bundle,
)
from tools.ai.neural_search.selfplay import (  # noqa: E402
    MappedSelfPlayGeneration,
    SelfPlayError,
)
from tools.ai.neural_search.split import RUN_SEED, semantic_sha256  # noqa: E402
from tools.ai.neural_search.success_conditioning import screen_passes  # noqa: E402
from tools.ai.neural_search.teacher_distillation import (  # noqa: E402
    CONFIRMATION_EVALUATION_SET,
    CONFIRMATION_ROOT_COUNT,
    CONFIRMATION_ROOT_START,
    EXPECTED_CORPUS_SHA256,
    EXPECTED_FROZEN_VALUE_STATE_SHA256,
    EXPECTED_G0_BUNDLE_SHA256,
    EXPECTED_G1_SELF_PLAY_SHA256,
    EXPECTED_WARM_START_CHECKPOINT_SHA256,
    EXPECTED_WARM_START_MANIFEST_SHA256,
    MAXIMUM_SECONDS,
    PROFILE_ID,
    SCREEN_EVALUATION_SET,
    SCREEN_ROOT_COUNT,
    SCREEN_ROOT_START,
    TEACHER_DISTILLATION_CONTRACT_ID,
    TEACHER_POLICY_HASH,
    MappedTeacherCorpus,
    TeacherDistillationError,
    build_teacher_index,
    create_pair_split,
    create_training_mix,
    qualification_gates,
    relabel_teacher_sidecars,
    train_teacher_distillation,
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
DEFAULT_CORPUS = (
    ROOT / "artifacts/ai-training/rapid-da-is-exit-v1/demonstration-train-index-v1"
)
DEFAULT_OUTPUT = (
    ROOT / "artifacts/ai-training/rapid-v9-one-step-dagger/seed-20260803-v1"
)
REPORT_CONTRACT_ID = "rapid-v9-one-step-dagger-report-v1"


def parser() -> argparse.ArgumentParser:
    result = argparse.ArgumentParser()
    result.add_argument("--runner", type=Path, required=True)
    result.add_argument("--parent-root", type=Path, default=PARENT_ROOT)
    result.add_argument("--corpus", type=Path, default=DEFAULT_CORPUS)
    result.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    result.add_argument("--relabel-workers", type=int, default=4)
    result.add_argument("--evaluation-workers", type=int, default=2)
    return result


def _generation_root(parent_root: Path) -> Path:
    return parent_root / "generations/generation-000001/self-play"


def _validate_inputs(
    *, parent_root: Path, corpus_root: Path, runner: Path
) -> dict[str, object]:
    warm_manifest = _sealed(
        parent_root / "warm-start/run-manifest.json", "manifest_sha256"
    )
    checkpoint = _sealed(
        parent_root / "warm-start/checkpoint-000256/manifest.json",
        "checkpoint_sha256",
    )
    g0 = load_bundle(parent_root / "warm-start/bundle")
    corpus = MappedDemonstrationCorpus(corpus_root, verify_hashes=True)
    generation = MappedSelfPlayGeneration(
        _generation_root(parent_root), verify_hashes=True
    )
    if (
        warm_manifest.get("manifest_sha256") != EXPECTED_WARM_START_MANIFEST_SHA256
        or warm_manifest.get("corpus_manifest_sha256") != EXPECTED_CORPUS_SHA256
        or checkpoint.get("checkpoint_sha256") != EXPECTED_WARM_START_CHECKPOINT_SHA256
        or checkpoint.get("run_manifest_sha256") != EXPECTED_WARM_START_MANIFEST_SHA256
        or g0.get("bundle_sha256") != EXPECTED_G0_BUNDLE_SHA256
        or corpus.manifest.get("manifest_sha256") != EXPECTED_CORPUS_SHA256
        or generation.manifest.get("manifest_sha256") != EXPECTED_G1_SELF_PLAY_SHA256
    ):
        raise TeacherDistillationError("Rapid v9 frozen input identity differs")
    if not runner.is_file() or runner.is_symlink():
        raise TeacherDistillationError("Rapid v9 evaluation runner is missing")
    return {
        "warm_manifest": warm_manifest,
        "checkpoint": checkpoint,
        "g0": g0,
        "corpus": corpus,
        "generation": generation,
        "runner_sha256": _file_sha256(runner),
    }


def _parity_identity(
    manifest: dict[str, object],
) -> dict[tuple[int, int], tuple[str, str]]:
    return {
        (int(game["pair_index"]), int(game["seat_swap"])): (
            str(game["sidecar_sha256"]),
            str(game["teacher_trace_hash"]),
        )
        for game in manifest["games"]
    }


def _run_relabel_parity(
    *,
    runner: Path,
    source_root: Path,
    split: dict[str, object],
    output: Path,
) -> dict[str, object]:
    parity_pairs = split["collection"][:2]
    parity_split = {
        **split,
        "collection": parity_pairs,
        "update": parity_pairs,
        "diagnostic": [],
    }
    parity_split.pop("manifest_sha256")
    parity_split["manifest_sha256"] = semantic_sha256(parity_split)
    first = relabel_teacher_sidecars(
        runner=runner,
        source_root=source_root,
        split=parity_split,
        output=output / "first",
        workers=2,
    )
    second = relabel_teacher_sidecars(
        runner=runner,
        source_root=source_root,
        split=parity_split,
        output=output / "second",
        workers=2,
    )
    first_identity = _parity_identity(first)
    second_identity = _parity_identity(second)
    if first_identity != second_identity or len(first_identity) != 4:
        raise TeacherDistillationError("fixed 2-pair teacher parity differs")
    report: dict[str, object] = {
        "contract_id": "one-step-dagger-relabel-parity-v1",
        "schema_version": 1,
        "pairs": [
            {
                "pair_index": pair["pair_index"],
                "root_seed": pair["root_seed"],
            }
            for pair in parity_pairs
        ],
        "games": [
            {
                "pair_index": pair_index,
                "seat_swap": seat_swap,
                "sidecar_sha256": identity[0],
                "teacher_trace_hash": identity[1],
            }
            for (pair_index, seat_swap), identity in sorted(first_identity.items())
        ],
        "identical": True,
    }
    report["report_sha256"] = semantic_sha256(report)
    write_json_once(output / "report.json", report)
    return report


def _training_identity(training: dict[str, object]) -> dict[str, object]:
    return {
        key: training[key]
        for key in (
            "model_state_sha256",
            "optimizer_state_sha256",
            "value_state_before_sha256",
            "value_state_after_sha256",
            "baseline",
            "candidate",
            "metrics",
            "progress",
        )
    }


def _deadline(started: datetime) -> None:
    if (datetime.now(timezone.utc) - started).total_seconds() > MAXIMUM_SECONDS:
        raise TeacherDistillationError("Rapid v9 exceeded the 65-minute deadline")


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
    write_json_once(output / "rapid-v9-report.json", report)
    return report


def _run(arguments: argparse.Namespace) -> int:
    setup_started = datetime.now(timezone.utc)
    output = arguments.output.resolve()
    manifest_sha256: str | None = None
    formal_started = setup_started
    try:
        if arguments.relabel_workers != 4 or arguments.evaluation_workers != 2:
            raise TeacherDistillationError(
                "formal Rapid v9 requires 4 relabel and 2 evaluation workers"
            )
        if output.exists():
            raise TeacherDistillationError("Rapid v9 output root already exists")
        if _git("status", "--porcelain"):
            raise TeacherDistillationError("formal Rapid v9 requires a clean worktree")
        inputs = _validate_inputs(
            parent_root=arguments.parent_root.resolve(),
            corpus_root=arguments.corpus.resolve(),
            runner=arguments.runner.resolve(),
        )
        split = create_pair_split(inputs["generation"].manifest)
        output.mkdir(parents=True, mode=0o700)
        output.chmod(0o700)
        preflight = _run_relabel_parity(
            runner=arguments.runner.resolve(),
            source_root=_generation_root(arguments.parent_root.resolve()),
            split=split,
            output=output / "preflight/relabel-parity",
        )
        formal_started = datetime.now(timezone.utc)
        run_manifest: dict[str, object] = {
            "contract_id": TEACHER_DISTILLATION_CONTRACT_ID,
            "schema_version": 1,
            "source_commit": _git("rev-parse", "HEAD"),
            "run_seed": RUN_SEED,
            "wall_clock": {
                "setup_started_at": setup_started.isoformat(),
                "formal_started_at": formal_started.isoformat(),
                "deadline": (
                    formal_started + timedelta(seconds=MAXIMUM_SECONDS)
                ).isoformat(),
                "maximum_seconds": MAXIMUM_SECONDS,
            },
            "inputs": {
                "warm_start_manifest_sha256": EXPECTED_WARM_START_MANIFEST_SHA256,
                "warm_start_checkpoint_sha256": (EXPECTED_WARM_START_CHECKPOINT_SHA256),
                "g0_bundle_sha256": EXPECTED_G0_BUNDLE_SHA256,
                "demonstration_corpus_sha256": EXPECTED_CORPUS_SHA256,
                "g0_self_play_manifest_sha256": EXPECTED_G1_SELF_PLAY_SHA256,
                "teacher_policy": "one_step:v1",
                "teacher_policy_hash": TEACHER_POLICY_HASH,
                "evaluation_runner_sha256": inputs["runner_sha256"],
                "relabel_parity_report_sha256": preflight["report_sha256"],
                "pair_split_manifest_sha256": split["manifest_sha256"],
            },
            "candidate": PROFILE_ID,
            "orchestration": {
                "relabel_workers": arguments.relabel_workers,
                "evaluation_workers": arguments.evaluation_workers,
                "root_batch_size": 1,
                "training_repetitions": 2,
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
                "new_logical_self_play_generated": False,
                "source_trajectory_actions_changed": False,
                "terminal_payload_used_for_training": False,
                "search_visits_used_for_training": False,
                "replay_supervised_heldout_read": False,
                "prior_evaluation_payloads_read": False,
                "selection_read": False,
                "validation_read": False,
                "test_v1_read": False,
            },
        }
        run_manifest["manifest_sha256"] = semantic_sha256(run_manifest)
        manifest_sha256 = str(run_manifest["manifest_sha256"])
        write_json_once(output / "run-manifest.json", run_manifest)
        write_json_once(output / "teacher/pair-split.json", split)

        sidecars = relabel_teacher_sidecars(
            runner=arguments.runner.resolve(),
            source_root=_generation_root(arguments.parent_root.resolve()),
            split=split,
            output=output / "teacher/sidecars",
            workers=arguments.relabel_workers,
            progress=lambda completed, total: (
                print(
                    f"teacher relabel progress {completed}/{total}",
                    file=sys.stderr,
                    flush=True,
                )
                if completed == total or completed % 16 == 0
                else None
            ),
        )
        teacher_index = build_teacher_index(
            source_root=_generation_root(arguments.parent_root.resolve()),
            sidecar_root=output / "teacher/sidecars",
            output=output / "teacher/index",
        )
        _deadline(formal_started)
        teacher = MappedTeacherCorpus(output / "teacher/index", verify_hashes=True)
        mix = create_training_mix(
            split_manifest_sha256=split["manifest_sha256"],
            sidecar_manifest_sha256=sidecars["manifest_sha256"],
            teacher_index_manifest_sha256=teacher_index["manifest_sha256"],
        )
        write_json_once(output / "training/training-mix.json", mix)
        parent_model, _, progress = load_warm_start_checkpoint(
            arguments.parent_root.resolve() / "warm-start/checkpoint-000256",
            device=torch.device("cuda"),
            run_manifest_sha256=EXPECTED_WARM_START_MANIFEST_SHA256,
        )
        if not isinstance(progress, WarmStartProgress) or progress.step != 256:
            raise TeacherDistillationError("g0 warm-start checkpoint is incomplete")
        first = train_teacher_distillation(
            parent_model=parent_model,
            corpus=inputs["corpus"],
            teacher=teacher,
            device=torch.device("cuda"),
        )
        second = train_teacher_distillation(
            parent_model=parent_model,
            corpus=inputs["corpus"],
            teacher=teacher,
            device=torch.device("cuda"),
        )
        if _training_identity(first) != _training_identity(second):
            raise TeacherDistillationError(
                "Rapid v9 training or diagnostic rerun differs"
            )
        gates = qualification_gates(first)
        checkpoint_identity: dict[str, object] = {
            "contract_id": "rapid-v9-one-step-dagger-logical-checkpoint-v1",
            "schema_version": 1,
            "training_mix_sha256": mix["manifest_sha256"],
            "model_state_sha256": first["model_state_sha256"],
            "optimizer_state_sha256": first["optimizer_state_sha256"],
            "value_state_sha256": first["value_state_after_sha256"],
            "progress": first["progress"],
        }
        checkpoint_identity["checkpoint_sha256"] = semantic_sha256(checkpoint_identity)
        write_json_once(
            output / "training/logical-checkpoint.json", checkpoint_identity
        )
        training_report: dict[str, object] = {
            "contract_id": TEACHER_DISTILLATION_CONTRACT_ID,
            "schema_version": 1,
            "profile_id": PROFILE_ID,
            "run_manifest_sha256": manifest_sha256,
            "training_mix": mix,
            "pair_split_manifest_sha256": split["manifest_sha256"],
            "sidecar_manifest_sha256": sidecars["manifest_sha256"],
            "teacher_index_manifest_sha256": teacher_index["manifest_sha256"],
            "teacher_index_partition": teacher_index["partition"],
            "model_state_sha256": first["model_state_sha256"],
            "optimizer_state_sha256": first["optimizer_state_sha256"],
            "value_state_before_sha256": first["value_state_before_sha256"],
            "value_state_after_sha256": first["value_state_after_sha256"],
            "checkpoint_identity": checkpoint_identity,
            "baseline": first["baseline"],
            "candidate": first["candidate"],
            "metrics": first["metrics"],
            "progress": first["progress"],
            "runtime": first["runtime"],
            "reproducibility": {
                "training_repetitions": 2,
                "identical": True,
                "model_state_sha256": second["model_state_sha256"],
                "optimizer_state_sha256": second["optimizer_state_sha256"],
            },
            "qualification_gates": gates,
        }
        training_report["report_sha256"] = semantic_sha256(training_report)
        write_json_once(output / "training/training-report.json", training_report)
        _deadline(formal_started)
        if not gates["passed"]:
            report = _terminal(
                output,
                started=formal_started,
                manifest_sha256=manifest_sha256,
                verdict="NO-GO",
                reason="teacher distillation failed at least one internal qualification gate",
                evidence={
                    "relabel_parity_report_sha256": preflight["report_sha256"],
                    "pair_split_manifest_sha256": split["manifest_sha256"],
                    "sidecar_manifest_sha256": sidecars["manifest_sha256"],
                    "teacher_index_manifest_sha256": teacher_index["manifest_sha256"],
                    "training_report_sha256": training_report["report_sha256"],
                    "qualification_gates": gates,
                    "strength_roots_read": False,
                },
            )
            print(json.dumps(report, indent=2, sort_keys=True))
            return 0

        bundle = publish_recovery_bundle(
            output=output / "training/bundle",
            model=first["model"],
            checkpoint_sha256=checkpoint_identity["checkpoint_sha256"],
            training_mix_sha256=mix["manifest_sha256"],
        )
        if first["value_state_after_sha256"] != EXPECTED_FROZEN_VALUE_STATE_SHA256:
            raise TeacherDistillationError("published candidate value identity differs")
        screen_armed: dict[str, object] = {
            "contract_id": "rapid-v9-one-step-dagger-screen-read-once-v1",
            "schema_version": 1,
            "run_manifest_sha256": manifest_sha256,
            "candidate_bundle_sha256": bundle["bundle_sha256"],
            "training_report_sha256": training_report["report_sha256"],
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
            started=formal_started,
        )
        if not screen_passes(screen):
            report = _terminal(
                output,
                started=formal_started,
                manifest_sha256=manifest_sha256,
                verdict="NO-GO",
                reason="qualified teacher candidate failed the catastrophic screen",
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

        confirmation_armed: dict[str, object] = {
            "contract_id": "rapid-v9-one-step-dagger-confirmation-read-once-v1",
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
            started=formal_started,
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
            started=formal_started,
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
            scratch=output / "evaluations/confirmation/candidate-vs-one-step/scratch",
            workers=arguments.evaluation_workers,
            started=formal_started,
        )
        verdict = final_verdict(
            direct=direct,
            g0_vs_one_step=g0_one_step,
            selected_vs_one_step=candidate_one_step,
        )
        report = _terminal(
            output,
            started=formal_started,
            manifest_sha256=manifest_sha256,
            verdict=verdict.verdict,
            reason=(
                "teacher candidate passed both confirmation gates"
                if verdict.verdict == "GO"
                else "valid teacher candidate failed at least one confirmation gate"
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
        if output.exists() and not (output / "rapid-v9-report.json").exists():
            report = _terminal(
                output,
                started=formal_started,
                manifest_sha256=manifest_sha256,
                verdict="INVALID",
                reason=str(error),
                evidence={},
            )
            print(json.dumps(report, indent=2, sort_keys=True), file=sys.stderr)
        else:
            print(f"Rapid v9 failed: {error}", file=sys.stderr)
        return 1


def main(argv: list[str] | None = None) -> int:
    return _run(parser().parse_args(argv))


if __name__ == "__main__":
    raise SystemExit(main())
