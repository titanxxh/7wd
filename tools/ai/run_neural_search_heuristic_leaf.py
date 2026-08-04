#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import math
import subprocess
import sys
from datetime import datetime, timedelta, timezone
from pathlib import Path


ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from tools.ai.neural_search.bundle import BundleError, load_bundle  # noqa: E402
from tools.ai.neural_search.heuristic_leaf import (  # noqa: E402
    CONFIRMATION_EVALUATION_SET,
    CONFIRMATION_ROOT_COUNT,
    CONFIRMATION_ROOT_START,
    EXPECTED_CANDIDATE_BUNDLE_SHA256,
    EXPECTED_CANDIDATE_POLICY_ID,
    EXPECTED_FROZEN_VALUE_STATE_SHA256,
    EXPECTED_G0_BUNDLE_SHA256,
    EXPECTED_SOURCE_BUNDLE_SHA256,
    EXPECTED_SOURCE_CHECKPOINT_SHA256,
    EXPECTED_SOURCE_MODEL_FILE_SHA256,
    EXPECTED_SOURCE_MODEL_STATE_SHA256,
    EXPECTED_SOURCE_TRAINING_MIX_SHA256,
    EXPECTED_V6_REPORT_SHA256,
    EXPECTED_V7_REPORT_SHA256,
    HEURISTIC_LEAF_CONTRACT_ID,
    HEURISTIC_LEAF_PROFILE_ID,
    MAXIMUM_SECONDS,
    SCREEN_EVALUATION_SET,
    SCREEN_ROOT_COUNT,
    SCREEN_ROOT_START,
    HeuristicLeafError,
    construct_heuristic_leaf_manifest,
    create_derivation_record,
    publish_heuristic_leaf_bundle,
)
from tools.ai.neural_search.rapid import RapidError, write_json_once  # noqa: E402
from tools.ai.neural_search.recovery import (  # noqa: E402
    RecoveryError,
    final_verdict,
)
from tools.ai.neural_search.split import RUN_SEED, semantic_sha256  # noqa: E402
from tools.ai.neural_search.success_conditioning import (  # noqa: E402
    screen_passes,
)
from tools.ai.ppo.evaluation import EvaluationError  # noqa: E402
from tools.ai.run_neural_search_seat_router import (  # noqa: E402
    PINNED_IMAGE,
    PINNED_IMAGE_ID,
    _evaluate,
    _file_sha256,
    _git,
    _sealed,
)


V6_V1_ROOT = (
    ROOT
    / "artifacts/ai-training/rapid-v6-multigeneration-recovery/seed-20260803-v1"
)
V6_V2_ROOT = (
    ROOT
    / "artifacts/ai-training/rapid-v6-multigeneration-recovery/seed-20260803-v2"
)
V7_ROOT = (
    ROOT
    / "artifacts/ai-training/rapid-v7-multigeneration-replication/seed-20260803-v1"
)
PARENT_ROOT = (
    ROOT / "artifacts/ai-training/rapid-da-is-exit-v2/seed-20260803-v3"
)
DEFAULT_OUTPUT = (
    ROOT
    / "artifacts/ai-training/rapid-v14-neural-prior-heuristic-leaf/seed-20260803-v1"
)
REPORT_CONTRACT_ID = "rapid-v14-neural-prior-heuristic-leaf-report-v1"
SEARCH_CONTRACT_ID = "release-search-neural-prior-heuristic-leaf-v1"


def parser() -> argparse.ArgumentParser:
    result = argparse.ArgumentParser()
    result.add_argument("--runner", type=Path, required=True)
    result.add_argument("--parent-root", type=Path, default=PARENT_ROOT)
    result.add_argument("--v6-v1-root", type=Path, default=V6_V1_ROOT)
    result.add_argument("--v6-v2-root", type=Path, default=V6_V2_ROOT)
    result.add_argument("--v7-root", type=Path, default=V7_ROOT)
    result.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    result.add_argument("--evaluation-workers", type=int, default=2)
    return result


def _deadline(started: datetime) -> None:
    if (datetime.now(timezone.utc) - started).total_seconds() > MAXIMUM_SECONDS:
        raise HeuristicLeafError("Rapid v14 exceeded the 65-minute deadline")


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
    write_json_once(output / "rapid-v14-report.json", report)
    return report


def _runner_report(
    runner: Path, mode: str, bundle: Path, *, timeout: int = 180
) -> dict[str, object]:
    completed = subprocess.run(
        [
            str(runner),
            "--mode",
            mode,
            "--policy-bundle",
            str(bundle),
        ],
        check=True,
        capture_output=True,
        text=True,
        timeout=timeout,
    )
    report = json.loads(completed.stdout)
    if not isinstance(report, dict) or report.get("ok") is not True:
        raise HeuristicLeafError(f"Rapid v14 {mode} report is invalid")
    return report


def validate_qualification_reports(
    *,
    source_contract: dict[str, object],
    candidate_contract: dict[str, object],
    search: dict[str, object],
    parity: dict[str, object],
) -> dict[str, object]:
    if (
        source_contract.get("policy_hash") != EXPECTED_SOURCE_BUNDLE_SHA256
        or source_contract.get("search_contract") != "release-search-v1"
        or candidate_contract.get("policy_hash")
        != EXPECTED_CANDIDATE_BUNDLE_SHA256
        or candidate_contract.get("policy_id") != EXPECTED_CANDIDATE_POLICY_ID
        or candidate_contract.get("search_contract") != SEARCH_CONTRACT_ID
        or candidate_contract.get("generation") != 1
        or candidate_contract.get("run_seed") != RUN_SEED
    ):
        raise HeuristicLeafError("Rapid v14 bundle contract evidence differs")
    try:
        search_trace = search["trace"]
        parity_trace = parity["trace"]
        root_actions = search_trace["root_actions"]
        visits = sum(int(action["visits"]) for action in root_actions)
        finite_values = all(
            math.isfinite(float(action["value_mean"]))
            and -1.0 <= float(action["value_mean"]) <= 1.0
            for action in root_actions
        )
        legal = set(search["legal_actions"])
        actions_legal = (
            search["action"] in legal
            and all(action["action"] in legal for action in root_actions)
        )
        leaf_total = int(search_trace["heuristic_leaf_evaluations"]) + int(
            search_trace["terminal_leaf_evaluations"]
        )
    except (KeyError, TypeError, ValueError) as error:
        raise HeuristicLeafError(
            "Rapid v14 qualification trace shape differs"
        ) from error
    if (
        search_trace != parity_trace
        or search.get("action") != parity.get("action")
        or parity.get("parallel_decisions") != 1
        or parity.get("sequential_decisions") != 1
        or parity.get("visits") != 256
        or visits != 256
        or not finite_values
        or not actions_legal
        or search_trace.get("search_contract") != SEARCH_CONTRACT_ID
        or search_trace.get("leaf_evaluation")
        != "player-zero-tanh-difference-v1"
        or search_trace.get("leaf_scale") != 8192
        or search_trace.get("neural_leaf_evaluations") != 0
        or int(search_trace.get("heuristic_leaf_evaluations", 0)) < 1
        or leaf_total != 256
        or int(search_trace.get("maximum_choice_depth", 9)) > 8
    ):
        raise HeuristicLeafError("Rapid v14 qualification gates failed")
    return {
        "old_search_contract_compatible": True,
        "candidate_search_contract_exact": True,
        "parallel_sequential_exact": True,
        "deterministic_reopen_exact": True,
        "visits": visits,
        "heuristic_leaf_evaluations": search_trace[
            "heuristic_leaf_evaluations"
        ],
        "terminal_leaf_evaluations": search_trace[
            "terminal_leaf_evaluations"
        ],
        "neural_leaf_evaluations": 0,
        "finite_root_values": True,
        "legal_root_actions": True,
        "maximum_choice_depth": search_trace["maximum_choice_depth"],
    }


def _run(arguments: argparse.Namespace) -> int:
    started = datetime.now(timezone.utc)
    output = arguments.output.resolve()
    manifest_sha256: str | None = None
    try:
        if arguments.evaluation_workers != 2:
            raise HeuristicLeafError(
                "formal Rapid v14 requires 2 evaluation workers"
            )
        if output.exists():
            raise HeuristicLeafError("Rapid v14 output root already exists")
        if _git("status", "--porcelain"):
            raise HeuristicLeafError(
                "formal Rapid v14 requires a clean worktree"
            )
        runner = arguments.runner.resolve()
        if not runner.is_file() or runner.is_symlink():
            raise HeuristicLeafError("Rapid v14 runner path is invalid")
        source_bundle = arguments.v6_v1_root.resolve() / "training/bundle"
        parent_bundle = arguments.parent_root.resolve() / "warm-start/bundle"
        if (
            load_bundle(parent_bundle).get("bundle_sha256")
            != EXPECTED_G0_BUNDLE_SHA256
        ):
            raise HeuristicLeafError("Rapid v14 g0 bundle identity differs")
        v6_report = _sealed(
            arguments.v6_v2_root.resolve() / "rapid-v6-report.json",
            "report_sha256",
        )
        v7_report = _sealed(
            arguments.v7_root.resolve() / "rapid-v7-report.json",
            "report_sha256",
        )
        if (
            v6_report.get("report_sha256") != EXPECTED_V6_REPORT_SHA256
            or v6_report.get("verdict") != "GO"
            or v6_report.get("evidence", {}).get("candidate_bundle_sha256")
            != EXPECTED_SOURCE_BUNDLE_SHA256
            or v7_report.get("report_sha256") != EXPECTED_V7_REPORT_SHA256
            or v7_report.get("verdict") != "NO-GO"
            or v7_report.get("evidence", {}).get("candidate_bundle_sha256")
            != EXPECTED_SOURCE_BUNDLE_SHA256
            or v7_report.get("evidence", {}).get("gates")
            != {"direct": False, "one_step": True}
        ):
            raise HeuristicLeafError("Rapid v14 source report evidence differs")

        first = construct_heuristic_leaf_manifest(source_bundle)
        second = construct_heuristic_leaf_manifest(source_bundle)
        if first != second:
            raise HeuristicLeafError("Rapid v14 double construction differs")
        derivation = create_derivation_record(source_bundle, first)
        output.mkdir(parents=True, mode=0o700)
        run_manifest: dict[str, object] = {
            "contract_id": HEURISTIC_LEAF_CONTRACT_ID,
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
            "inputs": {
                "g0_bundle_sha256": EXPECTED_G0_BUNDLE_SHA256,
                "source_bundle_sha256": EXPECTED_SOURCE_BUNDLE_SHA256,
                "source_model_file_sha256": EXPECTED_SOURCE_MODEL_FILE_SHA256,
                "source_model_state_sha256": EXPECTED_SOURCE_MODEL_STATE_SHA256,
                "source_value_state_sha256": EXPECTED_FROZEN_VALUE_STATE_SHA256,
                "source_checkpoint_sha256": EXPECTED_SOURCE_CHECKPOINT_SHA256,
                "source_training_mix_sha256": (
                    EXPECTED_SOURCE_TRAINING_MIX_SHA256
                ),
                "rapid_v6_report_sha256": EXPECTED_V6_REPORT_SHA256,
                "rapid_v7_report_sha256": EXPECTED_V7_REPORT_SHA256,
                "evaluation_runner_sha256": _file_sha256(runner),
            },
            "candidate": {
                "profile_id": HEURISTIC_LEAF_PROFILE_ID,
                "bundle_sha256": EXPECTED_CANDIDATE_BUNDLE_SHA256,
                "policy_id": EXPECTED_CANDIDATE_POLICY_ID,
                "search_contract": SEARCH_CONTRACT_ID,
                "model_bytes_reused": True,
            },
            "orchestration": {
                "construction_repetitions": 2,
                "evaluation_workers": arguments.evaluation_workers,
                "root_batch_size": 1,
            },
            "root_domains": derivation["root_domains"],
            "isolation": {
                "replay_refetched": False,
                "sidecars_relabelled": False,
                "new_logical_games_generated": False,
                "source_model_retrained": False,
                "source_model_reexported": False,
                "historical_game_payloads_read": False,
                "prior_strength_roots_reused": False,
                "search_selected_from_strength": False,
                "bga_supervised_heldout_read": False,
                "selection_read": False,
                "validation_read": False,
                "test_v1_read": False,
            },
        }
        run_manifest["manifest_sha256"] = semantic_sha256(run_manifest)
        manifest_sha256 = str(run_manifest["manifest_sha256"])
        write_json_once(output / "run-manifest.json", run_manifest)
        derivation["run_manifest_sha256"] = manifest_sha256
        derivation["record_sha256"] = semantic_sha256(
            {key: value for key, value in derivation.items() if key != "record_sha256"}
        )
        write_json_once(output / "training/derivation-record.json", derivation)
        bundle = publish_heuristic_leaf_bundle(
            source_bundle=source_bundle,
            output=output / "training/bundle",
        )
        candidate_lock: dict[str, object] = {
            "contract_id": "rapid-v14-heuristic-leaf-candidate-lock-v1",
            "schema_version": 1,
            "run_manifest_sha256": manifest_sha256,
            "derivation_record_sha256": derivation["record_sha256"],
            "source_bundle_sha256": EXPECTED_SOURCE_BUNDLE_SHA256,
            "candidate_bundle_sha256": bundle["bundle_sha256"],
            "candidate_policy_id": bundle["policy_id"],
            "model_file_sha256": bundle["model"]["sha256"],
            "qualification_status": "unread",
            "strength_status": "unread",
        }
        candidate_lock["lock_sha256"] = semantic_sha256(candidate_lock)
        write_json_once(output / "training/candidate-lock.json", candidate_lock)
        _deadline(started)

        source_contract = _runner_report(
            runner, "bundle-contract", source_bundle
        )
        candidate_contract = _runner_report(
            runner, "bundle-contract", output / "training/bundle"
        )
        search = _runner_report(
            runner, "bundle-search-contract", output / "training/bundle"
        )
        parity = _runner_report(
            runner, "bundle-route-parity", output / "training/bundle"
        )
        gates = validate_qualification_reports(
            source_contract=source_contract,
            candidate_contract=candidate_contract,
            search=search,
            parity=parity,
        )
        qualification: dict[str, object] = {
            "contract_id": "rapid-v14-no-strength-root-qualification-v1",
            "schema_version": 1,
            "run_manifest_sha256": manifest_sha256,
            "candidate_lock_sha256": candidate_lock["lock_sha256"],
            "source_contract": source_contract,
            "candidate_contract": candidate_contract,
            "search_report": search,
            "route_parity_report": parity,
            "gates": {**gates, "passed": True},
        }
        qualification["report_sha256"] = semantic_sha256(qualification)
        write_json_once(
            output / "training/qualification-report.json", qualification
        )
        _deadline(started)

        screen_armed: dict[str, object] = {
            "contract_id": "rapid-v14-heuristic-leaf-screen-read-once-v1",
            "schema_version": 1,
            "run_manifest_sha256": manifest_sha256,
            "candidate_bundle_sha256": bundle["bundle_sha256"],
            "candidate_lock_sha256": candidate_lock["lock_sha256"],
            "qualification_report_sha256": qualification["report_sha256"],
            "evaluation_set": SCREEN_EVALUATION_SET,
            "root_start": SCREEN_ROOT_START,
            "root_count": SCREEN_ROOT_COUNT,
            "armed_at": datetime.now(timezone.utc).isoformat(),
        }
        screen_armed["armed_sha256"] = semantic_sha256(screen_armed)
        write_json_once(output / "screen/armed.json", screen_armed)
        screen = _evaluate(
            runner=runner,
            candidate=output / "training/bundle",
            opponent=parent_bundle,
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
                reason="qualified heuristic-leaf candidate failed the screen",
                evidence={
                    "candidate_bundle_sha256": bundle["bundle_sha256"],
                    "candidate_lock_sha256": candidate_lock["lock_sha256"],
                    "qualification_report_sha256": qualification[
                        "report_sha256"
                    ],
                    "screen_armed_sha256": screen_armed["armed_sha256"],
                    "screen_report_sha256": screen["report_sha256"],
                    "confirmation_armed": False,
                },
            )
            print(json.dumps(report, indent=2, sort_keys=True))
            return 0

        confirmation_armed: dict[str, object] = {
            "contract_id": (
                "rapid-v14-heuristic-leaf-confirmation-read-once-v1"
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
        confirmation_armed["armed_sha256"] = semantic_sha256(
            confirmation_armed
        )
        write_json_once(output / "confirmation/armed.json", confirmation_armed)
        direct = _evaluate(
            runner=runner,
            candidate=output / "training/bundle",
            opponent=parent_bundle,
            evaluation_set=CONFIRMATION_EVALUATION_SET,
            root_start=CONFIRMATION_ROOT_START,
            root_count=CONFIRMATION_ROOT_COUNT,
            output=output / "evaluations/confirmation/candidate-vs-g0/report.json",
            scratch=output
            / "evaluations/confirmation/candidate-vs-g0/scratch",
            workers=arguments.evaluation_workers,
            started=started,
        )
        g0_one_step = _evaluate(
            runner=runner,
            candidate=parent_bundle,
            opponent="one_step:v1",
            evaluation_set=CONFIRMATION_EVALUATION_SET,
            root_start=CONFIRMATION_ROOT_START,
            root_count=CONFIRMATION_ROOT_COUNT,
            output=output / "evaluations/confirmation/g0-vs-one-step/report.json",
            scratch=output
            / "evaluations/confirmation/g0-vs-one-step/scratch",
            workers=arguments.evaluation_workers,
            started=started,
        )
        candidate_one_step = _evaluate(
            runner=runner,
            candidate=output / "training/bundle",
            opponent="one_step:v1",
            evaluation_set=CONFIRMATION_EVALUATION_SET,
            root_start=CONFIRMATION_ROOT_START,
            root_count=CONFIRMATION_ROOT_COUNT,
            output=output
            / "evaluations/confirmation/candidate-vs-one-step/report.json",
            scratch=output
            / "evaluations/confirmation/candidate-vs-one-step/scratch",
            workers=arguments.evaluation_workers,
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
                "neural-prior heuristic-leaf candidate passed confirmation"
                if verdict.verdict == "GO"
                else "valid heuristic-leaf candidate failed confirmation"
            ),
            evidence={
                "derivation_record_sha256": derivation["record_sha256"],
                "candidate_bundle_sha256": bundle["bundle_sha256"],
                "candidate_lock_sha256": candidate_lock["lock_sha256"],
                "qualification_report_sha256": qualification[
                    "report_sha256"
                ],
                "screen_armed_sha256": screen_armed["armed_sha256"],
                "screen_report_sha256": screen["report_sha256"],
                "confirmation_armed_sha256": confirmation_armed[
                    "armed_sha256"
                ],
                "confirmation_reports": {
                    "candidate_vs_g0": direct["report_sha256"],
                    "g0_vs_one_step": g0_one_step["report_sha256"],
                    "candidate_vs_one_step": candidate_one_step[
                        "report_sha256"
                    ],
                },
                "gates": {
                    "qualification": True,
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
        HeuristicLeafError,
        OSError,
        RapidError,
        RecoveryError,
        RuntimeError,
        subprocess.CalledProcessError,
        subprocess.TimeoutExpired,
        ValueError,
    ) as error:
        if output.exists() and not (output / "rapid-v14-report.json").exists():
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
            print(f"Rapid v14 failed: {error}", file=sys.stderr)
        return 1


def main(argv: list[str] | None = None) -> int:
    return _run(parser().parse_args(argv))


if __name__ == "__main__":
    raise SystemExit(main())
