#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import os
import resource
import shutil
import subprocess
import sys
import time
from collections import Counter
from pathlib import Path
from typing import Mapping, Sequence

import numpy as np


ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


from tools.ai import probe_information_set_terminal_reanalysis as v34  # noqa: E402
from tools.ai.neural_search import information_set_terminal_reanalysis as terminal  # noqa: E402
from tools.ai.neural_search.onestep_terminal_reanalysis import (  # noqa: E402
    BELIEF_QUANTILES,
    CHANCE_SCHEDULE_ID,
    CONTRACT_ID,
    EXPECTED_PARTITION_ROOTS,
    FIRST_PROGRESS_DEADLINE_SECONDS,
    GENERATIONS,
    ONESTEP_DECISION_LIMIT,
    PARENT_BUNDLE_SHA256,
    PARENT_MODEL_SHA256,
    REPORT_CONTRACT_ID,
    RUNNER_INPUT_CONTRACT_ID,
    RUNNER_MODE,
    RUNNER_OUTPUT_CONTRACT_ID,
    RUN_SEED,
    SCHEMA_VERSION,
    TEACHER_POLICY_HASH,
    TEACHER_POLICY_ID,
    TOTAL_DEADLINE_SECONDS,
    WORKER_THREADS,
    OneStepTerminalReanalysisError,
    development_gates,
    reproducible_view,
)
from tools.ai.neural_search.runtime import runtime_snapshot  # noqa: E402
from tools.ai.neural_search.split import semantic_sha256  # noqa: E402


PINNED_IMAGE = "seven-wonders-duel-dgx:25.11-v1"
PINNED_IMAGE_ID = (
    "sha256:5eaae3d547b5b7fcb2e3bffb47eb51b320ca3f4ea639cec9fead199c3444fa13"
)
DEFAULT_OUTPUT = ROOT / (
    "artifacts/ai-training/rapid-v36-onestep-terminal-reanalysis/development-v1"
)
DEFAULT_BUILD_ROOT = Path("/workspace/build")


class OneStepTerminalReanalysisProbeError(RuntimeError):
    pass


def _runner_rollout(
    *,
    contexts: Sequence[v34.RootContext],
    scratch_path: Path,
    build_root: Path,
) -> tuple[dict[tuple[int, int, int], tuple[int, str]], dict[str, object]]:
    payload = {
        "contract_id": RUNNER_INPUT_CONTRACT_ID,
        "schema_version": SCHEMA_VERSION,
        "run_seed": RUN_SEED,
        "worker_threads": WORKER_THREADS,
        "onestep_decision_limit": ONESTEP_DECISION_LIMIT,
        "roots": [
            {
                "root_index": root_index,
                "generation": context.descriptor.generation,
                "pair_index": context.descriptor.pair_index,
                "root_actor": context.actor,
                "actions": list(context.actions),
                "worlds": [world.serialize() for world in context.sampled_worlds],
            }
            for root_index, context in enumerate(contexts)
        ],
    }
    v34._write_private_json_once(scratch_path, payload)
    input_sha256 = v34._sha256_file(scratch_path)
    try:
        completed = subprocess.run(
            [
                str(Path(build_root) / "duel_evaluation_runner"),
                "--mode",
                RUNNER_MODE,
                "--input",
                str(scratch_path),
                "--policy-bundle",
                str(v34.PARENT_BUNDLE),
            ],
            cwd=ROOT,
            check=False,
            capture_output=True,
            text=True,
        )
    finally:
        scratch_path.unlink(missing_ok=True)
    if completed.returncode != 0:
        raise OneStepTerminalReanalysisProbeError(
            "OneStep terminal C++ rollout failed: " + completed.stderr.strip()
        )
    try:
        output = json.loads(completed.stdout)
    except json.JSONDecodeError as error:
        raise OneStepTerminalReanalysisProbeError(
            "OneStep terminal C++ rollout output is invalid"
        ) from error
    if (
        output.get("contract_id") != RUNNER_OUTPUT_CONTRACT_ID
        or output.get("schema_version") != SCHEMA_VERSION
        or not isinstance(output.get("terminal_returns"), list)
        or not isinstance(output.get("terminal_reasons"), list)
        or not isinstance(output.get("metrics"), dict)
    ):
        raise OneStepTerminalReanalysisProbeError(
            "OneStep terminal C++ rollout contract differs"
        )

    returns = output["terminal_returns"]
    reasons = output["terminal_reasons"]
    results: dict[tuple[int, int, int], tuple[int, str]] = {}
    if len(returns) != len(contexts) or len(reasons) != len(contexts):
        raise OneStepTerminalReanalysisProbeError(
            "OneStep terminal C++ root count differs"
        )
    for root_index, context in enumerate(contexts):
        if (
            len(returns[root_index]) != len(context.actions)
            or len(reasons[root_index]) != len(context.actions)
        ):
            raise OneStepTerminalReanalysisProbeError(
                "OneStep terminal C++ action count differs"
            )
        for action_index in range(len(context.actions)):
            if (
                len(returns[root_index][action_index]) != len(BELIEF_QUANTILES)
                or len(reasons[root_index][action_index])
                != len(BELIEF_QUANTILES)
            ):
                raise OneStepTerminalReanalysisProbeError(
                    "OneStep terminal C++ quantile count differs"
                )
            for quantile_index in range(len(BELIEF_QUANTILES)):
                value = returns[root_index][action_index][quantile_index]
                reason = reasons[root_index][action_index][quantile_index]
                if (
                    value not in (-1, 0, 1)
                    or reason not in v34.TERMINAL_REASON_NAMES.values()
                ):
                    raise OneStepTerminalReanalysisProbeError(
                        "OneStep terminal C++ result lattice differs"
                    )
                results[(root_index, action_index, quantile_index)] = (
                    int(value),
                    str(reason),
                )

    metrics = dict(output["metrics"])
    trace_hash = metrics.get("teacher_trace_hash")
    if (
        metrics.get("trajectories") != len(results)
        or metrics.get("worker_threads") != WORKER_THREADS
        or metrics.get("onestep_decision_limit") != ONESTEP_DECISION_LIMIT
        or metrics.get("teacher_policy_id") != TEACHER_POLICY_ID
        or metrics.get("teacher_policy_hash") != TEACHER_POLICY_HASH
        or metrics.get("actor_value_read") is not False
        or metrics.get("cuda_used") is not True
        or not isinstance(metrics.get("onestep_decisions"), int)
        or int(metrics["onestep_decisions"]) <= 0
        or int(metrics["onestep_decisions"])
        > len(results) * ONESTEP_DECISION_LIMIT
        or not isinstance(metrics.get("parent_policy_decisions"), int)
        or int(metrics["parent_policy_decisions"]) <= 0
        or not isinstance(metrics.get("parent_inference_batches"), int)
        or int(metrics["parent_inference_batches"]) <= 0
        or not isinstance(metrics.get("parent_inference_rows"), int)
        or int(metrics["parent_inference_rows"])
        != int(metrics["parent_policy_decisions"])
        or metrics.get("parent_fixed_batch_size") != 256
        or metrics.get("parent_illegal_mask_exact") is not True
        or metrics.get("parent_policy_parity_exact") is not True
        or not isinstance(metrics.get("chance_actions"), int)
        or int(metrics["chance_actions"]) < 0
        or not isinstance(metrics.get("maximum_history"), int)
        or int(metrics["maximum_history"]) <= 0
        or not isinstance(trace_hash, str)
        or len(trace_hash) != 16
        or any(value not in "0123456789abcdef" for value in trace_hash)
        or not isinstance(metrics.get("elapsed_seconds"), (int, float))
        or float(metrics["elapsed_seconds"]) <= 0.0
        or not isinstance(metrics.get("peak_rss_kib"), int)
        or int(metrics["peak_rss_kib"]) <= 0
        or not isinstance(metrics.get("peak_cuda_bytes"), int)
        or int(metrics["peak_cuda_bytes"]) <= 0
    ):
        raise OneStepTerminalReanalysisProbeError(
            "OneStep terminal C++ rollout metrics differ: "
            + json.dumps(metrics, sort_keys=True)
        )
    metrics["input_sha256"] = input_sha256
    return results, metrics


def _partition_roots(
    roots: Sequence[terminal.ReanalyzedRoot], partition: str
) -> tuple[terminal.ReanalyzedRoot, ...]:
    return tuple(
        sorted(
            (root for root in roots if root.partition == partition),
            key=lambda root: (root.generation, root.pair_index),
        )
    )


def _run_once(
    *,
    repetition: int,
    pair_descriptors: Sequence[v34.PairDescriptor],
    sidecars: Mapping[str, object],
    v33_parameters: Mapping[str, object],
    formal_started: float,
    scratch_root: Path,
    build_root: Path,
) -> dict[str, object]:
    import pyspiel

    started = time.monotonic()
    sources, self_play_identity = v34._load_sources()
    game = pyspiel.load_game("seven_wonders_duel")
    initial = game.new_initial_state()
    initial_serialization = initial.serialize()
    if game.deserialize_state(initial_serialization).serialize() != initial_serialization:
        raise OneStepTerminalReanalysisProbeError(
            "OneStep terminal pyspiel round-trip differs"
        )
    descriptors = v34.create_action_descriptors()
    if descriptors.contract_sha256 != v34.EXPECTED_ACTION_DESCRIPTOR_SHA256:
        raise OneStepTerminalReanalysisProbeError(
            "OneStep terminal action descriptor differs"
        )
    action_families = descriptors.kind.detach().cpu().numpy().astype(np.int64)
    if action_families.shape != (v34.ACTION_COUNT,):
        raise OneStepTerminalReanalysisProbeError(
            "OneStep terminal action-family array differs"
        )
    sidecar_descriptors = {
        (
            int(item["generation"]),
            int(item["pair_index"]),
            int(item["seat_swap"]),
        ): item
        for item in sidecars["games"]
    }
    if len(sidecar_descriptors) != len(sidecars["games"]):
        raise OneStepTerminalReanalysisProbeError(
            "OneStep terminal sidecar identities overlap"
        )

    first_context = v34._raw_root_context(
        game=game,
        descriptor=pair_descriptors[0],
        source=sources[pair_descriptors[0].generation],
        sidecar_descriptors=sidecar_descriptors,
        v33_parameters=v33_parameters,
        action_families=action_families,
    )
    first_results, first_rollout = _runner_rollout(
        contexts=(first_context,),
        scratch_path=scratch_root / f"repetition-{repetition}-first-root.json",
        build_root=build_root,
    )
    first_roots = v34._contexts_to_roots((first_context,), first_results)
    first_progress = time.monotonic() - formal_started
    repetition_progress = time.monotonic() - started
    event = {
        "repetition": repetition,
        "roots": 1,
        "trajectories": int(first_rollout["trajectories"]),
        "elapsed_seconds": first_progress,
        "repetition_elapsed_seconds": repetition_progress,
    }
    print(
        json.dumps(
            {"progress": "rapid-v36-first-root", **event}, sort_keys=True
        ),
        flush=True,
    )
    if repetition == 1 and first_progress >= FIRST_PROGRESS_DEADLINE_SECONDS:
        raise OneStepTerminalReanalysisProbeError(
            "OneStep terminal development missed first progress deadline"
        )
    del first_results

    remaining_contexts = tuple(
        v34._raw_root_context(
            game=game,
            descriptor=descriptor,
            source=sources[descriptor.generation],
            sidecar_descriptors=sidecar_descriptors,
            v33_parameters=v33_parameters,
            action_families=action_families,
        )
        for descriptor in pair_descriptors[1:]
    )
    remaining_results, remaining_rollout = _runner_rollout(
        contexts=remaining_contexts,
        scratch_path=scratch_root / f"repetition-{repetition}-remaining.json",
        build_root=build_root,
    )
    remaining_roots = v34._contexts_to_roots(
        remaining_contexts, remaining_results
    )
    outcome_free_roots = first_roots + remaining_roots
    if len(outcome_free_roots) != sum(EXPECTED_PARTITION_ROOTS.values()):
        raise OneStepTerminalReanalysisProbeError(
            "OneStep terminal teacher root count differs"
        )

    provisional_update = terminal.build_partition(
        "update",
        _partition_roots(outcome_free_roots, "update"),
        outcomes_bound=False,
    )
    scale, scale_fit = terminal.fit_tilt_scale(provisional_update)
    bound_roots = v34._read_outcomes(outcome_free_roots)
    partitions = {
        name: terminal.build_partition(name, _partition_roots(bound_roots, name))
        for name in ("update", "control", "audit")
    }
    v33_scale = float(v33_parameters["scale"])
    update_report, _ = terminal.evaluate_partition(
        partitions["update"], scale=scale, v33_scale=v33_scale
    )
    control_report, control_arrays = terminal.evaluate_partition(
        partitions["control"], scale=scale, v33_scale=v33_scale
    )
    audit_report, audit_arrays = terminal.evaluate_partition(
        partitions["audit"], scale=scale, v33_scale=v33_scale
    )
    combined = terminal.combine_evaluations(control_arrays, audit_arrays)
    elapsed = time.monotonic() - started
    reason_counts = Counter(
        reason
        for root in bound_roots
        for action_reasons in root.terminal_reasons
        for reason in action_reasons
    )
    source_reason_counts = Counter(root.source_terminal_reason for root in bound_roots)
    unique_world_histogram = Counter(root.unique_worlds for root in bound_roots)
    root_actions = sum(len(root.actions) for root in bound_roots)
    trajectories = root_actions * len(BELIEF_QUANTILES)
    unique_worlds = sum(root.unique_worlds for root in bound_roots)
    repeated_quantiles = sum(root.repeated_quantiles for root in bound_roots)
    rollout = {
        key: int(first_rollout[key]) + int(remaining_rollout[key])
        for key in (
            "trajectories",
            "onestep_decisions",
            "parent_policy_decisions",
            "parent_inference_batches",
            "parent_inference_rows",
            "chance_actions",
        )
    }
    rollout.update(
        {
            "maximum_history": max(
                int(first_rollout["maximum_history"]),
                int(remaining_rollout["maximum_history"]),
            ),
            "worker_threads": WORKER_THREADS,
            "onestep_decision_limit": ONESTEP_DECISION_LIMIT,
            "teacher_policy_id": TEACHER_POLICY_ID,
            "teacher_policy_hash": TEACHER_POLICY_HASH,
            "parent_bundle_sha256": PARENT_BUNDLE_SHA256,
            "parent_model_sha256": PARENT_MODEL_SHA256,
            "parent_fixed_batch_size": 256,
            "parent_illegal_mask_exact": bool(
                first_rollout["parent_illegal_mask_exact"]
                and remaining_rollout["parent_illegal_mask_exact"]
            ),
            "parent_policy_parity_exact": bool(
                first_rollout["parent_policy_parity_exact"]
                and remaining_rollout["parent_policy_parity_exact"]
            ),
            "teacher_trace_sha256": semantic_sha256(
                [
                    first_rollout["teacher_trace_hash"],
                    remaining_rollout["teacher_trace_hash"],
                ]
            ),
            "actor_value_read": False,
            "cuda_used": True,
            "input_sha256": [
                first_rollout["input_sha256"],
                remaining_rollout["input_sha256"],
            ],
        }
    )
    if rollout["trajectories"] != trajectories:
        raise OneStepTerminalReanalysisProbeError(
            "OneStep terminal trajectory total differs"
        )
    terminal_payload = np.asarray(
        [
            value
            for root in bound_roots
            for action_returns in root.terminal_returns
            for value in action_returns
        ],
        dtype=np.int8,
    )
    result = {
        "repetition": repetition,
        "recipe": {
            "run_seed": RUN_SEED,
            "belief_quantiles": list(BELIEF_QUANTILES),
            "worker_threads": WORKER_THREADS,
            "onestep_decision_limit": ONESTEP_DECISION_LIMIT,
            "teacher_policy_id": TEACHER_POLICY_ID,
            "teacher_policy_hash": TEACHER_POLICY_HASH,
            "parent_bundle_sha256": PARENT_BUNDLE_SHA256,
            "parent_model_sha256": PARENT_MODEL_SHA256,
            "chance_schedule_id": CHANCE_SCHEDULE_ID,
            "target_kl": scale_fit["target_kl"],
            "bisection_steps": scale_fit["bisection_steps"],
            "root_selector": "sha256-minimum-v1",
            "continuation": "four-onestep-decisions-then-v6-terminal-v1",
            "actor_value_read": False,
            "source_outcome_teacher": False,
            "cross_trajectory_cache": False,
        },
        "inputs": {
            "self_play_sha256": self_play_identity,
            "action_descriptor_sha256": descriptors.contract_sha256,
        },
        "counts": {
            "roots": len(bound_roots),
            "root_actions": root_actions,
            "belief_quantiles": len(bound_roots) * len(BELIEF_QUANTILES),
            "unique_worlds": unique_worlds,
            "repeated_quantiles": repeated_quantiles,
            "unique_world_histogram": {
                str(key): value
                for key, value in sorted(unique_world_histogram.items())
            },
            "trajectories": trajectories,
            "partition_roots": {
                name: len(partitions[name].roots)
                for name in ("update", "control", "audit")
            },
            "terminal_reasons": dict(sorted(reason_counts.items())),
            "source_terminal_reasons": dict(sorted(source_reason_counts.items())),
        },
        "hashes": {
            "root_identity": {
                name: partitions[name].identity_sha256
                for name in ("update", "control", "audit")
            },
            "terminal_returns_sha256": terminal.sha256_array(terminal_payload),
            "teacher_trace_sha256": rollout["teacher_trace_sha256"],
            "scale_sha256": terminal.sha256_array(
                np.asarray([scale], dtype="<f8")
            ),
            "v33_direction_sha256": v34.EXPECTED_V33_DIRECTION_SHA256,
        },
        "scale_fit": scale_fit,
        "update": update_report,
        "control": control_report,
        "audit": audit_report,
        "combined": combined,
        "rollout": rollout,
        "teacher_identity": {
            "exact": True,
            "policy_id": TEACHER_POLICY_ID,
            "policy_hash": TEACHER_POLICY_HASH,
            "actor_value_read": False,
            "both_actors": True,
            "parent_policy_parity_exact": rollout[
                "parent_policy_parity_exact"
            ],
        },
        "outcome_isolation": {
            "root_selection_outcome_free": True,
            "teacher_outcome_free": True,
            "scale_frozen_before_pair_terminal": True,
            "source_actual_world_excluded": True,
            "v34_per_root_payload_read": False,
        },
        "information_boundary_exact": True,
        "progress_events": [event],
        "first_progress_seconds": first_progress,
        "elapsed_seconds": elapsed,
        "runner_elapsed_seconds": [
            float(first_rollout["elapsed_seconds"]),
            float(remaining_rollout["elapsed_seconds"]),
        ],
        "runner_peak_rss_kib": max(
            int(first_rollout["peak_rss_kib"]),
            int(remaining_rollout["peak_rss_kib"]),
        ),
        "runner_peak_cuda_bytes": max(
            int(first_rollout["peak_cuda_bytes"]),
            int(remaining_rollout["peak_cuda_bytes"]),
        ),
        "peak_rss_kib": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
    }
    del (
        remaining_results,
        remaining_contexts,
        first_context,
        outcome_free_roots,
        bound_roots,
        provisional_update,
        partitions,
    )
    return result


def run_development(*, output: Path, build_root: Path) -> int:
    import torch

    output = Path(output).resolve()
    if output != DEFAULT_OUTPUT.resolve():
        raise OneStepTerminalReanalysisProbeError(
            "OneStep terminal output differs from preregistration"
        )
    if output.exists():
        raise OneStepTerminalReanalysisProbeError(
            "OneStep terminal output exists"
        )
    if not torch.cuda.is_available():
        raise OneStepTerminalReanalysisProbeError(
            "OneStep terminal pinned DGX runtime requires CUDA visibility"
        )
    source = v34._source_identity()
    build = v34._build_identity(build_root)
    started = time.monotonic()
    building = output.with_name(f"{output.name}.building-{os.getpid()}")
    if building.exists():
        raise OneStepTerminalReanalysisProbeError(
            "stale OneStep terminal build root exists"
        )
    building.mkdir(parents=True, mode=0o700)
    building.chmod(0o700)
    try:
        pair_split, sidecars, v33_parameters, parent = v34._load_frozen_inputs()
        pairs = v34._pair_descriptors(pair_split)
        first = _run_once(
            repetition=1,
            pair_descriptors=pairs,
            sidecars=sidecars,
            v33_parameters=v33_parameters,
            formal_started=started,
            scratch_root=building,
            build_root=build_root,
        )
        second = _run_once(
            repetition=2,
            pair_descriptors=pairs,
            sidecars=sidecars,
            v33_parameters=v33_parameters,
            formal_started=started,
            scratch_root=building,
            build_root=build_root,
        )
        reproducible = reproducible_view(first) == reproducible_view(second)
        elapsed = time.monotonic() - started
        integrity = bool(
            first["information_boundary_exact"]
            and first["teacher_identity"]["exact"]
            and first["teacher_identity"]["both_actors"]
            and not first["teacher_identity"]["actor_value_read"]
            and first["rollout"]["worker_threads"] == WORKER_THREADS
            and first["rollout"]["teacher_policy_hash"] == TEACHER_POLICY_HASH
            and first["rollout"]["teacher_policy_id"] == TEACHER_POLICY_ID
            and first["rollout"]["onestep_decision_limit"]
            == ONESTEP_DECISION_LIMIT
            and first["rollout"]["parent_bundle_sha256"]
            == PARENT_BUNDLE_SHA256
            and first["rollout"]["parent_model_sha256"]
            == PARENT_MODEL_SHA256
            and first["rollout"]["parent_illegal_mask_exact"]
            and first["rollout"]["parent_policy_parity_exact"]
            and not first["rollout"]["actor_value_read"]
            and first["rollout"]["cuda_used"]
            and first["rollout"]["maximum_history"] <= 1024
            and all(first["outcome_isolation"].values())
            and first["counts"]["roots"]
            == sum(EXPECTED_PARTITION_ROOTS.values())
            and first["counts"]["trajectories"]
            == first["rollout"]["trajectories"]
            and first["counts"]["partition_roots"]
            == EXPECTED_PARTITION_ROOTS
        )
        gates = development_gates(
            update=first["update"],
            control=first["control"],
            audit=first["audit"],
            combined=first["combined"],
            update_kl=float(first["scale_fit"]["update_macro_kl"]),
            reproducible=reproducible,
            integrity=integrity,
            within_deadline=elapsed < TOTAL_DEADLINE_SECONDS,
            first_progress_within_deadline=float(first["first_progress_seconds"])
            < FIRST_PROGRESS_DEADLINE_SECONDS,
        )
        if elapsed >= TOTAL_DEADLINE_SECONDS:
            raise OneStepTerminalReanalysisProbeError(
                "OneStep terminal development exceeded deadline"
            )
        verdict = "GO" if gates["passed"] else "NO-GO"
        inputs = {
            "pair_split_sha256": pair_split["manifest_sha256"],
            "pair_split_file_sha256": v34.EXPECTED_PAIR_SPLIT_FILE_SHA256,
            "sidecar_sha256": sidecars["manifest_sha256"],
            "sidecar_file_sha256": v34.EXPECTED_SIDECAR_FILE_SHA256,
            "self_play_sha256": {
                str(generation): v34.EXPECTED_SELF_PLAY_SHA256[generation]
                for generation in GENERATIONS
            },
            "v33_report_sha256": v34.EXPECTED_V33_REPORT_SHA256,
            "v33_report_file_sha256": v34.EXPECTED_V33_REPORT_FILE_SHA256,
            "v33_direction_sha256": v34.EXPECTED_V33_DIRECTION_SHA256,
            "action_descriptor_sha256": v34.EXPECTED_ACTION_DESCRIPTOR_SHA256,
            "teacher_policy_id": TEACHER_POLICY_ID,
            "teacher_policy_hash": TEACHER_POLICY_HASH,
            "parent_bundle_sha256": parent["bundle_sha256"],
            "parent_manifest_file_sha256": (
                v34.EXPECTED_PARENT_MANIFEST_FILE_SHA256
            ),
            "parent_model_sha256": parent["model"]["sha256"],
            "v34_per_root_payload_read": False,
        }
        report = {
            "contract_id": REPORT_CONTRACT_ID,
            "schema_version": SCHEMA_VERSION,
            "mechanism_contract_id": CONTRACT_ID,
            **source,
            "verdict": verdict,
            "candidate_use": (
                "new-onestep-terminal-teacher-ticket-only"
                if verdict == "GO"
                else "forbidden"
            ),
            "selected": None,
            "runtime": {
                "image": PINNED_IMAGE,
                "image_id": PINNED_IMAGE_ID,
                "numeric_runtime": (
                    "cpu-one-step-prefix-cpp20-cuda-fp32-v6-terminal"
                ),
                "device": torch.cuda.get_device_name(0),
                "cpu_workers": WORKER_THREADS,
                "peak_cuda_bytes": max(
                    int(first["runner_peak_cuda_bytes"]),
                    int(second["runner_peak_cuda_bytes"]),
                ),
                "process_peak_rss_kib": resource.getrusage(
                    resource.RUSAGE_SELF
                ).ru_maxrss,
                "runner_peak_rss_kib": max(
                    int(first["runner_peak_rss_kib"]),
                    int(second["runner_peak_rss_kib"]),
                ),
                "cgroup_memory_peak_bytes": v34._cgroup_memory_peak(),
                "snapshot": runtime_snapshot(),
                "build": build,
            },
            "inputs": inputs,
            "repetitions": [first, second],
            "reproducible": reproducible,
            "integrity": integrity,
            "gates": gates,
            "first_progress_seconds": first["first_progress_seconds"],
            "first_progress_deadline_seconds": FIRST_PROGRESS_DEADLINE_SECONDS,
            "fresh_strength_roots_read": False,
            "forbidden_inputs_read": [],
            "recovery_heldout_read": False,
            "selection_validation_test_read": False,
            "elapsed_seconds": elapsed,
            "deadline_seconds": TOTAL_DEADLINE_SECONDS,
        }
        report["report_sha256"] = semantic_sha256(report)
        v34._write_private_json_once(building / "report.json", report)
        if [path.name for path in building.iterdir()] != ["report.json"]:
            raise OneStepTerminalReanalysisProbeError(
                "OneStep terminal output contains extra files"
            )
        output.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
        output.parent.chmod(0o700)
        os.rename(building, output)
        print(
            json.dumps(
                {
                    "ok": True,
                    "verdict": verdict,
                    "output": str(output),
                    "report_sha256": report["report_sha256"],
                    "reproducible": reproducible,
                    "elapsed_seconds": elapsed,
                },
                sort_keys=True,
            ),
            flush=True,
        )
        return 0 if verdict == "GO" else 2
    except BaseException:
        if building.exists():
            shutil.rmtree(building)
        raise


def main() -> int:
    parser = argparse.ArgumentParser(
        description=(
            "Run the preregistered Rapid v36 OneStep information-set "
            "terminal reanalysis development."
        )
    )
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--build-root", type=Path, default=DEFAULT_BUILD_ROOT)
    arguments = parser.parse_args()
    return run_development(output=arguments.output, build_root=arguments.build_root)


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except (
        terminal.TerminalReanalysisError,
        v34.TerminalReanalysisProbeError,
        OneStepTerminalReanalysisError,
        OneStepTerminalReanalysisProbeError,
    ) as error:
        print(json.dumps({"ok": False, "error": str(error)}, sort_keys=True))
        raise SystemExit(1) from error
