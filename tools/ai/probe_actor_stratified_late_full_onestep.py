#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import os
import resource
import shutil
import sys
import time
from collections import Counter
from pathlib import Path
from typing import Mapping, Sequence


ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


from tools.ai import probe_information_set_terminal_reanalysis as v34  # noqa: E402
from tools.ai import probe_late_full_onestep_improvement as base  # noqa: E402
from tools.ai.neural_search import late_full_onestep_improvement as v39  # noqa: E402
from tools.ai.neural_search.actor_stratified_late_full_onestep import (  # noqa: E402
    CONTRACT_ID,
    EXPECTED_ROOTS,
    FIRST_PROGRESS_DEADLINE_SECONDS,
    GENERATIONS,
    REPORT_CONTRACT_ID,
    ROOT_IDENTITY_SHA256,
    SCHEMA_VERSION,
    TOTAL_DEADLINE_SECONDS,
    WORLD_SUPPORT,
    ActorStratifiedLateFullOneStepError,
    select_pair_descriptors,
    target_actor,
)
from tools.ai.neural_search.runtime import runtime_snapshot  # noqa: E402
from tools.ai.neural_search.split import semantic_sha256  # noqa: E402


DEFAULT_OUTPUT = ROOT / (
    "artifacts/ai-training/"
    "rapid-v40-actor-stratified-late-full-onestep/qualification-v1"
)
DEFAULT_BUILD_ROOT = Path("/workspace/build")


class ActorStratifiedLateFullOneStepProbeError(RuntimeError):
    pass


def _late_root_actor(
    descriptor: v34.PairDescriptor, source: base.PolicySourceGeneration
) -> int:
    seat_swap = int(descriptor.source_game["seat_swap"])
    source_game = source.games.get((descriptor.pair_index, seat_swap))
    if source_game is None:
        raise ActorStratifiedLateFullOneStepProbeError("v40 source game is absent")
    row_start = int(source_game["row_start"])
    decisions = int(source_game["decisions"])
    branching = tuple(
        local
        for local in range(decisions)
        if int(source.offsets[row_start + local + 1])
        - int(source.offsets[row_start + local])
        > 1
    )
    if len(branching) < 2:
        raise ActorStratifiedLateFullOneStepProbeError(
            "v40 source has fewer than two branching decisions"
        )
    actor = int(source.actor[row_start + branching[-2]])
    if actor not in (0, 1):
        raise ActorStratifiedLateFullOneStepProbeError("v40 source actor differs")
    return actor


def _root_actor_map(
    descriptors: Sequence[v34.PairDescriptor],
    sources: Mapping[int, base.PolicySourceGeneration],
) -> dict[tuple[str, int, int], int]:
    result = {
        (
            descriptor.partition,
            descriptor.generation,
            descriptor.pair_index,
        ): _late_root_actor(descriptor, sources[descriptor.generation])
        for descriptor in descriptors
    }
    if len(result) != len(descriptors):
        raise ActorStratifiedLateFullOneStepProbeError(
            "v40 source actor identities overlap"
        )
    return result


def _run_once(
    *,
    repetition: int,
    pair_descriptors: Sequence[v34.PairDescriptor],
    formal_started: float,
    scratch_root: Path,
    build_root: Path,
) -> dict[str, object]:
    import pyspiel

    sources, source_identities = base._load_policy_sources()
    game = pyspiel.load_game("seven_wonders_duel")
    contexts = tuple(
        base._root_context(
            game=game,
            descriptor=descriptor,
            source=sources[descriptor.generation],
        )
        for descriptor in pair_descriptors
    )
    if Counter(context.actor for context in contexts) != Counter({0: 6, 1: 6}):
        raise ActorStratifiedLateFullOneStepProbeError(
            "v40 frozen roots do not have actor 0/1 = 6/6"
        )
    if any(
        context.actor
        != target_actor(context.descriptor.partition, context.descriptor.generation)
        for context in contexts
    ):
        raise ActorStratifiedLateFullOneStepProbeError(
            "v40 reconstructed actor differs from target"
        )
    roots: list[dict[str, object]] = []
    first_progress_seconds: float | None = None
    for root_index, context in enumerate(contexts):
        root = base._runner_root(
            context=context,
            scratch_path=scratch_root
            / f"repetition-{repetition}-root-{root_index:02d}.json",
            build_root=build_root,
            timeout_seconds=base._runner_timeout(
                formal_started=formal_started,
                repetition=repetition,
                root_index=root_index,
            ),
        )
        root["target_actor"] = target_actor(
            context.descriptor.partition, context.descriptor.generation
        )
        roots.append(root)
        if repetition == 1 and root_index == 0:
            first_progress_seconds = time.monotonic() - formal_started
            if first_progress_seconds >= FIRST_PROGRESS_DEADLINE_SECONDS:
                raise ActorStratifiedLateFullOneStepProbeError(
                    "v40 missed the first-root progress deadline"
                )
            print(
                json.dumps(
                    {
                        "progress": "rapid-v40-first-root",
                        "elapsed_seconds": first_progress_seconds,
                        "improvement": root["improvement"],
                        "q_range": root["q_range"],
                    },
                    sort_keys=True,
                ),
                flush=True,
            )
    if repetition == 1 and first_progress_seconds is None:
        raise ActorStratifiedLateFullOneStepProbeError(
            "v40 first-root progress is absent"
        )
    return {
        "repetition": repetition,
        "inputs": {
            "root_identity_sha256": ROOT_IDENTITY_SHA256,
            "self_play_sha256": source_identities,
        },
        "counts": {
            "roots": len(roots),
            "worlds": len(roots) * WORLD_SUPPORT,
            "actors": dict(
                sorted(Counter(str(root["actor"]) for root in roots).items())
            ),
            "trajectories": sum(int(root["runner"]["trajectories"]) for root in roots),
        },
        "roots": roots,
        "first_progress_seconds": first_progress_seconds,
        "sampled_support_complete_by_definition": True,
        "globally_information_set_closed": False,
        "input_isolation_exact": True,
        "outcome_isolation": dict(v39.OUTCOME_ISOLATION_CONTRACT),
        "runner_peak_rss_kib": max(
            int(root["runner"]["peak_rss_kib"]) for root in roots
        ),
    }


def run_qualification(*, output: Path, build_root: Path) -> int:
    output = Path(output).resolve()
    if output != DEFAULT_OUTPUT.resolve():
        raise ActorStratifiedLateFullOneStepProbeError(
            "v40 output differs from preregistration"
        )
    if output.exists():
        raise ActorStratifiedLateFullOneStepProbeError("v40 output exists")
    if not base._network_isolated():
        raise ActorStratifiedLateFullOneStepProbeError(
            "v40 qualification requires an isolated network namespace"
        )
    source = v34._source_identity()
    build = base._build_identity(build_root)
    started = time.monotonic()
    building = output.with_name(f"{output.name}.building-{os.getpid()}")
    if building.exists():
        raise ActorStratifiedLateFullOneStepProbeError("stale v40 building root exists")
    output.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
    output.parent.chmod(0o700)
    building.mkdir(mode=0o700)
    building.chmod(0o700)
    try:
        pair_split = v34._sealed_json(
            v34.PAIR_SPLIT_PATH,
            expected_semantic=v34.EXPECTED_PAIR_SPLIT_SHA256,
            expected_file=v34.EXPECTED_PAIR_SPLIT_FILE_SHA256,
        )
        all_descriptors = v34._pair_descriptors(pair_split)
        selection_sources, _ = base._load_policy_sources()
        actors = _root_actor_map(all_descriptors, selection_sources)
        pair_descriptors = select_pair_descriptors(all_descriptors, actors=actors)
        first = _run_once(
            repetition=1,
            pair_descriptors=pair_descriptors,
            formal_started=started,
            scratch_root=building,
            build_root=build_root,
        )
        second = _run_once(
            repetition=2,
            pair_descriptors=pair_descriptors,
            formal_started=started,
            scratch_root=building,
            build_root=build_root,
        )
        reproducible = v39.reproducible_view(first) == v39.reproducible_view(second)
        elapsed = time.monotonic() - started
        integrity = bool(
            first["counts"]["roots"] == EXPECTED_ROOTS
            and first["counts"]["worlds"] == EXPECTED_ROOTS * WORLD_SUPPORT
            and first["counts"]["actors"] == {"0": 6, "1": 6}
            and first["inputs"]["root_identity_sha256"] == ROOT_IDENTITY_SHA256
            and first["sampled_support_complete_by_definition"]
            and not first["globally_information_set_closed"]
            and first["input_isolation_exact"]
            and first["outcome_isolation"] == v39.OUTCOME_ISOLATION_CONTRACT
            and all(
                root["actor"] == root["target_actor"]
                and root["information_boundary_exact"]
                and root["sampled_support_complete_by_definition"]
                and not root["globally_information_set_closed"]
                and len(root["hashes"]["world_sha256"]) == WORLD_SUPPORT
                and root["runner"]["teacher_policy_hash"]
                == base.EXPECTED_ONESTEP_POLICY_HASH
                and not root["runner"]["cuda_used"]
                for root in first["roots"]
            )
            and not any(building.iterdir())
        )
        within_deadline = elapsed < TOTAL_DEADLINE_SECONDS
        first_progress_within_deadline = (
            float(first["first_progress_seconds"]) < FIRST_PROGRESS_DEADLINE_SECONDS
        )
        gates = v39.qualification_gates(
            roots=first["roots"],
            reproducible=reproducible,
            integrity=integrity,
            within_deadline=within_deadline,
            first_progress_within_deadline=first_progress_within_deadline,
        )
        base._require_valid_qualification(
            reproducible=reproducible,
            integrity=integrity,
            within_deadline=within_deadline,
            first_progress_within_deadline=first_progress_within_deadline,
        )
        verdict = "GO" if gates["go"] else "NO-GO"
        report = {
            "contract_id": REPORT_CONTRACT_ID,
            "schema_version": SCHEMA_VERSION,
            "mechanism_contract_id": CONTRACT_ID,
            **source,
            "verdict": verdict,
            "candidate_use": (
                "fresh-current-parent-late-improvement-ticket-only"
                if verdict == "GO"
                else "forbidden"
            ),
            "selected": None,
            "runtime": {
                "image": base.PINNED_IMAGE,
                "image_id": base.PINNED_IMAGE_ID,
                "numeric_runtime": "cpu-full-onestep-terminal",
                "network_isolated": True,
                "service_mutation_attempted": False,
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
            "inputs": {
                "pair_split_sha256": pair_split["manifest_sha256"],
                "pair_split_file_sha256": v34.EXPECTED_PAIR_SPLIT_FILE_SHA256,
                "root_identity_sha256": ROOT_IDENTITY_SHA256,
                "self_play_sha256": {
                    str(generation): v34.EXPECTED_SELF_PLAY_SHA256[generation]
                    for generation in GENERATIONS
                },
                "policy_source_fields": list(base.PolicySourceGeneration.ALLOWED_FILES),
                "source_visit_counts_mapped": False,
                "source_terminal_return_read": False,
                "source_terminal_return_hashed": False,
                "source_terminal_return_mapped": False,
            },
            "repetitions": [first, second],
            "reproducible": reproducible,
            "integrity": integrity,
            "gates": gates,
            "first_progress_seconds": first["first_progress_seconds"],
            "first_progress_deadline_seconds": FIRST_PROGRESS_DEADLINE_SECONDS,
            "elapsed_seconds": elapsed,
            "deadline_seconds": TOTAL_DEADLINE_SECONDS,
            "fresh_strength_roots_read": False,
            "forbidden_inputs_read": [],
            "recovery_heldout_read": False,
            "selection_validation_test_read": False,
        }
        report["report_sha256"] = semantic_sha256(report)
        v34._write_private_json_once(building / "report.json", report)
        if [path.name for path in building.iterdir()] != ["report.json"]:
            raise ActorStratifiedLateFullOneStepProbeError(
                "v40 output contains extra files"
            )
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
            "Run preregistered Rapid v40 actor-stratified full-OneStep qualification."
        )
    )
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--build-root", type=Path, default=DEFAULT_BUILD_ROOT)
    arguments = parser.parse_args()
    return run_qualification(output=arguments.output, build_root=arguments.build_root)


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except (
        ActorStratifiedLateFullOneStepError,
        ActorStratifiedLateFullOneStepProbeError,
        base.LateFullOneStepImprovementProbeError,
        v39.LateFullOneStepImprovementError,
        v34.TerminalReanalysisProbeError,
    ) as error:
        print(json.dumps({"ok": False, "error": str(error)}, sort_keys=True))
        raise SystemExit(1) from error
