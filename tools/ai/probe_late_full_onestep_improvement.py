#!/usr/bin/env python3
from __future__ import annotations

import argparse
import dataclasses
import hashlib
import json
import math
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
from tools.ai.neural_search.bundle import INFORMATION_STATE_SIZE  # noqa: E402
from tools.ai.neural_search.late_full_onestep_improvement import (  # noqa: E402
    BELIEF_QUANTILES,
    CONTRACT_ID,
    EXPECTED_ROOTS,
    FIRST_PROGRESS_DEADLINE_SECONDS,
    GENERATIONS,
    OUTCOME_ISOLATION_CONTRACT,
    REPORT_CONTRACT_ID,
    ROOT_IDENTITY_SHA256,
    RUNNER_INPUT_CONTRACT_ID,
    RUNNER_MODE,
    RUNNER_OUTPUT_CONTRACT_ID,
    RUN_SEED,
    SCHEMA_VERSION,
    TOTAL_DEADLINE_SECONDS,
    WORKER_THREADS,
    WORLD_SUPPORT,
    LateFullOneStepImprovementError,
    qualification_gates,
    reproducible_view,
    root_metrics,
    select_pair_descriptors,
)
from tools.ai.neural_search.runtime import runtime_snapshot  # noqa: E402
from tools.ai.neural_search.split import semantic_sha256  # noqa: E402


PINNED_IMAGE = "seven-wonders-duel-dgx:25.11-v1"
PINNED_IMAGE_ID = (
    "sha256:5eaae3d547b5b7fcb2e3bffb47eb51b320ca3f4ea639cec9fead199c3444fa13"
)
DEFAULT_OUTPUT = ROOT / (
    "artifacts/ai-training/rapid-v39-late-full-onestep/qualification-v1"
)
DEFAULT_BUILD_ROOT = Path("/workspace/build")
EXPECTED_ONESTEP_POLICY_HASH = "770259415840d80e"


class LateFullOneStepImprovementProbeError(RuntimeError):
    pass


@dataclasses.dataclass(frozen=True)
class RootContext:
    descriptor: v34.PairDescriptor
    actor: int
    age: int
    decision_index: int
    branching_index: int
    actions: tuple[int, ...]
    information_string_sha256: str
    information_tensor_sha256: str
    legal_actions_sha256: str
    conditional_root: str
    worlds: tuple[str, ...]
    world_sha256: tuple[str, ...]
    world_support_sha256: str


class PolicySourceGeneration:
    """Maps only fields needed to reconstruct a late information boundary."""

    ALLOWED_FILES = (
        "information_state",
        "actor",
        "visit_offsets",
        "visit_actions",
    )

    def __init__(
        self,
        generation: int,
        manifest: Mapping[str, object],
        *,
        root: Path | None = None,
    ) -> None:
        self.generation = generation
        self.root = v34._generation_root(generation) if root is None else Path(root)
        shard = manifest["training_shard"]
        rows = int(shard["rows"])
        entries = int(shard["visit_entries"])
        files = shard["files"]
        required = (*self.ALLOWED_FILES, "visit_counts", "terminal_return")
        if not all(name in files for name in required):
            raise LateFullOneStepImprovementProbeError("v39 source shard fields differ")
        for name in self.ALLOWED_FILES:
            descriptor = files[name]
            path = self.root / str(descriptor["file"])
            v34._private_file(path)
            if (
                path.stat().st_size != int(descriptor["bytes"])
                or v34._sha256_file(path) != descriptor["sha256"]
            ):
                raise LateFullOneStepImprovementProbeError(
                    f"v39 policy source field differs: {name}"
                )
        self.information = np.memmap(
            self.root / files["information_state"]["file"],
            dtype="<i2",
            mode="r",
            shape=(rows, INFORMATION_STATE_SIZE),
        )
        self.actor = np.memmap(
            self.root / files["actor"]["file"],
            dtype="i1",
            mode="r",
            shape=(rows,),
        )
        self.offsets = np.memmap(
            self.root / files["visit_offsets"]["file"],
            dtype="<i8",
            mode="r",
            shape=(rows + 1,),
        )
        self.actions = np.memmap(
            self.root / files["visit_actions"]["file"],
            dtype="<i4",
            mode="r",
            shape=(entries,),
        )
        self.games = {
            (int(game["pair_index"]), int(game["seat_swap"])): game
            for game in shard["games"]
        }


def _load_policy_sources() -> tuple[dict[int, PolicySourceGeneration], dict[str, str]]:
    sources: dict[int, PolicySourceGeneration] = {}
    identities: dict[str, str] = {}
    for generation in GENERATIONS:
        path = v34._generation_root(generation) / "manifest.json"
        manifest = v34._sealed_json(
            path,
            expected_semantic=v34.EXPECTED_SELF_PLAY_SHA256[generation],
            expected_file=v34.EXPECTED_SELF_PLAY_MANIFEST_FILE_SHA256[generation],
        )
        if (
            manifest.get("collection_generation") != generation
            or manifest.get("source_bundle_sha256")
            != v34.EXPECTED_SOURCE_BUNDLES[generation]
        ):
            raise LateFullOneStepImprovementProbeError(
                f"v39 self-play generation {generation} differs"
            )
        sources[generation] = PolicySourceGeneration(generation, manifest)
        identities[str(generation)] = str(manifest["manifest_sha256"])
    return sources, identities


def _sha256_text(value: str) -> str:
    return hashlib.sha256(value.encode("utf-8")).hexdigest()


def _sha256_information(value: np.ndarray) -> str:
    canonical = np.asarray(value, dtype="<i2")
    if canonical.shape != (INFORMATION_STATE_SIZE,):
        raise LateFullOneStepImprovementProbeError(
            "v39 information tensor shape differs"
        )
    return hashlib.sha256(canonical.tobytes(order="C")).hexdigest()


def _canonical_worlds(values: Sequence[str]) -> tuple[tuple[str, ...], tuple[str, ...]]:
    if len(values) != WORLD_SUPPORT or len(set(values)) != WORLD_SUPPORT:
        raise LateFullOneStepImprovementProbeError(
            "v39 sampled support is not 16 unique worlds"
        )
    ordered = tuple(
        sorted(
            values,
            key=lambda value: (
                hashlib.sha256(value.encode("utf-8")).digest(),
                value.encode("utf-8"),
            ),
        )
    )
    return ordered, tuple(_sha256_text(value) for value in ordered)


def _root_context_at_branching_offset(
    *,
    game: object,
    descriptor: v34.PairDescriptor,
    source: PolicySourceGeneration,
    branching_offset: int,
) -> RootContext:
    if branching_offset >= 0:
        raise LateFullOneStepImprovementProbeError(
            "v39 branching offset must be negative"
        )
    seat_swap = int(descriptor.source_game["seat_swap"])
    source_game = source.games.get((descriptor.pair_index, seat_swap))
    if (
        source_game is None
        or int(source_game["root_seed"]) != descriptor.root_seed
        or int(source_game["row_start"])
        != int(descriptor.source_game["source_row_start"])
        or int(source_game["decisions"]) != int(descriptor.source_game["decisions"])
    ):
        raise LateFullOneStepImprovementProbeError("v39 source game shard differs")
    row_start = int(source_game["row_start"])
    decisions = int(source_game["decisions"])
    branching = tuple(
        local
        for local in range(decisions)
        if int(source.offsets[row_start + local + 1])
        - int(source.offsets[row_start + local])
        > 1
    )
    if len(branching) < abs(branching_offset):
        raise LateFullOneStepImprovementProbeError(
            "v39 source has too few branching decisions"
        )
    selected_decision = branching[branching_offset]
    selected_branching_index = len(branching) + branching_offset
    raw_path = v34._generation_root(descriptor.generation) / str(
        descriptor.source_game["file"]
    )
    v34._private_file(raw_path)
    if raw_path.stat().st_size != int(descriptor.source_game["bytes"]):
        raise LateFullOneStepImprovementProbeError("v39 raw source size differs")

    state = game.new_initial_state()
    selected_label: Mapping[str, object] | None = None
    branch_ordinal = 0
    with raw_path.open("r", encoding="utf-8") as stream:
        header = json.loads(next(stream))
        if (
            header.get("kind") != "header"
            or header.get("root_seed") != descriptor.root_seed
            or header.get("seat_swap") != seat_swap
            or header.get("generation") != descriptor.generation - 1
        ):
            raise LateFullOneStepImprovementProbeError("v39 raw header differs")
        for local in range(selected_decision + 1):
            v34._advance_source_chance(state, descriptor.root_seed)
            if state.is_terminal() or state.is_chance_node():
                raise LateFullOneStepImprovementProbeError(
                    "v39 replay did not reach a player decision"
                )
            label = json.loads(next(stream))
            actor = int(state.current_player())
            legal = tuple(int(value) for value in state.legal_actions())
            information = np.asarray(
                state.information_state_tensor(actor), dtype=np.int16
            )
            source_row = row_start + local
            visit_start = int(source.offsets[source_row])
            visit_stop = int(source.offsets[source_row + 1])
            shard_actions = tuple(
                int(value) for value in source.actions[visit_start:visit_stop]
            )
            if (
                label.get("kind") != "decision"
                or label.get("decision_index") != local
                or label.get("actor") != actor
                or actor != int(source.actor[source_row])
                or legal != tuple(label.get("legal_action_ids", ()))
                or legal != shard_actions
                or information.shape != (INFORMATION_STATE_SIZE,)
                or not np.array_equal(information, source.information[source_row])
                or information.tolist() != label.get("information_state")
                or int(label.get("branching_index", -1)) != branch_ordinal
            ):
                raise LateFullOneStepImprovementProbeError(
                    "v39 source row alignment differs: "
                    f"g{descriptor.generation}/p{descriptor.pair_index}/d{local}"
                )
            if len(legal) > 1:
                branch_ordinal += 1
            if local == selected_decision:
                selected_label = label
                break
            source_action = int(label.get("chosen_action_id", -1))
            if source_action not in legal:
                raise LateFullOneStepImprovementProbeError(
                    "v39 source prefix chose an illegal action"
                )
            state.apply_action(source_action)
    if (
        selected_label is None
        or selected_decision not in branching
        or int(selected_label["branching_index"]) != selected_branching_index
    ):
        raise LateFullOneStepImprovementProbeError("v39 selected root is absent")

    actor = int(selected_label["actor"])
    actions = tuple(int(value) for value in selected_label["legal_action_ids"])
    if len(actions) < 2 or tuple(sorted(actions)) != actions:
        raise LateFullOneStepImprovementProbeError("v39 selected legal actions differ")
    source_information_string = state.information_state_string(actor)
    source_information_tensor = np.asarray(
        state.information_state_tensor(actor), dtype=np.int16
    )
    sampled_serializations: list[str] = []
    for quantile in BELIEF_QUANTILES:
        calls = 0

        def rng() -> float:
            nonlocal calls
            calls += 1
            return quantile

        sampled = state.resample_from_infostate(actor, rng)
        if (
            calls != 1
            or int(sampled.current_player()) != actor
            or tuple(int(value) for value in sampled.legal_actions()) != actions
            or sampled.information_state_string(actor) != source_information_string
            or np.asarray(
                sampled.information_state_tensor(actor), dtype=np.int16
            ).tolist()
            != source_information_tensor.tolist()
        ):
            raise LateFullOneStepImprovementProbeError(
                "v39 sampled information boundary differs"
            )
        serialization = sampled.serialize()
        restored = game.deserialize_state(serialization)
        if restored.serialize() != serialization:
            raise LateFullOneStepImprovementProbeError(
                "v39 sampled serialization round-trip differs"
            )
        sampled_serializations.append(serialization)
    worlds, world_hashes = _canonical_worlds(sampled_serializations)
    conditional_root = (
        f"{descriptor.partition}:generation-{descriptor.generation}:"
        f"pair-{descriptor.pair_index}:seat-{seat_swap}:decision-{selected_decision}"
    )
    return RootContext(
        descriptor=descriptor,
        actor=actor,
        age=int(source.information[row_start + selected_decision, 6]),
        decision_index=selected_decision,
        branching_index=selected_branching_index,
        actions=actions,
        information_string_sha256=_sha256_text(source_information_string),
        information_tensor_sha256=_sha256_information(source_information_tensor),
        legal_actions_sha256=semantic_sha256(list(actions)),
        conditional_root=conditional_root,
        worlds=worlds,
        world_sha256=world_hashes,
        world_support_sha256=semantic_sha256(list(world_hashes)),
    )


def _root_context(
    *,
    game: object,
    descriptor: v34.PairDescriptor,
    source: PolicySourceGeneration,
) -> RootContext:
    return _root_context_at_branching_offset(
        game=game,
        descriptor=descriptor,
        source=source,
        branching_offset=-2,
    )


def _remaining_timeout(formal_started: float) -> int:
    remaining = math.floor(formal_started + TOTAL_DEADLINE_SECONDS - time.monotonic())
    if remaining < 1:
        raise LateFullOneStepImprovementProbeError(
            "v39 qualification hard deadline is exhausted"
        )
    return remaining


def _runner_timeout(*, formal_started: float, repetition: int, root_index: int) -> int:
    total_remaining = _remaining_timeout(formal_started)
    if repetition != 1 or root_index != 0:
        return total_remaining
    first_remaining = math.floor(
        formal_started + FIRST_PROGRESS_DEADLINE_SECONDS - time.monotonic()
    )
    if first_remaining < 1:
        raise LateFullOneStepImprovementProbeError(
            "v39 first-root hard deadline is exhausted"
        )
    return min(total_remaining, first_remaining)


def _validate_runner_output(
    output: object, *, context: RootContext, input_sha256: str
) -> dict[str, object]:
    if not isinstance(output, dict) or set(output) != {
        "contract_id",
        "schema_version",
        "root_onestep_actions",
        "root_onestep_trace_hashes",
        "terminal_returns",
        "terminal_reasons",
        "metrics",
    }:
        raise LateFullOneStepImprovementProbeError("v39 runner output shape differs")
    if (
        output["contract_id"] != RUNNER_OUTPUT_CONTRACT_ID
        or output["schema_version"] != SCHEMA_VERSION
        or output["root_onestep_actions"] is None
        or len(output["root_onestep_actions"]) != 1
        or len(output["root_onestep_trace_hashes"]) != 1
    ):
        raise LateFullOneStepImprovementProbeError("v39 runner output contract differs")
    metrics = output["metrics"]
    expected_metric_keys = {
        "trajectories",
        "worker_threads",
        "world_support",
        "root_onestep_decisions",
        "continuation_onestep_decisions",
        "chance_actions",
        "maximum_history",
        "teacher_policy_id",
        "teacher_policy_hash",
        "root_teacher_trace_hash",
        "teacher_trace_hash",
        "actor_value_read",
        "cuda_used",
        "elapsed_seconds",
        "peak_rss_kib",
    }
    if not isinstance(metrics, dict) or set(metrics) != expected_metric_keys:
        raise LateFullOneStepImprovementProbeError("v39 runner metrics shape differs")
    if (
        int(metrics["trajectories"]) != len(context.actions) * WORLD_SUPPORT
        or int(metrics["worker_threads"]) != WORKER_THREADS
        or int(metrics["world_support"]) != WORLD_SUPPORT
        or int(metrics["root_onestep_decisions"]) != WORLD_SUPPORT
        or int(metrics["continuation_onestep_decisions"]) < 0
        or int(metrics["chance_actions"]) < 0
        or int(metrics["maximum_history"]) <= 0
        or metrics["teacher_policy_hash"] != EXPECTED_ONESTEP_POLICY_HASH
        or bool(metrics["actor_value_read"])
        or bool(metrics["cuda_used"])
        or not math.isfinite(float(metrics["elapsed_seconds"]))
        or float(metrics["elapsed_seconds"]) < 0.0
        or int(metrics["peak_rss_kib"]) <= 0
    ):
        raise LateFullOneStepImprovementProbeError("v39 runner metrics differ")
    returns = output["terminal_returns"]
    reasons = output["terminal_reasons"]
    if (
        not isinstance(returns, list)
        or len(returns) != 1
        or not isinstance(reasons, list)
        or len(reasons) != 1
        or len(returns[0]) != len(context.actions)
        or len(reasons[0]) != len(context.actions)
        or any(len(action) != WORLD_SUPPORT for action in returns[0])
        or any(len(action) != WORLD_SUPPORT for action in reasons[0])
        or any(
            not isinstance(reason, str) or not reason
            for action in reasons[0]
            for reason in action
        )
    ):
        raise LateFullOneStepImprovementProbeError(
            "v39 runner terminal lattice differs"
        )
    onestep_action = int(output["root_onestep_actions"][0])
    improvement = root_metrics(
        actions=context.actions,
        terminal_returns=returns[0],
        onestep_action=onestep_action,
    )
    return {
        "partition": context.descriptor.partition,
        "generation": context.descriptor.generation,
        "pair_index": context.descriptor.pair_index,
        "actor": context.actor,
        "age": context.age,
        "decision_index": context.decision_index,
        "branching_index": context.branching_index,
        "conditional_root": context.conditional_root,
        "actions": list(context.actions),
        **improvement,
        "root_onestep_trace_hash": str(output["root_onestep_trace_hashes"][0]),
        "terminal_returns_sha256": semantic_sha256(returns[0]),
        "terminal_reasons_sha256": semantic_sha256(reasons[0]),
        "terminal_reason_counts": dict(
            sorted(
                Counter(reason for action in reasons[0] for reason in action).items()
            )
        ),
        "hashes": {
            "information_string_sha256": context.information_string_sha256,
            "information_tensor_sha256": context.information_tensor_sha256,
            "legal_actions_sha256": context.legal_actions_sha256,
            "world_sha256": list(context.world_sha256),
            "world_support_sha256": context.world_support_sha256,
            "runner_input_sha256": input_sha256,
        },
        "sampled_support_complete_by_definition": True,
        "globally_information_set_closed": False,
        "information_boundary_exact": True,
        "runner": dict(metrics),
    }


def _runner_root(
    *,
    context: RootContext,
    scratch_path: Path,
    build_root: Path,
    timeout_seconds: int,
) -> dict[str, object]:
    if timeout_seconds < 1 or timeout_seconds > TOTAL_DEADLINE_SECONDS:
        raise LateFullOneStepImprovementProbeError("v39 runner timeout differs")
    payload = {
        "contract_id": RUNNER_INPUT_CONTRACT_ID,
        "schema_version": SCHEMA_VERSION,
        "run_seed": RUN_SEED,
        "worker_threads": WORKER_THREADS,
        "world_support": WORLD_SUPPORT,
        "roots": [
            {
                "root_index": 0,
                "partition": context.descriptor.partition,
                "generation": context.descriptor.generation,
                "pair_index": context.descriptor.pair_index,
                "root_actor": context.actor,
                "actions": list(context.actions),
                "worlds": list(context.worlds),
            }
        ],
    }
    v34._write_private_json_once(scratch_path, payload)
    input_sha256 = v34._sha256_file(scratch_path)
    try:
        try:
            completed = subprocess.run(
                [
                    str(Path(build_root) / "duel_evaluation_runner"),
                    "--mode",
                    RUNNER_MODE,
                    "--input",
                    str(scratch_path),
                ],
                cwd=ROOT,
                check=False,
                capture_output=True,
                text=True,
                timeout=timeout_seconds,
            )
        except subprocess.TimeoutExpired as error:
            raise LateFullOneStepImprovementProbeError(
                "v39 runner exceeded the qualification hard timeout"
            ) from error
    finally:
        scratch_path.unlink(missing_ok=True)
    if completed.returncode != 0:
        raise LateFullOneStepImprovementProbeError(
            "v39 C++ runner failed: " + completed.stderr.strip()
        )
    try:
        output = json.loads(completed.stdout)
    except json.JSONDecodeError as error:
        raise LateFullOneStepImprovementProbeError(
            "v39 C++ runner output is invalid"
        ) from error
    return _validate_runner_output(output, context=context, input_sha256=input_sha256)


def _build_identity(build_root: Path) -> dict[str, object]:
    import pyspiel

    build_root = Path(build_root).resolve()
    cache = build_root / "CMakeCache.txt"
    runner = build_root / "duel_evaluation_runner"
    pyspiel_path = Path(pyspiel.__file__).resolve()
    if (
        not cache.is_file()
        or not runner.is_file()
        or not pyspiel_path.is_file()
        or build_root not in pyspiel_path.parents
    ):
        raise LateFullOneStepImprovementProbeError("v39 build identity is incomplete")
    cache_text = cache.read_text(encoding="utf-8")
    if (
        "CMAKE_CXX_COMPILER:UNINITIALIZED=clang++-17" not in cache_text
        or "CMAKE_C_COMPILER:UNINITIALIZED=clang-17" not in cache_text
    ):
        raise LateFullOneStepImprovementProbeError("v39 Clang build contract differs")
    return {
        "build_root": str(build_root),
        "clang": "17",
        "pyspiel_file": str(pyspiel_path),
        "pyspiel_sha256": v34._sha256_file(pyspiel_path),
        "runner_sha256": v34._sha256_file(runner),
        "cmake_cache_sha256": v34._sha256_file(cache),
    }


def _network_isolated() -> bool:
    root = Path("/sys/class/net")
    return root.is_dir() and {path.name for path in root.iterdir()} == {"lo"}


def _run_once(
    *,
    repetition: int,
    pair_descriptors: Sequence[v34.PairDescriptor],
    formal_started: float,
    scratch_root: Path,
    build_root: Path,
) -> dict[str, object]:
    import pyspiel

    sources, source_identities = _load_policy_sources()
    game = pyspiel.load_game("seven_wonders_duel")
    contexts = tuple(
        _root_context(
            game=game,
            descriptor=descriptor,
            source=sources[descriptor.generation],
        )
        for descriptor in pair_descriptors
    )
    if Counter(context.actor for context in contexts) != Counter({0: 6, 1: 6}):
        raise LateFullOneStepImprovementProbeError(
            "v39 frozen roots do not have actor 0/1 = 6/6"
        )
    roots: list[dict[str, object]] = []
    first_progress_seconds: float | None = None
    for root_index, context in enumerate(contexts):
        root = _runner_root(
            context=context,
            scratch_path=scratch_root
            / f"repetition-{repetition}-root-{root_index:02d}.json",
            build_root=build_root,
            timeout_seconds=_runner_timeout(
                formal_started=formal_started,
                repetition=repetition,
                root_index=root_index,
            ),
        )
        roots.append(root)
        if repetition == 1 and root_index == 0:
            first_progress_seconds = time.monotonic() - formal_started
            if first_progress_seconds >= FIRST_PROGRESS_DEADLINE_SECONDS:
                raise LateFullOneStepImprovementProbeError(
                    "v39 missed the first-root progress deadline"
                )
            print(
                json.dumps(
                    {
                        "progress": "rapid-v39-first-root",
                        "elapsed_seconds": first_progress_seconds,
                        "improvement": root["improvement"],
                        "q_range": root["q_range"],
                    },
                    sort_keys=True,
                ),
                flush=True,
            )
    if repetition == 1 and first_progress_seconds is None:
        raise LateFullOneStepImprovementProbeError("v39 first-root progress is absent")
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
        "outcome_isolation": dict(OUTCOME_ISOLATION_CONTRACT),
        "runner_peak_rss_kib": max(
            int(root["runner"]["peak_rss_kib"]) for root in roots
        ),
    }


def _require_valid_qualification(
    *,
    reproducible: bool,
    integrity: bool,
    within_deadline: bool,
    first_progress_within_deadline: bool,
) -> None:
    failures = [
        name
        for name, passed in (
            ("reproducible", reproducible),
            ("integrity", integrity),
            ("within_deadline", within_deadline),
            ("first_progress_within_deadline", first_progress_within_deadline),
        )
        if not passed
    ]
    if failures:
        raise LateFullOneStepImprovementProbeError(
            "v39 qualification is INVALID: " + ", ".join(failures)
        )


def run_qualification(*, output: Path, build_root: Path) -> int:
    output = Path(output).resolve()
    if output != DEFAULT_OUTPUT.resolve():
        raise LateFullOneStepImprovementProbeError(
            "v39 output differs from preregistration"
        )
    if output.exists():
        raise LateFullOneStepImprovementProbeError("v39 output exists")
    if not _network_isolated():
        raise LateFullOneStepImprovementProbeError(
            "v39 qualification requires an isolated network namespace"
        )
    source = v34._source_identity()
    build = _build_identity(build_root)
    started = time.monotonic()
    building = output.with_name(f"{output.name}.building-{os.getpid()}")
    if building.exists():
        raise LateFullOneStepImprovementProbeError("stale v39 building root exists")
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
        pair_descriptors = select_pair_descriptors(v34._pair_descriptors(pair_split))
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
        reproducible = reproducible_view(first) == reproducible_view(second)
        elapsed = time.monotonic() - started
        integrity = bool(
            first["counts"]["roots"] == EXPECTED_ROOTS
            and first["counts"]["worlds"] == EXPECTED_ROOTS * WORLD_SUPPORT
            and first["counts"]["actors"] == {"0": 6, "1": 6}
            and first["inputs"]["root_identity_sha256"] == ROOT_IDENTITY_SHA256
            and first["sampled_support_complete_by_definition"]
            and not first["globally_information_set_closed"]
            and first["input_isolation_exact"]
            and first["outcome_isolation"] == OUTCOME_ISOLATION_CONTRACT
            and all(
                root["information_boundary_exact"]
                and root["sampled_support_complete_by_definition"]
                and not root["globally_information_set_closed"]
                and len(root["hashes"]["world_sha256"]) == WORLD_SUPPORT
                and root["runner"]["teacher_policy_hash"]
                == EXPECTED_ONESTEP_POLICY_HASH
                and not root["runner"]["cuda_used"]
                for root in first["roots"]
            )
            and not any(building.iterdir())
        )
        within_deadline = elapsed < TOTAL_DEADLINE_SECONDS
        first_progress_within_deadline = (
            float(first["first_progress_seconds"]) < FIRST_PROGRESS_DEADLINE_SECONDS
        )
        gates = qualification_gates(
            roots=first["roots"],
            reproducible=reproducible,
            integrity=integrity,
            within_deadline=within_deadline,
            first_progress_within_deadline=first_progress_within_deadline,
        )
        _require_valid_qualification(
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
                "image": PINNED_IMAGE,
                "image_id": PINNED_IMAGE_ID,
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
                "policy_source_fields": list(PolicySourceGeneration.ALLOWED_FILES),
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
            raise LateFullOneStepImprovementProbeError(
                "v39 output contains extra files"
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
        description=("Run preregistered Rapid v39 late full-OneStep qualification.")
    )
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--build-root", type=Path, default=DEFAULT_BUILD_ROOT)
    arguments = parser.parse_args()
    return run_qualification(output=arguments.output, build_root=arguments.build_root)


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except (
        LateFullOneStepImprovementError,
        LateFullOneStepImprovementProbeError,
        v34.TerminalReanalysisProbeError,
    ) as error:
        print(json.dumps({"ok": False, "error": str(error)}, sort_keys=True))
        raise SystemExit(1) from error
