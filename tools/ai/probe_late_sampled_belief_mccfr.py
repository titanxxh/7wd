#!/usr/bin/env python3
from __future__ import annotations

import argparse
import concurrent.futures
import dataclasses
import hashlib
import itertools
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
from tools.ai.neural_search.late_sampled_belief_mccfr import (  # noqa: E402
    BELIEF_QUANTILES,
    CHECKPOINTS,
    CONTRACT_ID,
    EXPECTED_ROOTS,
    FIRST_PROGRESS_DEADLINE_SECONDS,
    GENERATIONS,
    OUTCOME_ISOLATION_CONTRACT,
    PARTITIONS,
    REPORT_CONTRACT_ID,
    ROOT_WORKERS,
    ROOT_IDENTITY_SHA256,
    RUNNER_INPUT_CONTRACT_ID,
    RUNNER_OUTPUT_CONTRACT_ID,
    SCHEMA_VERSION,
    SEED_WORKERS,
    SOLVER_SEEDS,
    TOTAL_DEADLINE_SECONDS,
    WORLD_SUPPORT,
    LateSampledBeliefMCCFRError,
    js_divergence,
    mean_policy,
    outcome_isolation_exact,
    qualification_gates,
    reproducible_view,
    root_identity_sha256,
    select_pair_descriptors,
    top_action,
    total_variation,
)
from tools.ai.neural_search.runtime import runtime_snapshot  # noqa: E402
from tools.ai.neural_search.split import semantic_sha256  # noqa: E402


PINNED_IMAGE = "seven-wonders-duel-dgx:25.11-v1"
PINNED_IMAGE_ID = (
    "sha256:5eaae3d547b5b7fcb2e3bffb47eb51b320ca3f4ea639cec9fead199c3444fa13"
)
DEFAULT_OUTPUT = ROOT / (
    "artifacts/ai-training/rapid-v38-late-sampled-belief-mccfr/qualification-v1"
)
DEFAULT_BUILD_ROOT = Path("/workspace/build")


class LateSampledBeliefMCCFRProbeError(RuntimeError):
    pass


@dataclasses.dataclass(frozen=True)
class RootContext:
    descriptor: v34.PairDescriptor
    actor: int
    age: int
    decision_index: int
    branching_index: int
    chosen_action: int
    actions: tuple[int, ...]
    visits: tuple[int, ...]
    source_behavior: tuple[float, ...]
    information_string_sha256: str
    information_tensor_sha256: str
    legal_actions_sha256: str
    source_behavior_sha256: str
    conditional_root: str
    worlds: tuple[str, ...]
    world_sha256: tuple[str, ...]
    world_support_sha256: str


class PolicySourceGeneration:
    """Maps only policy fields; terminal_return is deliberately never touched."""

    ALLOWED_FILES = (
        "information_state",
        "actor",
        "visit_offsets",
        "visit_actions",
        "visit_counts",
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
        if not all(name in files for name in (*self.ALLOWED_FILES, "terminal_return")):
            raise LateSampledBeliefMCCFRProbeError("v38 source shard files differ")
        for name in self.ALLOWED_FILES:
            descriptor = files[name]
            path = self.root / str(descriptor["file"])
            v34._private_file(path)
            if (
                path.stat().st_size != int(descriptor["bytes"])
                or v34._sha256_file(path) != descriptor["sha256"]
            ):
                raise LateSampledBeliefMCCFRProbeError(
                    f"v38 policy source field differs: {name}"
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
        self.counts = np.memmap(
            self.root / files["visit_counts"]["file"],
            dtype="<u2",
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
            raise LateSampledBeliefMCCFRProbeError(
                f"v38 self-play generation {generation} differs"
            )
        sources[generation] = PolicySourceGeneration(generation, manifest)
        identities[str(generation)] = str(manifest["manifest_sha256"])
    return sources, identities


def _sha256_text(value: str) -> str:
    return hashlib.sha256(value.encode("utf-8")).hexdigest()


def _sha256_information(value: np.ndarray) -> str:
    canonical = np.asarray(value, dtype="<i2")
    if canonical.shape != (INFORMATION_STATE_SIZE,):
        raise LateSampledBeliefMCCFRProbeError("v38 information shape differs")
    return hashlib.sha256(canonical.tobytes(order="C")).hexdigest()


def _canonical_worlds(values: Sequence[str]) -> tuple[tuple[str, ...], tuple[str, ...]]:
    if len(values) != WORLD_SUPPORT or len(set(values)) != WORLD_SUPPORT:
        raise LateSampledBeliefMCCFRProbeError("v38 sampled support is not unique")
    ordered = tuple(
        sorted(
            values,
            key=lambda value: (
                hashlib.sha256(value.encode("utf-8")).digest(),
                value.encode("utf-8"),
            ),
        )
    )
    hashes = tuple(_sha256_text(value) for value in ordered)
    return ordered, hashes


def _root_context(
    *,
    game: object,
    descriptor: v34.PairDescriptor,
    source: PolicySourceGeneration,
) -> RootContext:
    seat_swap = int(descriptor.source_game["seat_swap"])
    source_game = source.games.get((descriptor.pair_index, seat_swap))
    if (
        source_game is None
        or int(source_game["root_seed"]) != descriptor.root_seed
        or int(source_game["row_start"])
        != int(descriptor.source_game["source_row_start"])
        or int(source_game["decisions"]) != int(descriptor.source_game["decisions"])
    ):
        raise LateSampledBeliefMCCFRProbeError("v38 source game shard differs")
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
        raise LateSampledBeliefMCCFRProbeError("v38 source has fewer than two branches")
    selected_decision = branching[-2]
    selected_branching_index = len(branching) - 2
    raw_path = v34._generation_root(descriptor.generation) / str(
        descriptor.source_game["file"]
    )
    v34._private_file(raw_path)
    if (
        raw_path.stat().st_size != int(descriptor.source_game["bytes"])
        or v34._sha256_file(raw_path) != descriptor.source_game["sha256"]
    ):
        raise LateSampledBeliefMCCFRProbeError("v38 raw source game differs")

    state = game.new_initial_state()
    selected_label = None
    branch_ordinal = 0
    with raw_path.open("r", encoding="utf-8") as stream:
        header = json.loads(next(stream))
        if (
            header.get("kind") != "header"
            or header.get("root_seed") != descriptor.root_seed
            or header.get("seat_swap") != seat_swap
            or header.get("generation") != descriptor.generation - 1
        ):
            raise LateSampledBeliefMCCFRProbeError("v38 raw header differs")
        for local in range(selected_decision + 1):
            v34._advance_source_chance(state, descriptor.root_seed)
            if state.is_terminal() or state.is_chance_node():
                raise LateSampledBeliefMCCFRProbeError(
                    "v38 replay did not reach a player decision"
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
            shard_visits = tuple(
                int(value) for value in source.counts[visit_start:visit_stop]
            )
            root_actions = label.get("root_actions")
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
                or not isinstance(root_actions, list)
                or [int(item.get("action", -1)) for item in root_actions] != list(legal)
                or tuple(int(item.get("visits", -1)) for item in root_actions)
                != shard_visits
                or sum(shard_visits) != 256
                or int(label.get("chosen_action_id", -1)) not in legal
                or int(label.get("branching_index", -1)) != branch_ordinal
            ):
                raise LateSampledBeliefMCCFRProbeError(
                    "v38 source row alignment differs: "
                    f"g{descriptor.generation}/p{descriptor.pair_index}/d{local}"
                )
            if len(legal) > 1:
                branch_ordinal += 1
            if local == selected_decision:
                selected_label = label
                break
            state.apply_action(int(label["chosen_action_id"]))
    if (
        selected_label is None
        or selected_decision not in branching
        or int(selected_label["branching_index"]) != selected_branching_index
    ):
        raise LateSampledBeliefMCCFRProbeError("v38 selected root is absent")

    actor = int(selected_label["actor"])
    actions = tuple(int(value) for value in selected_label["legal_action_ids"])
    visits = tuple(int(item["visits"]) for item in selected_label["root_actions"])
    if len(actions) < 2 or tuple(sorted(actions)) != actions:
        raise LateSampledBeliefMCCFRProbeError("v38 selected legal actions differ")
    source_behavior = tuple(value / sum(visits) for value in visits)
    source_information_string = state.information_state_string(actor)
    source_information_tensor = np.asarray(
        state.information_state_tensor(actor), dtype=np.int16
    )
    source_legal = tuple(int(value) for value in state.legal_actions())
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
            or tuple(int(value) for value in sampled.legal_actions()) != source_legal
            or sampled.information_state_string(actor) != source_information_string
            or np.asarray(
                sampled.information_state_tensor(actor), dtype=np.int16
            ).tolist()
            != source_information_tensor.tolist()
        ):
            raise LateSampledBeliefMCCFRProbeError(
                "v38 sampled information boundary differs"
            )
        serialization = sampled.serialize()
        restored = game.deserialize_state(serialization)
        if restored.serialize() != serialization:
            raise LateSampledBeliefMCCFRProbeError(
                "v38 sampled serialization round-trip differs"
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
        chosen_action=int(selected_label["chosen_action_id"]),
        actions=actions,
        visits=visits,
        source_behavior=source_behavior,
        information_string_sha256=_sha256_text(source_information_string),
        information_tensor_sha256=_sha256_information(source_information_tensor),
        legal_actions_sha256=semantic_sha256(list(actions)),
        source_behavior_sha256=semantic_sha256(list(source_behavior)),
        conditional_root=conditional_root,
        worlds=worlds,
        world_sha256=world_hashes,
        world_support_sha256=semantic_sha256(list(world_hashes)),
    )


def _remaining_timeout(formal_started: float) -> int:
    remaining = math.floor(formal_started + TOTAL_DEADLINE_SECONDS - time.monotonic())
    if remaining < 1:
        raise LateSampledBeliefMCCFRProbeError(
            "v38 qualification hard deadline is exhausted"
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
        raise LateSampledBeliefMCCFRProbeError(
            "v38 first-root hard deadline is exhausted"
        )
    return min(total_remaining, first_remaining)


def _require_first_progress(
    *, repetition: int, root_index: int, elapsed_seconds: float
) -> None:
    if (
        repetition == 1
        and root_index == 0
        and elapsed_seconds >= FIRST_PROGRESS_DEADLINE_SECONDS
    ):
        raise LateSampledBeliefMCCFRProbeError(
            "v38 missed the first-root progress deadline"
        )


def _validated_policy(value: object, actions: Sequence[int]) -> tuple[float, ...]:
    if not isinstance(value, list) or len(value) != len(actions):
        raise LateSampledBeliefMCCFRProbeError("v38 runner policy shape differs")
    result = tuple(float(item) for item in value)
    if (
        any(not math.isfinite(item) or item < 0.0 for item in result)
        or abs(sum(result) - 1.0) > 1e-12
    ):
        raise LateSampledBeliefMCCFRProbeError("v38 runner policy is invalid")
    return result


def _runner_root(
    *,
    context: RootContext,
    scratch_path: Path,
    build_root: Path,
    timeout_seconds: int,
) -> dict[str, object]:
    if timeout_seconds < 1 or timeout_seconds > TOTAL_DEADLINE_SECONDS:
        raise LateSampledBeliefMCCFRProbeError("v38 runner timeout differs")
    payload = {
        "contract_id": RUNNER_INPUT_CONTRACT_ID,
        "schema_version": SCHEMA_VERSION,
        "world_support": WORLD_SUPPORT,
        "solver_seeds": list(SOLVER_SEEDS),
        "checkpoints": list(CHECKPOINTS),
        "conditional_root": context.conditional_root,
        "root_actor": context.actor,
        "legal_actions": list(context.actions),
        "worlds": list(context.worlds),
    }
    if set(payload) != {
        "contract_id",
        "schema_version",
        "world_support",
        "solver_seeds",
        "checkpoints",
        "conditional_root",
        "root_actor",
        "legal_actions",
        "worlds",
    }:
        raise LateSampledBeliefMCCFRProbeError("v38 runner input isolation differs")
    v34._write_private_json_once(scratch_path, payload)
    input_sha256 = v34._sha256_file(scratch_path)
    try:
        try:
            completed = subprocess.run(
                [
                    str(Path(build_root) / "duel_mccfr_probe_runner"),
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
            raise LateSampledBeliefMCCFRProbeError(
                "v38 runner exceeded the qualification hard timeout"
            ) from error
    finally:
        scratch_path.unlink(missing_ok=True)
    if completed.returncode != 0:
        raise LateSampledBeliefMCCFRProbeError(
            "v38 C++ runner failed: " + completed.stderr.strip()
        )
    try:
        output = json.loads(completed.stdout)
    except json.JSONDecodeError as error:
        raise LateSampledBeliefMCCFRProbeError(
            "v38 C++ runner output is invalid"
        ) from error
    if (
        not isinstance(output, dict)
        or set(output)
        != {
            "contract_id",
            "schema_version",
            "root_actor",
            "legal_actions",
            "world_support",
            "conditional_root",
            "cached_node_count",
            "root_information_hash",
            "runs",
            "metrics",
        }
        or output.get("contract_id") != RUNNER_OUTPUT_CONTRACT_ID
        or output.get("schema_version") != SCHEMA_VERSION
        or output.get("root_actor") != context.actor
        or output.get("legal_actions") != list(context.actions)
        or output.get("world_support") != WORLD_SUPPORT
        or output.get("conditional_root") != context.conditional_root
        or output.get("cached_node_count") != 0
        or not isinstance(output.get("root_information_hash"), int)
        or not isinstance(output.get("runs"), list)
        or not isinstance(output.get("metrics"), dict)
    ):
        raise LateSampledBeliefMCCFRProbeError("v38 C++ runner contract differs")
    metrics = output["metrics"]
    if (
        set(metrics)
        != {
            "elapsed_seconds",
            "peak_rss_kib",
            "seed_workers",
            "solver_seeds",
            "checkpoints",
            "average_type",
            "algorithm",
        }
        or metrics.get("solver_seeds") != list(SOLVER_SEEDS)
        or metrics.get("seed_workers") != SEED_WORKERS
        or metrics.get("checkpoints") != list(CHECKPOINTS)
        or metrics.get("average_type") != "simple"
        or metrics.get("algorithm") != "external-sampling-mccfr"
        or not isinstance(metrics.get("elapsed_seconds"), (int, float))
        or not math.isfinite(float(metrics["elapsed_seconds"]))
        or float(metrics["elapsed_seconds"]) <= 0.0
        or not isinstance(metrics.get("peak_rss_kib"), int)
        or int(metrics["peak_rss_kib"]) <= 0
    ):
        raise LateSampledBeliefMCCFRProbeError("v38 C++ runner metrics differ")

    policies: dict[int, dict[int, tuple[float, ...]]] = {}
    if len(output["runs"]) != len(SOLVER_SEEDS):
        raise LateSampledBeliefMCCFRProbeError("v38 solver run count differs")
    for expected_seed, run in zip(SOLVER_SEEDS, output["runs"]):
        if (
            not isinstance(run, dict)
            or set(run) != {"seed", "checkpoints"}
            or run.get("seed") != expected_seed
            or not isinstance(run.get("checkpoints"), list)
            or len(run["checkpoints"]) != len(CHECKPOINTS)
        ):
            raise LateSampledBeliefMCCFRProbeError("v38 solver seed differs")
        seed_policies: dict[int, tuple[float, ...]] = {}
        for expected_checkpoint, checkpoint in zip(CHECKPOINTS, run["checkpoints"]):
            if (
                not isinstance(checkpoint, dict)
                or set(checkpoint) != {"iteration", "probabilities"}
                or checkpoint.get("iteration") != expected_checkpoint
            ):
                raise LateSampledBeliefMCCFRProbeError("v38 solver checkpoint differs")
            seed_policies[expected_checkpoint] = _validated_policy(
                checkpoint["probabilities"], context.actions
            )
        policies[expected_seed] = seed_policies

    final_policies = tuple(policies[seed][CHECKPOINTS[-1]] for seed in SOLVER_SEEDS)
    teacher = mean_policy(final_policies)
    checkpoint_tv = max(
        total_variation(policies[seed][CHECKPOINTS[0]], policies[seed][CHECKPOINTS[1]])
        for seed in SOLVER_SEEDS
    )
    seed_tv = max(
        total_variation(final_policies[left], final_policies[right])
        for left, right in itertools.combinations(range(len(SOLVER_SEEDS)), 2)
    )
    behavior_js = js_divergence(teacher, context.source_behavior)
    teacher_top = top_action(context.actions, teacher)
    behavior_top = top_action(context.actions, context.source_behavior)
    return {
        "partition": context.descriptor.partition,
        "generation": context.descriptor.generation,
        "pair_index": context.descriptor.pair_index,
        "seat_swap": int(context.descriptor.source_game["seat_swap"]),
        "actor": context.actor,
        "age": context.age,
        "decision_index": context.decision_index,
        "branching_index": context.branching_index,
        "chosen_action": context.chosen_action,
        "legal_actions": list(context.actions),
        "visits": list(context.visits),
        "source_behavior": list(context.source_behavior),
        "teacher_policy": list(teacher),
        "solver_policies": [
            {
                "seed": seed,
                "checkpoints": [
                    {
                        "iteration": checkpoint,
                        "probabilities": list(policies[seed][checkpoint]),
                    }
                    for checkpoint in CHECKPOINTS
                ],
            }
            for seed in SOLVER_SEEDS
        ],
        "checkpoint_tv": checkpoint_tv,
        "seed_tv": seed_tv,
        "teacher_behavior_js": behavior_js,
        "teacher_top1": teacher_top,
        "source_behavior_top1": behavior_top,
        "top1_different": teacher_top != behavior_top,
        "hashes": {
            "information_string_sha256": context.information_string_sha256,
            "information_tensor_sha256": context.information_tensor_sha256,
            "legal_actions_sha256": context.legal_actions_sha256,
            "source_behavior_sha256": context.source_behavior_sha256,
            "world_sha256": list(context.world_sha256),
            "world_support_sha256": context.world_support_sha256,
            "runner_input_sha256": input_sha256,
            "runner_root_information_hash": str(output["root_information_hash"]),
        },
        "sampled_support_complete_by_definition": True,
        "globally_information_set_closed": False,
        "information_boundary_exact": True,
        "cached_node_count": 0,
        "runner": dict(metrics),
    }


def _build_identity(build_root: Path) -> dict[str, object]:
    import pyspiel

    build_root = Path(build_root).resolve()
    cache = build_root / "CMakeCache.txt"
    runner = build_root / "duel_mccfr_probe_runner"
    pyspiel_path = Path(pyspiel.__file__).resolve()
    if (
        not cache.is_file()
        or not runner.is_file()
        or not pyspiel_path.is_file()
        or build_root not in pyspiel_path.parents
    ):
        raise LateSampledBeliefMCCFRProbeError("v38 build identity is incomplete")
    cache_text = cache.read_text(encoding="utf-8")
    if (
        "CMAKE_CXX_COMPILER:UNINITIALIZED=clang++-17" not in cache_text
        or "CMAKE_C_COMPILER:UNINITIALIZED=clang-17" not in cache_text
    ):
        raise LateSampledBeliefMCCFRProbeError("v38 Clang build contract differs")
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

    started = time.monotonic()
    sources, self_play_identity = _load_policy_sources()
    game = pyspiel.load_game("seven_wonders_duel")
    initial_serialization = game.new_initial_state().serialize()
    if (
        game.deserialize_state(initial_serialization).serialize()
        != initial_serialization
    ):
        raise LateSampledBeliefMCCFRProbeError("v38 pyspiel round-trip differs")
    contexts = tuple(
        _root_context(
            game=game,
            descriptor=descriptor,
            source=sources[descriptor.generation],
        )
        for descriptor in pair_descriptors
    )
    if len(contexts) != EXPECTED_ROOTS:
        raise LateSampledBeliefMCCFRProbeError("v38 context count differs")

    def execute(root_index: int) -> dict[str, object]:
        return _runner_root(
            context=contexts[root_index],
            scratch_path=(
                scratch_root / f"repetition-{repetition}-root-{root_index:02d}.json"
            ),
            build_root=build_root,
            timeout_seconds=_runner_timeout(
                formal_started=formal_started,
                repetition=repetition,
                root_index=root_index,
            ),
        )

    roots: list[dict[str, object] | None] = [None] * len(contexts)
    roots[0] = execute(0)
    first_progress = time.monotonic() - formal_started
    _require_first_progress(
        repetition=repetition,
        root_index=0,
        elapsed_seconds=first_progress,
    )
    first_descriptor = pair_descriptors[0]
    print(
        json.dumps(
            {
                "progress": "rapid-v38-root-complete",
                "repetition": repetition,
                "roots": 1,
                "partition": first_descriptor.partition,
                "generation": first_descriptor.generation,
                "pair_index": first_descriptor.pair_index,
                "elapsed_seconds": first_progress,
            },
            sort_keys=True,
        ),
        flush=True,
    )
    completed_roots = 1
    with concurrent.futures.ThreadPoolExecutor(max_workers=ROOT_WORKERS) as executor:
        futures = {
            executor.submit(execute, root_index): root_index
            for root_index in range(1, len(contexts))
        }
        for future in concurrent.futures.as_completed(futures):
            root_index = futures[future]
            roots[root_index] = future.result()
            completed_roots += 1
            descriptor = pair_descriptors[root_index]
            progress = time.monotonic() - formal_started
            print(
                json.dumps(
                    {
                        "progress": "rapid-v38-root-complete",
                        "repetition": repetition,
                        "roots": completed_roots,
                        "partition": descriptor.partition,
                        "generation": descriptor.generation,
                        "pair_index": descriptor.pair_index,
                        "elapsed_seconds": progress,
                    },
                    sort_keys=True,
                ),
                flush=True,
            )
    if any(root is None for root in roots):
        raise LateSampledBeliefMCCFRProbeError("v38 root execution is incomplete")
    completed = [root for root in roots if root is not None]
    for root in completed:
        if root["runner"]["seed_workers"] != SEED_WORKERS:
            raise LateSampledBeliefMCCFRProbeError("v38 seed worker count differs")
    roots = completed
    if len(roots) != EXPECTED_ROOTS:
        raise LateSampledBeliefMCCFRProbeError("v38 root execution count differs")
    identities = tuple(
        (
            str(root["partition"]),
            int(root["generation"]),
            int(root["pair_index"]),
        )
        for root in roots
    )
    actors = Counter(int(root["actor"]) for root in roots)
    elapsed = time.monotonic() - started
    result = {
        "repetition": repetition,
        "recipe": {
            "root_selector": "sha256-minimum-per-partition-generation-v1",
            "root_decision": "second-last-branching-decision-v1",
            "world_sampler": "duel-belief-world-v3",
            "belief_quantiles": list(BELIEF_QUANTILES),
            "world_canonicalization": "serialized-sha256-then-bytes-v1",
            "world_support": WORLD_SUPPORT,
            "solver": "open-spiel-external-sampling-mccfr",
            "solver_seeds": list(SOLVER_SEEDS),
            "checkpoints": list(CHECKPOINTS),
            "seed_workers": SEED_WORKERS,
            "root_workers": ROOT_WORKERS,
            "average_type": "simple",
            "hard_timeout": True,
            "source_behavior_sent_to_solver": False,
            "cached_tree": False,
        },
        "inputs": {
            "self_play_sha256": self_play_identity,
            "root_identity_sha256": root_identity_sha256(pair_descriptors),
        },
        "counts": {
            "roots": len(roots),
            "worlds": len(roots) * WORLD_SUPPORT,
            "unique_worlds_per_root": [WORLD_SUPPORT] * len(roots),
            "actors": {str(actor): count for actor, count in sorted(actors.items())},
            "partitions": dict(Counter(str(root["partition"]) for root in roots)),
            "generations": {
                str(generation): count
                for generation, count in sorted(
                    Counter(int(root["generation"]) for root in roots).items()
                )
            },
        },
        "root_identities": [
            {
                "partition": partition,
                "generation": generation,
                "pair_index": pair_index,
            }
            for partition, generation, pair_index in identities
        ],
        "roots": roots,
        "outcome_isolation": dict(OUTCOME_ISOLATION_CONTRACT),
        "sampled_support_complete_by_definition": True,
        "globally_information_set_closed": False,
        "lazy_no_cache": all(root["cached_node_count"] == 0 for root in roots),
        "input_isolation_exact": True,
        "first_progress_seconds": first_progress,
        "runner_elapsed_seconds": [
            float(root["runner"]["elapsed_seconds"]) for root in roots
        ],
        "runner_peak_rss_kib": max(
            int(root["runner"]["peak_rss_kib"]) for root in roots
        ),
        "elapsed_seconds": elapsed,
        "peak_rss_kib": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
    }
    if (
        result["inputs"]["root_identity_sha256"] != ROOT_IDENTITY_SHA256
        or actors != Counter({0: 6, 1: 6})
        or result["counts"]["partitions"] != {partition: 4 for partition in PARTITIONS}
        or result["counts"]["generations"]
        != {str(generation): 3 for generation in GENERATIONS}
        or not outcome_isolation_exact(result["outcome_isolation"])
    ):
        raise LateSampledBeliefMCCFRProbeError("v38 repetition integrity differs")
    return result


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
        raise LateSampledBeliefMCCFRProbeError(
            "v38 qualification is INVALID: " + ", ".join(failures)
        )


def run_qualification(*, output: Path, build_root: Path) -> int:
    output = Path(output).resolve()
    if output != DEFAULT_OUTPUT.resolve():
        raise LateSampledBeliefMCCFRProbeError(
            "v38 output differs from preregistration"
        )
    if output.exists():
        raise LateSampledBeliefMCCFRProbeError("v38 output exists")
    if not _network_isolated():
        raise LateSampledBeliefMCCFRProbeError(
            "v38 qualification requires an isolated network namespace"
        )
    source = v34._source_identity()
    build = _build_identity(build_root)
    started = time.monotonic()
    building = output.with_name(f"{output.name}.building-{os.getpid()}")
    if building.exists():
        raise LateSampledBeliefMCCFRProbeError("stale v38 building root exists")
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
            and first["lazy_no_cache"]
            and first["input_isolation_exact"]
            and outcome_isolation_exact(first["outcome_isolation"])
            and all(
                root["information_boundary_exact"]
                and root["sampled_support_complete_by_definition"]
                and not root["globally_information_set_closed"]
                and root["cached_node_count"] == 0
                and len(root["hashes"]["world_sha256"]) == WORLD_SUPPORT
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
        verdict = "GO" if gates["passed"] else "NO-GO"
        report = {
            "contract_id": REPORT_CONTRACT_ID,
            "schema_version": SCHEMA_VERSION,
            "mechanism_contract_id": CONTRACT_ID,
            **source,
            "verdict": verdict,
            "candidate_use": (
                "cross-root-mccfr-extraction-development-ticket-only"
                if verdict == "GO"
                else "forbidden"
            ),
            "selected": None,
            "runtime": {
                "image": PINNED_IMAGE,
                "image_id": PINNED_IMAGE_ID,
                "numeric_runtime": "cpu-float64-external-sampling-mccfr",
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
            raise LateSampledBeliefMCCFRProbeError("v38 output contains extra files")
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
            "Run preregistered Rapid v38 late sampled-belief MCCFR qualification."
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
        LateSampledBeliefMCCFRError,
        LateSampledBeliefMCCFRProbeError,
        v34.TerminalReanalysisProbeError,
    ) as error:
        print(json.dumps({"ok": False, "error": str(error)}, sort_keys=True))
        raise SystemExit(1) from error
