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
import stat
import subprocess
import sys
import time
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Mapping, Sequence

import numpy as np


ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


from tools.ai.neural_search.behavior_component_gradient import (  # noqa: E402
    COMPONENT_FIELDS,
)
from tools.ai.neural_search.bundle import (  # noqa: E402
    ACTION_COUNT,
    INFORMATION_STATE_SIZE,
    load_bundle,
)
from tools.ai.neural_search.information_set_terminal_reanalysis import (  # noqa: E402
    BELIEF_QUANTILES,
    CONTRACT_ID,
    EXPECTED_PARTITION_ROOTS,
    FIRST_PROGRESS_DEADLINE_SECONDS,
    GENERATIONS,
    INFERENCE_BATCH_SIZE,
    REPORT_CONTRACT_ID,
    RUN_SEED,
    SCHEMA_VERSION,
    TOTAL_DEADLINE_SECONDS,
    ReanalyzedRoot,
    TerminalReanalysisError,
    behavior_probability,
    build_partition,
    combine_evaluations,
    development_gates,
    evaluate_partition,
    fit_tilt_scale,
    reproducible_view,
    sample_index,
    select_root_decision,
    sha256_array,
    source_chance_word,
    terminal_chance_word,
    unit_interval,
)
from tools.ai.neural_search.runtime import runtime_snapshot  # noqa: E402
from tools.ai.neural_search.split import semantic_sha256  # noqa: E402
from tools.ai.neural_search.structured_model import (  # noqa: E402
    create_action_descriptors,
)
from tools.ai.neural_search.structured_selfplay_value import (  # noqa: E402
    EXPECTED_SELF_PLAY_MANIFEST_FILE_SHA256,
    EXPECTED_SELF_PLAY_SHA256,
    EXPECTED_SOURCE_BUNDLES,
)


PINNED_IMAGE = "seven-wonders-duel-dgx:25.11-v1"
PINNED_IMAGE_ID = (
    "sha256:5eaae3d547b5b7fcb2e3bffb47eb51b320ca3f4ea639cec9fead199c3444fa13"
)
SELF_PLAY_ROOT = ROOT / (
    "artifacts/ai-training/rapid-da-is-exit-v2/seed-20260803-v3/generations"
)
TEACHER_ROOT = ROOT / (
    "artifacts/ai-training/rapid-v15-one-step-preference/"
    "seed-20260803-v1/teacher"
)
PAIR_SPLIT_PATH = TEACHER_ROOT / "pair-split.json"
SIDECAR_ROOT = TEACHER_ROOT / "sidecars"
PARENT_BUNDLE = ROOT / (
    "artifacts/ai-training/rapid-v6-multigeneration-recovery/"
    "seed-20260803-v1/training/bundle"
)
V33_REPORT = ROOT / (
    "artifacts/ai-training/rapid-v33-behavior-centered-onestep-components/"
    "development-v1/report.json"
)
DEFAULT_OUTPUT = ROOT / (
    "artifacts/ai-training/rapid-v34-information-set-terminal-reanalysis/"
    "development-v1"
)
DEFAULT_BUILD_ROOT = Path("/workspace/build")

EXPECTED_PAIR_SPLIT_SHA256 = (
    "b2e4cd71421a4d8fa54f8b3f18d639629c327cb187cce78ce41fb108b44ff6b2"
)
EXPECTED_PAIR_SPLIT_FILE_SHA256 = (
    "36ff4fc9184014ae8f6b7e94032c924c9a2e35f58dc89bce62d58ded60dfd14f"
)
EXPECTED_SIDECAR_SHA256 = (
    "0852116956030aead250727f80e4d5502bebc83431992610893d7d667effaebd"
)
EXPECTED_SIDECAR_FILE_SHA256 = (
    "8a8ced5c4c66764c5284558b475da5de65417826066331013ab93a3653b791bc"
)
EXPECTED_PARENT_BUNDLE_SHA256 = (
    "a5432019bfae41c11b3376f84aba35624bbd08f5e4161432443278608ee95b31"
)
EXPECTED_PARENT_MANIFEST_FILE_SHA256 = (
    "3ad10aa35ad097f414224ed1c0a127883fd3c53dbe9f488ea5d1800fbc1aef61"
)
EXPECTED_PARENT_MODEL_SHA256 = (
    "9c2740f4fba26b1f2e74eb4184b6eac3cf5cb0ccbe8627e6c36365a3ed493071"
)
EXPECTED_V33_REPORT_SHA256 = (
    "dd82e916f2f0b1594ac0340096d39e814d52382800a1f71a9650ac2084438de8"
)
EXPECTED_V33_REPORT_FILE_SHA256 = (
    "f8592cc43c2587fe8f117c41fdf0d5327045b678fabb0ce5fd4af0c6417e461c"
)
EXPECTED_V33_DIRECTION_SHA256 = (
    "4584099c4fd538f40e00663a92acdd2a464b87a4b30a4facfa94fe4d08a92363"
)
EXPECTED_ACTION_DESCRIPTOR_SHA256 = (
    "55cf7841c7b62bb59c1c83b197adfbbdff0c6f25b4553b23606e2543c58bb2f5"
)

TERMINAL_REASON_NAMES = {
    1: "military",
    2: "science",
    3: "political",
    4: "civilian",
    5: "draw",
}


class TerminalReanalysisProbeError(RuntimeError):
    pass


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as source:
        while chunk := source.read(1024 * 1024):
            digest.update(chunk)
    return digest.hexdigest()


def _private_file(path: Path) -> None:
    path = Path(path)
    if (
        not path.is_file()
        or path.is_symlink()
        or stat.S_IMODE(path.stat().st_mode) != 0o600
    ):
        raise TerminalReanalysisProbeError(
            f"terminal input is missing, symlinked, or exposed: {path}"
        )


def _write_private_json_once(path: Path, value: object) -> None:
    descriptor = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
    with os.fdopen(descriptor, "w", encoding="utf-8") as target:
        target.write(json.dumps(value, ensure_ascii=False, indent=2, sort_keys=True))
        target.write("\n")
    path.chmod(0o600)


def _source_identity() -> dict[str, object]:
    commit = subprocess.run(
        ["git", "rev-parse", "HEAD"],
        cwd=ROOT,
        check=True,
        capture_output=True,
        text=True,
    ).stdout.strip()
    dirty = subprocess.run(
        ["git", "status", "--porcelain", "--untracked-files=all"],
        cwd=ROOT,
        check=True,
        capture_output=True,
        text=True,
    ).stdout.strip()
    if dirty:
        raise TerminalReanalysisProbeError(
            "terminal development requires clean source"
        )
    return {"source_commit": commit, "clean_worktree": True}


def _sealed_json(
    path: Path, *, expected_semantic: str, expected_file: str
) -> dict[str, object]:
    _private_file(path)
    if _sha256_file(path) != expected_file:
        raise TerminalReanalysisProbeError(f"terminal manifest file differs: {path}")
    value = json.loads(path.read_text(encoding="utf-8"))
    identity = {key: item for key, item in value.items() if key != "manifest_sha256"}
    if (
        value.get("manifest_sha256") != expected_semantic
        or semantic_sha256(identity) != expected_semantic
    ):
        raise TerminalReanalysisProbeError(
            f"terminal manifest semantic identity differs: {path}"
        )
    return value


def _generation_root(generation: int) -> Path:
    return SELF_PLAY_ROOT / f"generation-{generation:06d}" / "self-play"


@dataclass(frozen=True)
class PairDescriptor:
    partition: str
    generation: int
    pair_index: int
    root_seed: int
    source_game: Mapping[str, object]


class SourceGeneration:
    def __init__(self, generation: int, manifest: Mapping[str, object]) -> None:
        self.generation = generation
        self.root = _generation_root(generation)
        shard = manifest["training_shard"]
        rows = int(shard["rows"])
        entries = int(shard["visit_entries"])
        files = shard["files"]
        for descriptor in files.values():
            path = self.root / str(descriptor["file"])
            _private_file(path)
            if (
                path.stat().st_size != descriptor["bytes"]
                or _sha256_file(path) != descriptor["sha256"]
            ):
                raise TerminalReanalysisProbeError(
                    f"terminal source shard differs: {path}"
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


@dataclass
class RootContext:
    descriptor: PairDescriptor
    state: object
    actor: int
    age: int
    decision_index: int
    branching_index: int
    chosen_action: int
    actions: tuple[int, ...]
    visits: tuple[int, ...]
    v33_score: tuple[float, ...]
    action_families: tuple[int, ...]
    sampled_worlds: tuple[object, ...]
    unique_worlds: int


@dataclass
class Trajectory:
    root_index: int
    action_index: int
    quantile_index: int
    root_actor: int
    generation: int
    pair_index: int
    state: object
    chance_ordinal: int = 0
    transitions: int = 1


def _load_shared_frozen_inputs() -> tuple[
    dict[str, object],
    dict[str, object],
    dict[str, object],
]:
    pair_split = _sealed_json(
        PAIR_SPLIT_PATH,
        expected_semantic=EXPECTED_PAIR_SPLIT_SHA256,
        expected_file=EXPECTED_PAIR_SPLIT_FILE_SHA256,
    )
    sidecars = _sealed_json(
        SIDECAR_ROOT / "manifest.json",
        expected_semantic=EXPECTED_SIDECAR_SHA256,
        expected_file=EXPECTED_SIDECAR_FILE_SHA256,
    )
    _private_file(V33_REPORT)
    if _sha256_file(V33_REPORT) != EXPECTED_V33_REPORT_FILE_SHA256:
        raise TerminalReanalysisProbeError("terminal v33 report file differs")
    v33 = json.loads(V33_REPORT.read_text(encoding="utf-8"))
    v33_identity = {key: value for key, value in v33.items() if key != "report_sha256"}
    if (
        v33.get("report_sha256") != EXPECTED_V33_REPORT_SHA256
        or semantic_sha256(v33_identity) != EXPECTED_V33_REPORT_SHA256
        or not v33.get("reproducible")
        or len(v33.get("repetitions", ())) != 2
    ):
        raise TerminalReanalysisProbeError("terminal v33 report identity differs")
    first_v33 = v33["repetitions"][0]
    second_v33 = v33["repetitions"][1]
    if reproducible_view(first_v33) != reproducible_view(second_v33):
        raise TerminalReanalysisProbeError("terminal v33 repetitions differ")
    direction = np.asarray(first_v33["fit"]["direction"], dtype=np.float64)
    sigma = np.asarray(first_v33["fit"]["features"]["sigma"], dtype=np.float64)
    v33_parameters = {
        "direction": direction,
        "sigma": sigma,
        "scale": float(first_v33["scale_fit"]["scale"]),
    }
    if (
        direction.shape != (len(COMPONENT_FIELDS),)
        or sigma.shape != direction.shape
        or not np.all(np.isfinite(direction))
        or not np.all(np.isfinite(sigma))
        or np.any(sigma <= 0.0)
        or sha256_array(direction.astype("<f8", copy=False))
        != EXPECTED_V33_DIRECTION_SHA256
    ):
        raise TerminalReanalysisProbeError("terminal v33 direction differs")
    return pair_split, sidecars, v33_parameters


def _load_frozen_inputs() -> tuple[
    dict[str, object],
    dict[str, object],
    dict[str, object],
    dict[str, object],
]:
    pair_split, sidecars, v33_parameters = _load_shared_frozen_inputs()
    if _sha256_file(PARENT_BUNDLE / "manifest.json") != EXPECTED_PARENT_MANIFEST_FILE_SHA256:
        raise TerminalReanalysisProbeError("terminal parent manifest file differs")
    parent = load_bundle(PARENT_BUNDLE)
    if (
        parent.get("bundle_sha256") != EXPECTED_PARENT_BUNDLE_SHA256
        or parent["model"].get("sha256") != EXPECTED_PARENT_MODEL_SHA256
        or _sha256_file(PARENT_BUNDLE / "policy.ts") != EXPECTED_PARENT_MODEL_SHA256
    ):
        raise TerminalReanalysisProbeError("terminal parent bundle differs")
    return pair_split, sidecars, v33_parameters, parent


def _pair_descriptors(pair_split: Mapping[str, object]) -> tuple[PairDescriptor, ...]:
    descriptors: list[PairDescriptor] = []
    for partition in ("update", "control", "audit"):
        pairs = pair_split.get(partition)
        if not isinstance(pairs, list) or len(pairs) != EXPECTED_PARTITION_ROOTS[partition]:
            raise TerminalReanalysisProbeError(
                f"terminal {partition} pair split differs"
            )
        per_generation = Counter(int(item["generation"]) for item in pairs)
        expected_per_generation = EXPECTED_PARTITION_ROOTS[partition] // len(GENERATIONS)
        if per_generation != Counter(
            {generation: expected_per_generation for generation in GENERATIONS}
        ):
            raise TerminalReanalysisProbeError(
                f"terminal {partition} generation split differs"
            )
        for pair in pairs:
            generation = int(pair["generation"])
            pair_index = int(pair["pair_index"])
            seat_swap = (generation + pair_index) % 2
            games = {
                int(game["seat_swap"]): game for game in pair.get("games", ())
            }
            if (
                set(games) != {0, 1}
                or int(pair["root_seed"]) != int(games[0]["root_seed"])
                or int(pair["root_seed"]) != int(games[1]["root_seed"])
            ):
                raise TerminalReanalysisProbeError("terminal pair game identity differs")
            descriptors.append(
                PairDescriptor(
                    partition=partition,
                    generation=generation,
                    pair_index=pair_index,
                    root_seed=int(pair["root_seed"]),
                    source_game=games[seat_swap],
                )
            )
    result = tuple(
        sorted(descriptors, key=lambda item: (item.partition, item.generation, item.pair_index))
    )
    if len({(item.generation, item.pair_index) for item in result}) != len(result):
        raise TerminalReanalysisProbeError("terminal pair split overlaps")
    return result


def _load_sources() -> tuple[dict[int, SourceGeneration], dict[str, str]]:
    sources: dict[int, SourceGeneration] = {}
    identities: dict[str, str] = {}
    for generation in GENERATIONS:
        path = _generation_root(generation) / "manifest.json"
        manifest = _sealed_json(
            path,
            expected_semantic=EXPECTED_SELF_PLAY_SHA256[generation],
            expected_file=EXPECTED_SELF_PLAY_MANIFEST_FILE_SHA256[generation],
        )
        if (
            manifest.get("collection_generation") != generation
            or manifest.get("source_bundle_sha256")
            != EXPECTED_SOURCE_BUNDLES[generation]
        ):
            raise TerminalReanalysisProbeError(
                f"terminal self-play generation {generation} differs"
            )
        sources[generation] = SourceGeneration(generation, manifest)
        identities[str(generation)] = str(manifest["manifest_sha256"])
    return sources, identities


def _sidecar_score(
    *,
    descriptor: PairDescriptor,
    decision_index: int,
    actions: tuple[int, ...],
    behavior: np.ndarray,
    sidecar_descriptors: Mapping[tuple[int, int, int], Mapping[str, object]],
    v33_parameters: Mapping[str, object],
) -> tuple[float, ...]:
    seat_swap = int(descriptor.source_game["seat_swap"])
    key = (descriptor.generation, descriptor.pair_index, seat_swap)
    source = sidecar_descriptors.get(key)
    if (
        source is None
        or source.get("partition") != descriptor.partition
        or int(source.get("decisions", -1))
        != int(descriptor.source_game["decisions"])
        or int(source.get("source_row_start", -1))
        != int(descriptor.source_game["source_row_start"])
    ):
        raise TerminalReanalysisProbeError("terminal v33 sidecar descriptor differs")
    path = SIDECAR_ROOT / str(source["sidecar"])
    _private_file(path)
    if (
        path.stat().st_size != int(source["sidecar_bytes"])
        or _sha256_file(path) != source["sidecar_sha256"]
    ):
        raise TerminalReanalysisProbeError("terminal v33 sidecar payload differs")
    selected = None
    header = None
    with path.open("r", encoding="utf-8") as stream:
        for line_index, line in enumerate(stream):
            if line_index == 0:
                header = json.loads(line)
            elif line_index == decision_index + 1:
                selected = json.loads(line)
                break
    preferences = None if selected is None else selected.get("action_preferences")
    if (
        not isinstance(header, dict)
        or header.get("kind") != "header"
        or not isinstance(selected, dict)
        or selected.get("kind") != "label"
        or selected.get("decision_index") != decision_index
        or selected.get("source_action_id") not in actions
        or not isinstance(preferences, list)
        or [item.get("action_id") for item in preferences] != list(actions)
    ):
        raise TerminalReanalysisProbeError("terminal v33 sidecar row differs")
    features = np.asarray(
        [
            [float(item["breakdown"][field]) for field in COMPONENT_FIELDS[:-1]]
            + [float(item["tactical_rank_ordinal"])]
            for item in preferences
        ],
        dtype=np.float64,
    )
    sigma = np.asarray(v33_parameters["sigma"], dtype=np.float64)
    direction = np.asarray(v33_parameters["direction"], dtype=np.float64)
    if (
        features.shape != (len(actions), len(COMPONENT_FIELDS))
        or not np.all(np.isfinite(features))
        or behavior.shape != (len(actions),)
    ):
        raise TerminalReanalysisProbeError("terminal v33 feature array differs")
    mean = np.sum(behavior[:, None] * features, axis=0, dtype=np.float64)
    score = ((features - mean) / sigma) @ direction
    if score.shape != (len(actions),) or not np.all(np.isfinite(score)):
        raise TerminalReanalysisProbeError("terminal v33 score differs")
    return tuple(float(value) for value in score)


def _chance_descriptor(state: object) -> tuple[int, int, tuple[int, ...]]:
    serialized = json.loads(state.serialize())
    pending = serialized.get("data", {}).get("pending_shuffle")
    if not isinstance(pending, dict):
        raise TerminalReanalysisProbeError("terminal chance descriptor is absent")
    candidates = tuple(sorted(int(value) for value in pending.get("remaining", ())))
    if (
        not candidates
        or len(candidates) != len(set(candidates))
        or any(value < 0 or value > 0xFFFF for value in candidates)
    ):
        raise TerminalReanalysisProbeError("terminal chance candidates differ")
    return int(pending["scope"]), int(pending["invocation_index"]), candidates


def _advance_source_chance(state: object, root_seed: int) -> None:
    while state.is_chance_node():
        scope, invocation, candidates = _chance_descriptor(state)
        outcomes = sorted(state.chance_outcomes())
        probabilities = [float(probability) for _, probability in outcomes]
        word = source_chance_word(root_seed, scope, invocation, candidates)
        action = int(outcomes[sample_index(probabilities, unit_interval(word))][0])
        state.apply_action(action)


def _raw_root_context(
    *,
    game: object,
    descriptor: PairDescriptor,
    source: SourceGeneration,
    sidecar_descriptors: Mapping[tuple[int, int, int], Mapping[str, object]],
    v33_parameters: Mapping[str, object],
    action_families: np.ndarray,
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
        raise TerminalReanalysisProbeError("terminal source game shard differs")
    row_start = int(source_game["row_start"])
    decisions = int(source_game["decisions"])
    branching = tuple(
        local
        for local in range(decisions)
        if int(source.offsets[row_start + local + 1])
        - int(source.offsets[row_start + local])
        > 1
    )
    selected_decision = select_root_decision(
        descriptor.generation,
        descriptor.pair_index,
        seat_swap,
        branching,
    )
    raw_path = _generation_root(descriptor.generation) / str(
        descriptor.source_game["file"]
    )
    _private_file(raw_path)
    if (
        raw_path.stat().st_size != int(descriptor.source_game["bytes"])
        or _sha256_file(raw_path) != descriptor.source_game["sha256"]
    ):
        raise TerminalReanalysisProbeError("terminal raw source game differs")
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
            raise TerminalReanalysisProbeError("terminal raw header differs")
        for local in range(selected_decision + 1):
            _advance_source_chance(state, descriptor.root_seed)
            if state.is_terminal() or state.is_chance_node():
                raise TerminalReanalysisProbeError(
                    "terminal replay did not reach a player decision"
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
                or [int(item.get("action", -1)) for item in root_actions]
                != list(legal)
                or tuple(int(item.get("visits", -1)) for item in root_actions)
                != shard_visits
                or sum(shard_visits) != 256
                or int(label.get("chosen_action_id", -1)) not in legal
                or int(label.get("branching_index", -1)) != branch_ordinal
            ):
                raise TerminalReanalysisProbeError(
                    f"terminal source row alignment differs: "
                    f"g{descriptor.generation}/p{descriptor.pair_index}/d{local}"
                )
            if len(legal) > 1:
                expected_temperature = 1.0 if branch_ordinal < 24 else 0.25
                if not math.isclose(
                    float(label.get("temperature", -1.0)),
                    expected_temperature,
                    rel_tol=0.0,
                    abs_tol=0.0,
                ):
                    raise TerminalReanalysisProbeError(
                        "terminal source temperature differs"
                    )
                branch_ordinal += 1
            if local == selected_decision:
                selected_label = label
                break
            state.apply_action(int(label["chosen_action_id"]))
    if selected_label is None or selected_decision not in branching:
        raise TerminalReanalysisProbeError("terminal selected root is absent")
    actor = int(selected_label["actor"])
    actions = tuple(int(value) for value in selected_label["legal_action_ids"])
    root_actions = selected_label["root_actions"]
    visits = tuple(int(item["visits"]) for item in root_actions)
    branching_index = int(selected_label["branching_index"])
    behavior = behavior_probability(visits, branching_index)
    v33_score = _sidecar_score(
        descriptor=descriptor,
        decision_index=selected_decision,
        actions=actions,
        behavior=behavior,
        sidecar_descriptors=sidecar_descriptors,
        v33_parameters=v33_parameters,
    )
    source_information_string = state.information_state_string(actor)
    source_information_tensor = state.information_state_tensor(actor)
    source_legal = state.legal_actions()
    worlds: list[object] = []
    serializations: list[str] = []
    for quantile in BELIEF_QUANTILES:
        calls = 0

        def rng() -> float:
            nonlocal calls
            calls += 1
            return quantile

        sampled = state.resample_from_infostate(actor, rng)
        if (
            calls != 1
            or sampled.current_player() != actor
            or sampled.legal_actions() != source_legal
            or sampled.information_state_string(actor) != source_information_string
            or sampled.information_state_tensor(actor) != source_information_tensor
        ):
            raise TerminalReanalysisProbeError(
                "terminal sampled information boundary differs"
            )
        serialization = sampled.serialize()
        restored = game.deserialize_state(serialization)
        if restored.serialize() != serialization:
            raise TerminalReanalysisProbeError(
                "terminal sampled serialization round-trip differs"
            )
        worlds.append(sampled)
        serializations.append(serialization)
    return RootContext(
        descriptor=descriptor,
        state=state,
        actor=actor,
        age=int(source.information[row_start + selected_decision, 6]),
        decision_index=selected_decision,
        branching_index=branching_index,
        chosen_action=int(selected_label["chosen_action_id"]),
        actions=actions,
        visits=visits,
        v33_score=v33_score,
        action_families=tuple(int(action_families[action]) for action in actions),
        sampled_worlds=tuple(worlds),
        unique_worlds=len(set(serializations)),
    )


def _make_trajectories(contexts: Sequence[RootContext]) -> list[Trajectory]:
    trajectories: list[Trajectory] = []
    for root_index, context in enumerate(contexts):
        for action_index, action in enumerate(context.actions):
            for quantile_index, world in enumerate(context.sampled_worlds):
                child = world.clone()
                if action not in child.legal_actions():
                    raise TerminalReanalysisProbeError(
                        "terminal root action is illegal in sampled world"
                    )
                child.apply_action(action)
                trajectories.append(
                    Trajectory(
                        root_index=root_index,
                        action_index=action_index,
                        quantile_index=quantile_index,
                        root_actor=context.actor,
                        generation=context.descriptor.generation,
                        pair_index=context.descriptor.pair_index,
                        state=child,
                    )
                )
    return trajectories


def _advance_terminal_chance(trajectory: Trajectory, max_history: int) -> None:
    while trajectory.state.is_chance_node():
        scope, invocation, candidates = _chance_descriptor(trajectory.state)
        outcomes = sorted(trajectory.state.chance_outcomes())
        probabilities = [float(probability) for _, probability in outcomes]
        word = terminal_chance_word(
            generation=trajectory.generation,
            pair_index=trajectory.pair_index,
            quantile_index=trajectory.quantile_index,
            chance_ordinal=trajectory.chance_ordinal,
            semantic_scope_id=scope,
            invocation_index=invocation,
            sorted_candidate_ids=candidates,
        )
        action = int(outcomes[sample_index(probabilities, unit_interval(word))][0])
        trajectory.state.apply_action(action)
        trajectory.chance_ordinal += 1
        trajectory.transitions += 1
        if (
            trajectory.transitions > max_history
            or len(trajectory.state.history()) > max_history
        ):
            raise TerminalReanalysisProbeError(
                "terminal chance rollout exceeded history bound"
            )


def _terminal_result(trajectory: Trajectory) -> tuple[int, str]:
    returns = tuple(float(value) for value in trajectory.state.returns())
    serialized = json.loads(trajectory.state.serialize())
    terminal = serialized.get("data", {}).get("terminal")
    if (
        len(returns) != 2
        or returns[0] != -returns[1]
        or returns[trajectory.root_actor] not in (-1.0, 0.0, 1.0)
        or not isinstance(terminal, list)
        or len(terminal) != 2
        or int(terminal[0]) not in TERMINAL_REASON_NAMES
    ):
        raise TerminalReanalysisProbeError("terminal rollout result differs")
    return int(returns[trajectory.root_actor]), TERMINAL_REASON_NAMES[int(terminal[0])]


def _rollout_trajectories(
    *,
    trajectories: Sequence[Trajectory],
    model: object,
    device: object,
    game: object,
) -> tuple[dict[tuple[int, int, int], tuple[int, str]], dict[str, object]]:
    import torch

    active = list(trajectories)
    results: dict[tuple[int, int, int], tuple[int, str]] = {}
    max_history = int(game.max_game_length())
    inference_batches = 0
    inference_rows = 0
    policy_decisions = 0
    chance_actions = 0
    maximum_history = 0
    illegal_mask_exact = True
    while active:
        next_active: list[Trajectory] = []
        for offset in range(0, len(active), INFERENCE_BATCH_SIZE):
            candidates = active[offset : offset + INFERENCE_BATCH_SIZE]
            player: list[Trajectory] = []
            for trajectory in candidates:
                before = trajectory.chance_ordinal
                _advance_terminal_chance(trajectory, max_history)
                chance_actions += trajectory.chance_ordinal - before
                maximum_history = max(maximum_history, len(trajectory.state.history()))
                if trajectory.state.is_terminal():
                    key = (
                        trajectory.root_index,
                        trajectory.action_index,
                        trajectory.quantile_index,
                    )
                    if key in results:
                        raise TerminalReanalysisProbeError(
                            "terminal trajectory identity is duplicated"
                        )
                    results[key] = _terminal_result(trajectory)
                else:
                    if trajectory.state.is_chance_node():
                        raise TerminalReanalysisProbeError(
                            "terminal chance rollout did not advance"
                        )
                    player.append(trajectory)
            if not player:
                continue
            information = np.empty(
                (len(player), INFORMATION_STATE_SIZE), dtype=np.float32
            )
            legal_mask = np.zeros((len(player), ACTION_COUNT), dtype=np.bool_)
            legal_lists: list[tuple[int, ...]] = []
            for row, trajectory in enumerate(player):
                actor = int(trajectory.state.current_player())
                legal = tuple(int(value) for value in trajectory.state.legal_actions())
                if (
                    actor not in (0, 1)
                    or not legal
                    or any(action < 0 or action >= ACTION_COUNT for action in legal)
                    or tuple(sorted(legal)) != legal
                ):
                    raise TerminalReanalysisProbeError(
                        "terminal policy decision boundary differs"
                    )
                tensor = np.asarray(
                    trajectory.state.information_state_tensor(actor),
                    dtype=np.float32,
                )
                if tensor.shape != (INFORMATION_STATE_SIZE,) or not np.all(
                    np.isfinite(tensor)
                ):
                    raise TerminalReanalysisProbeError(
                        "terminal policy information tensor differs"
                    )
                information[row] = tensor
                legal_mask[row, list(legal)] = True
                legal_lists.append(legal)
            with torch.inference_mode():
                inputs = torch.from_numpy(information).to(device)
                masks = torch.from_numpy(legal_mask).to(device)
                logits, _ = model(inputs, masks)
                if logits.shape != (len(player), ACTION_COUNT):
                    raise TerminalReanalysisProbeError(
                        "terminal policy output shape differs"
                    )
                legal_finite = torch.isfinite(logits[masks]).all()
                illegal_values = logits[~masks]
                mask_exact = bool(
                    torch.all(illegal_values == -1_000_000_000.0).item()
                )
                illegal_mask_exact = illegal_mask_exact and mask_exact
                if not bool(legal_finite.item()) or not mask_exact:
                    raise TerminalReanalysisProbeError(
                        "terminal policy legal mask differs"
                    )
                selected = torch.argmax(logits, dim=1).cpu().numpy()
            inference_batches += 1
            inference_rows += len(player)
            for row, trajectory in enumerate(player):
                action = int(selected[row])
                if action not in legal_lists[row]:
                    raise TerminalReanalysisProbeError(
                        "terminal policy argmax is illegal"
                    )
                trajectory.state.apply_action(action)
                trajectory.transitions += 1
                policy_decisions += 1
                if (
                    trajectory.transitions > max_history
                    or len(trajectory.state.history()) > max_history
                ):
                    raise TerminalReanalysisProbeError(
                        "terminal policy rollout exceeded history bound"
                    )
                next_active.append(trajectory)
        active = next_active
    if len(results) != len(trajectories):
        raise TerminalReanalysisProbeError("terminal rollout result count differs")
    return results, {
        "trajectories": len(trajectories),
        "inference_batches": inference_batches,
        "inference_rows": inference_rows,
        "policy_decisions": policy_decisions,
        "chance_actions": chance_actions,
        "maximum_history": maximum_history,
        "illegal_mask_exact": illegal_mask_exact,
    }


def _contexts_to_roots(
    contexts: Sequence[RootContext],
    results: Mapping[tuple[int, int, int], tuple[int, str]],
) -> tuple[ReanalyzedRoot, ...]:
    roots: list[ReanalyzedRoot] = []
    for root_index, context in enumerate(contexts):
        returns: list[tuple[int, int, int, int]] = []
        reasons: list[tuple[str, str, str, str]] = []
        for action_index in range(len(context.actions)):
            action_results = tuple(
                results[(root_index, action_index, quantile_index)]
                for quantile_index in range(len(BELIEF_QUANTILES))
            )
            returns.append(tuple(value[0] for value in action_results))
            reasons.append(tuple(value[1] for value in action_results))
        roots.append(
            ReanalyzedRoot(
                partition=context.descriptor.partition,
                generation=context.descriptor.generation,
                pair_index=context.descriptor.pair_index,
                seat_swap=int(context.descriptor.source_game["seat_swap"]),
                decision_index=context.decision_index,
                branching_index=context.branching_index,
                actor=context.actor,
                age=context.age,
                chosen_action=context.chosen_action,
                actions=context.actions,
                visits=context.visits,
                terminal_returns=tuple(returns),
                terminal_reasons=tuple(reasons),
                action_families=context.action_families,
                advantage=0.0,
                source_terminal_reason="sealed",
                v33_score=context.v33_score,
                unique_worlds=context.unique_worlds,
                repeated_quantiles=len(BELIEF_QUANTILES) - context.unique_worlds,
            )
        )
    return tuple(roots)


def _runner_rollout(
    *,
    contexts: Sequence[RootContext],
    scratch_path: Path,
    build_root: Path,
) -> tuple[dict[tuple[int, int, int], tuple[int, str]], dict[str, object]]:
    payload = {
        "contract_id": "rapid-v34-terminal-rollout-input-v1",
        "schema_version": 1,
        "run_seed": RUN_SEED,
        "batch_size": INFERENCE_BATCH_SIZE,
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
    _write_private_json_once(scratch_path, payload)
    input_sha256 = _sha256_file(scratch_path)
    environment = dict(os.environ)
    environment["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
    try:
        completed = subprocess.run(
            [
                str(Path(build_root) / "duel_evaluation_runner"),
                "--mode",
                "rapid-v34-terminal-rollout",
                "--input",
                str(scratch_path),
                "--policy-bundle",
                str(PARENT_BUNDLE),
            ],
            cwd=ROOT,
            env=environment,
            check=False,
            capture_output=True,
            text=True,
        )
    finally:
        scratch_path.unlink(missing_ok=True)
    if completed.returncode != 0:
        raise TerminalReanalysisProbeError(
            "terminal C++ rollout failed: " + completed.stderr.strip()
        )
    try:
        output = json.loads(completed.stdout)
    except json.JSONDecodeError as error:
        raise TerminalReanalysisProbeError(
            "terminal C++ rollout output is invalid"
        ) from error
    if (
        output.get("contract_id") != "rapid-v34-terminal-rollout-output-v1"
        or output.get("schema_version") != 1
        or not isinstance(output.get("terminal_returns"), list)
        or not isinstance(output.get("terminal_reasons"), list)
        or not isinstance(output.get("metrics"), dict)
    ):
        raise TerminalReanalysisProbeError(
            "terminal C++ rollout contract differs"
        )
    returns = output["terminal_returns"]
    reasons = output["terminal_reasons"]
    results: dict[tuple[int, int, int], tuple[int, str]] = {}
    if len(returns) != len(contexts) or len(reasons) != len(contexts):
        raise TerminalReanalysisProbeError("terminal C++ root count differs")
    for root_index, context in enumerate(contexts):
        if (
            len(returns[root_index]) != len(context.actions)
            or len(reasons[root_index]) != len(context.actions)
        ):
            raise TerminalReanalysisProbeError(
                "terminal C++ action count differs"
            )
        for action_index in range(len(context.actions)):
            if (
                len(returns[root_index][action_index]) != len(BELIEF_QUANTILES)
                or len(reasons[root_index][action_index])
                != len(BELIEF_QUANTILES)
            ):
                raise TerminalReanalysisProbeError(
                    "terminal C++ quantile count differs"
                )
            for quantile_index in range(len(BELIEF_QUANTILES)):
                value = returns[root_index][action_index][quantile_index]
                reason = reasons[root_index][action_index][quantile_index]
                if value not in (-1, 0, 1) or reason not in TERMINAL_REASON_NAMES.values():
                    raise TerminalReanalysisProbeError(
                        "terminal C++ result lattice differs"
                    )
                results[(root_index, action_index, quantile_index)] = (
                    int(value),
                    str(reason),
                )
    metrics = dict(output["metrics"])
    if (
        metrics.get("trajectories") != len(results)
        or metrics.get("fixed_batch_size") != INFERENCE_BATCH_SIZE
        or not metrics.get("illegal_mask_exact")
        or not metrics.get("policy_parity_exact")
        or metrics.get("actor_value_read") is not False
    ):
        raise TerminalReanalysisProbeError(
            "terminal C++ rollout metrics differ: "
            + json.dumps(metrics, sort_keys=True)
        )
    metrics["input_sha256"] = input_sha256
    return results, metrics


def _read_outcomes(
    roots: Sequence[ReanalyzedRoot],
) -> tuple[ReanalyzedRoot, ...]:
    manifests: dict[int, dict[str, object]] = {}
    for generation in GENERATIONS:
        path = _generation_root(generation) / "manifest.json"
        manifests[generation] = _sealed_json(
            path,
            expected_semantic=EXPECTED_SELF_PLAY_SHA256[generation],
            expected_file=EXPECTED_SELF_PLAY_MANIFEST_FILE_SHA256[generation],
        )
    result: list[ReanalyzedRoot] = []
    for root in roots:
        games = {
            (int(game["pair_index"]), int(game["seat_swap"])): game
            for game in manifests[root.generation]["games"]
        }
        own = games.get((root.pair_index, root.seat_swap))
        other = games.get((root.pair_index, 1 - root.seat_swap))
        if own is None or other is None:
            raise TerminalReanalysisProbeError("terminal pair outcome is absent")
        own_returns = tuple(float(value) for value in own["returns"])
        other_returns = tuple(float(value) for value in other["returns"])
        advantage = 0.5 * (
            own_returns[root.actor] - other_returns[root.actor]
        )
        if advantage not in (-1.0, 0.0, 1.0):
            raise TerminalReanalysisProbeError("terminal pair advantage differs")
        result.append(
            dataclasses.replace(
                root,
                advantage=advantage,
                source_terminal_reason=str(own["terminal_reason"]),
            )
        )
    return tuple(result)


def _policy_parity_probe(model: object, device: object, context: RootContext) -> dict[str, object]:
    import torch

    information = torch.tensor(
        context.state.information_state_tensor(context.actor),
        dtype=torch.float32,
        device=device,
    ).unsqueeze(0)
    mask = torch.zeros((1, ACTION_COUNT), dtype=torch.bool, device=device)
    mask[0, list(context.actions)] = True
    with torch.inference_mode():
        first, _ = model(information, mask)
        second, _ = model(information, mask)
    if (
        first.shape != (1, ACTION_COUNT)
        or not torch.equal(first, second)
        or not bool(torch.isfinite(first[mask]).all().item())
        or not bool(torch.all(first[~mask] == -1_000_000_000.0).item())
        or int(torch.argmax(first, dim=1).item()) not in context.actions
    ):
        raise TerminalReanalysisProbeError("terminal policy parity differs")
    payload = first.detach().cpu().numpy().astype("<f4", copy=False)
    return {
        "bit_exact": True,
        "logits_sha256": sha256_array(payload),
        "actor_value_read": False,
    }


def _partition_roots(
    roots: Sequence[ReanalyzedRoot], partition: str
) -> tuple[ReanalyzedRoot, ...]:
    return tuple(
        sorted(
            (root for root in roots if root.partition == partition),
            key=lambda root: (root.generation, root.pair_index),
        )
    )


def _run_once(
    *,
    repetition: int,
    pair_descriptors: Sequence[PairDescriptor],
    sidecars: Mapping[str, object],
    v33_parameters: Mapping[str, object],
    formal_started: float,
    scratch_root: Path,
    build_root: Path,
) -> dict[str, object]:
    import torch
    import pyspiel

    started = time.monotonic()
    sources, self_play_identity = _load_sources()
    game = pyspiel.load_game("seven_wonders_duel")
    initial = game.new_initial_state()
    initial_serialization = initial.serialize()
    if game.deserialize_state(initial_serialization).serialize() != initial_serialization:
        raise TerminalReanalysisProbeError("terminal pyspiel round-trip differs")
    descriptors = create_action_descriptors()
    if descriptors.contract_sha256 != EXPECTED_ACTION_DESCRIPTOR_SHA256:
        raise TerminalReanalysisProbeError("terminal action descriptor differs")
    action_families = descriptors.kind.detach().cpu().numpy().astype(np.int64)
    if action_families.shape != (ACTION_COUNT,):
        raise TerminalReanalysisProbeError("terminal action-family array differs")
    sidecar_descriptors = {
        (
            int(item["generation"]),
            int(item["pair_index"]),
            int(item["seat_swap"]),
        ): item
        for item in sidecars["games"]
    }
    if len(sidecar_descriptors) != len(sidecars["games"]):
        raise TerminalReanalysisProbeError("terminal sidecar identities overlap")
    if not torch.cuda.is_available():
        raise TerminalReanalysisProbeError("terminal development requires CUDA")

    first_context = _raw_root_context(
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
    first_roots = _contexts_to_roots((first_context,), first_results)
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
        json.dumps({"progress": "rapid-v34-first-root", **event}, sort_keys=True),
        flush=True,
    )
    if repetition == 1 and first_progress >= FIRST_PROGRESS_DEADLINE_SECONDS:
        raise TerminalReanalysisProbeError(
            "terminal development missed first progress deadline"
        )
    del first_results

    remaining_contexts = tuple(
        _raw_root_context(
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
    parity = {
        "bit_exact": bool(
            first_rollout["policy_parity_exact"]
            and remaining_rollout["policy_parity_exact"]
        ),
        "runner": "duel_evaluation_runner",
        "actor_value_read": False,
    }
    remaining_roots = _contexts_to_roots(remaining_contexts, remaining_results)
    outcome_free_roots = first_roots + remaining_roots
    if len(outcome_free_roots) != sum(EXPECTED_PARTITION_ROOTS.values()):
        raise TerminalReanalysisProbeError("terminal teacher root count differs")

    # Freeze the only v34 fitted parameter before loading either seat's outcome.
    provisional_update = build_partition(
        "update",
        _partition_roots(outcome_free_roots, "update"),
        outcomes_bound=False,
    )
    scale, scale_fit = fit_tilt_scale(provisional_update)
    bound_roots = _read_outcomes(outcome_free_roots)
    partitions = {
        name: build_partition(name, _partition_roots(bound_roots, name))
        for name in ("update", "control", "audit")
    }
    v33_scale = float(v33_parameters["scale"])
    update_report, _ = evaluate_partition(
        partitions["update"], scale=scale, v33_scale=v33_scale
    )
    control_report, control_arrays = evaluate_partition(
        partitions["control"], scale=scale, v33_scale=v33_scale
    )
    audit_report, audit_arrays = evaluate_partition(
        partitions["audit"], scale=scale, v33_scale=v33_scale
    )
    combined = combine_evaluations(control_arrays, audit_arrays)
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
            "inference_batches",
            "inference_rows",
            "policy_decisions",
            "chance_actions",
        )
    }
    rollout["maximum_history"] = max(
        int(first_rollout["maximum_history"]),
        int(remaining_rollout["maximum_history"]),
    )
    rollout["illegal_mask_exact"] = bool(
        first_rollout["illegal_mask_exact"]
        and remaining_rollout["illegal_mask_exact"]
    )
    rollout["policy_parity_exact"] = bool(
        first_rollout["policy_parity_exact"]
        and remaining_rollout["policy_parity_exact"]
    )
    rollout["fixed_batch_size"] = INFERENCE_BATCH_SIZE
    rollout["actor_value_read"] = False
    rollout["input_sha256"] = [
        first_rollout["input_sha256"],
        remaining_rollout["input_sha256"],
    ]
    if rollout["trajectories"] != trajectories:
        raise TerminalReanalysisProbeError("terminal trajectory total differs")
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
            "inference_batch_size": INFERENCE_BATCH_SIZE,
            "numeric_runtime": "cuda-fp32-tf32-disabled",
            "target_kl": scale_fit["target_kl"],
            "bisection_steps": scale_fit["bisection_steps"],
            "root_selector": "sha256-minimum-v1",
            "continuation": "v6-direct-policy-terminal-v1",
            "actor_value_read": False,
            "source_outcome_teacher": False,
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
                str(key): value for key, value in sorted(unique_world_histogram.items())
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
            "terminal_returns_sha256": sha256_array(terminal_payload),
            "scale_sha256": sha256_array(np.asarray([scale], dtype="<f8")),
            "v33_direction_sha256": EXPECTED_V33_DIRECTION_SHA256,
        },
        "scale_fit": scale_fit,
        "update": update_report,
        "control": control_report,
        "audit": audit_report,
        "combined": combined,
        "rollout": rollout,
        "policy_parity": parity,
        "outcome_isolation": {
            "root_selection_outcome_free": True,
            "teacher_outcome_free": True,
            "scale_frozen_before_pair_terminal": True,
            "source_actual_world_excluded": True,
        },
        "information_boundary_exact": True,
        "progress_events": [event],
        "first_progress_seconds": first_progress,
        "elapsed_seconds": elapsed,
        "peak_cuda_bytes": max(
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
        raise TerminalReanalysisProbeError("terminal build identity is incomplete")
    cache_text = cache.read_text(encoding="utf-8")
    if (
        "CMAKE_CXX_COMPILER:UNINITIALIZED=clang++-17" not in cache_text
        or "CMAKE_C_COMPILER:UNINITIALIZED=clang-17" not in cache_text
        or "SEVEN_WONDERS_DUEL_BUILD_EVALUATION_RUNNER:BOOL=ON" not in cache_text
    ):
        raise TerminalReanalysisProbeError("terminal Clang build contract differs")
    return {
        "build_root": str(build_root),
        "clang": "17",
        "pyspiel_file": str(pyspiel_path),
        "pyspiel_sha256": _sha256_file(pyspiel_path),
        "runner_sha256": _sha256_file(runner),
        "cmake_cache_sha256": _sha256_file(cache),
    }


def _cgroup_memory_peak() -> int | None:
    path = Path("/sys/fs/cgroup/memory.peak")
    if not path.is_file():
        return None
    value = path.read_text(encoding="ascii").strip()
    return int(value) if value.isdigit() else None


def run_development(*, output: Path, build_root: Path) -> int:
    import torch

    output = Path(output).resolve()
    if output != DEFAULT_OUTPUT.resolve():
        raise TerminalReanalysisProbeError(
            "terminal output differs from preregistration"
        )
    if output.exists():
        raise TerminalReanalysisProbeError("terminal output exists")
    source = _source_identity()
    build = _build_identity(build_root)
    started = time.monotonic()
    building = output.with_name(f"{output.name}.building-{os.getpid()}")
    if building.exists():
        raise TerminalReanalysisProbeError("stale terminal build root exists")
    building.mkdir(parents=True, mode=0o700)
    building.chmod(0o700)
    try:
        pair_split, sidecars, v33_parameters, parent = _load_frozen_inputs()
        pairs = _pair_descriptors(pair_split)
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
            and first["policy_parity"]["bit_exact"]
            and not first["policy_parity"]["actor_value_read"]
            and first["rollout"]["illegal_mask_exact"]
            and first["rollout"]["maximum_history"] <= 512
            and all(first["outcome_isolation"].values())
            and first["counts"]["roots"] == sum(EXPECTED_PARTITION_ROOTS.values())
            and first["counts"]["trajectories"]
            == first["rollout"]["trajectories"]
            and first["counts"]["partition_roots"] == EXPECTED_PARTITION_ROOTS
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
            raise TerminalReanalysisProbeError(
                "terminal development exceeded deadline"
            )
        verdict = "GO" if gates["passed"] else "NO-GO"
        inputs = {
            "pair_split_sha256": pair_split["manifest_sha256"],
            "pair_split_file_sha256": EXPECTED_PAIR_SPLIT_FILE_SHA256,
            "sidecar_sha256": sidecars["manifest_sha256"],
            "sidecar_file_sha256": EXPECTED_SIDECAR_FILE_SHA256,
            "self_play_sha256": {
                str(generation): EXPECTED_SELF_PLAY_SHA256[generation]
                for generation in GENERATIONS
            },
            "parent_bundle_sha256": parent["bundle_sha256"],
            "parent_manifest_file_sha256": EXPECTED_PARENT_MANIFEST_FILE_SHA256,
            "parent_model_sha256": EXPECTED_PARENT_MODEL_SHA256,
            "v33_report_sha256": EXPECTED_V33_REPORT_SHA256,
            "v33_report_file_sha256": EXPECTED_V33_REPORT_FILE_SHA256,
            "v33_direction_sha256": EXPECTED_V33_DIRECTION_SHA256,
            "action_descriptor_sha256": EXPECTED_ACTION_DESCRIPTOR_SHA256,
        }
        report = {
            "contract_id": REPORT_CONTRACT_ID,
            "schema_version": SCHEMA_VERSION,
            "mechanism_contract_id": CONTRACT_ID,
            **source,
            "verdict": verdict,
            "candidate_use": (
                "new-terminal-teacher-ticket-only" if verdict == "GO" else "forbidden"
            ),
            "selected": None,
            "runtime": {
                "image": PINNED_IMAGE,
                "image_id": PINNED_IMAGE_ID,
                "numeric_runtime": "cuda-fp32-tf32-disabled-deterministic",
                "device": torch.cuda.get_device_name(0),
                "peak_cuda_bytes": max(
                    int(first["peak_cuda_bytes"]), int(second["peak_cuda_bytes"])
                ),
                "process_peak_rss_kib": resource.getrusage(
                    resource.RUSAGE_SELF
                ).ru_maxrss,
                "cgroup_memory_peak_bytes": _cgroup_memory_peak(),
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
        _write_private_json_once(building / "report.json", report)
        if [path.name for path in building.iterdir()] != ["report.json"]:
            raise TerminalReanalysisProbeError("terminal output contains extra files")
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
            "Run the preregistered Rapid v34 information-set terminal "
            "reanalysis development."
        )
    )
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--build-root", type=Path, default=DEFAULT_BUILD_ROOT)
    arguments = parser.parse_args()
    return run_development(output=arguments.output, build_root=arguments.build_root)


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except (TerminalReanalysisError, TerminalReanalysisProbeError) as error:
        print(json.dumps({"ok": False, "error": str(error)}, sort_keys=True))
        raise SystemExit(1) from error
