#!/usr/bin/env python3
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import resource
import stat
import subprocess
import sys
import time
from pathlib import Path
from typing import Mapping

import numpy as np


ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


from tools.ai.neural_search.behavior_component_gradient import (  # noqa: E402
    COMPONENT_FIELDS,
    CONTRACT_ID,
    EXPECTED_PARTITION_COUNTS,
    FEATURE_COUNT,
    FIRST_PROGRESS_DEADLINE_SECONDS,
    FIRST_PROGRESS_SIDECARS,
    GENERATIONS,
    REPORT_CONTRACT_ID,
    RUN_SEED,
    SCHEMA_VERSION,
    TARGET_KL,
    TOTAL_DEADLINE_SECONDS,
    BehaviorComponentGradientError,
    ComponentPartition,
    canonical_sha256,
    combine_evaluations,
    development_gates,
    evaluate_partition,
    fit_component_direction,
    fit_tilt_scale,
    reproducible_view,
    sha256_array,
)
from tools.ai.neural_search.bundle import INFORMATION_STATE_SIZE  # noqa: E402
from tools.ai.neural_search.preference_distillation import (  # noqa: E402
    BREAKDOWN_FIELDS,
    PREFERENCE_POLICY,
    PREFERENCE_POLICY_HASH,
    PREFERENCE_SIDECAR_CONTRACT_ID,
    RANK_ORDINALS,
    MappedPreferenceCorpus,
)
from tools.ai.neural_search.runtime import runtime_snapshot  # noqa: E402
from tools.ai.neural_search.split import semantic_sha256  # noqa: E402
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
UPDATE_CONTROL_INDEX = TEACHER_ROOT / "update-control-index"
AUDIT_INDEX = TEACHER_ROOT / "audit-index"
DEFAULT_OUTPUT = ROOT / (
    "artifacts/ai-training/rapid-v33-behavior-centered-onestep-components/"
    "development-v1"
)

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
EXPECTED_UPDATE_CONTROL_INDEX_SHA256 = (
    "ef063cb64283ac7cc33bd255b2d2ab863ad5fa9a213346352213deeeae826b34"
)
EXPECTED_UPDATE_CONTROL_INDEX_FILE_SHA256 = (
    "59e2be4a19550d952d796a2ff36677240d4304a2efdd6cdef707eeb85b4767b3"
)
EXPECTED_AUDIT_INDEX_SHA256 = (
    "91c6bb5576fd5d41f4ca1a84db23083eceb0d7c8b6193099f43fa3c45ae6dc5c"
)
EXPECTED_AUDIT_INDEX_FILE_SHA256 = (
    "ee455c2edc5b6fe83e0a9afa62462f20da6d0f7bae80bbaf4cb9ad274118b230"
)


class BehaviorComponentProbeError(RuntimeError):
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
        raise BehaviorComponentProbeError(
            f"component input is missing, symlinked, or exposed: {path}"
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
        raise BehaviorComponentProbeError(
            "component development requires clean source"
        )
    return {"source_commit": commit, "clean_worktree": True}


def _sealed_json(
    path: Path, *, expected_semantic: str, expected_file: str
) -> dict[str, object]:
    _private_file(path)
    if _sha256_file(path) != expected_file:
        raise BehaviorComponentProbeError(f"component manifest file differs: {path}")
    value = json.loads(path.read_text(encoding="utf-8"))
    identity = {key: item for key, item in value.items() if key != "manifest_sha256"}
    if (
        value.get("manifest_sha256") != expected_semantic
        or semantic_sha256(identity) != expected_semantic
    ):
        raise BehaviorComponentProbeError(
            f"component manifest semantic identity differs: {path}"
        )
    return value


def _generation_root(generation: int) -> Path:
    return SELF_PLAY_ROOT / f"generation-{generation:06d}" / "self-play"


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
                raise BehaviorComponentProbeError(
                    f"component source shard differs: {path}"
                )
        self.information = np.memmap(
            self.root / files["information_state"]["file"],
            dtype="<i2",
            mode="r",
            shape=(rows, INFORMATION_STATE_SIZE),
        )
        self.actor = np.memmap(
            self.root / files["actor"]["file"], dtype="i1", mode="r", shape=(rows,)
        )
        self.target = np.memmap(
            self.root / files["terminal_return"]["file"],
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
            for game in manifest["games"]
        }


def _sealed_inputs() -> tuple[
    dict[int, SourceGeneration],
    dict[str, object],
    dict[str, object],
    MappedPreferenceCorpus,
    MappedPreferenceCorpus,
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
    update_control_manifest = _sealed_json(
        UPDATE_CONTROL_INDEX / "manifest.json",
        expected_semantic=EXPECTED_UPDATE_CONTROL_INDEX_SHA256,
        expected_file=EXPECTED_UPDATE_CONTROL_INDEX_FILE_SHA256,
    )
    audit_manifest = _sealed_json(
        AUDIT_INDEX / "manifest.json",
        expected_semantic=EXPECTED_AUDIT_INDEX_SHA256,
        expected_file=EXPECTED_AUDIT_INDEX_FILE_SHA256,
    )
    for root, manifest in (
        (UPDATE_CONTROL_INDEX, update_control_manifest),
        (AUDIT_INDEX, audit_manifest),
    ):
        for descriptor in manifest["format"]["files"].values():
            path = root / descriptor["file"]
            _private_file(path)
            if (
                path.stat().st_size != descriptor["bytes"]
                or _sha256_file(path) != descriptor["sha256"]
            ):
                raise BehaviorComponentProbeError(
                    f"component preference index file differs: {path}"
                )
    manifests = {}
    for generation in GENERATIONS:
        path = _generation_root(generation) / "manifest.json"
        manifests[generation] = _sealed_json(
            path,
            expected_semantic=EXPECTED_SELF_PLAY_SHA256[generation],
            expected_file=EXPECTED_SELF_PLAY_MANIFEST_FILE_SHA256[generation],
        )
        if (
            manifests[generation].get("collection_generation") != generation
            or manifests[generation].get("source_bundle_sha256")
            != EXPECTED_SOURCE_BUNDLES[generation]
        ):
            raise BehaviorComponentProbeError(
                f"component self-play generation {generation} differs"
            )
    sources = {
        generation: SourceGeneration(generation, manifests[generation])
        for generation in GENERATIONS
    }
    update_control = MappedPreferenceCorpus(
        UPDATE_CONTROL_INDEX, verify_hashes=False
    )
    audit = MappedPreferenceCorpus(AUDIT_INDEX, verify_hashes=False)
    identity = {
        "pair_split_sha256": pair_split["manifest_sha256"],
        "pair_split_file_sha256": EXPECTED_PAIR_SPLIT_FILE_SHA256,
        "sidecar_sha256": sidecars["manifest_sha256"],
        "sidecar_file_sha256": EXPECTED_SIDECAR_FILE_SHA256,
        "update_control_index_sha256": update_control_manifest["manifest_sha256"],
        "update_control_index_file_sha256": EXPECTED_UPDATE_CONTROL_INDEX_FILE_SHA256,
        "audit_index_sha256": audit_manifest["manifest_sha256"],
        "audit_index_file_sha256": EXPECTED_AUDIT_INDEX_FILE_SHA256,
        "self_play_sha256": {
            str(generation): manifests[generation]["manifest_sha256"]
            for generation in GENERATIONS
        },
        "teacher_policy": PREFERENCE_POLICY,
        "teacher_policy_hash": PREFERENCE_POLICY_HASH,
    }
    return sources, sidecars, pair_split, update_control, audit, identity


def _parse_partition(
    *,
    partition: str,
    index: MappedPreferenceCorpus,
    sources: Mapping[int, SourceGeneration],
    sidecar_descriptors: Mapping[tuple[int, int, int], Mapping[str, object]],
    repetition: int,
    formal_started: float,
    progress_state: dict[str, object],
) -> ComponentPartition:
    expected = EXPECTED_PARTITION_COUNTS[partition]
    games = [
        game for game in index.manifest["games"] if game["partition"] == partition
    ]
    if len(games) != expected["games"]:
        raise BehaviorComponentProbeError(
            f"component {partition} game count differs"
        )
    feature_chunks = []
    probability_chunks = []
    offsets = [0]
    chosen_entries = []
    advantages = []
    weights = []
    actors = []
    ages = []
    early_rows = []
    generations = []
    pair_keys = []
    zero_support_entries = 0
    source_rows = 0
    sidecars_read = 0
    for game in games:
        generation = int(game["generation"])
        pair_index = int(game["pair_index"])
        seat_swap = int(game["seat_swap"])
        key = (generation, pair_index, seat_swap)
        descriptor = sidecar_descriptors.get(key)
        if (
            descriptor is None
            or descriptor.get("partition") != partition
            or descriptor.get("sidecar_sha256") != game.get("sidecar_sha256")
            or descriptor.get("source_row_start") != game.get("source_row_start")
            or descriptor.get("decisions") != game.get("decisions")
        ):
            raise BehaviorComponentProbeError(
                f"component {partition} sidecar descriptor differs"
            )
        sidecar_path = SIDECAR_ROOT / descriptor["sidecar"]
        _private_file(sidecar_path)
        payload = sidecar_path.read_bytes()
        if (
            len(payload) != descriptor["sidecar_bytes"]
            or hashlib.sha256(payload).hexdigest() != descriptor["sidecar_sha256"]
        ):
            raise BehaviorComponentProbeError(
                f"component {partition} sidecar payload differs"
            )
        rows = [json.loads(line) for line in payload.decode("utf-8").splitlines()]
        decisions = int(game["decisions"])
        if (
            len(rows) != decisions + 2
            or rows[0].get("kind") != "header"
            or rows[0].get("contract_id") != PREFERENCE_SIDECAR_CONTRACT_ID
            or rows[0].get("root_seed") != descriptor["root_seed"]
            or rows[0].get("seat_swap") != seat_swap
            or rows[0].get("source_policy_hash")
            != descriptor["source_policy_hash"]
            or rows[0].get("teacher_policy") != PREFERENCE_POLICY
            or rows[0].get("teacher_policy_hash") != PREFERENCE_POLICY_HASH
            or rows[-1].get("kind") != "terminal"
        ):
            raise BehaviorComponentProbeError(
                f"component {partition} sidecar row contract differs"
            )
        source = sources[generation]
        source_start = int(game["source_row_start"])
        index_start = int(game["row_start"])
        branching_count = sum(
            int(source.offsets[row + 1]) - int(source.offsets[row]) > 1
            for row in range(source_start, source_start + decisions)
        )
        if branching_count < 1:
            raise BehaviorComponentProbeError(
                f"component {partition} game has no branching decisions"
            )
        own_game = source.games[(pair_index, seat_swap)]
        other_game = source.games[(pair_index, 1 - seat_swap)]
        own_returns = tuple(int(value) for value in own_game["returns"])
        other_returns = tuple(int(value) for value in other_game["returns"])
        branch_ordinal = 0
        for local, label in enumerate(rows[1:-1]):
            source_row = source_start + local
            index_row = index_start + local
            visit_start = int(source.offsets[source_row])
            visit_stop = int(source.offsets[source_row + 1])
            preference_start = int(index.preference_offsets[index_row])
            preference_stop = int(index.preference_offsets[index_row + 1])
            visit_actions = np.asarray(
                source.actions[visit_start:visit_stop], dtype=np.int64
            )
            visit_counts = np.asarray(
                source.counts[visit_start:visit_stop], dtype=np.float64
            )
            index_actions = np.asarray(
                index.preference_actions[preference_start:preference_stop],
                dtype=np.int64,
            )
            preferences = label.get("action_preferences")
            actor = int(source.actor[source_row])
            target = int(source.target[source_row])
            age = int(source.information[source_row, 6])
            if (
                label.get("kind") != "label"
                or label.get("decision_index") != local
                or label.get("actor") != actor
                or int(index.source_generation[index_row]) != generation
                or int(index.source_row[index_row]) != source_row
                or not isinstance(preferences, list)
                or not preferences
                or not np.array_equal(visit_actions, index_actions)
                or visit_actions.tolist()
                != [item.get("action_id") for item in preferences]
                or int(index.teacher_action[index_row])
                != int(label.get("teacher_action_id", -1))
                or target != own_returns[actor]
                or age not in (0, 1, 2, 3)
                or int(visit_counts.sum()) != 256
            ):
                raise BehaviorComponentProbeError(
                    f"component {partition} row alignment differs"
                )
            for offset, preference in enumerate(preferences):
                breakdown = preference.get("breakdown")
                rank = preference.get("tactical_rank")
                ordinal = preference.get("tactical_rank_ordinal")
                if (
                    not isinstance(breakdown, dict)
                    or set(breakdown) != BREAKDOWN_FIELDS
                    or rank not in RANK_ORDINALS
                    or ordinal != RANK_ORDINALS[rank]
                    or ordinal != int(index.rank_ordinals[preference_start + offset])
                    or not math.isclose(
                        float(breakdown["total"]),
                        sum(
                            float(breakdown[field])
                            for field in COMPONENT_FIELDS[:-1]
                        ),
                        rel_tol=0.0,
                        abs_tol=1.0e-9,
                    )
                    or not math.isclose(
                        float(breakdown["total"]),
                        float(index.totals[preference_start + offset]),
                        rel_tol=0.0,
                        abs_tol=1.0e-12,
                    )
                    or any(
                        not isinstance(value, (int, float))
                        or isinstance(value, bool)
                        or not math.isfinite(float(value))
                        for value in breakdown.values()
                    )
                ):
                    raise BehaviorComponentProbeError(
                        f"component {partition} preference feature differs"
                    )
            source_rows += 1
            if len(visit_actions) <= 1:
                continue
            early = branch_ordinal < 24
            powered = visit_counts if early else np.power(visit_counts, 4.0)
            behavior = powered / powered.sum()
            positive = behavior > 0.0
            chosen_action = int(label.get("source_action_id", -1))
            chosen_matches = np.where(visit_actions == chosen_action)[0]
            if len(chosen_matches) != 1 or not positive[chosen_matches[0]]:
                raise BehaviorComponentProbeError(
                    f"component {partition} chosen action support differs"
                )
            all_features = np.asarray(
                [
                    [float(item["breakdown"][field]) for field in COMPONENT_FIELDS[:-1]]
                    + [float(item["tactical_rank_ordinal"])]
                    for item in preferences
                ],
                dtype=np.float64,
            )
            positive_before = int(np.sum(positive[: chosen_matches[0]]))
            chosen_entries.append(offsets[-1] + positive_before)
            selected_features = all_features[positive]
            selected_probability = behavior[positive]
            selected_probability /= selected_probability.sum()
            feature_chunks.append(selected_features)
            probability_chunks.append(selected_probability)
            offsets.append(offsets[-1] + len(selected_features))
            advantages.append(
                0.5 * (own_returns[actor] - other_returns[actor])
            )
            weights.append(
                1.0
                / (
                    len(GENERATIONS)
                    * (expected["pairs"] // len(GENERATIONS))
                    * 2.0
                    * branching_count
                )
            )
            actors.append(actor)
            ages.append(age)
            early_rows.append(early)
            generations.append(generation)
            pair_keys.append((generation - 1) * 128 + pair_index)
            zero_support_entries += int(np.sum(~positive))
            branch_ordinal += 1
        if branch_ordinal != branching_count:
            raise BehaviorComponentProbeError(
                f"component {partition} branching count differs"
            )
        sidecars_read += 1
        progress_state["sidecars"] = int(progress_state["sidecars"]) + 1
        if (
            not progress_state["printed"]
            and int(progress_state["sidecars"]) >= FIRST_PROGRESS_SIDECARS
        ):
            elapsed = time.monotonic() - formal_started
            event = {
                "repetition": repetition,
                "partition": partition,
                "sidecars": int(progress_state["sidecars"]),
                "elapsed_seconds": elapsed,
            }
            print(
                json.dumps({"progress": "rapid-v33-sidecars", **event}, sort_keys=True),
                flush=True,
            )
            progress_state["events"].append(event)
            progress_state["printed"] = True
            if repetition == 1 and elapsed >= FIRST_PROGRESS_DEADLINE_SECONDS:
                raise BehaviorComponentProbeError(
                    "component development missed first progress deadline"
                )
    features = np.concatenate(feature_chunks).astype("<f8", copy=False)
    behavior_probability = np.concatenate(probability_chunks).astype(
        "<f8", copy=False
    )
    offsets_array = np.asarray(offsets, dtype="<i8")
    chosen_array = np.asarray(chosen_entries, dtype="<i8")
    advantage_array = np.asarray(advantages, dtype="<f8")
    weight_array = np.asarray(weights, dtype="<f8")
    actor_array = np.asarray(actors, dtype="i1").astype(np.int64)
    age_array = np.asarray(ages, dtype="i1").astype(np.int64)
    early_array = np.asarray(early_rows, dtype=np.bool_)
    generation_array = np.asarray(generations, dtype="i1").astype(np.int64)
    pair_key_array = np.asarray(pair_keys, dtype="<i8")
    identity = {
        "partition": partition,
        "features_sha256": sha256_array(features),
        "behavior_probability_sha256": sha256_array(behavior_probability),
        "offsets_sha256": sha256_array(offsets_array),
        "chosen_entry_sha256": sha256_array(chosen_array),
        "advantage_sha256": sha256_array(advantage_array),
        "weight_sha256": sha256_array(weight_array),
        "actor_sha256": sha256_array(actor_array),
        "age_sha256": sha256_array(age_array),
        "early_sha256": sha256_array(early_array),
        "generation_sha256": sha256_array(generation_array),
        "pair_key_sha256": sha256_array(pair_key_array),
        "source_rows": source_rows,
        "source_games": len(games),
        "positive_support_entries": len(features),
        "zero_support_entries": zero_support_entries,
        "sidecars_read": sidecars_read,
    }
    return ComponentPartition(
        name=partition,
        features=features,
        behavior_probability=behavior_probability,
        offsets=offsets_array,
        chosen_entry=chosen_array,
        advantage=advantage_array,
        weight=weight_array,
        actor=actor_array,
        age=age_array,
        early=early_array,
        generation=generation_array,
        pair_key=pair_key_array,
        source_rows=source_rows,
        source_games=len(games),
        zero_support_entries=zero_support_entries,
        identity_sha256=canonical_sha256(identity),
    )


def _run_once(
    *,
    repetition: int,
    sources: Mapping[int, SourceGeneration],
    sidecars: Mapping[str, object],
    update_control: MappedPreferenceCorpus,
    audit_index: MappedPreferenceCorpus,
    formal_started: float,
) -> dict[str, object]:
    started = time.monotonic()
    progress_state: dict[str, object] = {
        "sidecars": 0,
        "printed": False,
        "events": [],
    }
    descriptors = {
        (
            int(item["generation"]),
            int(item["pair_index"]),
            int(item["seat_swap"]),
        ): item
        for item in sidecars["games"]
    }
    update = _parse_partition(
        partition="update",
        index=update_control,
        sources=sources,
        sidecar_descriptors=descriptors,
        repetition=repetition,
        formal_started=formal_started,
        progress_state=progress_state,
    )
    control = _parse_partition(
        partition="control",
        index=update_control,
        sources=sources,
        sidecar_descriptors=descriptors,
        repetition=repetition,
        formal_started=formal_started,
        progress_state=progress_state,
    )
    audit = _parse_partition(
        partition="audit",
        index=audit_index,
        sources=sources,
        sidecar_descriptors=descriptors,
        repetition=repetition,
        formal_started=formal_started,
        progress_state=progress_state,
    )
    parameters, fit = fit_component_direction(update)
    scale, scale_fit = fit_tilt_scale(
        update,
        sigma=parameters["sigma"],
        direction=parameters["direction"],
    )
    update_report, _ = evaluate_partition(
        update,
        sigma=parameters["sigma"],
        direction=parameters["direction"],
        scale=scale,
    )
    control_report, control_arrays = evaluate_partition(
        control,
        sigma=parameters["sigma"],
        direction=parameters["direction"],
        scale=scale,
    )
    audit_report, audit_arrays = evaluate_partition(
        audit,
        sigma=parameters["sigma"],
        direction=parameters["direction"],
        scale=scale,
    )
    combined = combine_evaluations(control_arrays, audit_arrays)
    result = {
        "repetition": repetition,
        "recipe": {
            "run_seed": RUN_SEED,
            "component_fields": list(COMPONENT_FIELDS),
            "feature_count": FEATURE_COUNT,
            "fisher_ridge": 0.01,
            "target_kl": TARGET_KL,
            "bisection_steps": 64,
            "behavior_temperature": {"early": 1.0, "late": 0.25},
        },
        "partitions": {
            "update": update.identity_sha256,
            "control": control.identity_sha256,
            "audit": audit.identity_sha256,
        },
        "support": {
            name: {
                "source_rows": value.source_rows,
                "branching_rows": len(value.advantage),
                "positive_support_entries": len(value.features),
                "zero_support_entries": value.zero_support_entries,
                "discordant_roots": len(
                    np.unique(value.pair_key[value.advantage != 0.0])
                ),
            }
            for name, value in (
                ("update", update),
                ("control", control),
                ("audit", audit),
            )
        },
        "fit": fit,
        "scale_fit": scale_fit,
        "update": update_report,
        "control": control_report,
        "audit": audit_report,
        "combined": combined,
        "progress_events": progress_state["events"],
        "elapsed_seconds": time.monotonic() - started,
        "peak_rss_kib": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
    }
    del update, control, audit, control_arrays, audit_arrays
    return result


def run_development(*, output: Path) -> int:
    output = Path(output).resolve()
    if output != DEFAULT_OUTPUT.resolve():
        raise BehaviorComponentProbeError(
            "component output differs from preregistration"
        )
    if output.exists():
        raise BehaviorComponentProbeError("component output exists")
    source_identity = _source_identity()
    started = time.monotonic()
    building = output.with_name(f"{output.name}.building-{os.getpid()}")
    if building.exists():
        raise BehaviorComponentProbeError("stale component build root exists")
    building.mkdir(parents=True, mode=0o700)
    building.chmod(0o700)
    sources, sidecars, _, update_control, audit_index, inputs = _sealed_inputs()
    first = _run_once(
        repetition=1,
        sources=sources,
        sidecars=sidecars,
        update_control=update_control,
        audit_index=audit_index,
        formal_started=started,
    )
    second = _run_once(
        repetition=2,
        sources=sources,
        sidecars=sidecars,
        update_control=update_control,
        audit_index=audit_index,
        formal_started=started,
    )
    reproducible = reproducible_view(first) == reproducible_view(second)
    feature_fit = first["fit"]["features"]
    fit_integrity = bool(
        feature_fit["covariance_rank"] == FEATURE_COUNT
        and first["fit"]["fisher_rank"] == FEATURE_COUNT
        and first["fit"]["gradient_dot_direction"] > 0.0
        and min(feature_fit["sigma"]) > 1.0e-6
        and all(
            first["support"][name]["branching_rows"]
            == EXPECTED_PARTITION_COUNTS[name]["branching"]
            for name in ("update", "control", "audit")
        )
    )
    gates = development_gates(
        first["control"],
        first["audit"],
        first["combined"],
        update_kl=first["scale_fit"]["update_macro_kl"],
        fit_integrity=fit_integrity,
        reproducible=reproducible,
    )
    elapsed = time.monotonic() - started
    if elapsed >= TOTAL_DEADLINE_SECONDS:
        raise BehaviorComponentProbeError("component development exceeded deadline")
    verdict = "GO" if gates["passed"] else "NO-GO"
    report = {
        "contract_id": REPORT_CONTRACT_ID,
        "schema_version": SCHEMA_VERSION,
        "mechanism_contract_id": CONTRACT_ID,
        **source_identity,
        "verdict": verdict,
        "candidate_use": "formal-independent-audit-only" if verdict == "GO" else "forbidden",
        "selected": None,
        "runtime": {
            "image": PINNED_IMAGE,
            "image_id": PINNED_IMAGE_ID,
            "numeric_runtime": "cpu-float64",
            "process_peak_rss_kib": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
            "snapshot": runtime_snapshot(),
        },
        "inputs": inputs,
        "repetitions": [first, second],
        "reproducible": reproducible,
        "fit_integrity": fit_integrity,
        "gates": gates,
        "first_progress_seconds": first["progress_events"][0]["elapsed_seconds"],
        "first_progress_deadline_seconds": FIRST_PROGRESS_DEADLINE_SECONDS,
        "fresh_strength_roots_read": False,
        "forbidden_inputs_read": [],
        "elapsed_seconds": elapsed,
        "deadline_seconds": TOTAL_DEADLINE_SECONDS,
    }
    report["report_sha256"] = semantic_sha256(report)
    _write_private_json_once(building / "report.json", report)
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


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Run the preregistered Rapid v33 component-gradient development."
    )
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    arguments = parser.parse_args()
    return run_development(output=arguments.output)


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except (BehaviorComponentGradientError, BehaviorComponentProbeError) as error:
        print(json.dumps({"ok": False, "error": str(error)}, sort_keys=True))
        raise SystemExit(1) from error
