from __future__ import annotations

import hashlib
import json
import math
import os
import stat
import subprocess
import time
import copy
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass
from pathlib import Path
from typing import Mapping, Sequence

import torch
from torch import Tensor
from torch.nn import functional as F

from .bundle import ACTION_COUNT, INFORMATION_STATE_SIZE
from .demonstrations import MappedDemonstrationCorpus
from .model import DenseResMlp, expert_policy_loss
from .runtime import configure_fp32_tf32, runtime_snapshot
from .sampling import DemonstrationGame, DemonstrationSampler, _uniform_index
from .selfplay import validate_self_play_game
from .split import RUN_SEED, semantic_sha256
from .warmstart import policy_parameters, semantic_state_sha256


PREFERENCE_CONTRACT_ID = "rapid-v15-one-step-preference-v1"
PREFERENCE_SIDECAR_CONTRACT_ID = "one-step-preference-sidecar-v1"
PREFERENCE_SIDECAR_SET_CONTRACT_ID = "one-step-preference-sidecar-set-v1"
PREFERENCE_INDEX_CONTRACT_ID = "one-step-preference-index-v1"
PREFERENCE_POLICY = "one_step:v1"
PREFERENCE_POLICY_HASH = "770259415840d80e"
EXPECTED_PARENT_BUNDLE_SHA256 = (
    "a5432019bfae41c11b3376f84aba35624bbd08f5e4161432443278608ee95b31"
)
EXPECTED_PARENT_MODEL_STATE_SHA256 = (
    "ec1b0a5ebb9e8e6466a166bdea9d8f662ab7304e68fc22b1225724587620b9f6"
)
EXPECTED_PARENT_CHECKPOINT_SHA256 = (
    "0774aed8df7870355bc48da4abd43a0f9cdb59a9d2b919507342ce7980340e5b"
)
EXPECTED_FROZEN_VALUE_STATE_SHA256 = (
    "29a6d5c2a6c2c64b72e3f217db77f5b95962406903a42214445d0be3f53b2945"
)
EXPECTED_SELF_PLAY_SHA256 = {
    1: "a6320892c03e11c6e0b53fbb3f0cd5b2d5ee9cb098c66c1a0b1f8827c4e540cb",
    2: "60f3472843f0e18f07cc5705b1477560b9e74ad3ba12afd2ff8d81e030ab8694",
    3: "fb7f0bc7b90a125286973962b6f271af07d92e5c11dbeb85e7fcf5266c18e24e",
    4: "e9eb08c8c2f963ffc24df230f668f5137d62446399fb7e72950812cd82c2740e",
}
EXPECTED_SELF_PLAY_ROWS = {1: 32_035, 2: 31_140, 3: 31_461, 4: 31_497}
EXPECTED_SOURCE_BUNDLES = {
    1: "41be5a08402cdf405d767783c6a3d121e88610ecbbfa5d937db8c601f0d0a776",
    2: "d0f721e015987b391f15ada23ad92e680e94ce073c5c07b81c26ca84d2156426",
    3: "e0067320f9bd0426206d2858455861f3989d38fb2a8cea2d4b5f48c655ddf908",
    4: "04ac26c21e88416a835d18d8c4245a160631b426581f8f1d1cd11090d4e360aa",
}
EXPECTED_CORPUS_SHA256 = (
    "d60bb46b0674ad125bb521558ed80093677e89bfc441e116fa32009306bdaed1"
)
GENERATIONS = (1, 2, 3, 4)
UPDATE_PAIRS_PER_GENERATION = 80
CONTROL_PAIRS_PER_GENERATION = 24
AUDIT_PAIRS_PER_GENERATION = 24
MAX_LEGAL_ACTIONS = 128
UPDATES = 64
CHECKPOINT_UPDATES = (1, 2, 4, 8, 16, 32, 64)
ENDPOINT_ALPHAS = (0.125, 0.25, 0.5, 1.0)
BATCH_SIZE = 2_048
EXPERT_BATCH_SIZE = 1_024
PREFERENCE_BATCH_SIZE = 1_024
PREFERENCE_ROWS_PER_GENERATION = PREFERENCE_BATCH_SIZE // 4
LEARNING_RATE = 1.0e-4
ADAM_BETAS = (0.9, 0.95)
WEIGHT_DECAY = 1.0e-4
GRADIENT_CLIP = 1.0
REFERENCE_KL_WEIGHT = 4.0
BGA_PROBE_SAMPLES = 4_096
RANK_ORDINALS = {
    "terminal_loss": 0,
    "allows_forced_win": 1,
    "safe": 2,
    "blocks_forced_win": 3,
    "immediate_win": 4,
}
BREAKDOWN_FIELDS = {
    "terminal",
    "immediate_threat",
    "economy",
    "military",
    "science",
    "politics",
    "pantheon",
    "conspiracy",
    "wonders",
    "tempo",
    "card_access",
    "victory_points",
    "total",
}


class PreferenceDistillationError(RuntimeError):
    pass


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as source:
        while chunk := source.read(1024 * 1024):
            digest.update(chunk)
    return digest.hexdigest()


def _private_regular_file(path: Path) -> None:
    path = Path(path)
    if (
        not path.is_file()
        or path.is_symlink()
        or stat.S_IMODE(path.stat().st_mode) != 0o600
    ):
        raise PreferenceDistillationError(
            f"private preference input is missing, symlinked, or exposed: {path}"
        )


def _new_private_file(path: Path):
    descriptor = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
    return os.fdopen(descriptor, "wb")


def _write_private_json(path: Path, value: object) -> None:
    descriptor = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
    with os.fdopen(descriptor, "w", encoding="utf-8") as target:
        target.write(json.dumps(value, ensure_ascii=False, indent=2, sort_keys=True))
        target.write("\n")


def _load_private_json(path: Path) -> dict[str, object]:
    _private_regular_file(path)
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as error:
        raise PreferenceDistillationError(f"invalid JSON: {path}") from error
    if not isinstance(value, dict):
        raise PreferenceDistillationError(f"JSON object required: {path}")
    claimed = value.get("manifest_sha256")
    identity = {key: item for key, item in value.items() if key != "manifest_sha256"}
    if claimed is not None and claimed != semantic_sha256(identity):
        raise PreferenceDistillationError(f"manifest SHA256 differs: {path}")
    return value


def _descriptor(path: Path, *, dtype: str, shape: list[int]) -> dict[str, object]:
    path.chmod(0o600)
    return {
        "file": path.name,
        "dtype": dtype,
        "shape": shape,
        "bytes": path.stat().st_size,
        "sha256": _sha256_file(path),
    }


def _rank(domain: str, identity: str) -> tuple[bytes, str]:
    return hashlib.sha256(f"{domain}:{identity}".encode()).digest(), identity


def _validated_generation_pairs(
    generation: int, manifest: Mapping[str, object]
) -> list[dict[str, object]]:
    if (
        generation not in GENERATIONS
        or manifest.get("manifest_sha256") != EXPECTED_SELF_PLAY_SHA256[generation]
        or manifest.get("collection_generation") != generation
        or manifest.get("source_bundle_sha256") != EXPECTED_SOURCE_BUNDLES[generation]
        or manifest.get("admission", {}).get("games") != 256
        or manifest.get("admission", {}).get("decisions")
        != EXPECTED_SELF_PLAY_ROWS[generation]
    ):
        raise PreferenceDistillationError(
            f"generation {generation} self-play identity differs"
        )
    shard_games = {
        (int(game["pair_index"]), int(game["seat_swap"])): game
        for game in manifest.get("training_shard", {}).get("games", [])
    }
    pairs: dict[int, dict[str, object]] = {}
    for game in manifest.get("games", []):
        pair_index = game.get("pair_index")
        root_seed = game.get("root_seed")
        seat_swap = game.get("seat_swap")
        if (
            not isinstance(pair_index, int)
            or isinstance(pair_index, bool)
            or not isinstance(root_seed, int)
            or isinstance(root_seed, bool)
            or seat_swap not in (0, 1)
            or (pair_index, seat_swap) not in shard_games
        ):
            raise PreferenceDistillationError("preference pair identity is invalid")
        shard = shard_games[(pair_index, seat_swap)]
        if (
            shard.get("root_seed") != root_seed
            or shard.get("decisions") != game.get("decisions")
            or not isinstance(shard.get("row_start"), int)
        ):
            raise PreferenceDistillationError("self-play shard game identity differs")
        pair = pairs.setdefault(
            pair_index,
            {
                "generation": generation,
                "pair_index": pair_index,
                "root_seed": root_seed,
                "games": [],
            },
        )
        if pair["root_seed"] != root_seed:
            raise PreferenceDistillationError("self-play pair changed root seed")
        pair["games"].append(
            {
                "generation": generation,
                "pair_index": pair_index,
                "root_seed": root_seed,
                "seat_swap": seat_swap,
                "file": game["file"],
                "bytes": game["bytes"],
                "sha256": game["sha256"],
                "decisions": game["decisions"],
                "transcript_hash": game["transcript_hash"],
                "source_row_start": shard["row_start"],
                "source_policy_hash": EXPECTED_SOURCE_BUNDLES[generation],
            }
        )
    if len(pairs) != 128:
        raise PreferenceDistillationError(
            f"generation {generation} does not contain 128 pairs"
        )
    result = []
    for pair in pairs.values():
        pair["games"].sort(key=lambda item: item["seat_swap"])
        if [game["seat_swap"] for game in pair["games"]] != [0, 1]:
            raise PreferenceDistillationError("preference pair lacks both seats")
        result.append(pair)
    return result


def create_preference_pair_split(
    generation_manifests: Mapping[int, Mapping[str, object]],
) -> dict[str, object]:
    if tuple(sorted(generation_manifests)) != GENERATIONS:
        raise PreferenceDistillationError("preference split requires g1 through g4")
    partitions = {"update": [], "control": [], "audit": []}
    for generation in GENERATIONS:
        pairs = _validated_generation_pairs(
            generation, generation_manifests[generation]
        )
        ordered = sorted(
            pairs,
            key=lambda pair: _rank(
                "one-step-preference-v1",
                f"{generation}:{pair['root_seed']}",
            ),
        )
        partitions["update"].extend(ordered[:UPDATE_PAIRS_PER_GENERATION])
        partitions["control"].extend(
            ordered[
                UPDATE_PAIRS_PER_GENERATION : UPDATE_PAIRS_PER_GENERATION
                + CONTROL_PAIRS_PER_GENERATION
            ]
        )
        partitions["audit"].extend(ordered[-AUDIT_PAIRS_PER_GENERATION:])
    split: dict[str, object] = {
        "contract_id": "one-step-preference-paired-split-v1",
        "schema_version": 1,
        "run_seed": RUN_SEED,
        "source_self_play_manifest_sha256": EXPECTED_SELF_PLAY_SHA256,
        "domain": "one-step-preference-v1",
        **partitions,
    }
    split["manifest_sha256"] = semantic_sha256(split)
    return split


def create_preference_bga_split(
    corpus_manifest: Mapping[str, object],
) -> dict[str, object]:
    if (
        corpus_manifest.get("manifest_sha256") != EXPECTED_CORPUS_SHA256
        or corpus_manifest.get("partition", {}).get("groups") != 457
        or corpus_manifest.get("partition", {}).get("games") != 1_375
        or corpus_manifest.get("partition", {}).get("samples") != 165_297
    ):
        raise PreferenceDistillationError("demonstration corpus identity differs")
    groups = sorted(
        {str(game["group_id"]) for game in corpus_manifest.get("games", [])}
    )
    if len(groups) != 457:
        raise PreferenceDistillationError("demonstration group cardinality differs")
    ordered = sorted(
        groups, key=lambda group: _rank("one-step-preference-v1:bga", group)
    )
    split: dict[str, object] = {
        "contract_id": "one-step-preference-bga-split-v1",
        "schema_version": 1,
        "run_seed": RUN_SEED,
        "source_corpus_sha256": EXPECTED_CORPUS_SHA256,
        "update": ordered[:329],
        "control": ordered[329:393],
        "audit": ordered[393:],
    }
    split["manifest_sha256"] = semantic_sha256(split)
    return split


def _split_games(split: Mapping[str, object]) -> list[dict[str, object]]:
    games = []
    for partition in ("update", "control", "audit"):
        for pair in split.get(partition, []):
            for game in pair["games"]:
                games.append({**game, "partition": partition})
    return sorted(
        games,
        key=lambda item: (
            int(item["generation"]),
            int(item["pair_index"]),
            int(item["seat_swap"]),
        ),
    )


def _preference_is_better(
    candidate: Mapping[str, object], current: Mapping[str, object]
) -> bool:
    candidate_rank = int(candidate["tactical_rank_ordinal"])
    current_rank = int(current["tactical_rank_ordinal"])
    if candidate_rank != current_rank:
        return candidate_rank > current_rank
    candidate_total = float(candidate["breakdown"]["total"])
    current_total = float(current["breakdown"]["total"])
    if abs(candidate_total - current_total) > 1.0e-12:
        return candidate_total > current_total
    return int(candidate["action_id"]) < int(current["action_id"])


def validate_preference_sidecar(
    path: Path,
    *,
    source_game: Mapping[str, object],
) -> dict[str, object]:
    _private_regular_file(path)
    with Path(path).open(encoding="utf-8") as source:
        try:
            header = json.loads(next(source))
        except (StopIteration, json.JSONDecodeError) as error:
            raise PreferenceDistillationError(
                "preference sidecar has no header"
            ) from error
        if (
            header.get("kind") != "header"
            or header.get("contract_id") != PREFERENCE_SIDECAR_CONTRACT_ID
            or header.get("root_seed") != source_game["root_seed"]
            or header.get("seat_swap") != source_game["seat_swap"]
            or header.get("source_policy_hash") != source_game["source_policy_hash"]
            or header.get("teacher_policy") != PREFERENCE_POLICY
            or header.get("teacher_policy_hash") != PREFERENCE_POLICY_HASH
        ):
            raise PreferenceDistillationError("preference sidecar header differs")
        labels = 0
        preference_entries = 0
        maximum_legal = 0
        terminal = None
        for line in source:
            try:
                row = json.loads(line)
            except json.JSONDecodeError as error:
                raise PreferenceDistillationError(
                    "preference sidecar JSON differs"
                ) from error
            if row.get("kind") == "terminal":
                if terminal is not None:
                    raise PreferenceDistillationError(
                        "preference sidecar contains multiple terminals"
                    )
                terminal = row
                continue
            preferences = row.get("action_preferences")
            verbose = row.get("teacher_verbose")
            if (
                terminal is not None
                or row.get("kind") != "label"
                or row.get("decision_index") != labels
                or row.get("actor") not in (0, 1)
                or not isinstance(row.get("source_action_id"), int)
                or not isinstance(row.get("teacher_action_id"), int)
                or not isinstance(verbose, dict)
                or verbose.get("action") != row.get("teacher_action_id")
                or verbose.get("policy_hash") != PREFERENCE_POLICY_HASH
                or not isinstance(preferences, list)
                or not preferences
                or len(preferences) > MAX_LEGAL_ACTIONS
            ):
                raise PreferenceDistillationError(
                    f"preference label differs at {labels}"
                )
            actions = []
            best = 0
            for index, preference in enumerate(preferences):
                breakdown = preference.get("breakdown")
                rank = preference.get("tactical_rank")
                ordinal = preference.get("tactical_rank_ordinal")
                action = preference.get("action_id")
                if (
                    not isinstance(action, int)
                    or isinstance(action, bool)
                    or action < 0
                    or action >= ACTION_COUNT
                    or rank not in RANK_ORDINALS
                    or ordinal != RANK_ORDINALS[rank]
                    or not isinstance(breakdown, dict)
                    or set(breakdown) != BREAKDOWN_FIELDS
                    or any(
                        not isinstance(value, (int, float))
                        or isinstance(value, bool)
                        or not math.isfinite(float(value))
                        for value in breakdown.values()
                    )
                    or preference.get("opponent_response") is not None
                    and not isinstance(preference.get("opponent_response"), int)
                ):
                    raise PreferenceDistillationError(
                        f"preference action differs at {labels}:{index}"
                    )
                actions.append(action)
                if index and _preference_is_better(preference, preferences[best]):
                    best = index
            if actions != sorted(set(actions)):
                raise PreferenceDistillationError(
                    "preference actions are not sorted and unique"
                )
            selected = preferences[best]
            if (
                selected["action_id"] != row["teacher_action_id"]
                or selected["breakdown"] != verbose.get("breakdown")
                or selected["tactical_rank"] != verbose.get("tactical_rank")
                or selected["opponent_response"] != verbose.get("opponent_response")
            ):
                raise PreferenceDistillationError(
                    "preference argmax differs from OneStep"
                )
            preference_entries += len(preferences)
            maximum_legal = max(maximum_legal, len(preferences))
            labels += 1
        if (
            terminal is None
            or terminal.get("root_seed") != source_game["root_seed"]
            or terminal.get("seat_swap") != source_game["seat_swap"]
            or terminal.get("labels") != labels
            or terminal.get("source_transcript_hash") != source_game["transcript_hash"]
            or terminal.get("source_verified") is not True
            or not isinstance(terminal.get("teacher_trace_hash"), str)
            or len(terminal["teacher_trace_hash"]) != 16
            or labels != source_game["decisions"]
        ):
            raise PreferenceDistillationError("preference sidecar terminal differs")
    return {
        "labels": labels,
        "preference_entries": preference_entries,
        "maximum_legal_actions": maximum_legal,
        "teacher_trace_hash": terminal["teacher_trace_hash"],
        "bytes": Path(path).stat().st_size,
        "sha256": _sha256_file(path),
    }


def relabel_preference_sidecars(
    *,
    runner: Path,
    source_roots: Mapping[int, Path],
    split: Mapping[str, object],
    output: Path,
    workers: int = 4,
    progress=None,
) -> dict[str, object]:
    runner = Path(runner).resolve()
    output = Path(output).resolve()
    roots = {
        generation: Path(root).resolve() for generation, root in source_roots.items()
    }
    if tuple(sorted(roots)) != GENERATIONS:
        raise PreferenceDistillationError("preference relabel requires four roots")
    if not runner.is_file() or runner.is_symlink():
        raise PreferenceDistillationError("preference relabel runner is missing")
    if workers < 1 or workers > 8:
        raise PreferenceDistillationError("preference worker count is invalid")
    if output.exists():
        raise PreferenceDistillationError("preference sidecar output already exists")
    games = _split_games(split)
    building = output.with_name(f"{output.name}.building-{os.getpid()}")
    if building.exists():
        raise PreferenceDistillationError("stale preference sidecar build root exists")
    building.mkdir(parents=True, mode=0o700)
    building.chmod(0o700)
    started = time.monotonic()

    def run(game: dict[str, object]) -> dict[str, object]:
        relative = Path(str(game["file"]))
        if (
            relative.is_absolute()
            or len(relative.parts) != 2
            or relative.parts[0] != "games"
        ):
            raise PreferenceDistillationError("preference source game path is unsafe")
        generation = int(game["generation"])
        source_path = roots[generation] / relative
        validated = validate_self_play_game(
            source_path,
            expected_policy_hash=str(game["source_policy_hash"]),
            expected_root_seed=int(game["root_seed"]),
            expected_seat_swap=int(game["seat_swap"]),
        )
        if (
            validated["sha256"] != game["sha256"]
            or validated["decisions"] != game["decisions"]
            or validated["transcript_hash"] != game["transcript_hash"]
        ):
            raise PreferenceDistillationError("preference source game differs")
        sidecar = building / (
            f"generation-{generation:06d}-pair-{int(game['pair_index']):06d}-"
            f"seat-{int(game['seat_swap'])}.jsonl"
        )
        result = subprocess.run(
            [
                str(runner),
                "--mode",
                "one-step-preference-relabel",
                "--input",
                str(source_path),
                "--output",
                str(sidecar),
            ],
            check=False,
            capture_output=True,
            text=True,
            timeout=900,
        )
        if result.returncode:
            raise PreferenceDistillationError(
                "preference relabel actor failed: "
                f"stdout={result.stdout!r} stderr={result.stderr!r}"
            )
        try:
            summary = json.loads(result.stdout)
        except json.JSONDecodeError as error:
            raise PreferenceDistillationError(
                "preference relabel actor returned invalid JSON"
            ) from error
        descriptor = validate_preference_sidecar(sidecar, source_game=game)
        if (
            summary.get("ok") is not True
            or summary.get("root_seed") != game["root_seed"]
            or summary.get("seat_swap") != game["seat_swap"]
            or summary.get("labels") != descriptor["labels"]
            or summary.get("teacher_trace_hash") != descriptor["teacher_trace_hash"]
        ):
            raise PreferenceDistillationError(
                "preference relabel actor summary differs"
            )
        return {
            **game,
            "sidecar": sidecar.name,
            "sidecar_sha256": descriptor["sha256"],
            "sidecar_bytes": descriptor["bytes"],
            "preference_entries": descriptor["preference_entries"],
            "maximum_legal_actions": descriptor["maximum_legal_actions"],
            "teacher_trace_hash": descriptor["teacher_trace_hash"],
        }

    completed = []
    with ThreadPoolExecutor(max_workers=workers) as executor:
        futures = [executor.submit(run, game) for game in games]
        for future in as_completed(futures):
            completed.append(future.result())
            if progress is not None:
                progress(len(completed), len(games))
    completed.sort(
        key=lambda item: (
            int(item["generation"]),
            int(item["pair_index"]),
            int(item["seat_swap"]),
        )
    )
    elapsed = time.monotonic() - started
    manifest: dict[str, object] = {
        "contract_id": PREFERENCE_SIDECAR_SET_CONTRACT_ID,
        "schema_version": 1,
        "source_self_play_manifest_sha256": EXPECTED_SELF_PLAY_SHA256,
        "source_bundle_sha256": EXPECTED_SOURCE_BUNDLES,
        "split_manifest_sha256": split["manifest_sha256"],
        "teacher_policy": PREFERENCE_POLICY,
        "teacher_policy_hash": PREFERENCE_POLICY_HASH,
        "games": completed,
        "admission": {
            "pairs": len(completed) // 2,
            "games": len(completed),
            "labels": sum(int(game["decisions"]) for game in completed),
            "preference_entries": sum(
                int(game["preference_entries"]) for game in completed
            ),
            "maximum_legal_actions": max(
                int(game["maximum_legal_actions"]) for game in completed
            ),
            "terminal_payload_in_training": False,
            "search_visit_payload_in_training": False,
        },
        "execution": {"workers": workers, "elapsed_seconds": elapsed},
    }
    manifest["manifest_sha256"] = semantic_sha256(manifest)
    _write_private_json(building / "manifest.json", manifest)
    os.rename(building, output)
    return manifest


def build_preference_index(
    *,
    source_roots: Mapping[int, Path],
    sidecar_root: Path,
    output: Path,
    partitions: Sequence[str],
) -> dict[str, object]:
    import numpy as np

    roots = {
        generation: Path(root).resolve() for generation, root in source_roots.items()
    }
    sidecar_root = Path(sidecar_root).resolve()
    output = Path(output).resolve()
    requested = tuple(partitions)
    if (
        tuple(sorted(roots)) != GENERATIONS
        or not requested
        or len(set(requested)) != len(requested)
        or any(
            partition not in {"update", "control", "audit"} for partition in requested
        )
    ):
        raise PreferenceDistillationError("preference index partitions differ")
    sidecars = _load_private_json(sidecar_root / "manifest.json")
    if (
        sidecars.get("contract_id") != PREFERENCE_SIDECAR_SET_CONTRACT_ID
        or sidecars.get("source_self_play_manifest_sha256")
        != {str(key): value for key, value in EXPECTED_SELF_PLAY_SHA256.items()}
        and sidecars.get("source_self_play_manifest_sha256")
        != EXPECTED_SELF_PLAY_SHA256
    ):
        raise PreferenceDistillationError("preference sidecar set differs")
    selected = [game for game in sidecars["games"] if game["partition"] in requested]
    if not selected or output.exists():
        raise PreferenceDistillationError("preference index output differs")
    building = output.with_name(f"{output.name}.building-{os.getpid()}")
    if building.exists():
        raise PreferenceDistillationError("stale preference index build root exists")
    building.mkdir(parents=True, mode=0o700)
    building.chmod(0o700)
    paths = {
        "source_generation": building / "source_generation.i8",
        "source_row": building / "source_row.i32",
        "teacher_action": building / "teacher_action.i32",
        "preference_offsets": building / "preference_offsets.i64",
        "preference_actions": building / "preference_actions.i32",
        "rank_ordinals": building / "rank_ordinals.i8",
        "totals": building / "totals.f64",
    }
    row_count = 0
    preference_count = 0
    game_descriptors = []
    with (
        _new_private_file(paths["source_generation"]) as generation_target,
        _new_private_file(paths["source_row"]) as source_row_target,
        _new_private_file(paths["teacher_action"]) as teacher_target,
        _new_private_file(paths["preference_offsets"]) as offset_target,
        _new_private_file(paths["preference_actions"]) as action_target,
        _new_private_file(paths["rank_ordinals"]) as rank_target,
        _new_private_file(paths["totals"]) as total_target,
    ):
        offset_target.write(np.asarray([0], dtype="<i8").tobytes())
        for descriptor in selected:
            generation = int(descriptor["generation"])
            source_path = roots[generation] / str(descriptor["file"])
            sidecar_path = sidecar_root / str(descriptor["sidecar"])
            validated = validate_preference_sidecar(
                sidecar_path, source_game=descriptor
            )
            if (
                validated["sha256"] != descriptor["sidecar_sha256"]
                or source_path.stat().st_size != descriptor["bytes"]
                or _sha256_file(source_path) != descriptor["sha256"]
            ):
                raise PreferenceDistillationError(
                    "preference index source or sidecar differs"
                )
            game_start = row_count
            with (
                source_path.open(encoding="utf-8") as raw_source,
                sidecar_path.open(encoding="utf-8") as label_source,
            ):
                next(raw_source)
                next(label_source)
                for raw_line, label_line in zip(raw_source, label_source, strict=True):
                    raw = json.loads(raw_line)
                    label = json.loads(label_line)
                    if raw.get("kind") == "terminal":
                        if label.get("kind") != "terminal":
                            raise PreferenceDistillationError(
                                "preference index terminal alignment differs"
                            )
                        continue
                    legal = raw.get("legal_action_ids")
                    preferences = label.get("action_preferences")
                    teacher = label.get("teacher_action_id")
                    if (
                        raw.get("kind") != "decision"
                        or label.get("kind") != "label"
                        or raw.get("decision_index") != row_count - game_start
                        or label.get("decision_index") != row_count - game_start
                        or raw.get("actor") != label.get("actor")
                        or raw.get("chosen_action_id") != label.get("source_action_id")
                        or not isinstance(legal, list)
                        or not isinstance(preferences, list)
                        or legal != [item.get("action_id") for item in preferences]
                        or teacher not in legal
                        or len(legal) > MAX_LEGAL_ACTIONS
                    ):
                        raise PreferenceDistillationError(
                            "preference index decision alignment differs"
                        )
                    actions = np.asarray(legal, dtype="<i4")
                    ranks = np.asarray(
                        [item["tactical_rank_ordinal"] for item in preferences],
                        dtype="i1",
                    )
                    totals = np.asarray(
                        [item["breakdown"]["total"] for item in preferences],
                        dtype="<f8",
                    )
                    if not np.all(np.isfinite(totals)):
                        raise PreferenceDistillationError(
                            "preference index contains non-finite totals"
                        )
                    source_row = (
                        int(descriptor["source_row_start"]) + row_count - game_start
                    )
                    generation_target.write(
                        np.asarray([generation], dtype="i1").tobytes()
                    )
                    source_row_target.write(
                        np.asarray([source_row], dtype="<i4").tobytes()
                    )
                    teacher_target.write(np.asarray([teacher], dtype="<i4").tobytes())
                    action_target.write(actions.tobytes())
                    rank_target.write(ranks.tobytes())
                    total_target.write(totals.tobytes())
                    preference_count += len(legal)
                    offset_target.write(
                        np.asarray([preference_count], dtype="<i8").tobytes()
                    )
                    row_count += 1
            decisions = row_count - game_start
            if decisions != descriptor["decisions"]:
                raise PreferenceDistillationError(
                    "preference index game decision count differs"
                )
            game_descriptors.append(
                {
                    "generation": generation,
                    "pair_index": descriptor["pair_index"],
                    "root_seed": descriptor["root_seed"],
                    "seat_swap": descriptor["seat_swap"],
                    "partition": descriptor["partition"],
                    "row_start": game_start,
                    "source_row_start": descriptor["source_row_start"],
                    "decisions": decisions,
                    "source_sha256": descriptor["sha256"],
                    "sidecar_sha256": descriptor["sidecar_sha256"],
                    "teacher_trace_hash": descriptor["teacher_trace_hash"],
                }
            )
    files = {
        "source_generation": _descriptor(
            paths["source_generation"], dtype="int8", shape=[row_count]
        ),
        "source_row": _descriptor(
            paths["source_row"], dtype="int32-le", shape=[row_count]
        ),
        "teacher_action": _descriptor(
            paths["teacher_action"], dtype="int32-le", shape=[row_count]
        ),
        "preference_offsets": _descriptor(
            paths["preference_offsets"], dtype="int64-le", shape=[row_count + 1]
        ),
        "preference_actions": _descriptor(
            paths["preference_actions"], dtype="int32-le", shape=[preference_count]
        ),
        "rank_ordinals": _descriptor(
            paths["rank_ordinals"], dtype="int8", shape=[preference_count]
        ),
        "totals": _descriptor(
            paths["totals"], dtype="float64-le", shape=[preference_count]
        ),
    }
    source_information = {}
    for generation in GENERATIONS:
        manifest_path = roots[generation] / "manifest.json"
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        descriptor = manifest["training_shard"]["files"]["information_state"]
        information_path = roots[generation] / descriptor["file"]
        if information_path.stat().st_size != descriptor["bytes"]:
            raise PreferenceDistillationError(
                "source information-state file size differs"
            )
        source_information[str(generation)] = {
            "root": str(roots[generation]),
            **descriptor,
        }
    partition_rows = {
        partition: sum(
            int(game["decisions"])
            for game in game_descriptors
            if game["partition"] == partition
        )
        for partition in requested
    }
    manifest: dict[str, object] = {
        "contract_id": PREFERENCE_INDEX_CONTRACT_ID,
        "schema_version": 1,
        "run_seed": RUN_SEED,
        "source": {
            "self_play_manifest_sha256": EXPECTED_SELF_PLAY_SHA256,
            "sidecar_manifest_sha256": sidecars["manifest_sha256"],
            "split_manifest_sha256": sidecars["split_manifest_sha256"],
            "teacher_policy_hash": PREFERENCE_POLICY_HASH,
            "information_state": source_information,
        },
        "partition": {
            "names": list(requested),
            "rows": row_count,
            "preference_entries": preference_count,
            "maximum_legal_actions": max(
                int(game["maximum_legal_actions"]) for game in selected
            ),
            "rows_by_partition": partition_rows,
            "terminal_payload_in_index": False,
            "search_visit_payload_in_index": False,
        },
        "format": {
            "id": "one-step-preference-memmap-v1",
            "information_state_size": INFORMATION_STATE_SIZE,
            "action_count": ACTION_COUNT,
            "files": files,
        },
        "games": game_descriptors,
    }
    manifest["manifest_sha256"] = semantic_sha256(manifest)
    _write_private_json(building / "manifest.json", manifest)
    os.rename(building, output)
    return manifest


@dataclass(frozen=True)
class PreferenceBatch:
    information_state: object
    legal_mask: object
    teacher_action: object
    preference_actions: object
    rank_ordinals: object
    totals: object
    preference_mask: object


class MappedPreferenceCorpus:
    def __init__(self, root: Path, *, verify_hashes: bool = False) -> None:
        import numpy as np

        self.root = Path(root).resolve()
        self.manifest = _load_private_json(self.root / "manifest.json")
        if self.manifest.get("contract_id") != PREFERENCE_INDEX_CONTRACT_ID:
            raise PreferenceDistillationError("unexpected preference index contract")
        files = self.manifest["format"]["files"]
        for descriptor in files.values():
            path = self.root / descriptor["file"]
            _private_regular_file(path)
            if path.stat().st_size != descriptor["bytes"]:
                raise PreferenceDistillationError("preference index file size changed")
            if verify_hashes and _sha256_file(path) != descriptor["sha256"]:
                raise PreferenceDistillationError("preference index SHA256 changed")
        rows = int(self.manifest["partition"]["rows"])
        entries = int(self.manifest["partition"]["preference_entries"])
        self.source_generation = np.memmap(
            self.root / files["source_generation"]["file"],
            dtype="i1",
            mode="r",
            shape=(rows,),
        )
        self.source_row = np.memmap(
            self.root / files["source_row"]["file"],
            dtype="<i4",
            mode="r",
            shape=(rows,),
        )
        self.teacher_action = np.memmap(
            self.root / files["teacher_action"]["file"],
            dtype="<i4",
            mode="r",
            shape=(rows,),
        )
        self.preference_offsets = np.memmap(
            self.root / files["preference_offsets"]["file"],
            dtype="<i8",
            mode="r",
            shape=(rows + 1,),
        )
        self.preference_actions = np.memmap(
            self.root / files["preference_actions"]["file"],
            dtype="<i4",
            mode="r",
            shape=(entries,),
        )
        self.rank_ordinals = np.memmap(
            self.root / files["rank_ordinals"]["file"],
            dtype="i1",
            mode="r",
            shape=(entries,),
        )
        self.totals = np.memmap(
            self.root / files["totals"]["file"],
            dtype="<f8",
            mode="r",
            shape=(entries,),
        )
        self.information_state = {}
        for generation_text, descriptor in self.manifest["source"][
            "information_state"
        ].items():
            generation = int(generation_text)
            path = Path(descriptor["root"]) / descriptor["file"]
            if (
                not path.is_file()
                or path.is_symlink()
                or path.stat().st_size != descriptor["bytes"]
            ):
                raise PreferenceDistillationError("source information state differs")
            if verify_hashes and _sha256_file(path) != descriptor["sha256"]:
                raise PreferenceDistillationError("source information hash differs")
            self.information_state[generation] = np.memmap(
                path,
                dtype="<i2",
                mode="r",
                shape=tuple(descriptor["shape"]),
            )
        self.rows_by_generation_partition: dict[tuple[int, str], tuple[int, ...]] = {}
        self.branching_rows_by_generation_partition: dict[
            tuple[int, str], tuple[int, ...]
        ] = {}
        for game in self.manifest["games"]:
            key = (int(game["generation"]), str(game["partition"]))
            start = int(game["row_start"])
            stop = start + int(game["decisions"])
            self.rows_by_generation_partition.setdefault(key, tuple())
            self.rows_by_generation_partition[key] += tuple(range(start, stop))
            branching = tuple(
                row
                for row in range(start, stop)
                if int(self.preference_offsets[row + 1])
                - int(self.preference_offsets[row])
                > 1
            )
            self.branching_rows_by_generation_partition.setdefault(key, tuple())
            self.branching_rows_by_generation_partition[key] += branching

    def batch(self, rows: Sequence[int]) -> PreferenceBatch:
        import numpy as np

        indices = np.asarray(rows, dtype=np.int64)
        if (
            indices.ndim != 1
            or len(indices) == 0
            or np.any(indices < 0)
            or np.any(indices >= len(self.source_row))
        ):
            raise PreferenceDistillationError("preference batch rows differ")
        information = np.empty((len(indices), INFORMATION_STATE_SIZE), dtype=np.float32)
        legal_mask = np.zeros((len(indices), ACTION_COUNT), dtype=np.bool_)
        actions = np.zeros((len(indices), MAX_LEGAL_ACTIONS), dtype=np.int64)
        ranks = np.full((len(indices), MAX_LEGAL_ACTIONS), -1, dtype=np.int64)
        totals = np.zeros((len(indices), MAX_LEGAL_ACTIONS), dtype=np.float64)
        mask = np.zeros((len(indices), MAX_LEGAL_ACTIONS), dtype=np.bool_)
        for batch_index, row_value in enumerate(indices):
            row = int(row_value)
            generation = int(self.source_generation[row])
            source_row = int(self.source_row[row])
            information[batch_index] = self.information_state[generation][source_row]
            start = int(self.preference_offsets[row])
            stop = int(self.preference_offsets[row + 1])
            count = stop - start
            if count < 1 or count > MAX_LEGAL_ACTIONS:
                raise PreferenceDistillationError("preference legal count differs")
            row_actions = self.preference_actions[start:stop]
            actions[batch_index, :count] = row_actions
            ranks[batch_index, :count] = self.rank_ordinals[start:stop]
            totals[batch_index, :count] = self.totals[start:stop]
            mask[batch_index, :count] = True
            legal_mask[batch_index, row_actions] = True
        teacher = np.asarray(self.teacher_action[indices], dtype=np.int64)
        if not np.all(legal_mask[np.arange(len(indices)), teacher]):
            raise PreferenceDistillationError("preference teacher action is illegal")
        return PreferenceBatch(
            information,
            legal_mask,
            teacher,
            actions,
            ranks,
            totals,
            mask,
        )


def preference_pairwise_objective(
    logits: Tensor,
    actions: Tensor,
    rank_ordinals: Tensor,
    totals: Tensor,
    preference_mask: Tensor,
) -> tuple[Tensor, Tensor]:
    if (
        logits.ndim != 2
        or logits.shape[1] != ACTION_COUNT
        or actions.ndim != 2
        or rank_ordinals.shape != actions.shape
        or totals.shape != actions.shape
        or preference_mask.shape != actions.shape
        or actions.shape[0] != logits.shape[0]
        or actions.shape[1] > MAX_LEGAL_ACTIONS
    ):
        raise PreferenceDistillationError("pairwise preference tensor shape differs")
    gathered = logits.gather(1, actions)
    valid_pair = preference_mask.unsqueeze(2) & preference_mask.unsqueeze(1)
    upper = torch.triu(
        torch.ones(
            (actions.shape[1], actions.shape[1]),
            dtype=torch.bool,
            device=actions.device,
        ),
        diagonal=1,
    )
    valid_pair = valid_pair & upper.unsqueeze(0)
    rank_i = rank_ordinals.unsqueeze(2)
    rank_j = rank_ordinals.unsqueeze(1)
    total_i = totals.unsqueeze(2)
    total_j = totals.unsqueeze(1)
    action_i = actions.unsqueeze(2)
    action_j = actions.unsqueeze(1)
    total_delta = total_i - total_j
    i_better = (rank_i > rank_j) | (
        (rank_i == rank_j)
        & (
            (total_delta > 1.0e-12)
            | ((total_delta.abs() <= 1.0e-12) & (action_i < action_j))
        )
    )
    direction = torch.where(i_better, 1.0, -1.0)
    same_rank = rank_i == rank_j
    absolute_delta = total_delta.abs()
    same_rank_delta = torch.where(
        valid_pair & same_rank, absolute_delta, torch.zeros_like(absolute_delta)
    )
    maximum_delta = same_rank_delta.amax(dim=(1, 2), keepdim=True)
    normalized = torch.where(
        maximum_delta > 0,
        absolute_delta / maximum_delta.clamp_min(torch.finfo(totals.dtype).tiny),
        torch.zeros_like(absolute_delta),
    )
    same_rank_weight = normalized.clamp_min(0.1).clamp_max(1.0)
    weights = torch.where(same_rank, same_rank_weight, torch.ones_like(normalized))
    weights = torch.where(valid_pair, weights, torch.zeros_like(weights))
    weight_sum = weights.sum(dim=(1, 2))
    branching = weight_sum > 0
    if not bool(torch.any(branching).item()):
        raise PreferenceDistillationError(
            "pairwise preference batch has no branching state"
        )
    logit_delta = gathered.unsqueeze(2) - gathered.unsqueeze(1)
    losses = F.softplus(-direction * logit_delta)
    safe_weight_sum = weight_sum.clamp_min(1)
    per_state_loss = (losses * weights).sum(dim=(1, 2)) / safe_weight_sum
    agreement = (direction * logit_delta > 0).to(weights.dtype)
    per_state_accuracy = (agreement * weights).sum(dim=(1, 2)) / safe_weight_sum
    return per_state_loss[branching].mean(), per_state_accuracy[branching].mean()


def _demonstration_sampler(
    corpus: MappedDemonstrationCorpus,
    split: Mapping[str, object],
    partition: str,
    *,
    stream: str,
) -> DemonstrationSampler:
    groups = set(split.get(partition, []))
    if not groups:
        raise PreferenceDistillationError("demonstration partition is empty")
    games = [
        DemonstrationGame(
            str(game["group_id"]),
            str(game["game_id"]),
            int(game["decisions"]),
        )
        for game in corpus.manifest["games"]
        if game["group_id"] in groups
    ]
    sampler = DemonstrationSampler(games, run_seed=RUN_SEED, stream=stream)
    if sampler.group_count != len(groups):
        raise PreferenceDistillationError("demonstration partition group count differs")
    return sampler


def _preference_rows(
    corpus: MappedPreferenceCorpus,
    *,
    partition: str,
    start_counter: int,
    rows_per_generation: int,
    stream: str,
) -> tuple[int, ...]:
    if start_counter < 0 or rows_per_generation < 1:
        raise PreferenceDistillationError("preference sample range differs")
    result = []
    for generation in GENERATIONS:
        rows = corpus.branching_rows_by_generation_partition.get(
            (generation, partition), tuple()
        )
        if not rows:
            raise PreferenceDistillationError(
                f"preference partition lacks generation {generation}"
            )
        for counter in range(start_counter, start_counter + rows_per_generation):
            result.append(
                rows[
                    _uniform_index(
                        len(rows),
                        domain=f"{stream}:{partition}:{generation}",
                        counter=counter,
                        run_seed=RUN_SEED,
                    )
                ]
            )
    return tuple(result)


def _all_preference_rows(
    corpus: MappedPreferenceCorpus, partition: str
) -> tuple[int, ...]:
    return tuple(
        row
        for generation in GENERATIONS
        for row in corpus.rows_by_generation_partition.get(
            (generation, partition), tuple()
        )
    )


def _load_bundle_model(
    bundle: Path,
    *,
    expected_model_state_sha256: str = EXPECTED_PARENT_MODEL_STATE_SHA256,
) -> DenseResMlp:
    bundle = Path(bundle).resolve()
    manifest = json.loads((bundle / "manifest.json").read_text(encoding="utf-8"))
    if manifest.get("bundle_sha256") != EXPECTED_PARENT_BUNDLE_SHA256:
        raise PreferenceDistillationError("preference parent bundle differs")
    policy = bundle / "policy.ts"
    if not policy.is_file() or policy.is_symlink():
        raise PreferenceDistillationError("preference parent model is missing")
    module = torch.jit.load(str(policy), map_location="cpu")
    state = module.state_dict()
    if semantic_state_sha256(state) != expected_model_state_sha256:
        raise PreferenceDistillationError("preference parent model state differs")
    model = DenseResMlp()
    model.load_state_dict(state, strict=True)
    if (
        semantic_state_sha256(model.value.state_dict())
        != EXPECTED_FROZEN_VALUE_STATE_SHA256
    ):
        raise PreferenceDistillationError("preference parent value state differs")
    return model


@dataclass(frozen=True)
class PreferenceTrainingMetric:
    update: int
    total_loss: float
    expert_loss: float
    preference_loss: float
    preference_accuracy: float
    reference_kl: float
    gradient_norm: float


def preference_distillation_step(
    *,
    model: DenseResMlp,
    reference_model: DenseResMlp,
    optimizer: torch.optim.AdamW,
    expert_information: Tensor,
    expert_legal: Tensor,
    expert_action: Tensor,
    preference_information: Tensor,
    preference_legal: Tensor,
    preference_actions: Tensor,
    rank_ordinals: Tensor,
    totals: Tensor,
    preference_mask: Tensor,
    update: int,
) -> PreferenceTrainingMetric:
    if (
        expert_information.shape[0] != EXPERT_BATCH_SIZE
        or preference_information.shape[0] != PREFERENCE_BATCH_SIZE
        or update < 1
        or update > UPDATES
    ):
        raise PreferenceDistillationError(
            "preference training batch composition differs"
        )
    model.train()
    reference_model.eval()
    optimizer.zero_grad(set_to_none=True)
    information = torch.cat((expert_information, preference_information), dim=0)
    legal = torch.cat((expert_legal, preference_legal), dim=0)
    logits, values = model(information, legal)
    if not bool(torch.all(values == 0).item()):
        raise PreferenceDistillationError("preference candidate value is not zero")
    expert_loss = expert_policy_loss(
        logits[:EXPERT_BATCH_SIZE], expert_legal, expert_action
    )
    preference_loss, preference_accuracy = preference_pairwise_objective(
        logits[EXPERT_BATCH_SIZE:],
        preference_actions,
        rank_ordinals,
        totals,
        preference_mask,
    )
    with torch.no_grad():
        reference_logits, reference_values = reference_model(information, legal)
        if not bool(torch.all(reference_values == 0).item()):
            raise PreferenceDistillationError("preference reference value is not zero")
        reference_log_probability = F.log_softmax(reference_logits, dim=1)
        reference_probability = reference_log_probability.exp()
    candidate_log_probability = F.log_softmax(logits, dim=1)
    reference_kl = (
        (
            reference_probability
            * (reference_log_probability - candidate_log_probability)
        )
        .sum(dim=1)
        .mean()
    )
    total = (
        0.5 * expert_loss + 0.5 * preference_loss + REFERENCE_KL_WEIGHT * reference_kl
    )
    total.backward()
    if any(parameter.grad is not None for parameter in model.value.parameters()):
        raise PreferenceDistillationError("preference gradient reached value head")
    gradient_norm = torch.nn.utils.clip_grad_norm_(
        policy_parameters(model), GRADIENT_CLIP
    )
    values_to_check = (
        total,
        expert_loss,
        preference_loss,
        preference_accuracy,
        reference_kl,
        gradient_norm,
    )
    if not all(bool(torch.isfinite(value).item()) for value in values_to_check):
        raise PreferenceDistillationError("preference training metric is non-finite")
    optimizer.step()
    return PreferenceTrainingMetric(
        update=update,
        total_loss=float(total.detach().cpu()),
        expert_loss=float(expert_loss.detach().cpu()),
        preference_loss=float(preference_loss.detach().cpu()),
        preference_accuracy=float(preference_accuracy.detach().cpu()),
        reference_kl=float(reference_kl.detach().cpu()),
        gradient_norm=float(gradient_norm.detach().cpu()),
    )


def train_preference_direction(
    *,
    parent_model: DenseResMlp,
    corpus: MappedDemonstrationCorpus,
    bga_split: Mapping[str, object],
    preferences: MappedPreferenceCorpus,
    device: torch.device,
) -> dict[str, object]:
    if device.type != "cuda" or not torch.cuda.is_available():
        raise PreferenceDistillationError(
            "formal preference distillation requires CUDA"
        )
    torch.use_deterministic_algorithms(True)
    configure_fp32_tf32()
    reference_model = copy.deepcopy(parent_model).to(device).eval()
    for parameter in reference_model.parameters():
        parameter.requires_grad_(False)
    model = copy.deepcopy(parent_model).to(device)
    optimizer = torch.optim.AdamW(
        policy_parameters(model),
        lr=LEARNING_RATE,
        betas=ADAM_BETAS,
        weight_decay=WEIGHT_DECAY,
    )
    expert_sampler = _demonstration_sampler(
        corpus,
        bga_split,
        "update",
        stream="one-step-preference-v1:bga-update",
    )
    value_before = semantic_state_sha256(model.value.state_dict())
    metrics = []
    snapshots: dict[int, dict[str, Tensor]] = {}
    started = time.monotonic()
    for update_index in range(UPDATES):
        update = update_index + 1
        expert = corpus.batch(
            expert_sampler.sample_batch(
                update_index * EXPERT_BATCH_SIZE, EXPERT_BATCH_SIZE
            )
        )
        preference_rows = _preference_rows(
            preferences,
            partition="update",
            start_counter=update_index * PREFERENCE_ROWS_PER_GENERATION,
            rows_per_generation=PREFERENCE_ROWS_PER_GENERATION,
            stream="one-step-preference-v1:teacher-update",
        )
        preference = preferences.batch(preference_rows)
        metric = preference_distillation_step(
            model=model,
            reference_model=reference_model,
            optimizer=optimizer,
            expert_information=torch.from_numpy(expert.information_state).to(device),
            expert_legal=torch.from_numpy(expert.legal_mask).to(device),
            expert_action=torch.from_numpy(expert.expert_action).to(device),
            preference_information=torch.from_numpy(preference.information_state).to(
                device
            ),
            preference_legal=torch.from_numpy(preference.legal_mask).to(device),
            preference_actions=torch.from_numpy(preference.preference_actions).to(
                device
            ),
            rank_ordinals=torch.from_numpy(preference.rank_ordinals).to(device),
            totals=torch.from_numpy(preference.totals).to(device),
            preference_mask=torch.from_numpy(preference.preference_mask).to(device),
            update=update,
        )
        metrics.append(metric.__dict__)
        if update in CHECKPOINT_UPDATES:
            snapshots[update] = {
                key: value.detach().cpu().clone()
                for key, value in model.state_dict().items()
            }
    elapsed = time.monotonic() - started
    value_after = semantic_state_sha256(model.value.state_dict())
    if (
        value_before != EXPECTED_FROZEN_VALUE_STATE_SHA256
        or value_after != value_before
    ):
        raise PreferenceDistillationError("preference value state changed")
    return {
        "model": model,
        "optimizer": optimizer,
        "snapshots": snapshots,
        "metrics": metrics,
        "model_state_sha256": semantic_state_sha256(model.state_dict()),
        "optimizer_state_sha256": semantic_state_sha256(optimizer.state_dict()),
        "value_state_before_sha256": value_before,
        "value_state_after_sha256": value_after,
        "runtime": {
            "elapsed_seconds": elapsed,
            "updates_completed": UPDATES,
            "samples": UPDATES * BATCH_SIZE,
            "samples_per_second": UPDATES * BATCH_SIZE / elapsed,
            "snapshot": runtime_snapshot(),
        },
    }


def interpolate_endpoint(
    *,
    parent_model: DenseResMlp,
    direction_state: Mapping[str, Tensor],
    alpha: float,
    device: torch.device,
) -> DenseResMlp:
    if alpha not in ENDPOINT_ALPHAS:
        raise PreferenceDistillationError("preference endpoint alpha differs")
    parent = parent_model.state_dict()
    if tuple(parent) != tuple(direction_state):
        raise PreferenceDistillationError("preference endpoint keys differ")
    state = {}
    for key, parent_value in parent.items():
        direction_value = direction_state[key]
        if (
            parent_value.shape != direction_value.shape
            or parent_value.dtype != direction_value.dtype
        ):
            raise PreferenceDistillationError(
                "preference endpoint tensor identity differs"
            )
        if parent_value.is_floating_point():
            value = parent_value.cpu() + alpha * (
                direction_value.cpu() - parent_value.cpu()
            )
            if not bool(torch.all(torch.isfinite(value)).item()):
                raise PreferenceDistillationError("preference endpoint is non-finite")
            state[key] = value
        else:
            if not torch.equal(parent_value.cpu(), direction_value.cpu()):
                raise PreferenceDistillationError(
                    "preference endpoint non-floating state differs"
                )
            state[key] = parent_value.cpu().clone()
    model = DenseResMlp()
    model.load_state_dict(state, strict=True)
    model.to(device)
    if (
        semantic_state_sha256(model.value.state_dict())
        != EXPECTED_FROZEN_VALUE_STATE_SHA256
    ):
        raise PreferenceDistillationError("preference endpoint value state differs")
    return model


@dataclass(frozen=True)
class PreferencePolicyMetric:
    pairwise_loss: float
    pairwise_accuracy: float
    top1_accuracy: float
    reference_kl: float
    argmax_changed: float
    samples: int
    branching_samples: int


@dataclass(frozen=True)
class AnchorPolicyMetric:
    nll: float
    accuracy: float
    reference_kl: float
    argmax_changed: float
    samples: int


def evaluate_preference_rows(
    *,
    model: DenseResMlp,
    reference_model: DenseResMlp,
    preferences: MappedPreferenceCorpus,
    rows: Sequence[int],
    device: torch.device,
    chunk_size: int = 512,
) -> PreferencePolicyMetric:
    total_pairwise_loss = 0.0
    total_pairwise_accuracy = 0.0
    total_top1 = 0
    total_kl = 0.0
    total_changed = 0
    samples = 0
    branching_samples = 0
    model.eval()
    reference_model.eval()
    with torch.inference_mode():
        for start in range(0, len(rows), chunk_size):
            batch = preferences.batch(rows[start : start + chunk_size])
            information = torch.from_numpy(batch.information_state).to(device)
            legal = torch.from_numpy(batch.legal_mask).to(device)
            teacher = torch.from_numpy(batch.teacher_action).to(device)
            actions = torch.from_numpy(batch.preference_actions).to(device)
            ranks = torch.from_numpy(batch.rank_ordinals).to(device)
            totals = torch.from_numpy(batch.totals).to(device)
            mask = torch.from_numpy(batch.preference_mask).to(device)
            logits, values = model(information, legal)
            reference_logits, reference_values = reference_model(information, legal)
            if not bool(torch.all(values == 0).item()) or not bool(
                torch.all(reference_values == 0).item()
            ):
                raise PreferenceDistillationError(
                    "preference metric value output differs"
                )
            branching = mask.sum(dim=1) > 1
            count = int(teacher.shape[0])
            branching_count = int(branching.sum().item())
            if branching_count:
                pair_loss, pair_accuracy = preference_pairwise_objective(
                    logits[branching],
                    actions[branching],
                    ranks[branching],
                    totals[branching],
                    mask[branching],
                )
                total_pairwise_loss += float(pair_loss.cpu()) * branching_count
                total_pairwise_accuracy += float(pair_accuracy.cpu()) * branching_count
                branching_samples += branching_count
            reference_log_probability = F.log_softmax(reference_logits, dim=1)
            candidate_log_probability = F.log_softmax(logits, dim=1)
            reference_probability = reference_log_probability.exp()
            total_top1 += int((logits.argmax(dim=1) == teacher).sum().item())
            total_changed += int(
                (logits.argmax(dim=1) != reference_logits.argmax(dim=1)).sum().item()
            )
            total_kl += float(
                (
                    reference_probability
                    * (reference_log_probability - candidate_log_probability)
                )
                .sum()
                .cpu()
            )
            samples += count
    if samples < 1 or branching_samples < 1:
        raise PreferenceDistillationError("preference metric is empty")
    values = (
        total_pairwise_loss / branching_samples,
        total_pairwise_accuracy / branching_samples,
        total_top1 / samples,
        total_kl / samples,
        total_changed / samples,
    )
    if not all(math.isfinite(value) for value in values):
        raise PreferenceDistillationError("preference metric is non-finite")
    return PreferencePolicyMetric(
        *values, samples=samples, branching_samples=branching_samples
    )


def evaluate_anchor_probe(
    *,
    model: DenseResMlp,
    reference_model: DenseResMlp,
    corpus: MappedDemonstrationCorpus,
    sampler: DemonstrationSampler,
    device: torch.device,
    samples: int = BGA_PROBE_SAMPLES,
    chunk_size: int = 512,
) -> AnchorPolicyMetric:
    references = sampler.sample_batch(0, samples)
    total_nll = 0.0
    total_correct = 0
    total_kl = 0.0
    total_changed = 0
    model.eval()
    reference_model.eval()
    with torch.inference_mode():
        for start in range(0, samples, chunk_size):
            batch = corpus.batch(references[start : start + chunk_size])
            information = torch.from_numpy(batch.information_state).to(device)
            legal = torch.from_numpy(batch.legal_mask).to(device)
            actions = torch.from_numpy(batch.expert_action).to(device)
            logits, values = model(information, legal)
            reference_logits, reference_values = reference_model(information, legal)
            if not bool(torch.all(values == 0).item()) or not bool(
                torch.all(reference_values == 0).item()
            ):
                raise PreferenceDistillationError("anchor metric value differs")
            reference_log_probability = F.log_softmax(reference_logits, dim=1)
            candidate_log_probability = F.log_softmax(logits, dim=1)
            reference_probability = reference_log_probability.exp()
            total_nll += float(F.cross_entropy(logits, actions, reduction="sum").cpu())
            total_correct += int((logits.argmax(dim=1) == actions).sum().item())
            total_kl += float(
                (
                    reference_probability
                    * (reference_log_probability - candidate_log_probability)
                )
                .sum()
                .cpu()
            )
            total_changed += int(
                (logits.argmax(dim=1) != reference_logits.argmax(dim=1)).sum().item()
            )
    values = (
        total_nll / samples,
        total_correct / samples,
        total_kl / samples,
        total_changed / samples,
    )
    if not all(math.isfinite(value) for value in values):
        raise PreferenceDistillationError("anchor metric is non-finite")
    return AnchorPolicyMetric(*values, samples=samples)


def _asdict_metric(value) -> dict[str, object]:
    return dict(value.__dict__)


def evaluate_endpoint(
    *,
    parent_model: DenseResMlp,
    candidate_model: DenseResMlp,
    corpus: MappedDemonstrationCorpus,
    bga_split: Mapping[str, object],
    preferences: MappedPreferenceCorpus,
    partition: str,
    device: torch.device,
) -> dict[str, object]:
    parent_model = parent_model.to(device).eval()
    candidate_model = candidate_model.to(device).eval()
    rows = _all_preference_rows(preferences, partition)
    sampler = _demonstration_sampler(
        corpus,
        bga_split,
        partition,
        stream=f"one-step-preference-v1:bga-{partition}-probe",
    )
    return {
        "teacher": _asdict_metric(
            evaluate_preference_rows(
                model=candidate_model,
                reference_model=parent_model,
                preferences=preferences,
                rows=rows,
                device=device,
            )
        ),
        "bga": _asdict_metric(
            evaluate_anchor_probe(
                model=candidate_model,
                reference_model=parent_model,
                corpus=corpus,
                sampler=sampler,
                device=device,
            )
        ),
        "model_state_sha256": semantic_state_sha256(candidate_model.state_dict()),
        "value_state_sha256": semantic_state_sha256(candidate_model.value.state_dict()),
    }


def control_gates(
    baseline: Mapping[str, object], candidate: Mapping[str, object]
) -> dict[str, bool]:
    teacher_before = baseline["teacher"]
    teacher_after = candidate["teacher"]
    bga_before = baseline["bga"]
    bga_after = candidate["bga"]
    gates = {
        "teacher_pairwise_loss": teacher_after["pairwise_loss"]
        <= teacher_before["pairwise_loss"] * 0.98,
        "teacher_pairwise_accuracy": teacher_after["pairwise_accuracy"]
        >= teacher_before["pairwise_accuracy"] + 0.005,
        "teacher_top1_accuracy": teacher_after["top1_accuracy"]
        >= teacher_before["top1_accuracy"],
        "bga_nll": bga_after["nll"] <= bga_before["nll"] + 0.002,
        "bga_accuracy": bga_after["accuracy"] >= bga_before["accuracy"] - 0.0025,
        "reference_kl": teacher_after["reference_kl"] <= 0.02
        and bga_after["reference_kl"] <= 0.02,
        "teacher_argmax_changed": 0.005 <= teacher_after["argmax_changed"] <= 0.08,
        "value_frozen": candidate["value_state_sha256"]
        == EXPECTED_FROZEN_VALUE_STATE_SHA256,
    }
    gates["passed"] = all(gates.values())
    return gates


def audit_gates(
    baseline: Mapping[str, object], candidate: Mapping[str, object]
) -> dict[str, bool]:
    teacher_before = baseline["teacher"]
    teacher_after = candidate["teacher"]
    bga_before = baseline["bga"]
    bga_after = candidate["bga"]
    gates = {
        "teacher_pairwise_loss": teacher_after["pairwise_loss"]
        <= teacher_before["pairwise_loss"] * 0.98,
        "teacher_pairwise_accuracy": teacher_after["pairwise_accuracy"]
        >= teacher_before["pairwise_accuracy"] + 0.005,
        "teacher_top1_accuracy": teacher_after["top1_accuracy"]
        >= teacher_before["top1_accuracy"] + 0.0025,
        "bga_nll": bga_after["nll"] <= bga_before["nll"] + 0.005,
        "bga_accuracy": bga_after["accuracy"] >= bga_before["accuracy"] - 0.0025,
        "reference_kl": teacher_after["reference_kl"] <= 0.025
        and bga_after["reference_kl"] <= 0.025,
        "teacher_argmax_changed": 0.005 <= teacher_after["argmax_changed"] <= 0.10,
        "value_frozen": candidate["value_state_sha256"]
        == EXPECTED_FROZEN_VALUE_STATE_SHA256,
    }
    gates["passed"] = all(gates.values())
    return gates


def select_endpoint(
    endpoints: Sequence[Mapping[str, object]],
) -> dict[str, object] | None:
    eligible = [endpoint for endpoint in endpoints if endpoint["gates"]["passed"]]
    if not eligible:
        return None
    selected = min(
        eligible,
        key=lambda endpoint: (
            endpoint["candidate"]["teacher"]["pairwise_loss"],
            -endpoint["candidate"]["teacher"]["pairwise_accuracy"],
            endpoint["candidate"]["bga"]["nll"],
            endpoint["update"],
            endpoint["alpha"],
        ),
    )
    return dict(selected)
