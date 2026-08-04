from __future__ import annotations

import copy
import hashlib
import json
import math
import os
import stat
import subprocess
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Iterable, Sequence

import torch
from torch import Tensor
from torch.nn import functional as F

from .bundle import ACTION_COUNT, INFORMATION_STATE_SIZE
from .demonstrations import MappedDemonstrationCorpus
from .model import DenseResMlp, expert_policy_loss
from .runtime import configure_fp32_tf32, runtime_snapshot
from .sampling import (
    DemonstrationGame,
    DemonstrationReference,
    DemonstrationSampler,
)
from .selfplay import MappedSelfPlayGeneration, validate_self_play_game
from .split import RUN_SEED, semantic_sha256
from .warmstart import policy_parameters, semantic_state_sha256


TEACHER_DISTILLATION_CONTRACT_ID = "rapid-v9-one-step-dagger-v1"
TEACHER_INDEX_CONTRACT_ID = "one-step-dagger-private-index-v1"
TEACHER_SIDECAR_CONTRACT_ID = "one-step-relabel-sidecar-v1"
TEACHER_POLICY = "one_step:v1"
TEACHER_POLICY_HASH = "770259415840d80e"
PROFILE_ID = "one-step-dagger-full-kl4"
EXPECTED_G0_BUNDLE_SHA256 = (
    "41be5a08402cdf405d767783c6a3d121e88610ecbbfa5d937db8c601f0d0a776"
)
EXPECTED_G1_SELF_PLAY_SHA256 = (
    "a6320892c03e11c6e0b53fbb3f0cd5b2d5ee9cb098c66c1a0b1f8827c4e540cb"
)
EXPECTED_CORPUS_SHA256 = (
    "d60bb46b0674ad125bb521558ed80093677e89bfc441e116fa32009306bdaed1"
)
EXPECTED_WARM_START_MANIFEST_SHA256 = (
    "7bbe64e005394874490e705734b996a6a2ad862d98a2d0fc0395b8a58393389f"
)
EXPECTED_WARM_START_CHECKPOINT_SHA256 = (
    "9052e1a05c639bd5ee9e2ede97ca5b18cdc13ccde2b35f181cbd3a54b3e74286"
)
EXPECTED_FROZEN_VALUE_STATE_SHA256 = (
    "29a6d5c2a6c2c64b72e3f217db77f5b95962406903a42214445d0be3f53b2945"
)
COLLECTION_PAIRS = 64
DIAGNOSTIC_PAIRS = 16
UPDATE_PAIRS = COLLECTION_PAIRS - DIAGNOSTIC_PAIRS
INTERNAL_DIAGNOSTIC_GROUPS = 64
INTERNAL_UPDATE_GROUPS = 457 - INTERNAL_DIAGNOSTIC_GROUPS
UPDATES = 32
BATCH_SIZE = 2048
EXPERT_BATCH_SIZE = BATCH_SIZE // 2
TEACHER_BATCH_SIZE = BATCH_SIZE // 2
LEARNING_RATE = 1.0e-4
ADAM_BETAS = (0.9, 0.95)
WEIGHT_DECAY = 1.0e-4
GRADIENT_CLIP = 1.0
REFERENCE_KL_WEIGHT = 4.0
BGA_DIAGNOSTIC_SAMPLES = 4096
SCREEN_EVALUATION_SET = "learner-one-step-dagger-v1-screen"
SCREEN_ROOT_START = 52_096
SCREEN_ROOT_COUNT = 16
CONFIRMATION_EVALUATION_SET = "learner-one-step-dagger-v1-confirmation"
CONFIRMATION_ROOT_START = 52_224
CONFIRMATION_ROOT_COUNT = 32
MAXIMUM_SECONDS = 65 * 60


class TeacherDistillationError(RuntimeError):
    pass


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as source:
        while chunk := source.read(1024 * 1024):
            digest.update(chunk)
    return digest.hexdigest()


def _rank(domain: str, identity: str) -> tuple[bytes, str]:
    return hashlib.sha256(f"{domain}:{identity}".encode()).digest(), identity


def _private_regular_file(path: Path) -> None:
    path = Path(path)
    if (
        not path.is_file()
        or path.is_symlink()
        or stat.S_IMODE(path.stat().st_mode) != 0o600
    ):
        raise TeacherDistillationError(
            f"private teacher input is missing, symlinked, or exposed: {path}"
        )


def _new_private_file(path: Path):
    descriptor = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
    return os.fdopen(descriptor, "wb")


def _write_private_json(path: Path, value: object) -> None:
    descriptor = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
    with os.fdopen(descriptor, "w", encoding="utf-8") as target:
        target.write(json.dumps(value, ensure_ascii=False, indent=2, sort_keys=True))
        target.write("\n")


def _descriptor(path: Path, *, dtype: str, shape: list[int]) -> dict[str, object]:
    path.chmod(0o600)
    return {
        "file": path.name,
        "dtype": dtype,
        "shape": shape,
        "bytes": path.stat().st_size,
        "sha256": _sha256_file(path),
    }


def _load_private_json(path: Path) -> dict[str, object]:
    _private_regular_file(path)
    try:
        result = json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as error:
        raise TeacherDistillationError(f"invalid JSON: {path}") from error
    if not isinstance(result, dict):
        raise TeacherDistillationError(f"JSON object required: {path}")
    return result


def create_pair_split(generation_manifest: dict[str, object]) -> dict[str, object]:
    if (
        generation_manifest.get("manifest_sha256") != EXPECTED_G1_SELF_PLAY_SHA256
        or generation_manifest.get("source_bundle_sha256") != EXPECTED_G0_BUNDLE_SHA256
        or generation_manifest.get("collection_generation") != 1
        or generation_manifest.get("admission", {}).get("games") != 256
        or generation_manifest.get("admission", {}).get("decisions") != 32_035
    ):
        raise TeacherDistillationError("g0 generation-1 self-play input differs")
    pairs: dict[int, dict[str, object]] = {}
    for game in generation_manifest.get("games", []):
        pair_index = game.get("pair_index")
        root_seed = game.get("root_seed")
        seat_swap = game.get("seat_swap")
        if (
            not isinstance(pair_index, int)
            or isinstance(pair_index, bool)
            or not isinstance(root_seed, int)
            or isinstance(root_seed, bool)
            or seat_swap not in (0, 1)
        ):
            raise TeacherDistillationError("self-play pair identity is invalid")
        pair = pairs.setdefault(
            pair_index,
            {"pair_index": pair_index, "root_seed": root_seed, "games": []},
        )
        if pair["root_seed"] != root_seed:
            raise TeacherDistillationError("self-play pair changed root seed")
        pair["games"].append(game)
    if len(pairs) != 128:
        raise TeacherDistillationError("self-play input does not contain 128 pairs")
    for pair in pairs.values():
        games = sorted(pair["games"], key=lambda item: item["seat_swap"])
        if [game["seat_swap"] for game in games] != [0, 1]:
            raise TeacherDistillationError("self-play pair does not contain both seats")
        pair["games"] = games
    ordered = sorted(
        pairs.values(),
        key=lambda pair: _rank("one-step-dagger-v1:collection", str(pair["root_seed"])),
    )
    collection = ordered[:COLLECTION_PAIRS]
    diagnostic = sorted(
        collection,
        key=lambda pair: _rank("one-step-dagger-v1:diagnostic", str(pair["root_seed"])),
    )[:DIAGNOSTIC_PAIRS]
    diagnostic_ids = {int(pair["pair_index"]) for pair in diagnostic}
    update = [
        pair for pair in collection if int(pair["pair_index"]) not in diagnostic_ids
    ]
    if len(update) != UPDATE_PAIRS:
        raise TeacherDistillationError("teacher pair split cardinality differs")

    def identity(pair: dict[str, object]) -> dict[str, object]:
        return {
            "pair_index": pair["pair_index"],
            "root_seed": pair["root_seed"],
            "games": [
                {
                    "seat_swap": game["seat_swap"],
                    "file": game["file"],
                    "bytes": game["bytes"],
                    "sha256": game["sha256"],
                    "decisions": game["decisions"],
                    "transcript_hash": game["transcript_hash"],
                }
                for game in pair["games"]
            ],
        }

    split: dict[str, object] = {
        "contract_id": "one-step-dagger-paired-split-v1",
        "schema_version": 1,
        "run_seed": RUN_SEED,
        "source_self_play_manifest_sha256": EXPECTED_G1_SELF_PLAY_SHA256,
        "collection_domain": "one-step-dagger-v1:collection",
        "diagnostic_domain": "one-step-dagger-v1:diagnostic",
        "collection": [identity(pair) for pair in collection],
        "update": [identity(pair) for pair in update],
        "diagnostic": [identity(pair) for pair in diagnostic],
    }
    split["manifest_sha256"] = semantic_sha256(split)
    return split


def _split_games(split: dict[str, object]) -> list[dict[str, object]]:
    diagnostic = {int(pair["pair_index"]) for pair in split.get("diagnostic", [])}
    result = []
    for pair in split.get("collection", []):
        pair_index = int(pair["pair_index"])
        partition = "diagnostic" if pair_index in diagnostic else "update"
        for game in pair["games"]:
            result.append(
                {
                    **game,
                    "pair_index": pair_index,
                    "root_seed": int(pair["root_seed"]),
                    "partition": partition,
                }
            )
    return sorted(result, key=lambda item: (item["pair_index"], item["seat_swap"]))


def validate_sidecar(
    path: Path,
    *,
    source_game: dict[str, object],
    source_policy_hash: str = EXPECTED_G0_BUNDLE_SHA256,
) -> dict[str, object]:
    _private_regular_file(path)
    with Path(path).open(encoding="utf-8") as source:
        try:
            header = json.loads(next(source))
        except (StopIteration, json.JSONDecodeError) as error:
            raise TeacherDistillationError("teacher sidecar has no header") from error
        if (
            header.get("kind") != "header"
            or header.get("contract_id") != TEACHER_SIDECAR_CONTRACT_ID
            or header.get("root_seed") != source_game["root_seed"]
            or header.get("seat_swap") != source_game["seat_swap"]
            or header.get("source_policy_hash") != source_policy_hash
            or header.get("teacher_policy") != TEACHER_POLICY
            or header.get("teacher_policy_hash") != TEACHER_POLICY_HASH
        ):
            raise TeacherDistillationError("teacher sidecar header differs")
        labels = 0
        terminal = None
        for line in source:
            try:
                row = json.loads(line)
            except json.JSONDecodeError as error:
                raise TeacherDistillationError(
                    "teacher sidecar JSON differs"
                ) from error
            if row.get("kind") == "terminal":
                if terminal is not None:
                    raise TeacherDistillationError(
                        "teacher sidecar contains multiple terminals"
                    )
                terminal = row
                continue
            if terminal is not None or row.get("kind") != "label":
                raise TeacherDistillationError(
                    "teacher sidecar contains data after terminal"
                )
            if (
                row.get("decision_index") != labels
                or row.get("actor") not in (0, 1)
                or not isinstance(row.get("source_action_id"), int)
                or not isinstance(row.get("teacher_action_id"), int)
                or not isinstance(row.get("teacher_verbose"), dict)
                or row["teacher_verbose"].get("action") != row["teacher_action_id"]
                or row["teacher_verbose"].get("policy_hash") != TEACHER_POLICY_HASH
            ):
                raise TeacherDistillationError(
                    f"teacher sidecar label differs at {labels}"
                )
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
            raise TeacherDistillationError("teacher sidecar terminal differs")
    return {
        "labels": labels,
        "teacher_trace_hash": terminal["teacher_trace_hash"],
        "bytes": Path(path).stat().st_size,
        "sha256": _sha256_file(path),
    }


def relabel_teacher_sidecars(
    *,
    runner: Path,
    source_root: Path,
    split: dict[str, object],
    output: Path,
    workers: int = 4,
    progress=None,
) -> dict[str, object]:
    runner = Path(runner).resolve()
    source_root = Path(source_root).resolve()
    output = Path(output).resolve()
    if not runner.is_file() or runner.is_symlink():
        raise TeacherDistillationError("teacher relabel runner is missing")
    if workers < 1 or workers > 8:
        raise TeacherDistillationError("teacher relabel worker count is invalid")
    if output.exists():
        raise TeacherDistillationError("teacher sidecar output already exists")
    games = _split_games(split)
    building = output.with_name(f"{output.name}.building-{os.getpid()}")
    if building.exists():
        raise TeacherDistillationError("stale teacher sidecar build root exists")
    building.mkdir(parents=True, mode=0o700)
    building.chmod(0o700)
    started = time.monotonic()

    def run(game: dict[str, object]):
        relative = Path(str(game["file"]))
        if (
            relative.is_absolute()
            or len(relative.parts) != 2
            or relative.parts[0] != "games"
        ):
            raise TeacherDistillationError("teacher source game path is unsafe")
        source_path = source_root / relative
        validated = validate_self_play_game(
            source_path,
            expected_policy_hash=EXPECTED_G0_BUNDLE_SHA256,
            expected_root_seed=int(game["root_seed"]),
            expected_seat_swap=int(game["seat_swap"]),
        )
        if (
            validated["sha256"] != game["sha256"]
            or validated["decisions"] != game["decisions"]
            or validated["transcript_hash"] != game["transcript_hash"]
        ):
            raise TeacherDistillationError("teacher source game differs")
        sidecar = (
            building
            / f"pair-{int(game['pair_index']):06d}-seat-{game['seat_swap']}.jsonl"
        )
        result = subprocess.run(
            [
                str(runner),
                "--mode",
                "one-step-relabel",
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
            raise TeacherDistillationError(
                "teacher relabel actor failed: "
                f"stdout={result.stdout!r} stderr={result.stderr!r}"
            )
        try:
            summary = json.loads(result.stdout)
        except json.JSONDecodeError as error:
            raise TeacherDistillationError(
                "teacher relabel actor returned invalid JSON"
            ) from error
        descriptor = validate_sidecar(sidecar, source_game=game)
        if (
            not summary.get("ok")
            or summary.get("root_seed") != game["root_seed"]
            or summary.get("seat_swap") != game["seat_swap"]
            or summary.get("labels") != descriptor["labels"]
            or summary.get("teacher_trace_hash") != descriptor["teacher_trace_hash"]
        ):
            raise TeacherDistillationError("teacher relabel actor summary differs")
        return {
            **game,
            "sidecar": sidecar.name,
            "sidecar_sha256": descriptor["sha256"],
            "sidecar_bytes": descriptor["bytes"],
            "teacher_trace_hash": descriptor["teacher_trace_hash"],
        }

    completed = []
    with ThreadPoolExecutor(max_workers=workers) as executor:
        futures = [executor.submit(run, game) for game in games]
        for future in as_completed(futures):
            completed.append(future.result())
            if progress is not None:
                progress(len(completed), len(games))
    completed.sort(key=lambda item: (item["pair_index"], item["seat_swap"]))
    elapsed = time.monotonic() - started
    pair_count = len({int(game["pair_index"]) for game in completed})
    manifest: dict[str, object] = {
        "contract_id": "one-step-dagger-sidecar-set-v1",
        "schema_version": 1,
        "source_self_play_manifest_sha256": EXPECTED_G1_SELF_PLAY_SHA256,
        "source_bundle_sha256": EXPECTED_G0_BUNDLE_SHA256,
        "split_manifest_sha256": split["manifest_sha256"],
        "teacher_policy": TEACHER_POLICY,
        "teacher_policy_hash": TEACHER_POLICY_HASH,
        "games": completed,
        "admission": {
            "pairs": pair_count,
            "games": len(completed),
            "labels": sum(int(game["decisions"]) for game in completed),
            "terminal_payload_in_training": False,
            "search_visit_payload_in_training": False,
        },
        "execution": {
            "workers": workers,
            "elapsed_seconds": elapsed,
        },
    }
    manifest["manifest_sha256"] = semantic_sha256(manifest)
    _write_private_json(building / "manifest.json", manifest)
    os.rename(building, output)
    return manifest


def build_teacher_index(
    *,
    source_root: Path,
    sidecar_root: Path,
    output: Path,
) -> dict[str, object]:
    import numpy as np

    source_root = Path(source_root).resolve()
    sidecar_root = Path(sidecar_root).resolve()
    output = Path(output).resolve()
    sidecars = _load_private_json(sidecar_root / "manifest.json")
    claimed = sidecars.pop("manifest_sha256", None)
    if claimed != semantic_sha256(sidecars):
        raise TeacherDistillationError("teacher sidecar manifest SHA256 differs")
    sidecars["manifest_sha256"] = claimed
    if (
        sidecars.get("contract_id") != "one-step-dagger-sidecar-set-v1"
        or sidecars.get("source_self_play_manifest_sha256")
        != EXPECTED_G1_SELF_PLAY_SHA256
        or sidecars.get("source_bundle_sha256") != EXPECTED_G0_BUNDLE_SHA256
    ):
        raise TeacherDistillationError("teacher sidecar set differs")
    if output.exists():
        raise TeacherDistillationError("teacher index output already exists")
    building = output.with_name(f"{output.name}.building-{os.getpid()}")
    if building.exists():
        raise TeacherDistillationError("stale teacher index build root exists")
    building.mkdir(parents=True, mode=0o700)
    building.chmod(0o700)
    names = {
        "information_state": "information_state.i16",
        "actor": "actor.i8",
        "source_action": "source_action.i32",
        "teacher_action": "teacher_action.i32",
        "legal_offsets": "legal_offsets.i64",
        "legal_actions": "legal_actions.i32",
    }
    paths = {name: building / filename for name, filename in names.items()}
    row_count = 0
    legal_count = 0
    game_descriptors = []
    initial_offset = np.asarray([0], dtype="<i8").tobytes()
    with (
        _new_private_file(paths["information_state"]) as information_target,
        _new_private_file(paths["actor"]) as actor_target,
        _new_private_file(paths["source_action"]) as source_action_target,
        _new_private_file(paths["teacher_action"]) as teacher_action_target,
        _new_private_file(paths["legal_offsets"]) as offset_target,
        _new_private_file(paths["legal_actions"]) as legal_target,
    ):
        offset_target.write(initial_offset)
        for descriptor in sidecars["games"]:
            relative = Path(str(descriptor["file"]))
            source_path = source_root / relative
            sidecar_path = sidecar_root / str(descriptor["sidecar"])
            validated = validate_sidecar(sidecar_path, source_game=descriptor)
            if (
                validated["sha256"] != descriptor["sidecar_sha256"]
                or source_path.stat().st_size != descriptor.get("bytes")
                or _sha256_file(source_path) != descriptor["sha256"]
            ):
                raise TeacherDistillationError(
                    "teacher index source or sidecar differs"
                )
            game_start = row_count
            with (
                source_path.open(encoding="utf-8") as raw_source,
                sidecar_path.open(encoding="utf-8") as label_source,
            ):
                raw_header = json.loads(next(raw_source))
                label_header = json.loads(next(label_source))
                if (
                    raw_header.get("root_seed") != descriptor["root_seed"]
                    or raw_header.get("seat_swap") != descriptor["seat_swap"]
                    or label_header.get("root_seed") != descriptor["root_seed"]
                    or label_header.get("seat_swap") != descriptor["seat_swap"]
                ):
                    raise TeacherDistillationError("teacher index game header differs")
                for raw_line, label_line in zip(raw_source, label_source, strict=True):
                    raw = json.loads(raw_line)
                    label = json.loads(label_line)
                    if raw.get("kind") == "terminal":
                        if label.get("kind") != "terminal":
                            raise TeacherDistillationError(
                                "teacher index terminal alignment differs"
                            )
                        continue
                    legal = raw.get("legal_action_ids")
                    source_action = raw.get("chosen_action_id")
                    teacher_action = label.get("teacher_action_id")
                    if (
                        raw.get("kind") != "decision"
                        or label.get("kind") != "label"
                        or raw.get("decision_index") != row_count - game_start
                        or label.get("decision_index") != row_count - game_start
                        or raw.get("actor") != label.get("actor")
                        or source_action != label.get("source_action_id")
                        or not isinstance(legal, list)
                        or not legal
                        or legal != sorted(set(legal))
                        or source_action not in legal
                        or teacher_action not in legal
                    ):
                        raise TeacherDistillationError(
                            "teacher index decision alignment differs"
                        )
                    state = np.asarray(raw.get("information_state"), dtype="<i2")
                    if state.shape != (INFORMATION_STATE_SIZE,):
                        raise TeacherDistillationError(
                            "teacher index information-state shape differs"
                        )
                    information_target.write(state.tobytes())
                    actor_target.write(np.asarray([raw["actor"]], dtype="i1").tobytes())
                    source_action_target.write(
                        np.asarray([source_action], dtype="<i4").tobytes()
                    )
                    teacher_action_target.write(
                        np.asarray([teacher_action], dtype="<i4").tobytes()
                    )
                    legal_target.write(np.asarray(legal, dtype="<i4").tobytes())
                    legal_count += len(legal)
                    offset_target.write(
                        np.asarray([legal_count], dtype="<i8").tobytes()
                    )
                    row_count += 1
            decisions = row_count - game_start
            if decisions != descriptor["decisions"]:
                raise TeacherDistillationError(
                    "teacher index game decision count differs"
                )
            game_descriptors.append(
                {
                    "pair_index": descriptor["pair_index"],
                    "root_seed": descriptor["root_seed"],
                    "seat_swap": descriptor["seat_swap"],
                    "game_id": (
                        f"{int(descriptor['pair_index']):06d}:"
                        f"{int(descriptor['seat_swap'])}"
                    ),
                    "partition": descriptor["partition"],
                    "row_start": game_start,
                    "decisions": decisions,
                    "source_sha256": descriptor["sha256"],
                    "sidecar_sha256": descriptor["sidecar_sha256"],
                    "teacher_trace_hash": descriptor["teacher_trace_hash"],
                }
            )
    files = {
        "information_state": _descriptor(
            paths["information_state"],
            dtype="int16-le",
            shape=[row_count, INFORMATION_STATE_SIZE],
        ),
        "actor": _descriptor(paths["actor"], dtype="int8", shape=[row_count]),
        "source_action": _descriptor(
            paths["source_action"], dtype="int32-le", shape=[row_count]
        ),
        "teacher_action": _descriptor(
            paths["teacher_action"], dtype="int32-le", shape=[row_count]
        ),
        "legal_offsets": _descriptor(
            paths["legal_offsets"], dtype="int64-le", shape=[row_count + 1]
        ),
        "legal_actions": _descriptor(
            paths["legal_actions"], dtype="int32-le", shape=[legal_count]
        ),
    }
    update_games = [game for game in game_descriptors if game["partition"] == "update"]
    diagnostic_games = [
        game for game in game_descriptors if game["partition"] == "diagnostic"
    ]
    update_pairs = {int(game["pair_index"]) for game in update_games}
    diagnostic_pairs = {int(game["pair_index"]) for game in diagnostic_games}
    if update_pairs & diagnostic_pairs or any(
        sum(int(game["pair_index"]) == pair for game in game_descriptors) != 2
        for pair in update_pairs | diagnostic_pairs
    ):
        raise TeacherDistillationError("teacher index pair partition differs")
    manifest: dict[str, object] = {
        "contract_id": TEACHER_INDEX_CONTRACT_ID,
        "schema_version": 1,
        "run_seed": RUN_SEED,
        "source": {
            "self_play_manifest_sha256": EXPECTED_G1_SELF_PLAY_SHA256,
            "bundle_sha256": EXPECTED_G0_BUNDLE_SHA256,
            "sidecar_manifest_sha256": sidecars["manifest_sha256"],
            "split_manifest_sha256": sidecars["split_manifest_sha256"],
            "teacher_policy_hash": TEACHER_POLICY_HASH,
        },
        "partition": {
            "collection_pairs": len(update_pairs | diagnostic_pairs),
            "update_pairs": len(update_pairs),
            "diagnostic_pairs": len(diagnostic_pairs),
            "games": len(game_descriptors),
            "update_games": len(update_games),
            "diagnostic_games": len(diagnostic_games),
            "rows": row_count,
            "update_rows": sum(game["decisions"] for game in update_games),
            "diagnostic_rows": sum(game["decisions"] for game in diagnostic_games),
            "terminal_payload_in_index": False,
            "search_visit_payload_in_index": False,
        },
        "format": {
            "id": "one-step-dagger-memmap-v1",
            "information_state_size": INFORMATION_STATE_SIZE,
            "action_count": ACTION_COUNT,
            "legal_action_entries": legal_count,
            "files": files,
        },
        "games": game_descriptors,
    }
    manifest["manifest_sha256"] = semantic_sha256(manifest)
    _write_private_json(building / "manifest.json", manifest)
    output.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
    os.rename(building, output)
    return manifest


@dataclass(frozen=True)
class TeacherBatch:
    information_state: object
    legal_mask: object
    teacher_action: object


class MappedTeacherCorpus:
    def __init__(self, root: Path, *, verify_hashes: bool = False) -> None:
        import numpy as np

        self.root = Path(root).resolve()
        self.manifest = _load_private_json(self.root / "manifest.json")
        claimed = self.manifest.pop("manifest_sha256", None)
        if claimed != semantic_sha256(self.manifest):
            raise TeacherDistillationError("teacher index manifest SHA256 differs")
        self.manifest["manifest_sha256"] = claimed
        if self.manifest.get("contract_id") != TEACHER_INDEX_CONTRACT_ID:
            raise TeacherDistillationError("teacher index contract differs")
        files = self.manifest["format"]["files"]
        for descriptor in files.values():
            path = self.root / descriptor["file"]
            _private_regular_file(path)
            if path.stat().st_size != descriptor["bytes"] or (
                verify_hashes and _sha256_file(path) != descriptor["sha256"]
            ):
                raise TeacherDistillationError("teacher index file differs")
        rows = int(self.manifest["partition"]["rows"])
        legal_entries = int(self.manifest["format"]["legal_action_entries"])
        self.information_state = np.memmap(
            self.root / files["information_state"]["file"],
            dtype="<i2",
            mode="r",
            shape=(rows, INFORMATION_STATE_SIZE),
        )
        self.teacher_action = np.memmap(
            self.root / files["teacher_action"]["file"],
            dtype="<i4",
            mode="r",
            shape=(rows,),
        )
        self.legal_offsets = np.memmap(
            self.root / files["legal_offsets"]["file"],
            dtype="<i8",
            mode="r",
            shape=(rows + 1,),
        )
        self.legal_actions = np.memmap(
            self.root / files["legal_actions"]["file"],
            dtype="<i4",
            mode="r",
            shape=(legal_entries,),
        )
        self._games = {game["game_id"]: game for game in self.manifest["games"]}

    def sampler(self, partition: str, *, stream: str) -> DemonstrationSampler:
        if partition not in ("update", "diagnostic"):
            raise TeacherDistillationError("teacher sampler partition is invalid")
        return DemonstrationSampler(
            (
                DemonstrationGame(
                    str(game["root_seed"]),
                    str(game["game_id"]),
                    int(game["decisions"]),
                )
                for game in self.manifest["games"]
                if game["partition"] == partition
            ),
            run_seed=RUN_SEED,
            stream=stream,
        )

    def diagnostic_references(self) -> tuple[DemonstrationReference, ...]:
        result = []
        for game in self.manifest["games"]:
            if game["partition"] != "diagnostic":
                continue
            result.extend(
                DemonstrationReference(
                    str(game["root_seed"]), str(game["game_id"]), offset
                )
                for offset in range(int(game["decisions"]))
            )
        return tuple(result)

    def batch(self, references: Sequence[DemonstrationReference]) -> TeacherBatch:
        import numpy as np

        rows = []
        for reference in references:
            game = self._games.get(reference.game_id)
            if (
                game is None
                or str(game["root_seed"]) != reference.group_id
                or reference.decision_offset < 0
                or reference.decision_offset >= game["decisions"]
            ):
                raise TeacherDistillationError(
                    "teacher sample reference is outside the index"
                )
            rows.append(int(game["row_start"]) + reference.decision_offset)
        indices = np.asarray(rows, dtype=np.int64)
        information = np.asarray(self.information_state[indices], dtype=np.float32)
        actions = np.asarray(self.teacher_action[indices], dtype=np.int64)
        legal_mask = np.zeros((len(rows), ACTION_COUNT), dtype=np.bool_)
        for batch_index, row in enumerate(rows):
            start = int(self.legal_offsets[row])
            end = int(self.legal_offsets[row + 1])
            legal_mask[batch_index, self.legal_actions[start:end]] = True
        if not np.all(legal_mask[np.arange(len(rows)), actions]):
            raise TeacherDistillationError("teacher batch action is illegal")
        return TeacherBatch(information, legal_mask, actions)


def demonstration_internal_samplers(
    corpus: MappedDemonstrationCorpus,
) -> tuple[DemonstrationSampler, DemonstrationSampler]:
    groups = sorted({str(game["group_id"]) for game in corpus.manifest["games"]})
    ranked = sorted(
        groups,
        key=lambda group_id: _rank("expert-only-internal-group-v1", group_id),
    )
    diagnostic = set(ranked[:INTERNAL_DIAGNOSTIC_GROUPS])
    update_games = []
    diagnostic_games = []
    for game in corpus.manifest["games"]:
        item = DemonstrationGame(
            str(game["group_id"]), str(game["game_id"]), int(game["decisions"])
        )
        (diagnostic_games if item.group_id in diagnostic else update_games).append(item)
    update_sampler = DemonstrationSampler(
        update_games,
        run_seed=RUN_SEED,
        stream="one-step-dagger-v1-expert-update",
    )
    diagnostic_sampler = DemonstrationSampler(
        diagnostic_games,
        run_seed=RUN_SEED,
        stream="expert-proximal-diagnostic-v1",
    )
    if (
        update_sampler.group_count != INTERNAL_UPDATE_GROUPS
        or diagnostic_sampler.group_count != INTERNAL_DIAGNOSTIC_GROUPS
    ):
        raise TeacherDistillationError("BGA internal split cardinality differs")
    return update_sampler, diagnostic_sampler


@dataclass(frozen=True)
class PolicyMetric:
    nll: float
    accuracy: float
    g0_legal_kl: float
    argmax_changed: float
    samples: int


def _metric_batches(
    *,
    model: DenseResMlp,
    reference_model: DenseResMlp,
    batches: Iterable[tuple[object, object, object]],
    device: torch.device,
) -> PolicyMetric:
    total_nll = 0.0
    total_correct = 0
    total_kl = 0.0
    total_changed = 0
    samples = 0
    model.eval()
    reference_model.eval()
    with torch.inference_mode():
        for information_array, legal_array, action_array in batches:
            information = torch.from_numpy(information_array).to(device)
            legal = torch.from_numpy(legal_array).to(device)
            actions = torch.from_numpy(action_array).to(device)
            logits, values = model(information, legal)
            reference_logits, reference_values = reference_model(information, legal)
            if not bool(torch.all(values == 0).item()) or not bool(
                torch.all(reference_values == 0).item()
            ):
                raise TeacherDistillationError("diagnostic value output is not zero")
            reference_log_probability = F.log_softmax(reference_logits, dim=1)
            candidate_log_probability = F.log_softmax(logits, dim=1)
            reference_probability = reference_log_probability.exp()
            count = int(actions.shape[0])
            total_nll += float(
                F.cross_entropy(logits, actions, reduction="sum").detach().cpu()
            )
            total_correct += int((logits.argmax(dim=1) == actions).sum().cpu())
            total_kl += float(
                (
                    reference_probability
                    * (reference_log_probability - candidate_log_probability)
                )
                .sum(dim=1)
                .sum()
                .detach()
                .cpu()
            )
            total_changed += int(
                (logits.argmax(dim=1) != reference_logits.argmax(dim=1)).sum().cpu()
            )
            samples += count
    if samples < 1:
        raise TeacherDistillationError("diagnostic probe is empty")
    values = (
        total_nll / samples,
        total_correct / samples,
        total_kl / samples,
        total_changed / samples,
    )
    if not all(math.isfinite(value) for value in values):
        raise TeacherDistillationError("diagnostic probe is non-finite")
    return PolicyMetric(*values, samples=samples)


def evaluate_diagnostics(
    *,
    model: DenseResMlp,
    reference_model: DenseResMlp,
    corpus: MappedDemonstrationCorpus,
    diagnostic_sampler: DemonstrationSampler,
    teacher: MappedTeacherCorpus,
    device: torch.device,
    chunk_size: int = 512,
) -> dict[str, PolicyMetric]:
    demonstration = corpus.batch(
        diagnostic_sampler.sample_batch(0, BGA_DIAGNOSTIC_SAMPLES)
    )
    bga = _metric_batches(
        model=model,
        reference_model=reference_model,
        batches=[
            (
                demonstration.information_state,
                demonstration.legal_mask,
                demonstration.expert_action,
            )
        ],
        device=device,
    )
    teacher_references = teacher.diagnostic_references()

    def teacher_batches():
        for start in range(0, len(teacher_references), chunk_size):
            batch = teacher.batch(teacher_references[start : start + chunk_size])
            yield batch.information_state, batch.legal_mask, batch.teacher_action

    teacher_metric = _metric_batches(
        model=model,
        reference_model=reference_model,
        batches=teacher_batches(),
        device=device,
    )
    return {"bga": bga, "teacher": teacher_metric}


@dataclass(frozen=True)
class TeacherTrainingMetric:
    total_loss: float
    expert_loss: float
    teacher_loss: float
    reference_kl: float
    gradient_norm: float


def teacher_distillation_step(
    *,
    model: DenseResMlp,
    reference_model: DenseResMlp,
    optimizer: torch.optim.AdamW,
    expert_information: Tensor,
    expert_legal: Tensor,
    expert_action: Tensor,
    teacher_information: Tensor,
    teacher_legal: Tensor,
    teacher_action: Tensor,
) -> TeacherTrainingMetric:
    if (
        expert_information.shape[0] != EXPERT_BATCH_SIZE
        or teacher_information.shape[0] != TEACHER_BATCH_SIZE
    ):
        raise TeacherDistillationError("teacher training batch composition differs")
    model.train()
    reference_model.eval()
    optimizer.zero_grad(set_to_none=True)
    information = torch.cat((expert_information, teacher_information), dim=0)
    legal = torch.cat((expert_legal, teacher_legal), dim=0)
    logits, values = model(information, legal)
    if not bool(torch.all(values == 0).item()):
        raise TeacherDistillationError("candidate value output is not frozen at zero")
    expert_loss = expert_policy_loss(
        logits[:EXPERT_BATCH_SIZE], expert_legal, expert_action
    )
    teacher_loss = expert_policy_loss(
        logits[EXPERT_BATCH_SIZE:], teacher_legal, teacher_action
    )
    with torch.no_grad():
        reference_logits, reference_values = reference_model(information, legal)
        if not bool(torch.all(reference_values == 0).item()):
            raise TeacherDistillationError("reference value output is not zero")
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
    total = 0.5 * expert_loss + 0.5 * teacher_loss + REFERENCE_KL_WEIGHT * reference_kl
    total.backward()
    if any(parameter.grad is not None for parameter in model.value.parameters()):
        raise TeacherDistillationError("teacher gradient reached the value head")
    gradient_norm = torch.nn.utils.clip_grad_norm_(
        policy_parameters(model), GRADIENT_CLIP
    )
    if not all(
        bool(torch.isfinite(value).item())
        for value in (
            total,
            expert_loss,
            teacher_loss,
            reference_kl,
            gradient_norm,
        )
    ):
        raise TeacherDistillationError("teacher training metric is non-finite")
    optimizer.step()
    return TeacherTrainingMetric(
        total_loss=float(total.detach().cpu()),
        expert_loss=float(expert_loss.detach().cpu()),
        teacher_loss=float(teacher_loss.detach().cpu()),
        reference_kl=float(reference_kl.detach().cpu()),
        gradient_norm=float(gradient_norm.detach().cpu()),
    )


def train_teacher_distillation(
    *,
    parent_model: DenseResMlp,
    corpus: MappedDemonstrationCorpus,
    teacher: MappedTeacherCorpus,
    device: torch.device,
) -> dict[str, object]:
    if device.type != "cuda" or not torch.cuda.is_available():
        raise TeacherDistillationError("formal teacher distillation requires CUDA")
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
    demonstration_sampler, diagnostic_sampler = demonstration_internal_samplers(corpus)
    teacher_sampler = teacher.sampler(
        "update", stream="one-step-dagger-v1-teacher-update"
    )
    value_before = semantic_state_sha256(model.value.state_dict())
    baseline = evaluate_diagnostics(
        model=reference_model,
        reference_model=reference_model,
        corpus=corpus,
        diagnostic_sampler=diagnostic_sampler,
        teacher=teacher,
        device=device,
    )
    metrics = []
    started = time.monotonic()
    for update in range(UPDATES):
        expert = corpus.batch(
            demonstration_sampler.sample_batch(
                update * EXPERT_BATCH_SIZE, EXPERT_BATCH_SIZE
            )
        )
        teacher_batch = teacher.batch(
            teacher_sampler.sample_batch(
                update * TEACHER_BATCH_SIZE, TEACHER_BATCH_SIZE
            )
        )
        metric = teacher_distillation_step(
            model=model,
            reference_model=reference_model,
            optimizer=optimizer,
            expert_information=torch.from_numpy(expert.information_state).to(device),
            expert_legal=torch.from_numpy(expert.legal_mask).to(device),
            expert_action=torch.from_numpy(expert.expert_action).to(device),
            teacher_information=torch.from_numpy(teacher_batch.information_state).to(
                device
            ),
            teacher_legal=torch.from_numpy(teacher_batch.legal_mask).to(device),
            teacher_action=torch.from_numpy(teacher_batch.teacher_action).to(device),
        )
        metrics.append({"update": update + 1, **asdict(metric)})
    candidate = evaluate_diagnostics(
        model=model,
        reference_model=reference_model,
        corpus=corpus,
        diagnostic_sampler=diagnostic_sampler,
        teacher=teacher,
        device=device,
    )
    elapsed = time.monotonic() - started
    value_after = semantic_state_sha256(model.value.state_dict())
    if value_before != value_after or value_after != EXPECTED_FROZEN_VALUE_STATE_SHA256:
        raise TeacherDistillationError("teacher training changed the value head")
    return {
        "model": model,
        "optimizer": optimizer,
        "model_state_sha256": semantic_state_sha256(model.state_dict()),
        "optimizer_state_sha256": semantic_state_sha256(optimizer.state_dict()),
        "value_state_before_sha256": value_before,
        "value_state_after_sha256": value_after,
        "baseline": {name: asdict(metric) for name, metric in baseline.items()},
        "candidate": {name: asdict(metric) for name, metric in candidate.items()},
        "metrics": metrics,
        "progress": {
            "updates": UPDATES,
            "expert_samples": UPDATES * EXPERT_BATCH_SIZE,
            "teacher_samples": UPDATES * TEACHER_BATCH_SIZE,
        },
        "runtime": {
            "elapsed_seconds": elapsed,
            "samples": UPDATES * BATCH_SIZE,
            "samples_per_second": UPDATES * BATCH_SIZE / elapsed,
            "snapshot": runtime_snapshot(),
        },
    }


def qualification_gates(training: dict[str, object]) -> dict[str, bool]:
    baseline = training["baseline"]
    candidate = training["candidate"]
    teacher_baseline = baseline["teacher"]
    teacher_candidate = candidate["teacher"]
    bga_baseline = baseline["bga"]
    bga_candidate = candidate["bga"]
    gates = {
        "teacher_nll": (teacher_candidate["nll"] <= teacher_baseline["nll"] - 0.02),
        "teacher_accuracy": (
            teacher_candidate["accuracy"] >= teacher_baseline["accuracy"] + 0.01
        ),
        "bga_nll": bga_candidate["nll"] <= bga_baseline["nll"] + 0.005,
        "bga_accuracy": (
            bga_candidate["accuracy"] >= bga_baseline["accuracy"] - 0.0025
        ),
        "teacher_kl": teacher_candidate["g0_legal_kl"] <= 0.02,
        "bga_kl": bga_candidate["g0_legal_kl"] <= 0.02,
        "teacher_argmax_changed": (0.01 <= teacher_candidate["argmax_changed"] <= 0.10),
        "value_frozen": (
            training["value_state_before_sha256"]
            == training["value_state_after_sha256"]
            == EXPECTED_FROZEN_VALUE_STATE_SHA256
        ),
    }
    return {**gates, "passed": all(gates.values())}


def create_training_mix(
    *,
    split_manifest_sha256: str,
    sidecar_manifest_sha256: str,
    teacher_index_manifest_sha256: str,
) -> dict[str, object]:
    digests = (
        split_manifest_sha256,
        sidecar_manifest_sha256,
        teacher_index_manifest_sha256,
    )
    if any(
        len(digest) != 64
        or any(character not in "0123456789abcdef" for character in digest)
        for digest in digests
    ):
        raise TeacherDistillationError("teacher training mix SHA256 is invalid")
    mix: dict[str, object] = {
        "contract_id": TEACHER_DISTILLATION_CONTRACT_ID,
        "schema_version": 1,
        "run_seed": RUN_SEED,
        "profile_id": PROFILE_ID,
        "inputs": {
            "warm_start_manifest_sha256": EXPECTED_WARM_START_MANIFEST_SHA256,
            "warm_start_checkpoint_sha256": EXPECTED_WARM_START_CHECKPOINT_SHA256,
            "g0_bundle_sha256": EXPECTED_G0_BUNDLE_SHA256,
            "demonstration_corpus_sha256": EXPECTED_CORPUS_SHA256,
            "g0_self_play_manifest_sha256": EXPECTED_G1_SELF_PLAY_SHA256,
            "teacher_policy": TEACHER_POLICY,
            "teacher_policy_hash": TEACHER_POLICY_HASH,
            "pair_split_manifest_sha256": split_manifest_sha256,
            "sidecar_manifest_sha256": sidecar_manifest_sha256,
            "teacher_index_manifest_sha256": teacher_index_manifest_sha256,
        },
        "configuration": {
            "optimizer": "AdamW",
            "learning_rate": LEARNING_RATE,
            "betas": list(ADAM_BETAS),
            "weight_decay": WEIGHT_DECAY,
            "gradient_clip": GRADIENT_CLIP,
            "updates": UPDATES,
            "batch_size": BATCH_SIZE,
            "expert_batch_size": EXPERT_BATCH_SIZE,
            "teacher_batch_size": TEACHER_BATCH_SIZE,
            "expert_weight": 0.5,
            "teacher_weight": 0.5,
            "reference_kl_weight": REFERENCE_KL_WEIGHT,
            "trainable": "all_policy_path_parameters",
            "value_head": "frozen_zero",
            "device": "cuda",
            "dtype": "float32",
        },
        "samplers": {
            "expert_update": "one-step-dagger-v1-expert-update",
            "bga_diagnostic": "expert-proximal-diagnostic-v1",
            "teacher_update": "one-step-dagger-v1-teacher-update",
            "teacher_diagnostic": "all_16_paired_roots",
        },
    }
    mix["manifest_sha256"] = semantic_sha256(mix)
    return mix
