from __future__ import annotations

import hashlib
import json
import os
import stat
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

from .bundle import ACTION_COUNT, INFORMATION_STATE_SIZE
from .sampling import DemonstrationGame, DemonstrationSampler
from .split import (
    RECOVERY_HELDOUT_GROUPS,
    RUN_SEED,
    SPLIT_CONTRACT_ID,
    TRAIN_GROUPS,
    SplitError,
    semantic_sha256,
)


CORPUS_CONTRACT_ID = "neural-search-demonstration-train-index-v1"
CORPUS_SCHEMA_VERSION = 1
AUDIT_CONTRACT_ID = "migrated-replay-policy-audit-v1"
POLICY_FIELDS = {
    "game_id",
    "decision_index",
    "information_state",
    "legal_action_ids",
    "expert_action_id",
    "actor",
    "phase",
    "age",
    "action_family",
}


class DemonstrationCorpusError(RuntimeError):
    pass


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as source:
        while chunk := source.read(1024 * 1024):
            digest.update(chunk)
    return digest.hexdigest()


def _private_regular_file(path: Path) -> None:
    if (
        not path.is_file()
        or path.is_symlink()
        or stat.S_IMODE(path.stat().st_mode) != 0o600
    ):
        raise DemonstrationCorpusError(
            f"private corpus input is missing, symlinked, or exposed: {path}"
        )


def _load_private_manifest(path: Path) -> dict[str, object]:
    _private_regular_file(path)
    try:
        manifest = json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as error:
        raise DemonstrationCorpusError(f"invalid JSON manifest: {path}") from error
    claimed = manifest.get("manifest_sha256")
    identity = {key: value for key, value in manifest.items() if key != "manifest_sha256"}
    if claimed != semantic_sha256(identity):
        raise DemonstrationCorpusError(f"manifest SHA256 does not match: {path}")
    return manifest


def _new_private_file(path: Path):
    descriptor = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
    return os.fdopen(descriptor, "wb")


def _write_private_json(path: Path, value: object) -> None:
    descriptor = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
    with os.fdopen(descriptor, "w", encoding="utf-8") as target:
        target.write(json.dumps(value, ensure_ascii=False, indent=2, sort_keys=True))
        target.write("\n")
    path.chmod(0o600)


def _file_descriptor(
    *, name: str, dtype: str, shape: list[int], byte_count: int, digest: str
) -> dict[str, object]:
    return {
        "file": name,
        "dtype": dtype,
        "shape": shape,
        "bytes": byte_count,
        "sha256": digest,
    }


def _write_training_arrays(
    *,
    audit_root: Path,
    game_descriptors: Iterable[dict[str, object]],
    output: Path,
) -> tuple[dict[str, dict[str, object]], list[dict[str, object]], int, int]:
    import numpy as np

    information_hash = hashlib.sha256()
    expert_hash = hashlib.sha256()
    legal_offset_hash = hashlib.sha256()
    legal_action_hash = hashlib.sha256()
    games = []
    row_count = 0
    legal_count = 0
    filenames = {
        "information_state": "information_state.i16",
        "expert_action": "expert_action.i32",
        "legal_offsets": "legal_offsets.i64",
        "legal_actions": "legal_actions.i32",
    }
    paths = {name: output / filename for name, filename in filenames.items()}
    with (
        _new_private_file(paths["information_state"]) as information_target,
        _new_private_file(paths["expert_action"]) as expert_target,
        _new_private_file(paths["legal_offsets"]) as legal_offset_target,
        _new_private_file(paths["legal_actions"]) as legal_action_target,
    ):
        initial_offset = np.asarray([0], dtype="<i8").tobytes()
        legal_offset_target.write(initial_offset)
        legal_offset_hash.update(initial_offset)
        for descriptor in game_descriptors:
            game_id = str(descriptor["game_id"])
            group_id = str(descriptor["group_id"])
            relative = Path(str(descriptor["dataset_file"]))
            if (
                relative.is_absolute()
                or len(relative.parts) != 2
                or relative.parts[0] != "games"
                or relative.name != f"{game_id}.jsonl"
            ):
                raise DemonstrationCorpusError("audit game dataset path is unsafe")
            source_path = audit_root / relative
            _private_regular_file(source_path)
            source_hash = hashlib.sha256()
            game_start = row_count
            previous_decision = -1
            with source_path.open("rb") as source:
                for line in source:
                    source_hash.update(line)
                    try:
                        row = json.loads(line)
                    except json.JSONDecodeError as error:
                        raise DemonstrationCorpusError(
                            f"invalid policy JSONL row in {game_id}"
                        ) from error
                    if set(row) != POLICY_FIELDS or row.get("game_id") != game_id:
                        raise DemonstrationCorpusError(
                            f"policy row contract changed in {game_id}"
                        )
                    decision_index = row.get("decision_index")
                    if (
                        not isinstance(decision_index, int)
                        or isinstance(decision_index, bool)
                        or decision_index <= previous_decision
                    ):
                        raise DemonstrationCorpusError(
                            f"policy decisions are not strictly ordered in {game_id}"
                        )
                    previous_decision = decision_index
                    state = row.get("information_state")
                    if not isinstance(state, list) or len(state) != INFORMATION_STATE_SIZE:
                        raise DemonstrationCorpusError(
                            f"information-state shape changed in {game_id}"
                        )
                    try:
                        state_array = np.asarray(state, dtype="<i2")
                    except (OverflowError, TypeError, ValueError) as error:
                        raise DemonstrationCorpusError(
                            f"information-state dtype changed in {game_id}"
                        ) from error
                    legal = row.get("legal_action_ids")
                    if (
                        not isinstance(legal, list)
                        or not legal
                        or legal != sorted(set(legal))
                        or any(
                            not isinstance(action, int)
                            or isinstance(action, bool)
                            or action < 0
                            or action >= ACTION_COUNT
                            for action in legal
                        )
                    ):
                        raise DemonstrationCorpusError(
                            f"legal-action mask changed in {game_id}"
                        )
                    expert = row.get("expert_action_id")
                    if expert not in legal:
                        raise DemonstrationCorpusError(
                            f"expert action is no longer legal in {game_id}"
                        )
                    state_bytes = state_array.tobytes()
                    expert_bytes = np.asarray([expert], dtype="<i4").tobytes()
                    legal_bytes = np.asarray(legal, dtype="<i4").tobytes()
                    legal_count += len(legal)
                    offset_bytes = np.asarray([legal_count], dtype="<i8").tobytes()
                    information_target.write(state_bytes)
                    expert_target.write(expert_bytes)
                    legal_action_target.write(legal_bytes)
                    legal_offset_target.write(offset_bytes)
                    information_hash.update(state_bytes)
                    expert_hash.update(expert_bytes)
                    legal_action_hash.update(legal_bytes)
                    legal_offset_hash.update(offset_bytes)
                    row_count += 1
            game_rows = row_count - game_start
            if (
                game_rows != descriptor["samples"]
                or source_hash.hexdigest() != descriptor["dataset_sha256"]
            ):
                raise DemonstrationCorpusError(
                    f"policy game no longer matches its audit descriptor: {game_id}"
                )
            games.append(
                {
                    "group_id": group_id,
                    "game_id": game_id,
                    "row_start": game_start,
                    "decisions": game_rows,
                }
            )
    information_bytes = row_count * INFORMATION_STATE_SIZE * 2
    expert_bytes = row_count * 4
    legal_offset_bytes = (row_count + 1) * 8
    legal_action_bytes = legal_count * 4
    files = {
        "information_state": _file_descriptor(
            name=filenames["information_state"],
            dtype="int16-le",
            shape=[row_count, INFORMATION_STATE_SIZE],
            byte_count=information_bytes,
            digest=information_hash.hexdigest(),
        ),
        "expert_action": _file_descriptor(
            name=filenames["expert_action"],
            dtype="int32-le",
            shape=[row_count],
            byte_count=expert_bytes,
            digest=expert_hash.hexdigest(),
        ),
        "legal_offsets": _file_descriptor(
            name=filenames["legal_offsets"],
            dtype="int64-le",
            shape=[row_count + 1],
            byte_count=legal_offset_bytes,
            digest=legal_offset_hash.hexdigest(),
        ),
        "legal_actions": _file_descriptor(
            name=filenames["legal_actions"],
            dtype="int32-le",
            shape=[legal_count],
            byte_count=legal_action_bytes,
            digest=legal_action_hash.hexdigest(),
        ),
    }
    for descriptor in files.values():
        path = output / str(descriptor["file"])
        path.chmod(0o600)
        if path.stat().st_size != descriptor["bytes"]:
            raise DemonstrationCorpusError("binary demonstration index size mismatch")
    return files, games, row_count, legal_count


def build_training_corpus(
    *,
    audit_manifest_path: Path,
    split_manifest_path: Path,
    output: Path,
    strict_frozen_counts: bool = True,
) -> dict[str, object]:
    audit_manifest_path = Path(audit_manifest_path).resolve()
    split_manifest_path = Path(split_manifest_path).resolve()
    output = Path(output).resolve()
    if output.exists():
        raise DemonstrationCorpusError(f"demonstration index output exists: {output}")
    audit = _load_private_manifest(audit_manifest_path)
    split = _load_private_manifest(split_manifest_path)
    if audit.get("contract_id") != AUDIT_CONTRACT_ID:
        raise DemonstrationCorpusError("unexpected replay policy audit contract")
    if split.get("contract_id") != SPLIT_CONTRACT_ID:
        raise DemonstrationCorpusError("unexpected demonstration split contract")
    if (
        split.get("run_seed") != RUN_SEED
        or split.get("source", {}).get("audit_manifest_sha256")
        != audit.get("manifest_sha256")
        or split.get("source", {}).get("dataset_sha256")
        != audit.get("dataset", {}).get("dataset_sha256")
    ):
        raise DemonstrationCorpusError("demonstration split and audit identities differ")
    if strict_frozen_counts and (
        split.get("train", {}).get("groups") != TRAIN_GROUPS
        or split.get("recovery_supervised_heldout", {}).get("groups")
        != RECOVERY_HELDOUT_GROUPS
    ):
        raise DemonstrationCorpusError("demonstration split is not frozen at 457/64")
    train_groups = set(split["train"]["group_ids"])
    heldout_groups = set(split["recovery_supervised_heldout"]["group_ids"])
    train_games = set(split["train"]["game_ids"])
    heldout_games = set(split["recovery_supervised_heldout"]["game_ids"])
    if train_groups & heldout_groups or train_games & heldout_games:
        raise DemonstrationCorpusError("demonstration split partitions overlap")
    descriptors = {
        str(game["game_id"]): game for game in audit["dataset"]["games"]
    }
    if set(descriptors) != train_games | heldout_games:
        raise DemonstrationCorpusError("demonstration split does not cover the audit games")
    selected = []
    for game_id in sorted(train_games):
        descriptor = descriptors[game_id]
        if descriptor["group_id"] not in train_groups:
            raise DemonstrationCorpusError("training game crossed its frozen group boundary")
        selected.append(descriptor)
    if any(descriptors[game_id]["group_id"] not in heldout_groups for game_id in heldout_games):
        raise DemonstrationCorpusError("held-out game crossed its frozen group boundary")

    building = output.with_name(f"{output.name}.building-{os.getpid()}")
    if building.exists():
        raise DemonstrationCorpusError(f"stale demonstration build root exists: {building}")
    building.mkdir(parents=True, mode=0o700)
    building.chmod(0o700)
    files, games, samples, legal_actions = _write_training_arrays(
        audit_root=audit_manifest_path.parent,
        game_descriptors=selected,
        output=building,
    )
    if samples != split["train"]["samples"] or len(games) != split["train"]["games"]:
        raise DemonstrationCorpusError("training index counts differ from the frozen split")
    manifest: dict[str, object] = {
        "contract_id": CORPUS_CONTRACT_ID,
        "schema_version": CORPUS_SCHEMA_VERSION,
        "run_seed": RUN_SEED,
        "source": {
            "audit_manifest_sha256": audit["manifest_sha256"],
            "dataset_sha256": audit["dataset"]["dataset_sha256"],
            "split_manifest_sha256": split["manifest_sha256"],
        },
        "partition": {
            "role": "expert_policy_training_anchor_only",
            "groups": len(train_groups),
            "games": len(games),
            "samples": samples,
            "heldout_groups": len(heldout_groups),
            "heldout_games": len(heldout_games),
            "heldout_sample_payloads_opened": False,
        },
        "format": {
            "id": "dense-policy-memmap-v1",
            "information_state_size": INFORMATION_STATE_SIZE,
            "action_count": ACTION_COUNT,
            "files": files,
            "legal_action_entries": legal_actions,
        },
        "games": games,
    }
    manifest["manifest_sha256"] = semantic_sha256(manifest)
    _write_private_json(building / "manifest.json", manifest)
    output.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
    output.parent.chmod(0o700)
    os.rename(building, output)
    return manifest


@dataclass(frozen=True)
class DemonstrationBatch:
    information_state: object
    legal_mask: object
    expert_action: object


class MappedDemonstrationCorpus:
    def __init__(self, root: Path, *, verify_hashes: bool = False) -> None:
        import numpy as np

        self.root = Path(root).resolve()
        self.manifest = _load_private_manifest(self.root / "manifest.json")
        if self.manifest.get("contract_id") != CORPUS_CONTRACT_ID:
            raise DemonstrationCorpusError("unexpected demonstration index contract")
        files = self.manifest["format"]["files"]
        for descriptor in files.values():
            path = self.root / descriptor["file"]
            _private_regular_file(path)
            if path.stat().st_size != descriptor["bytes"]:
                raise DemonstrationCorpusError("demonstration index file size changed")
            if verify_hashes and _sha256_file(path) != descriptor["sha256"]:
                raise DemonstrationCorpusError("demonstration index file SHA256 changed")
        sample_count = int(self.manifest["partition"]["samples"])
        legal_count = int(self.manifest["format"]["legal_action_entries"])
        self.information_state = np.memmap(
            self.root / files["information_state"]["file"],
            dtype="<i2",
            mode="r",
            shape=(sample_count, INFORMATION_STATE_SIZE),
        )
        self.expert_action = np.memmap(
            self.root / files["expert_action"]["file"],
            dtype="<i4",
            mode="r",
            shape=(sample_count,),
        )
        self.legal_offsets = np.memmap(
            self.root / files["legal_offsets"]["file"],
            dtype="<i8",
            mode="r",
            shape=(sample_count + 1,),
        )
        self.legal_actions = np.memmap(
            self.root / files["legal_actions"]["file"],
            dtype="<i4",
            mode="r",
            shape=(legal_count,),
        )
        self._games = {
            descriptor["game_id"]: descriptor for descriptor in self.manifest["games"]
        }

    def sampler(self, *, stream: str = "expert-policy-anchor") -> DemonstrationSampler:
        return DemonstrationSampler(
            (
                DemonstrationGame(
                    descriptor["group_id"],
                    descriptor["game_id"],
                    descriptor["decisions"],
                )
                for descriptor in self.manifest["games"]
            ),
            run_seed=int(self.manifest["run_seed"]),
            stream=stream,
        )

    def batch(self, references) -> DemonstrationBatch:
        import numpy as np

        rows = []
        for reference in references:
            descriptor = self._games.get(reference.game_id)
            if descriptor is None or descriptor["group_id"] != reference.group_id:
                raise DemonstrationCorpusError("sample reference is outside the train corpus")
            if reference.decision_offset < 0 or reference.decision_offset >= descriptor["decisions"]:
                raise DemonstrationCorpusError("sample reference decision is out of range")
            rows.append(descriptor["row_start"] + reference.decision_offset)
        indices = np.asarray(rows, dtype=np.int64)
        information = np.asarray(self.information_state[indices], dtype=np.float32)
        expert = np.asarray(self.expert_action[indices], dtype=np.int64)
        legal_mask = np.zeros((len(rows), ACTION_COUNT), dtype=np.bool_)
        for batch_index, row in enumerate(rows):
            start = int(self.legal_offsets[row])
            end = int(self.legal_offsets[row + 1])
            legal_mask[batch_index, self.legal_actions[start:end]] = True
        if not np.all(legal_mask[np.arange(len(rows)), expert]):
            raise DemonstrationCorpusError("mapped expert action is not legal")
        return DemonstrationBatch(information, legal_mask, expert)

    def information_rows(self, rows, *, width: int = INFORMATION_STATE_SIZE):
        import numpy as np

        indices = np.asarray(rows, dtype=np.int64)
        sample_count = int(self.manifest["partition"]["samples"])
        if (
            indices.ndim != 1
            or not len(indices)
            or np.any(indices < 0)
            or np.any(indices >= sample_count)
            or width < 1
            or width > INFORMATION_STATE_SIZE
        ):
            raise DemonstrationCorpusError("demonstration row slice is invalid")
        return np.asarray(self.information_state[indices, :width], dtype=np.float32)
