from __future__ import annotations

import hashlib
import json
import os
import stat
from array import array
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, Mapping

from .demonstrations import (
    CORPUS_CONTRACT_ID,
    POLICY_FIELDS,
)
from .sampling import DemonstrationGame, DemonstrationSampler
from .split import semantic_sha256
from tools.ai import bga_canonical


CONTRACT_ID = "neural-search-human-outcome-value-index-v1"
SCHEMA_VERSION = 1
AUDIT_CONTRACT_ID = "migrated-replay-policy-audit-v1"
EVIDENCE_CONTRACT_ID = "migrated-replay-evidence-v1"
BGA_SPLIT_CONTRACT_ID = "one-step-preference-bga-split-v1"
PARTITIONS = ("update", "control", "audit")

EXPECTED_AUDIT_MANIFEST_SHA256 = (
    "8c500010af75e12a8abcfe28dd0cab75d8ea9dbd555dc971b61e9cd1197a6206"
)
EXPECTED_AUDIT_MANIFEST_FILE_SHA256 = (
    "33a86f7345d8e6d2c855eaa3c633ee4515b4a8b0f43f4c8bbd26ef32e289000a"
)
EXPECTED_EVIDENCE_MANIFEST_FILE_SHA256 = (
    "4e29be3f6c7db8f9bc7b4e8355ea3df84e55dea4daf7a823e27c52b43c5d209c"
)
EXPECTED_DEMONSTRATION_MANIFEST_SHA256 = (
    "d60bb46b0674ad125bb521558ed80093677e89bfc441e116fa32009306bdaed1"
)
EXPECTED_DEMONSTRATION_MANIFEST_FILE_SHA256 = (
    "7041bfca31f7a49de433916f679f6db3d3125c9ebe2d241f7c39c4a84ef66b53"
)
EXPECTED_BGA_SPLIT_MANIFEST_SHA256 = (
    "dcea2713d9be42063f7b19990a6fd9a9f0cd286ebb9f93c01c6d6e7c285c25dd"
)
EXPECTED_BGA_SPLIT_MANIFEST_FILE_SHA256 = (
    "1d26da4c5a2987296a4dd2e9d781c75b79f7d27a4c4e081173c2ed94d176dd31"
)
EXPECTED_COUNTS = {"groups": 457, "games": 1_375, "samples": 165_297}
EXPECTED_PARTITION_GROUPS = {"update": 329, "control": 64, "audit": 64}


class OutcomeValueError(RuntimeError):
    pass


def _sha256_bytes(payload: bytes) -> str:
    return hashlib.sha256(payload).hexdigest()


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
        raise OutcomeValueError(
            f"private outcome input is missing, symlinked, or exposed: {path}"
        )


def _load_private_json(path: Path, *, semantic_manifest: bool = True) -> dict:
    _private_regular_file(path)
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as error:
        raise OutcomeValueError(f"invalid JSON input: {path}") from error
    if not isinstance(value, dict):
        raise OutcomeValueError(f"JSON input is not an object: {path}")
    if semantic_manifest:
        claimed = value.get("manifest_sha256")
        identity = {
            key: item for key, item in value.items() if key != "manifest_sha256"
        }
        if claimed != semantic_sha256(identity):
            raise OutcomeValueError(f"manifest SHA256 does not match: {path}")
    return value


def _write_private_bytes(path: Path, payload: bytes) -> None:
    descriptor = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
    with os.fdopen(descriptor, "wb") as target:
        target.write(payload)
    path.chmod(0o600)


def _write_private_json(path: Path, value: object) -> None:
    descriptor = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
    with os.fdopen(descriptor, "w", encoding="utf-8") as target:
        target.write(json.dumps(value, ensure_ascii=False, indent=2, sort_keys=True))
        target.write("\n")
    path.chmod(0o600)


def _file_descriptor(name: str, payload: bytes, samples: int) -> dict[str, object]:
    return {
        "file": name,
        "dtype": "int8",
        "shape": [samples],
        "bytes": len(payload),
        "sha256": _sha256_bytes(payload),
    }


def outcome_target(actor: int, winner_seat: int) -> int:
    if actor not in (0, 1) or winner_seat not in (0, 1):
        raise OutcomeValueError("outcome actor and winner must be engine seats")
    return 1 if actor == winner_seat else -1


def _partition_map(split: Mapping[str, object]) -> dict[str, str]:
    by_group: dict[str, str] = {}
    for partition in PARTITIONS:
        groups = split.get(partition)
        if (
            not isinstance(groups, list)
            or len(groups) != len(set(groups))
            or any(not isinstance(group_id, str) or not group_id for group_id in groups)
        ):
            raise OutcomeValueError(f"outcome {partition} group list is invalid")
        for group_id in groups:
            if group_id in by_group:
                raise OutcomeValueError("outcome split groups overlap")
            by_group[group_id] = partition
    return by_group


def _verify_strict_sources(
    *,
    audit_path: Path,
    evidence_path: Path,
    demonstration_path: Path,
    bga_split_path: Path,
    audit: Mapping[str, object],
    demonstration: Mapping[str, object],
    bga_split: Mapping[str, object],
) -> None:
    expected_file_hashes = {
        audit_path: EXPECTED_AUDIT_MANIFEST_FILE_SHA256,
        evidence_path: EXPECTED_EVIDENCE_MANIFEST_FILE_SHA256,
        demonstration_path: EXPECTED_DEMONSTRATION_MANIFEST_FILE_SHA256,
        bga_split_path: EXPECTED_BGA_SPLIT_MANIFEST_FILE_SHA256,
    }
    for path, expected in expected_file_hashes.items():
        if _sha256_file(path) != expected:
            raise OutcomeValueError(f"frozen outcome source file changed: {path}")
    if audit.get("manifest_sha256") != EXPECTED_AUDIT_MANIFEST_SHA256:
        raise OutcomeValueError("frozen outcome audit identity changed")
    if (
        demonstration.get("manifest_sha256")
        != EXPECTED_DEMONSTRATION_MANIFEST_SHA256
    ):
        raise OutcomeValueError("frozen demonstration identity changed")
    if bga_split.get("manifest_sha256") != EXPECTED_BGA_SPLIT_MANIFEST_SHA256:
        raise OutcomeValueError("frozen BGA split identity changed")


def _normalize_counter(counter: Counter) -> dict[str, int]:
    return {str(key): int(value) for key, value in sorted(counter.items())}


def build_outcome_value_index(
    *,
    audit_manifest_path: Path,
    evidence_manifest_path: Path,
    demonstration_manifest_path: Path,
    bga_split_path: Path,
    capture_root: Path,
    output: Path,
    strict_frozen_counts: bool = True,
) -> dict[str, object]:
    audit_manifest_path = Path(audit_manifest_path).resolve()
    evidence_manifest_path = Path(evidence_manifest_path).resolve()
    demonstration_manifest_path = Path(demonstration_manifest_path).resolve()
    bga_split_path = Path(bga_split_path).resolve()
    capture_root = Path(capture_root).resolve()
    output = Path(output).resolve()
    if output.exists():
        raise OutcomeValueError(f"outcome value index output exists: {output}")

    audit = _load_private_json(audit_manifest_path)
    evidence = _load_private_json(evidence_manifest_path, semantic_manifest=False)
    demonstration = _load_private_json(demonstration_manifest_path)
    bga_split = _load_private_json(bga_split_path)
    if audit.get("contract_id") != AUDIT_CONTRACT_ID:
        raise OutcomeValueError("unexpected replay audit contract")
    if evidence.get("contract_id") != EVIDENCE_CONTRACT_ID:
        raise OutcomeValueError("unexpected replay evidence contract")
    if demonstration.get("contract_id") != CORPUS_CONTRACT_ID:
        raise OutcomeValueError("unexpected demonstration corpus contract")
    if bga_split.get("contract_id") != BGA_SPLIT_CONTRACT_ID:
        raise OutcomeValueError("unexpected BGA value split contract")
    if bga_split.get("source_corpus_sha256") != demonstration.get(
        "manifest_sha256"
    ):
        raise OutcomeValueError("BGA value split does not bind the demonstration corpus")
    if demonstration.get("source", {}).get("audit_manifest_sha256") != audit.get(
        "manifest_sha256"
    ):
        raise OutcomeValueError("demonstration corpus does not bind the replay audit")
    if not capture_root.is_dir() or capture_root.is_symlink():
        raise OutcomeValueError("capture root is missing or symlinked")
    if strict_frozen_counts and (
        Path(str(evidence.get("capture_root", ""))).parts[-2:]
        != ("training-games", "bga")
        or capture_root.parts[-2:] != ("training-games", "bga")
    ):
        raise OutcomeValueError("capture root identity differs from frozen evidence")
    if strict_frozen_counts:
        _verify_strict_sources(
            audit_path=audit_manifest_path,
            evidence_path=evidence_manifest_path,
            demonstration_path=demonstration_manifest_path,
            bga_split_path=bga_split_path,
            audit=audit,
            demonstration=demonstration,
            bga_split=bga_split,
        )

    audit_games = {
        str(game["game_id"]): game for game in audit.get("dataset", {}).get("games", [])
    }
    evidence_records = {
        str(record["game_id"]): record for record in evidence.get("records", [])
    }
    demonstration_games = demonstration.get("games")
    if not isinstance(demonstration_games, list) or not demonstration_games:
        raise OutcomeValueError("demonstration game index is empty")
    partition_by_group = _partition_map(bga_split)
    corpus_groups = {str(game["group_id"]) for game in demonstration_games}
    if set(partition_by_group) != corpus_groups:
        raise OutcomeValueError("BGA value split does not exactly cover corpus groups")
    if strict_frozen_counts and (
        demonstration.get("partition", {}).get("groups") != EXPECTED_COUNTS["groups"]
        or demonstration.get("partition", {}).get("games") != EXPECTED_COUNTS["games"]
        or demonstration.get("partition", {}).get("samples")
        != EXPECTED_COUNTS["samples"]
        or any(
            len(bga_split[partition]) != expected
            for partition, expected in EXPECTED_PARTITION_GROUPS.items()
        )
    ):
        raise OutcomeValueError("frozen outcome corpus counts changed")

    building = output.with_name(f"{output.name}.building-{os.getpid()}")
    if building.exists():
        raise OutcomeValueError(f"stale outcome build root exists: {building}")
    building.mkdir(parents=True, mode=0o700)
    building.chmod(0o700)

    targets = array("b")
    actors = array("b")
    ages = array("b")
    games: list[dict[str, object]] = []
    selected_capture_identity: list[dict[str, str]] = []
    counters = {
        partition: {
            "games": 0,
            "samples": 0,
            "winner_seats": Counter(),
            "initial_start_seats": Counter(),
            "initial_start_result": Counter(),
            "labels": Counter(),
            "actors": Counter(),
            "ages": Counter(),
            "age_labels": {age: Counter() for age in range(4)},
        }
        for partition in PARTITIONS
    }
    groups_by_partition = {partition: set() for partition in PARTITIONS}
    expected_row_start = 0

    for corpus_game in demonstration_games:
        game_id = str(corpus_game.get("game_id", ""))
        group_id = str(corpus_game.get("group_id", ""))
        decisions = int(corpus_game.get("decisions", -1))
        row_start = int(corpus_game.get("row_start", -1))
        if row_start != expected_row_start or decisions < 1:
            raise OutcomeValueError("demonstration row ranges are not contiguous")
        audit_game = audit_games.get(game_id)
        evidence_record = evidence_records.get(game_id)
        if (
            audit_game is None
            or evidence_record is None
            or str(audit_game.get("group_id")) != group_id
            or str(evidence_record.get("group_id")) != group_id
            or int(audit_game.get("samples", -1)) != decisions
        ):
            raise OutcomeValueError(f"outcome source mapping differs for game {game_id}")
        partition = partition_by_group[group_id]
        groups_by_partition[partition].add(group_id)

        relative_capture = Path(str(evidence_record.get("relative_path", "")))
        if (
            relative_capture.is_absolute()
            or relative_capture.name != str(evidence_record.get("relative_path", ""))
            or not relative_capture.stem.isdecimal()
        ):
            raise OutcomeValueError("frozen capture path is unsafe")
        capture_path = capture_root / relative_capture
        _private_regular_file(capture_path)
        capture_payload = capture_path.read_bytes()
        if (
            len(capture_payload) != int(evidence_record.get("size", -1))
            or _sha256_bytes(capture_payload) != evidence_record.get("file_sha256")
        ):
            raise OutcomeValueError(f"frozen capture changed for game {game_id}")
        try:
            capture = json.loads(capture_payload)
        except json.JSONDecodeError as error:
            raise OutcomeValueError(f"frozen capture is invalid for game {game_id}") from error
        result = capture.get("result", {})
        if (
            result.get("victory") != evidence_record.get("terminal")
            or result.get("victory") != audit_game.get("terminal")
        ):
            raise OutcomeValueError(f"terminal identity differs for game {game_id}")
        try:
            seats = bga_canonical.engine_seat_map(capture)
            winner_id = int(result["winner_id"])
            winner_seat = int(seats[winner_id])
            initial = capture["replay"]["initial_states"]["1"]
            initial_start_id = int(initial["startPlayerId"])
            initial_start_seat = int(seats[initial_start_id])
        except (KeyError, TypeError, ValueError, bga_canonical.Quarantine) as error:
            raise OutcomeValueError(
                f"winner seat mapping failed for game {game_id}: {error}"
            ) from error
        if set(seats) != {1, 2} or set(seats.values()) != {0, 1}:
            raise OutcomeValueError(f"engine seat mapping differs for game {game_id}")

        dataset_relative = Path(str(audit_game.get("dataset_file", "")))
        if (
            dataset_relative.is_absolute()
            or len(dataset_relative.parts) != 2
            or dataset_relative.parts[0] != "games"
            or dataset_relative.name != f"{game_id}.jsonl"
        ):
            raise OutcomeValueError("audit policy path is unsafe")
        policy_path = audit_manifest_path.parent / dataset_relative
        _private_regular_file(policy_path)
        policy_hash = hashlib.sha256()
        game_rows = 0
        previous_decision = -1
        with policy_path.open("rb") as source:
            for line in source:
                policy_hash.update(line)
                try:
                    row = json.loads(line)
                except json.JSONDecodeError as error:
                    raise OutcomeValueError(
                        f"policy outcome row is invalid for game {game_id}"
                    ) from error
                if set(row) != POLICY_FIELDS or row.get("game_id") != game_id:
                    raise OutcomeValueError(
                        f"policy outcome row contract differs for game {game_id}"
                    )
                decision_index = row.get("decision_index")
                actor = row.get("actor")
                age = row.get("age")
                if (
                    not isinstance(decision_index, int)
                    or isinstance(decision_index, bool)
                    or decision_index <= previous_decision
                    or actor not in (0, 1)
                    or not isinstance(age, int)
                    or isinstance(age, bool)
                    or age not in range(4)
                ):
                    raise OutcomeValueError(
                        f"policy outcome metadata differs for game {game_id}"
                    )
                previous_decision = decision_index
                target = outcome_target(actor, winner_seat)
                targets.append(target)
                actors.append(actor)
                ages.append(age)
                counters[partition]["labels"]["positive" if target == 1 else "negative"] += 1
                counters[partition]["actors"][actor] += 1
                counters[partition]["ages"][age] += 1
                counters[partition]["age_labels"][age][
                    "positive" if target == 1 else "negative"
                ] += 1
                game_rows += 1
        if (
            game_rows != decisions
            or policy_hash.hexdigest() != audit_game.get("dataset_sha256")
        ):
            raise OutcomeValueError(f"policy outcome rows changed for game {game_id}")

        counters[partition]["games"] += 1
        counters[partition]["samples"] += decisions
        counters[partition]["winner_seats"][winner_seat] += 1
        counters[partition]["initial_start_seats"][initial_start_seat] += 1
        counters[partition]["initial_start_result"][
            "win" if initial_start_id == winner_id else "loss"
        ] += 1
        games.append(
            {
                "game_id": game_id,
                "group_id": group_id,
                "row_start": row_start,
                "decisions": decisions,
                "partition": partition,
                "winner_seat": winner_seat,
                "initial_start_seat": initial_start_seat,
                "terminal": str(audit_game["terminal"]),
            }
        )
        selected_capture_identity.append(
            {
                "game_id": game_id,
                "file_sha256": str(evidence_record["file_sha256"]),
                "semantic_sha256": str(evidence_record["semantic_sha256"]),
            }
        )
        expected_row_start += decisions

    if len(targets) != expected_row_start:
        raise OutcomeValueError("outcome sidecar row count differs")
    if strict_frozen_counts and (
        len(games) != EXPECTED_COUNTS["games"]
        or len(targets) != EXPECTED_COUNTS["samples"]
        or len(corpus_groups) != EXPECTED_COUNTS["groups"]
    ):
        raise OutcomeValueError("frozen outcome sidecar counts changed")

    payloads = {
        "target_return": ("target_return.i8", targets.tobytes()),
        "actor": ("actor.i8", actors.tobytes()),
        "age": ("age.i8", ages.tobytes()),
    }
    files = {}
    for key, (name, payload) in payloads.items():
        _write_private_bytes(building / name, payload)
        files[key] = _file_descriptor(name, payload, len(targets))

    count_manifest = {}
    for partition in PARTITIONS:
        counter = counters[partition]
        count_manifest[partition] = {
            "groups": len(groups_by_partition[partition]),
            "games": counter["games"],
            "samples": counter["samples"],
            "winner_seats": _normalize_counter(counter["winner_seats"]),
            "initial_start_seats": _normalize_counter(
                counter["initial_start_seats"]
            ),
            "initial_start_result": _normalize_counter(
                counter["initial_start_result"]
            ),
            "labels": _normalize_counter(counter["labels"]),
            "actors": _normalize_counter(counter["actors"]),
            "ages": _normalize_counter(counter["ages"]),
            "age_labels": {
                str(age): _normalize_counter(counter["age_labels"][age])
                for age in range(4)
            },
        }

    manifest: dict[str, object] = {
        "contract_id": CONTRACT_ID,
        "schema_version": SCHEMA_VERSION,
        "target_definition": {
            "perspective": "current_engine_actor",
            "win": 1,
            "loss": -1,
            "draws_present": False,
            "policy_payload_modified": False,
        },
        "source": {
            "audit_manifest_sha256": audit["manifest_sha256"],
            "audit_manifest_file_sha256": _sha256_file(audit_manifest_path),
            "evidence_manifest_file_sha256": _sha256_file(evidence_manifest_path),
            "demonstration_manifest_sha256": demonstration["manifest_sha256"],
            "demonstration_manifest_file_sha256": _sha256_file(
                demonstration_manifest_path
            ),
            "bga_split_manifest_sha256": bga_split["manifest_sha256"],
            "bga_split_manifest_file_sha256": _sha256_file(bga_split_path),
            "selected_capture_identity_sha256": semantic_sha256(
                selected_capture_identity
            ),
        },
        "format": {
            "id": "demonstration-aligned-outcome-sidecar-v1",
            "files": files,
        },
        "counts": count_manifest,
        "games": games,
    }
    manifest["manifest_sha256"] = semantic_sha256(manifest)
    _write_private_json(building / "manifest.json", manifest)
    output.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
    output.parent.chmod(0o700)
    os.rename(building, output)
    return manifest


@dataclass(frozen=True)
class OutcomeValueBatch:
    target_return: object
    actor: object
    age: object


class MappedOutcomeValueIndex:
    def __init__(
        self,
        root: Path,
        *,
        expected_demonstration_manifest_sha256: str,
        verify_hashes: bool = False,
    ) -> None:
        import numpy as np

        self.root = Path(root).resolve()
        self.manifest = _load_private_json(self.root / "manifest.json")
        if self.manifest.get("contract_id") != CONTRACT_ID:
            raise OutcomeValueError("unexpected mapped outcome value contract")
        if self.manifest.get("source", {}).get(
            "demonstration_manifest_sha256"
        ) != expected_demonstration_manifest_sha256:
            raise OutcomeValueError("mapped outcome value corpus identity differs")
        files = self.manifest.get("format", {}).get("files", {})
        samples = sum(
            int(self.manifest["counts"][partition]["samples"])
            for partition in PARTITIONS
        )
        self._arrays = {}
        for key in ("target_return", "actor", "age"):
            descriptor = files.get(key, {})
            path = self.root / str(descriptor.get("file", ""))
            _private_regular_file(path)
            if (
                descriptor.get("dtype") != "int8"
                or descriptor.get("shape") != [samples]
                or path.stat().st_size != descriptor.get("bytes")
                or (verify_hashes and _sha256_file(path) != descriptor.get("sha256"))
            ):
                raise OutcomeValueError(f"mapped outcome {key} file differs")
            self._arrays[key] = np.memmap(
                path, dtype=np.int8, mode="r", shape=(samples,)
            )
        self._games = {
            str(game["game_id"]): game for game in self.manifest.get("games", [])
        }

    def sampler(
        self, partition: str, *, stream: str = "human-outcome-value"
    ) -> DemonstrationSampler:
        if partition not in PARTITIONS:
            raise OutcomeValueError("mapped outcome partition is invalid")
        return DemonstrationSampler(
            (
                DemonstrationGame(
                    str(game["group_id"]),
                    str(game["game_id"]),
                    int(game["decisions"]),
                )
                for game in self.manifest["games"]
                if game["partition"] == partition
            ),
            stream=f"{stream}:{partition}",
        )

    def _rows(self, references: Iterable[object]):
        import numpy as np

        rows = []
        for reference in references:
            game = self._games.get(reference.game_id)
            if game is None or game["group_id"] != reference.group_id:
                raise OutcomeValueError("outcome value reference is outside the corpus")
            offset = reference.decision_offset
            if offset < 0 or offset >= int(game["decisions"]):
                raise OutcomeValueError("outcome value decision is out of range")
            rows.append(int(game["row_start"]) + offset)
        return np.asarray(rows, dtype=np.int64)

    def batch(self, references: Iterable[object]) -> OutcomeValueBatch:
        indices = self._rows(references)
        return self.batch_rows(indices)

    def batch_rows(self, rows) -> OutcomeValueBatch:
        import numpy as np

        indices = np.asarray(rows, dtype=np.int64)
        samples = len(self._arrays["target_return"])
        if (
            indices.ndim != 1
            or not len(indices)
            or np.any(indices < 0)
            or np.any(indices >= samples)
        ):
            raise OutcomeValueError("mapped outcome row slice is invalid")
        target = np.asarray(self._arrays["target_return"][indices], dtype=np.float32)
        actor = np.asarray(self._arrays["actor"][indices], dtype=np.int64)
        age = np.asarray(self._arrays["age"][indices], dtype=np.int64)
        if (
            not np.all(np.isin(target, (-1.0, 1.0)))
            or not np.all(np.isin(actor, (0, 1)))
            or not np.all(np.isin(age, (0, 1, 2, 3)))
        ):
            raise OutcomeValueError("mapped outcome value payload is invalid")
        return OutcomeValueBatch(target, actor, age)
