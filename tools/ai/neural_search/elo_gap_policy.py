from __future__ import annotations

import csv
import hashlib
import json
import math
import os
import stat
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from typing import Mapping, Sequence

import numpy as np
import torch
from torch.nn import functional as F

from tools.ai import bga_canonical

from .demonstrations import MappedDemonstrationCorpus
from .human_outcome_contextual_policy import (
    _evaluation_view,
    demonstration_batch_rows,
    sha256_array,
)
from .outcome_values import MappedOutcomeValueIndex
from .split import semantic_sha256
from .trajectory_td_policy import TrajectoryPartition, build_trajectory_partition


CONTRACT_ID = "rapid-v31-elo-gap-policy-v1"
INDEX_CONTRACT_ID = "neural-search-elo-gap-index-v1"
DEVELOPMENT_REPORT_CONTRACT_ID = "rapid-v31-elo-gap-policy-development-report-v1"
SCHEMA_VERSION = 1
ELO_SCALE = 400.0
ADVANTAGE_CLIP = 2.0
PARTITIONS = ("update", "control", "audit")
PARTITION_COUNTS = {
    "update": {"groups": 329, "games": 984, "samples": 118_347},
    "control": {"groups": 64, "games": 226, "samples": 27_686},
    "audit": {"groups": 64, "games": 165, "samples": 19_264},
}
EXPECTED_EVIDENCE_FILE_SHA256 = (
    "4e29be3f6c7db8f9bc7b4e8355ea3df84e55dea4daf7a823e27c52b43c5d209c"
)
EXPECTED_GAMES_CSV_FILE_SHA256 = (
    "5747c8527c0a6e486208df634bacd37c621ef3e091883addeb092cb716b53cac"
)
EXPECTED_OUTCOME_SHA256 = (
    "f44e7e5bff48ed22e05c63fdd5655838aff946ad61ae350693e7dc70c8f736cd"
)
EXPECTED_SELECTED_CAPTURE_IDENTITY_SHA256 = (
    "483b6bdc702780e8214840aa11b865988291560df0fe979e9c0bfd15379d9ab1"
)
EXPECTED_GAMES = 1_375
EXPECTED_SAMPLES = 165_297
SIDECAR_VALIDATION_WORKERS = 4
EXPECTED_DIAGNOSTICS = {
    "update": {
        "games": 984,
        "mean_absolute_gap": 76.9879674796748,
        "median_absolute_gap": 63.60000000000002,
        "p95_absolute_gap": 188.31599999999992,
    },
    "control": {
        "games": 226,
        "mean_absolute_gap": 75.11048672566372,
        "median_absolute_gap": 61.81000000000006,
        "p95_absolute_gap": 178.96249999999992,
    },
    "audit": {
        "games": 165,
        "mean_absolute_gap": 63.76739393939393,
        "median_absolute_gap": 53.05000000000018,
        "p95_absolute_gap": 149.53599999999992,
    },
}


class EloGapPolicyError(RuntimeError):
    pass


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as source:
        while chunk := source.read(1024 * 1024):
            digest.update(chunk)
    return digest.hexdigest()


def _canonical_sha256(value: object) -> str:
    payload = json.dumps(
        value, ensure_ascii=False, separators=(",", ":"), sort_keys=True
    ).encode()
    return hashlib.sha256(payload).hexdigest()


def _private_regular_file(path: Path) -> None:
    if (
        not Path(path).is_file()
        or Path(path).is_symlink()
        or stat.S_IMODE(Path(path).stat().st_mode) != 0o600
    ):
        raise EloGapPolicyError(f"private Elo input differs: {path}")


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


def _load_evidence(path: Path, *, strict: bool) -> dict[str, object]:
    _private_regular_file(path)
    if strict and _sha256_file(path) != EXPECTED_EVIDENCE_FILE_SHA256:
        raise EloGapPolicyError("Elo evidence file identity differs")
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as error:
        raise EloGapPolicyError("Elo evidence JSON is invalid") from error
    records = value.get("records")
    if (
        value.get("contract_id") != "migrated-replay-evidence-v1"
        or not isinstance(records, list)
        or not records
    ):
        raise EloGapPolicyError("Elo evidence contract differs")
    return value


def _load_rating_rows(path: Path, *, strict: bool) -> dict[str, dict[int, float]]:
    _private_regular_file(path)
    if strict and _sha256_file(path) != EXPECTED_GAMES_CSV_FILE_SHA256:
        raise EloGapPolicyError("Elo games CSV identity differs")
    result: dict[str, dict[int, float]] = {}
    with path.open(newline="", encoding="utf-8") as source:
        reader = csv.DictReader(source)
        required = {
            "table_id",
            "player_1_id",
            "player_1_elo_before",
            "player_2_id",
            "player_2_elo_before",
        }
        if reader.fieldnames is None or not required.issubset(reader.fieldnames):
            raise EloGapPolicyError("Elo games CSV schema differs")
        for row in reader:
            try:
                table_id = str(int(row["table_id"]))
                ratings = {
                    int(row["player_1_id"]): float(row["player_1_elo_before"]),
                    int(row["player_2_id"]): float(row["player_2_elo_before"]),
                }
            except (TypeError, ValueError) as error:
                raise EloGapPolicyError("Elo games CSV row is invalid") from error
            if (
                table_id in result
                or not all(math.isfinite(value) for value in ratings.values())
            ):
                raise EloGapPolicyError("Elo games CSV identity is ambiguous")
            result[table_id] = ratings
    return result


def _descriptor_identity(game: Mapping[str, object]) -> dict[str, object]:
    return {
        "game_id": str(game["game_id"]),
        "group_id": str(game["group_id"]),
        "partition": str(game["partition"]),
        "row_start": int(game["row_start"]),
        "decisions": int(game["decisions"]),
    }


def _validate_capture_gap(
    request: tuple[
        Path,
        Mapping[str, object],
        Mapping[str, object],
        Mapping[int, float],
    ],
) -> tuple[float, dict[str, str]]:
    capture_path, descriptor, record, game_ratings = request
    _private_regular_file(capture_path)
    payload = capture_path.read_bytes()
    if (
        len(payload) != int(record.get("size", -1))
        or hashlib.sha256(payload).hexdigest() != record.get("file_sha256")
    ):
        raise EloGapPolicyError("Elo frozen capture file differs")
    try:
        capture = json.loads(payload)
    except json.JSONDecodeError as error:
        raise EloGapPolicyError("Elo capture JSON is invalid") from error
    if _canonical_sha256(capture) != record.get("semantic_sha256"):
        raise EloGapPolicyError("Elo capture semantic identity differs")
    try:
        source_to_local = {
            int(player["source_id"]): int(player["local_id"])
            for player in capture["players"]
        }
        local_to_seat = bga_canonical.engine_seat_map(capture)
    except (KeyError, TypeError, ValueError, bga_canonical.Quarantine) as error:
        raise EloGapPolicyError("Elo player seat mapping failed") from error
    if (
        len(source_to_local) != 2
        or set(game_ratings) != set(source_to_local)
        or set(local_to_seat) != set(source_to_local.values())
        or set(local_to_seat.values()) != {0, 1}
    ):
        raise EloGapPolicyError("Elo player identity mapping differs")
    seat_rating = {
        local_to_seat[source_to_local[source]]: rating
        for source, rating in game_ratings.items()
    }
    gap = float(seat_rating[0] - seat_rating[1])
    if not math.isfinite(gap) or gap == 0.0:
        raise EloGapPolicyError("Elo game gap is zero or non-finite")
    return gap, {
        "game_id": str(descriptor["game_id"]),
        "file_sha256": str(record["file_sha256"]),
        "semantic_sha256": str(record["semantic_sha256"]),
    }


def _partition_diagnostics(
    games: Sequence[Mapping[str, object]], gaps: np.ndarray
) -> dict[str, dict[str, float | int]]:
    result = {}
    for name in PARTITIONS:
        selected = np.asarray(
            [game.get("partition") == name for game in games], dtype=np.bool_
        )
        values = np.abs(gaps[selected])
        result[name] = {
            "games": len(values),
            "nonzero_games": int(np.sum(values > 0.0)),
            "mean_absolute_gap": float(np.mean(values)),
            "median_absolute_gap": float(np.median(values)),
            "p95_absolute_gap": float(np.quantile(values, 0.95)),
        }
    return result


def _validate_diagnostics(
    diagnostics: Mapping[str, Mapping[str, float | int]], *, strict: bool
) -> None:
    for name in PARTITIONS:
        value = diagnostics[name]
        if value["games"] != value["nonzero_games"]:
            raise EloGapPolicyError("Elo gap contains a zero game")
        if strict:
            expected = EXPECTED_DIAGNOSTICS[name]
            if value["games"] != expected["games"] or any(
                not math.isclose(
                    float(value[key]), float(expected[key]), rel_tol=0.0, abs_tol=1.0e-9
                )
                for key in (
                    "mean_absolute_gap",
                    "median_absolute_gap",
                    "p95_absolute_gap",
                )
            ):
                raise EloGapPolicyError("Elo gap diagnostic differs")


def build_elo_gap_index(
    *,
    outcome: MappedOutcomeValueIndex,
    evidence_path: Path,
    games_csv_path: Path,
    capture_root: Path,
    output: Path,
    strict: bool = True,
) -> dict[str, object]:
    evidence_path = Path(evidence_path).resolve()
    games_csv_path = Path(games_csv_path).resolve()
    capture_root = Path(capture_root).resolve()
    output = Path(output).resolve()
    if output.exists():
        raise EloGapPolicyError("Elo gap index output exists")
    if not capture_root.is_dir() or capture_root.is_symlink():
        raise EloGapPolicyError("Elo capture root differs")
    if strict and (
        outcome.manifest.get("manifest_sha256") != EXPECTED_OUTCOME_SHA256
        or outcome.manifest.get("source", {}).get("selected_capture_identity_sha256")
        != EXPECTED_SELECTED_CAPTURE_IDENTITY_SHA256
    ):
        raise EloGapPolicyError("Elo outcome identity differs")

    evidence = _load_evidence(evidence_path, strict=strict)
    evidence_records = {
        str(record.get("game_id")): record for record in evidence["records"]
    }
    if len(evidence_records) != len(evidence["records"]):
        raise EloGapPolicyError("Elo evidence game IDs overlap")
    ratings = _load_rating_rows(games_csv_path, strict=strict)
    games = outcome.manifest.get("games")
    if not isinstance(games, list) or not games:
        raise EloGapPolicyError("Elo outcome game list is empty")

    gaps = np.empty(len(games), dtype="<f8")
    requests = []
    descriptors = []
    expected_row_start = 0
    for game in games:
        descriptor = _descriptor_identity(game)
        if descriptor["row_start"] != expected_row_start or descriptor["decisions"] < 1:
            raise EloGapPolicyError("Elo game row spans differ")
        record = evidence_records.get(descriptor["game_id"])
        if record is None or str(record.get("group_id")) != descriptor["group_id"]:
            raise EloGapPolicyError("Elo evidence mapping differs")
        relative = Path(str(record.get("relative_path", "")))
        if (
            relative.is_absolute()
            or relative.name != str(record.get("relative_path", ""))
            or relative.suffix != ".json"
            or relative.stem != str(record.get("table_id", ""))
        ):
            raise EloGapPolicyError("Elo capture path is unsafe")
        capture_path = capture_root / relative
        table_id = str(int(record["table_id"]))
        game_ratings = ratings.get(table_id)
        if (
            game_ratings is None
            or len(game_ratings) != 2
            or not all(value > 0.0 for value in game_ratings.values())
        ):
            raise EloGapPolicyError("Elo source rating row is missing")
        requests.append((capture_path, descriptor, record, game_ratings))
        descriptors.append(descriptor)
        expected_row_start += descriptor["decisions"]

    selected_capture_identity = []
    with ThreadPoolExecutor(max_workers=SIDECAR_VALIDATION_WORKERS) as executor:
        for index, (gap, identity) in enumerate(
            executor.map(_validate_capture_gap, requests)
        ):
            gaps[index] = gap
            selected_capture_identity.append(identity)

    if strict and (
        len(games) != EXPECTED_GAMES
        or expected_row_start != EXPECTED_SAMPLES
        or semantic_sha256(selected_capture_identity)
        != EXPECTED_SELECTED_CAPTURE_IDENTITY_SHA256
    ):
        raise EloGapPolicyError("Elo frozen corpus counts or capture identity differ")
    diagnostics = _partition_diagnostics(games, gaps)
    _validate_diagnostics(diagnostics, strict=strict)
    payload = gaps.tobytes()
    manifest: dict[str, object] = {
        "contract_id": INDEX_CONTRACT_ID,
        "schema_version": SCHEMA_VERSION,
        "source": {
            "outcome_sha256": str(outcome.manifest.get("manifest_sha256")),
            "evidence_file_sha256": _sha256_file(evidence_path),
            "games_csv_file_sha256": _sha256_file(games_csv_path),
            "selected_capture_identity_sha256": semantic_sha256(
                selected_capture_identity
            ),
        },
        "counts": {"games": len(games), "samples": expected_row_start},
        "execution": {"capture_validation_workers": SIDECAR_VALIDATION_WORKERS},
        "privacy": {
            "absolute_elo_stored": False,
            "source_player_id_stored": False,
            "table_id_stored": False,
            "anonymous_game_group_id_stored": True,
        },
        "format": {
            "elo_gap_seat0": {
                "file": "elo_gap_seat0.f64",
                "dtype": "float64-le",
                "shape": [len(games)],
                "bytes": len(payload),
                "sha256": hashlib.sha256(payload).hexdigest(),
            }
        },
        "games": descriptors,
        "diagnostics": diagnostics,
    }
    manifest["manifest_sha256"] = semantic_sha256(manifest)
    building = output.with_name(f"{output.name}.building-{os.getpid()}")
    if building.exists():
        raise EloGapPolicyError("stale Elo gap index build root exists")
    building.mkdir(parents=True, mode=0o700)
    building.chmod(0o700)
    _write_private_bytes(building / "elo_gap_seat0.f64", payload)
    _write_private_json(building / "manifest.json", manifest)
    output.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
    os.rename(building, output)
    return manifest


class MappedEloGapIndex:
    def __init__(
        self,
        root: Path,
        *,
        expected_outcome_sha256: str,
        verify_hashes: bool = False,
    ) -> None:
        root = Path(root).resolve()
        manifest_path = root / "manifest.json"
        _private_regular_file(manifest_path)
        try:
            self.manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        except json.JSONDecodeError as error:
            raise EloGapPolicyError("mapped Elo manifest is invalid") from error
        identity = {
            key: value for key, value in self.manifest.items()
            if key != "manifest_sha256"
        }
        descriptor = self.manifest.get("format", {}).get("elo_gap_seat0", {})
        path = root / str(descriptor.get("file", ""))
        _private_regular_file(path)
        games = self.manifest.get("games")
        if (
            self.manifest.get("contract_id") != INDEX_CONTRACT_ID
            or self.manifest.get("manifest_sha256") != semantic_sha256(identity)
            or self.manifest.get("source", {}).get("outcome_sha256")
            != expected_outcome_sha256
            or not isinstance(games, list)
            or descriptor.get("dtype") != "float64-le"
            or descriptor.get("shape") != [len(games)]
            or path.stat().st_size != descriptor.get("bytes")
            or verify_hashes and _sha256_file(path) != descriptor.get("sha256")
        ):
            raise EloGapPolicyError("mapped Elo gap index differs")
        self.root = root
        self.gaps = np.memmap(path, dtype="<f8", mode="r", shape=(len(games),))
        self._game_index = {
            str(game["game_id"]): index for index, game in enumerate(games)
        }
        if len(self._game_index) != len(games) or not np.all(np.isfinite(self.gaps)):
            raise EloGapPolicyError("mapped Elo gap payload differs")

    def gap(self, game_id: str) -> float:
        index = self._game_index.get(game_id)
        if index is None:
            raise EloGapPolicyError("Elo game is outside the mapped index")
        return float(self.gaps[index])


@dataclass(frozen=True)
class EloSkillPartition:
    trajectory: TrajectoryPartition
    raw_skill: np.ndarray
    skill: np.ndarray
    identity_sha256: str


def _raw_skill(
    trajectory: TrajectoryPartition, elo: MappedEloGapIndex
) -> np.ndarray:
    raw = np.empty(len(trajectory.rows), dtype=np.float64)
    actor = np.asarray(trajectory.labels.actor, dtype=np.int64)
    for game in trajectory.games_index:
        selected = slice(game.position_start, game.position_stop)
        gap = elo.gap(game.game_id) / ELO_SCALE
        raw[selected] = np.where(actor[selected] == 0, gap, -gap)
    if not np.all(np.isfinite(raw)) or np.any(raw == 0.0):
        raise EloGapPolicyError("Elo raw skill advantage differs")
    return raw


def build_skill_partitions(
    outcome: MappedOutcomeValueIndex, elo: MappedEloGapIndex
) -> tuple[dict[str, EloSkillPartition], float]:
    trajectories = {
        name: build_trajectory_partition(outcome, name) for name in PARTITIONS
    }
    raw = {name: _raw_skill(trajectory, elo) for name, trajectory in trajectories.items()}
    update = trajectories["update"]
    rms = float(math.sqrt(np.dot(update.weights, np.square(raw["update"]))))
    if not math.isfinite(rms) or rms <= 0.0:
        raise EloGapPolicyError("Elo update RMS is invalid")
    result = {}
    for name in PARTITIONS:
        skill = np.clip(raw[name] / rms, -ADVANTAGE_CLIP, ADVANTAGE_CLIP).astype(
            "<f4", copy=False
        )
        identity = {
            "partition": name,
            "trajectory_identity_sha256": trajectories[name].identity_sha256,
            "elo_index_sha256": elo.manifest["manifest_sha256"],
            "raw_sha256": sha256_array(raw[name].astype("<f8", copy=False)),
            "skill_sha256": sha256_array(skill),
            "update_rms": rms,
        }
        result[name] = EloSkillPartition(
            trajectory=trajectories[name],
            raw_skill=raw[name],
            skill=skill,
            identity_sha256=semantic_sha256(identity),
        )
    return result, rms


def evaluate_elo_partition(
    *,
    model,
    parent,
    corpus: MappedDemonstrationCorpus,
    partition: EloSkillPartition,
    device: torch.device,
    batch_size: int = 512,
) -> dict[str, object]:
    if batch_size <= 0:
        raise EloGapPolicyError("Elo evaluation batch is invalid")
    trajectory = partition.trajectory
    count = len(trajectory.rows)
    log_probability_delta = np.empty(count, dtype=np.float64)
    kl = np.empty(count, dtype=np.float64)
    parent_correct = np.empty(count, dtype=np.float64)
    candidate_correct = np.empty(count, dtype=np.float64)
    changed = np.empty(count, dtype=np.float64)
    prediction_hash = hashlib.sha256()
    model.eval()
    parent.eval()
    with torch.inference_mode():
        for start in range(0, count, batch_size):
            stop = min(count, start + batch_size)
            batch = demonstration_batch_rows(corpus, trajectory.rows[start:stop])
            information = torch.from_numpy(batch.information_state).to(device)
            legal = torch.from_numpy(batch.legal_mask).to(device)
            action = torch.from_numpy(batch.expert_action).to(device)
            candidate_logits, candidate_value = model(information, legal)
            parent_logits, parent_value = parent(information, legal)
            if not all(
                bool(torch.all(value == 0).item())
                for value in (candidate_value, parent_value)
            ):
                raise EloGapPolicyError("Elo evaluation value is not frozen")
            candidate_log = F.log_softmax(candidate_logits, dim=1)
            parent_log = F.log_softmax(parent_logits, dim=1)
            candidate_chosen = candidate_log.gather(1, action[:, None]).squeeze(1)
            parent_chosen = parent_log.gather(1, action[:, None]).squeeze(1)
            batch_delta = (candidate_chosen - parent_chosen).cpu().numpy()
            batch_kl = (
                parent_log.exp() * (parent_log - candidate_log)
            ).sum(dim=1).cpu().numpy()
            parent_top = torch.argmax(parent_logits, dim=1)
            candidate_top = torch.argmax(candidate_logits, dim=1)
            log_probability_delta[start:stop] = batch_delta
            kl[start:stop] = batch_kl
            parent_correct[start:stop] = (parent_top == action).cpu().numpy()
            candidate_correct[start:stop] = (candidate_top == action).cpu().numpy()
            changed[start:stop] = (parent_top != candidate_top).cpu().numpy()
            prediction_hash.update(
                np.stack(
                    (parent_top.cpu().numpy(), candidate_top.cpu().numpy()), axis=1
                ).astype("<i8", copy=False).tobytes()
            )
    if (
        not all(
            np.all(np.isfinite(value))
            for value in (
                log_probability_delta,
                kl,
                parent_correct,
                candidate_correct,
                changed,
            )
        )
        or np.any(kl < -1.0e-6)
    ):
        raise EloGapPolicyError("Elo evaluation arrays are invalid")
    kl = np.maximum(kl, 0.0)
    actor = np.asarray(trajectory.labels.actor, dtype=np.int64)
    age = np.asarray(trajectory.labels.age, dtype=np.int64)

    def views(residual: np.ndarray) -> dict[str, object]:
        arguments = {
            "log_probability_delta": log_probability_delta,
            "kl": kl,
            "parent_correct": parent_correct,
            "candidate_correct": candidate_correct,
            "changed": changed,
            "residual": residual,
            "actor": actor,
            "age": age,
        }
        return {
            "macro": _evaluation_view(weights=trajectory.weights, **arguments),
            "micro": _evaluation_view(
                weights=np.ones(count, dtype=np.float64), **arguments
            ),
        }

    return {
        "partition": trajectory.name,
        "rows": count,
        "skill": views(partition.skill.astype(np.float64)),
        "outcome": views(trajectory.residual),
        "log_probability_delta_sha256": sha256_array(
            log_probability_delta.astype("<f8", copy=False)
        ),
        "kl_sha256": sha256_array(kl.astype("<f8", copy=False)),
        "prediction_sha256": prediction_hash.hexdigest(),
    }


def elo_development_gates(
    control: Mapping[str, object],
    audit: Mapping[str, object],
    *,
    value_frozen: bool,
    parent_unchanged: bool,
    sidecar_valid: bool,
) -> dict[str, bool]:
    partitions = (control, audit)
    macro_gain = [
        float(item["skill"]["macro"]["outcome_gain"]) for item in partitions
    ]
    outcome_gain = [
        float(item["outcome"]["macro"]["outcome_gain"]) for item in partitions
    ]
    gates = {
        "partition_macro_skill_positive": all(value > 0.0 for value in macro_gain),
        "combined_macro_skill_effect": sum(macro_gain) / 2.0 >= 0.0005,
        "partition_micro_skill_positive": all(
            float(item["skill"]["micro"]["outcome_gain"]) > 0.0
            for item in partitions
        ),
        "partition_actor_0_skill_positive": all(
            float(item["skill"]["macro"]["actor"]["0"]["outcome_gain"]) > 0.0
            for item in partitions
        ),
        "partition_actor_1_skill_positive": all(
            float(item["skill"]["macro"]["actor"]["1"]["outcome_gain"]) > 0.0
            for item in partitions
        ),
        "combined_age_2_skill_positive": sum(
            float(item["skill"]["macro"]["age"]["2"]["outcome_gain"])
            for item in partitions
        ) / 2.0 > 0.0,
        "combined_age_3_skill_positive": sum(
            float(item["skill"]["macro"]["age"]["3"]["outcome_gain"])
            for item in partitions
        ) / 2.0 > 0.0,
        "partition_outcome_protection": all(value >= -0.0001 for value in outcome_gain),
        "combined_outcome_direction": sum(outcome_gain) / 2.0 >= 0.0,
        "nll_protection": all(
            float(item["skill"][view]["nll_delta"]) <= 0.003
            for item in partitions for view in ("macro", "micro")
        ),
        "accuracy_protection": all(
            float(item["skill"][view]["accuracy_delta"]) >= -0.0025
            for item in partitions for view in ("macro", "micro")
        ),
        "kl_protection": all(
            float(item["skill"][view]["kl"]) <= 0.005
            for item in partitions for view in ("macro", "micro")
        ),
        "argmax_changed": 0.01 <= (
            float(control["skill"]["micro"]["argmax_changed"]) * int(control["rows"])
            + float(audit["skill"]["micro"]["argmax_changed"]) * int(audit["rows"])
        ) / (int(control["rows"]) + int(audit["rows"])) <= 0.06,
        "value_frozen": bool(value_frozen),
        "parent_unchanged": bool(parent_unchanged),
        "sidecar_valid": bool(sidecar_valid),
    }
    gates["passed"] = all(gates.values())
    return gates


def select_elo_endpoint(
    endpoints: Sequence[Mapping[str, object]],
) -> Mapping[str, object] | None:
    eligible = [endpoint for endpoint in endpoints if endpoint["gates"]["passed"]]
    if not eligible:
        return None

    def ranking(endpoint: Mapping[str, object]) -> tuple[float, float, float, float, int]:
        control = endpoint["control"]
        audit = endpoint["audit"]
        skill = (
            float(control["skill"]["macro"]["outcome_gain"]),
            float(audit["skill"]["macro"]["outcome_gain"]),
        )
        outcome = (
            float(control["outcome"]["macro"]["outcome_gain"]),
            float(audit["outcome"]["macro"]["outcome_gain"]),
        )
        maximum_kl = max(
            float(item["skill"][view]["kl"])
            for item in (control, audit) for view in ("macro", "micro")
        )
        return (
            min(skill),
            sum(skill) / 2.0,
            sum(outcome) / 2.0,
            -maximum_kl,
            -int(endpoint["updates"]),
        )

    return max(eligible, key=ranking)


def reproducible_elo_view(scan: Mapping[str, object]) -> dict[str, object]:
    return {
        key: value for key, value in scan.items()
        if key not in {"repetition", "elapsed_seconds", "peak_cuda_bytes"}
    }
