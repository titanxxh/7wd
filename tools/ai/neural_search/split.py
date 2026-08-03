from __future__ import annotations

import hashlib
import json
from collections import Counter, defaultdict
from dataclasses import dataclass
from typing import Iterable, Mapping, Sequence


SPLIT_CONTRACT_ID = "neural-search-demonstration-split-v1"
SPLIT_SCHEMA_VERSION = 1
RUN_SEED = 20260803
LEGACY_TRAIN = "legacy_train"
CONSUMED_LEGACY_HOLDOUT = "consumed_legacy_holdout"
PREVIOUSLY_UNSEEN = "previously_unseen"
EXPOSURES = (LEGACY_TRAIN, CONSUMED_LEGACY_HOLDOUT, PREVIOUSLY_UNSEEN)
EXPECTED_GROUP_COUNTS = {
    LEGACY_TRAIN: 138,
    CONSUMED_LEGACY_HOLDOUT: 18,
    PREVIOUSLY_UNSEEN: 365,
}
RECOVERY_HELDOUT_GROUPS = 64
TRAIN_GROUPS = 457
SIZE_BUCKETS = 4
ELO_BUCKETS = (1800.0, 1900.0, 2000.0, 2100.0)
MASK64 = (1 << 64) - 1


class SplitError(RuntimeError):
    pass


def canonical_json(value: object) -> str:
    return json.dumps(value, ensure_ascii=False, separators=(",", ":"), sort_keys=True)


def semantic_sha256(value: object) -> str:
    return hashlib.sha256(canonical_json(value).encode()).hexdigest()


def splitmix64(value: int) -> int:
    value = (value + 0x9E3779B97F4A7C15) & MASK64
    value = ((value ^ (value >> 30)) * 0xBF58476D1CE4E5B9) & MASK64
    value = ((value ^ (value >> 27)) * 0x94D049BB133111EB) & MASK64
    return (value ^ (value >> 31)) & MASK64


def _domain_value(domain: str) -> int:
    return int.from_bytes(hashlib.sha256(domain.encode()).digest()[:8], "big")


def _tie_break(group_id: str, run_seed: int) -> int:
    return splitmix64(run_seed ^ _domain_value(f"{SPLIT_CONTRACT_ID}:{group_id}"))


def _counter_tuple(values: Mapping[str, int]) -> tuple[tuple[str, int], ...]:
    result = []
    for name, count in sorted(values.items()):
        if not isinstance(name, str) or not name:
            raise SplitError("profile counter names must be non-empty strings")
        if not isinstance(count, int) or isinstance(count, bool) or count < 0:
            raise SplitError("profile counter values must be non-negative integers")
        if count:
            result.append((name, count))
    return tuple(result)


def _elo_bucket(value: object) -> str:
    if value is None:
        return "missing"
    if not isinstance(value, (int, float)) or isinstance(value, bool):
        raise SplitError("Elo values must be numeric or null")
    numeric = float(value)
    if numeric < ELO_BUCKETS[0]:
        return "lt1800"
    if numeric < ELO_BUCKETS[1]:
        return "1800-1899"
    if numeric < ELO_BUCKETS[2]:
        return "1900-1999"
    if numeric < ELO_BUCKETS[3]:
        return "2000-2099"
    return "2100+"


@dataclass(frozen=True)
class GroupProfile:
    group_id: str
    exposure: str
    game_ids: tuple[str, ...]
    samples: int
    terminal_games: tuple[tuple[str, int], ...]
    elo_games: tuple[tuple[str, int], ...]
    ages: tuple[tuple[str, int], ...]
    action_families: tuple[tuple[str, int], ...]

    def __post_init__(self) -> None:
        if not self.group_id or self.exposure not in EXPOSURES:
            raise SplitError("group profile identity or exposure is invalid")
        if not self.game_ids or tuple(sorted(set(self.game_ids))) != self.game_ids:
            raise SplitError("group games must be non-empty, sorted, and unique")
        if not isinstance(self.samples, int) or self.samples < 1:
            raise SplitError("group sample count must be positive")
        if sum(dict(self.ages).values()) != self.samples:
            raise SplitError("group age counts do not equal its sample count")
        if sum(dict(self.action_families).values()) != self.samples:
            raise SplitError("group action-family counts do not equal its sample count")
        if sum(dict(self.terminal_games).values()) != len(self.game_ids):
            raise SplitError("group terminal counts do not equal its game count")
        low = sum(count for name, count in self.elo_games if name.startswith("low:"))
        high = sum(count for name, count in self.elo_games if name.startswith("high:"))
        if low != len(self.game_ids) or high != len(self.game_ids):
            raise SplitError("group Elo counts do not cover both players in every game")


@dataclass(frozen=True)
class DemonstrationSplit:
    train_group_ids: tuple[str, ...]
    recovery_heldout_group_ids: tuple[str, ...]
    selection_objective: float

    def __post_init__(self) -> None:
        if set(self.train_group_ids) & set(self.recovery_heldout_group_ids):
            raise SplitError("training and recovery held-out groups overlap")


def build_group_profiles(
    games: Sequence[Mapping[str, object]],
    metadata_by_game: Mapping[str, Mapping[str, object]],
) -> tuple[GroupProfile, ...]:
    grouped: dict[str, list[Mapping[str, object]]] = defaultdict(list)
    seen_games: set[str] = set()
    for game in games:
        try:
            game_id = str(game["game_id"])
            group_id = str(game["group_id"])
        except KeyError as error:
            raise SplitError("dataset game is missing its identity") from error
        if not game_id or not group_id or game_id in seen_games:
            raise SplitError("dataset game identities must be non-empty and unique")
        if game_id not in metadata_by_game:
            raise SplitError("dataset game is missing audited exposure metadata")
        seen_games.add(game_id)
        grouped[group_id].append(game)
    if set(metadata_by_game) != seen_games:
        raise SplitError("audited exposure metadata contains a non-dataset game")

    profiles = []
    for group_id, group_games in sorted(grouped.items()):
        terminal_games: Counter[str] = Counter()
        elo_games: Counter[str] = Counter()
        ages: Counter[str] = Counter()
        action_families: Counter[str] = Counter()
        exposures: set[str] = set()
        game_ids = []
        samples = 0
        for game in group_games:
            game_id = str(game["game_id"])
            metadata = metadata_by_game[game_id]
            if str(metadata.get("group_id")) != group_id:
                raise SplitError("audited game changed demonstration group")
            exposure = metadata.get("legacy_exposure")
            if exposure not in EXPOSURES:
                raise SplitError("audited game has an unknown legacy exposure")
            exposures.add(str(exposure))
            terminal = str(game.get("terminal", ""))
            if not terminal or terminal != metadata.get("terminal"):
                raise SplitError("dataset and audited terminal metadata differ")
            terminal_games[terminal] += 1
            elo_games[f"low:{_elo_bucket(metadata.get('elo_low'))}"] += 1
            elo_games[f"high:{_elo_bucket(metadata.get('elo_high'))}"] += 1
            try:
                game_samples = int(game["samples"])
                counts = game["counts"]
                game_ages = counts["ages"]
                game_families = counts["action_families"]
            except (KeyError, TypeError, ValueError) as error:
                raise SplitError("dataset game coverage metadata is invalid") from error
            if game_samples < 1:
                raise SplitError("dataset games must contain expert decisions")
            if sum(int(value) for value in game_ages.values()) != game_samples:
                raise SplitError("dataset game age counts do not match samples")
            if sum(int(value) for value in game_families.values()) != game_samples:
                raise SplitError("dataset game action-family counts do not match samples")
            ages.update({str(key): int(value) for key, value in game_ages.items()})
            action_families.update(
                {str(key): int(value) for key, value in game_families.items()}
            )
            game_ids.append(game_id)
            samples += game_samples
        if len(exposures) != 1:
            raise SplitError("one demonstration group crosses legacy exposure boundaries")
        profiles.append(
            GroupProfile(
                group_id=group_id,
                exposure=exposures.pop(),
                game_ids=tuple(sorted(game_ids)),
                samples=samples,
                terminal_games=_counter_tuple(terminal_games),
                elo_games=_counter_tuple(elo_games),
                ages=_counter_tuple(ages),
                action_families=_counter_tuple(action_families),
            )
        )
    return tuple(profiles)


def _rank_buckets(
    profiles: Sequence[GroupProfile], value
) -> dict[str, int]:
    ordered = sorted(profiles, key=lambda profile: (value(profile), profile.group_id))
    count = len(ordered)
    return {
        profile.group_id: min(SIZE_BUCKETS - 1, index * SIZE_BUCKETS // count)
        for index, profile in enumerate(ordered)
    }


def _features(
    profiles: Sequence[GroupProfile],
) -> dict[str, dict[str, dict[str, int]]]:
    sample_buckets = _rank_buckets(profiles, lambda profile: profile.samples)
    game_buckets = _rank_buckets(profiles, lambda profile: len(profile.game_ids))
    result: dict[str, dict[str, dict[str, int]]] = {}
    for profile in profiles:
        result[profile.group_id] = {
            "terminal": dict(profile.terminal_games),
            "elo": dict(profile.elo_games),
            "age": dict(profile.ages),
            "action_family": dict(profile.action_families),
            "size": {
                f"sample-quartile-{sample_buckets[profile.group_id]}": 1,
                f"game-quartile-{game_buckets[profile.group_id]}": 1,
            },
            "volume": {"games": len(profile.game_ids), "samples": profile.samples},
        }
    return result


def _totals(
    feature_rows: Iterable[Mapping[str, Mapping[str, int]]]
) -> dict[str, Counter[str]]:
    result: dict[str, Counter[str]] = defaultdict(Counter)
    for row in feature_rows:
        for dimension, values in row.items():
            result[dimension].update(values)
    return result


def _objective(
    selected: Mapping[str, Counter[str]],
    totals: Mapping[str, Counter[str]],
    fraction: float,
) -> float:
    dimension_scores = []
    for dimension in sorted(totals):
        residuals = []
        for name, total in sorted(totals[dimension].items()):
            if total:
                residuals.append(selected.get(dimension, {}).get(name, 0) / total - fraction)
        dimension_scores.append(
            sum(value * value for value in residuals) / len(residuals)
        )
    return sum(dimension_scores) / len(dimension_scores)


def _with_row(
    current: Mapping[str, Counter[str]],
    row: Mapping[str, Mapping[str, int]],
    sign: int = 1,
) -> dict[str, Counter[str]]:
    result = {dimension: Counter(values) for dimension, values in current.items()}
    for dimension, values in row.items():
        result.setdefault(dimension, Counter())
        for name, count in values.items():
            result[dimension][name] += sign * count
    return result


def select_recovery_heldout(
    profiles: Sequence[GroupProfile],
    *,
    heldout_count: int = RECOVERY_HELDOUT_GROUPS,
    run_seed: int = RUN_SEED,
) -> tuple[tuple[str, ...], float]:
    if heldout_count < 1:
        raise SplitError("recovery held-out group count must be positive")
    candidates = tuple(
        sorted(
            (profile for profile in profiles if profile.exposure == PREVIOUSLY_UNSEEN),
            key=lambda profile: profile.group_id,
        )
    )
    if heldout_count >= len(candidates):
        raise SplitError("recovery held-out must leave previously unseen training groups")
    if len({profile.group_id for profile in profiles}) != len(profiles):
        raise SplitError("demonstration group profiles must be unique")
    feature_rows = _features(candidates)
    totals = _totals(feature_rows.values())
    selected_ids: set[str] = set()
    selected_totals: dict[str, Counter[str]] = {}
    candidate_by_id = {profile.group_id: profile for profile in candidates}

    for count in range(1, heldout_count + 1):
        fraction = count / len(candidates)
        ranked = []
        for group_id in candidate_by_id:
            if group_id in selected_ids:
                continue
            proposed = _with_row(selected_totals, feature_rows[group_id])
            ranked.append(
                (
                    _objective(proposed, totals, fraction),
                    _tie_break(group_id, run_seed),
                    group_id,
                    proposed,
                )
            )
        _, _, chosen, selected_totals = min(ranked, key=lambda row: row[:3])
        selected_ids.add(chosen)

    fraction = heldout_count / len(candidates)
    current_score = _objective(selected_totals, totals, fraction)
    while True:
        best = None
        for removed in sorted(selected_ids):
            without = _with_row(selected_totals, feature_rows[removed], -1)
            for added in sorted(set(candidate_by_id) - selected_ids):
                proposed = _with_row(without, feature_rows[added])
                score = _objective(proposed, totals, fraction)
                key = (
                    score,
                    _tie_break(removed, run_seed),
                    _tie_break(added, run_seed),
                    removed,
                    added,
                )
                if score < current_score - 1e-18 and (best is None or key < best[0]):
                    best = (key, removed, added, proposed)
        if best is None:
            break
        _, removed, added, selected_totals = best
        selected_ids.remove(removed)
        selected_ids.add(added)
        current_score = _objective(selected_totals, totals, fraction)
    return tuple(sorted(selected_ids)), current_score


def freeze_demonstration_split(
    profiles: Sequence[GroupProfile], *, run_seed: int = RUN_SEED
) -> DemonstrationSplit:
    exposure_counts = Counter(profile.exposure for profile in profiles)
    if dict(exposure_counts) != EXPECTED_GROUP_COUNTS:
        raise SplitError(
            f"demonstration exposure counts changed: {dict(sorted(exposure_counts.items()))}"
        )
    heldout, objective = select_recovery_heldout(profiles, run_seed=run_seed)
    heldout_set = set(heldout)
    train = tuple(sorted(profile.group_id for profile in profiles if profile.group_id not in heldout_set))
    if len(train) != TRAIN_GROUPS or len(heldout) != RECOVERY_HELDOUT_GROUPS:
        raise SplitError("frozen demonstration split does not have 457/64 groups")
    exposure_by_group = {profile.group_id: profile.exposure for profile in profiles}
    if any(exposure_by_group[group_id] != PREVIOUSLY_UNSEEN for group_id in heldout):
        raise SplitError("recovery held-out contains a previously consumed group")
    return DemonstrationSplit(train, heldout, objective)


def _partition_summary(
    profiles: Sequence[GroupProfile], group_ids: Sequence[str]
) -> dict[str, object]:
    selected = [profile for profile in profiles if profile.group_id in set(group_ids)]
    exposure = Counter(profile.exposure for profile in selected)
    terminals = Counter()
    elo = Counter()
    ages = Counter()
    families = Counter()
    for profile in selected:
        terminals.update(dict(profile.terminal_games))
        elo.update(dict(profile.elo_games))
        ages.update(dict(profile.ages))
        families.update(dict(profile.action_families))
    return {
        "groups": len(selected),
        "games": sum(len(profile.game_ids) for profile in selected),
        "samples": sum(profile.samples for profile in selected),
        "legacy_exposure_groups": dict(sorted(exposure.items())),
        "terminal_games": dict(sorted(terminals.items())),
        "elo_games": dict(sorted(elo.items())),
        "ages": dict(sorted(ages.items())),
        "action_families": dict(sorted(families.items())),
        "group_ids": list(group_ids),
        "game_ids": sorted(
            game_id for profile in selected for game_id in profile.game_ids
        ),
    }


def create_split_manifest(
    profiles: Sequence[GroupProfile],
    split: DemonstrationSplit,
    *,
    source_audit_manifest_sha256: str,
    source_dataset_sha256: str,
    run_seed: int = RUN_SEED,
) -> dict[str, object]:
    for name, value in (
        ("source audit manifest", source_audit_manifest_sha256),
        ("source dataset", source_dataset_sha256),
    ):
        if len(value) != 64 or any(character not in "0123456789abcdef" for character in value):
            raise SplitError(f"{name} SHA256 is invalid")
    if len(split.train_group_ids) != TRAIN_GROUPS or len(split.recovery_heldout_group_ids) != RECOVERY_HELDOUT_GROUPS:
        raise SplitError("only the frozen 457/64 demonstration split can be manifested")
    manifest: dict[str, object] = {
        "contract_id": SPLIT_CONTRACT_ID,
        "schema_version": SPLIT_SCHEMA_VERSION,
        "run_seed": run_seed,
        "source": {
            "audit_manifest_sha256": source_audit_manifest_sha256,
            "dataset_sha256": source_dataset_sha256,
            "groups": len(profiles),
        },
        "selection": {
            "eligible_exposure": PREVIOUSLY_UNSEEN,
            "eligible_groups": EXPECTED_GROUP_COUNTS[PREVIOUSLY_UNSEEN],
            "algorithm": "seeded-greedy-plus-best-swap-v1",
            "random_derivation": "domain-separated-splitmix64-v1",
            "balance_dimensions": [
                "terminal",
                "elo_low_and_high",
                "age",
                "action_family",
                "sample_and_game_size_quartiles",
                "sample_and_game_volume",
            ],
            "objective": split.selection_objective,
            "sample_payloads_read": False,
        },
        "train": _partition_summary(profiles, split.train_group_ids),
        "recovery_supervised_heldout": {
            **_partition_summary(profiles, split.recovery_heldout_group_ids),
            "role": "expert_policy_generalization_and_forgetting_monitor_only",
            "strength_selection_or_go_no_go_eligible": False,
            "sample_payloads_read": False,
        },
        "cross_partition_group_leakage": 0,
    }
    manifest["manifest_sha256"] = semantic_sha256(manifest)
    return manifest
