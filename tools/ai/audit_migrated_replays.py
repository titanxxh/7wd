import argparse
import hashlib
import hmac
import json
import os
import stat
import sys
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from tools.ai import bga_canonical as canonical


CONTRACT_ID = "migrated-replay-policy-audit-v1"
SNAPSHOT_CONTRACT_ID = "migrated-replay-evidence-v1"
CAPTURE_KIND = "seven-wonders-duel-bga-replay"
RULESET = {"base_game": True, "pantheon": True, "agora": True}
FORBIDDEN_POLICY_FIELDS = {
    "source_digest",
    "target_return",
    "terminal",
    "winner",
    "winner_id",
}


class AuditError(RuntimeError):
    pass


def _canonical_json(value):
    return json.dumps(value, ensure_ascii=False, separators=(",", ":"), sort_keys=True)


def _semantic_hash(value):
    return hashlib.sha256(_canonical_json(value).encode()).hexdigest()


def _file_sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as source:
        while chunk := source.read(1024 * 1024):
            digest.update(chunk)
    return digest.hexdigest()


def _mode(path):
    return stat.S_IMODE(path.stat().st_mode)


def _valid_sha256(value):
    return (
        isinstance(value, str)
        and len(value) == 64
        and all(character in "0123456789abcdef" for character in value)
    )


def _private_file(path):
    if not path.is_file() or path.is_symlink() or _mode(path) != 0o600:
        raise AuditError("private evidence is missing, symlinked, or exposed")


def _new_private_root(path):
    if path.exists():
        raise AuditError(f"output already exists: {path}")
    path.mkdir(parents=True, mode=0o700)
    path.chmod(0o700)


def _write_new(path, payload):
    path.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
    path.parent.chmod(0o700)
    descriptor = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
    with os.fdopen(descriptor, "w", encoding="utf-8") as target:
        target.write(payload)
    path.chmod(0o600)


def _write_new_json(path, value, pretty=False):
    payload = (
        json.dumps(value, ensure_ascii=False, indent=2, sort_keys=True)
        if pretty
        else _canonical_json(value)
    )
    _write_new(path, f"{payload}\n")


def _snapshot_ids(salt, table_id, player_ids):
    players = ":".join(str(value) for value in sorted(int(value) for value in player_ids))

    def digest(kind, value):
        message = f"{SNAPSHOT_CONTRACT_ID}:{kind}:{value}".encode()
        return hmac.new(salt, message, hashlib.sha256).hexdigest()

    return {
        "game_id": digest("game", int(table_id)),
        "group_id": digest("group", players),
    }


def _distribution(values):
    ordered = sorted(float(value) for value in values)
    if not ordered:
        return {"count": 0}

    def percentile(numerator, denominator):
        index = (len(ordered) - 1) * numerator // denominator
        return ordered[index]

    return {
        "count": len(ordered),
        "min": ordered[0],
        "p25": percentile(1, 4),
        "median": percentile(1, 2),
        "p75": percentile(3, 4),
        "max": ordered[-1],
        "mean": sum(ordered) / len(ordered),
    }


def _elo_distribution(records):
    observed = [
        record
        for record in records
        if record.get("elo_low") is not None and record.get("elo_high") is not None
    ]
    lower = [record["elo_low"] for record in observed]
    higher = [record["elo_high"] for record in observed]
    buckets = Counter()
    for value in lower:
        if value < 1900:
            buckets["1800-1899"] += 1
        elif value < 2000:
            buckets["1900-1999"] += 1
        elif value < 2100:
            buckets["2000-2099"] += 1
        else:
            buckets["2100+"] += 1
    return {
        "missing_games": len(records) - len(observed),
        "lower_rated_player": _distribution(lower),
        "higher_rated_player": _distribution(higher),
        "lower_rated_player_buckets": dict(sorted(buckets.items())),
    }


def _legacy_exposure(records):
    games = Counter(record["legacy_exposure"] for record in records)
    groups = defaultdict(set)
    for record in records:
        groups[record["legacy_exposure"]].add(record["group_id"])
    return {
        "games": dict(sorted(games.items())),
        "snapshot_groups": {
            name: len(values) for name, values in sorted(groups.items())
        },
    }


def _validate_capture_contract(capture, frozen_record, salt):
    table_id = frozen_record["table_id"]
    try:
        players = capture["players"]
        player_ids = tuple(int(player["source_id"]) for player in players)
        local_ids = {int(player["local_id"]) for player in players}
        integrity = capture["integrity"]
    except (KeyError, TypeError, ValueError) as error:
        raise canonical.Quarantine("invalid_capture_source") from error
    if (
        capture.get("kind") != CAPTURE_KIND
        or capture.get("schema_version") != 1
        or capture.get("source", {}).get("table_id") != table_id
        or capture.get("ruleset") != RULESET
    ):
        raise canonical.Quarantine("invalid_capture_contract")
    if len(players) != 2 or len(set(player_ids)) != 2 or local_ids != {1, 2}:
        raise canonical.Quarantine("invalid_capture_players")
    if (
        set(capture.get("replay", {}).get("initial_states", {})) != {"1", "2"}
        or capture.get("training", {}).get("perspectives") != [1, 2]
        or capture.get("training", {}).get("chance_tape") is not None
    ):
        raise canonical.Quarantine("missing_two_views")
    required_hashes = (
        "selected_source_sha256",
        "opponent_source_sha256",
        "replay_html_sha256",
        "gamelogs_sha256",
    )
    if any(not _valid_sha256(integrity.get(name)) for name in required_hashes):
        raise canonical.Quarantine("invalid_integrity_digest")
    if any(
        integrity[name] != frozen_record["integrity"][name]
        for name in required_hashes
    ):
        raise canonical.Quarantine("frozen_integrity_claim_changed")
    if integrity.get("player_logs_identical") is False:
        raise canonical.Quarantine("player_logs_differ_declared")
    identities = _snapshot_ids(salt, table_id, player_ids)
    if (
        identities["game_id"] != frozen_record["game_id"]
        or identities["group_id"] != frozen_record["group_id"]
    ):
        raise canonical.Quarantine("frozen_anonymous_identity_changed")
    if capture.get("result", {}).get("victory") != frozen_record["terminal"]:
        raise canonical.Quarantine("frozen_terminal_changed")
    return player_ids


def _policy_row(game_id, row):
    if row["subdecision"] == "choose_payment_symbol":
        return None
    if row["expert_action_id"] not in row["legal_action_ids"]:
        raise canonical.Quarantine("expert_action_not_legal")
    exported = {
        "game_id": game_id,
        "decision_index": row["source_decision_index"],
        "information_state": row["information_state"],
        "legal_action_ids": row["legal_action_ids"],
        "expert_action_id": row["expert_action_id"],
        "actor": row["actor"],
        "phase": row["phase"],
        "age": row["age"],
        "action_family": row["subdecision"],
    }
    if FORBIDDEN_POLICY_FIELDS & set(exported):
        raise canonical.Quarantine("policy_row_contains_value_or_source_label")
    return exported


def _write_policy_game(path, game_id, terminal, rows):
    temporary = path.with_suffix(f"{path.suffix}.tmp-{os.getpid()}")
    descriptor = os.open(
        temporary,
        os.O_WRONLY | os.O_CREAT | os.O_EXCL,
        0o600,
    )
    digest = hashlib.sha256()
    counters = {
        "seats": Counter(),
        "phases": Counter(),
        "ages": Counter(),
        "action_families": Counter(),
        "terminal_samples": Counter(),
    }
    state_masks = []
    samples = 0
    try:
        with os.fdopen(descriptor, "w", encoding="utf-8") as target:
            for row in rows:
                exported = _policy_row(game_id, row)
                if exported is None:
                    continue
                line = f"{_canonical_json(exported)}\n"
                target.write(line)
                digest.update(line.encode())
                samples += 1
                counters["seats"][str(row["actor"])] += 1
                counters["phases"][str(row["phase"])] += 1
                counters["ages"][str(row["age"])] += 1
                counters["action_families"][row["subdecision"]] += 1
                counters["terminal_samples"][terminal] += 1
                state_masks.append(
                    (
                        canonical.semantic_hash(row["information_state"]),
                        tuple(row["legal_action_ids"]),
                    )
                )
        temporary.chmod(0o600)
        temporary.replace(path)
    except BaseException:
        if temporary.exists():
            temporary.unlink()
        raise
    return {
        "dataset_sha256": digest.hexdigest(),
        "dataset_bytes": path.stat().st_size,
        "samples": samples,
        "counts": {
            name: dict(sorted(counter.items()))
            for name, counter in counters.items()
        },
        "state_masks": state_masks,
    }


def _convert_worker(task):
    path = Path(task["path"])
    output_path = Path(task["output_path"])
    try:
        capture = json.loads(path.read_text(encoding="utf-8"))
        rows, evidence = canonical.convert_capture(capture)
        written = _write_policy_game(
            output_path,
            task["game_id"],
            evidence["terminal"],
            rows,
        )
        if written["samples"] != evidence["expert_decisions"]:
            raise canonical.Quarantine("policy_expert_decision_count_mismatch")
        return {
            "status": "candidate",
            "game_id": task["game_id"],
            "group_id": task["group_id"],
            "terminal": evidence["terminal"],
            "trajectory_sha256": evidence["trajectory_sha256"],
            "completion_witnesses": evidence["completion_witnesses"],
            "legacy_exposure": task["legacy_exposure"],
            "elo_low": task["elo_low"],
            "elo_high": task["elo_high"],
            "dataset_file": f"games/{task['game_id']}.jsonl",
            **written,
        }
    except canonical.Quarantine as error:
        return {
            "status": "quarantine",
            "game_id": task["game_id"],
            "group_id": task["group_id"],
            "stage": "canonical",
            "reason": str(error),
        }
    except (OSError, KeyError, TypeError, ValueError, json.JSONDecodeError):
        return {
            "status": "quarantine",
            "game_id": task["game_id"],
            "group_id": task["group_id"],
            "stage": "canonical",
            "reason": "invalid_canonical_input",
        }


def _aggregate_games(games):
    names = ("seats", "phases", "ages", "action_families", "terminal_samples")
    counters = {name: Counter() for name in names}
    terminal_games = Counter()
    for game in games:
        terminal_games[game["terminal"]] += 1
        for name in names:
            counters[name].update(game["counts"][name])
    return {
        "games": len(games),
        "groups": len({game["group_id"] for game in games}),
        "samples": sum(game["samples"] for game in games),
        "seats": dict(sorted(counters["seats"].items())),
        "phases": dict(sorted(counters["phases"].items())),
        "ages": dict(sorted(counters["ages"].items())),
        "action_families": dict(sorted(counters["action_families"].items())),
        "terminal_games": dict(sorted(terminal_games.items())),
        "terminal_samples": dict(sorted(counters["terminal_samples"].items())),
    }


def _stage_reason_counts(quarantine):
    return {
        "stage_counts": dict(sorted(Counter(row["stage"] for row in quarantine).items())),
        "reason_counts": dict(sorted(Counter(row["reason"] for row in quarantine).items())),
    }


def _load_json(path):
    _private_file(path)
    return json.loads(path.read_text(encoding="utf-8"))


def _verify_snapshot(arguments):
    manifest = _load_json(arguments.evidence_manifest)
    legacy = _load_json(arguments.legacy_manifest)
    if manifest.get("contract_id") != SNAPSHOT_CONTRACT_ID:
        raise AuditError("unexpected migration evidence contract")
    if manifest.get("capture_count") != 1704 or len(manifest.get("records", ())) != 1704:
        raise AuditError("frozen migration snapshot is not exactly 1,704 captures")
    _private_file(arguments.salt)
    salt = arguments.salt.read_bytes()
    if len(salt) < 32:
        raise AuditError("corpus HMAC salt is too short")
    if legacy["contracts"]["salt_sha256"] != hashlib.sha256(salt).hexdigest():
        raise AuditError("legacy bundle used a different HMAC salt")
    legacy_train = set(legacy["split"]["bc_train"]["group_ids"])
    legacy_holdout = set(legacy["split"]["bc_holdout"]["group_ids"])
    if legacy_train & legacy_holdout:
        raise AuditError("legacy train and consumed held-out groups overlap")

    snapshot = canonical._load_source_snapshot(
        arguments.summary,
        arguments.games,
        arguments.targets,
    )
    expected_names = {record["relative_path"] for record in manifest["records"]}
    if len(expected_names) != len(manifest["records"]):
        raise AuditError("duplicate frozen capture path")
    current_names = {
        path.name
        for path in arguments.capture_root.glob("[0-9]*.json")
        if path.stem.isdecimal()
    }
    extra_capture_files = len(current_names - expected_names)
    missing_capture_files = len(expected_names - current_names)
    if missing_capture_files:
        raise AuditError("a frozen capture is missing")

    records = []
    quarantine = []
    file_manifest_rows = []
    semantic_rows = []
    source_digests = []
    source_pairs = []
    capture_bytes = 0
    for frozen in manifest["records"]:
        relative = Path(frozen["relative_path"])
        if relative.name != frozen["relative_path"] or not relative.stem.isdecimal():
            raise AuditError("frozen manifest contains an unsafe relative path")
        path = arguments.capture_root / relative
        if not path.is_file() or path.is_symlink() or _mode(path) != 0o600:
            raise AuditError("a frozen capture is missing, symlinked, or exposed")
        payload = path.read_bytes()
        file_sha256 = hashlib.sha256(payload).hexdigest()
        if len(payload) != frozen["size"] or file_sha256 != frozen["file_sha256"]:
            raise AuditError("a frozen capture no longer matches its exact manifest")
        try:
            capture = json.loads(payload)
        except (UnicodeDecodeError, json.JSONDecodeError) as error:
            raise AuditError("a frozen capture is no longer valid JSON") from error
        semantic_sha256 = _semantic_hash(capture)
        if semantic_sha256 != frozen["semantic_sha256"]:
            raise AuditError("a frozen capture no longer matches its semantic manifest")
        capture_bytes += len(payload)
        file_manifest_rows.append(
            {
                "relative_path": frozen["relative_path"],
                "size": frozen["size"],
                "mode": frozen["mode"],
                "file_sha256": file_sha256,
                "semantic_sha256": semantic_sha256,
            }
        )
        semantic_rows.append(
            {"game_id": frozen["game_id"], "semantic_sha256": semantic_sha256}
        )
        source_digests.append(frozen["integrity"]["gamelogs_sha256"])
        source_pairs.append(
            tuple(
                sorted(
                    (
                        frozen["integrity"]["selected_source_sha256"],
                        frozen["integrity"]["opponent_source_sha256"],
                    )
                )
            )
        )
        try:
            player_ids = _validate_capture_contract(capture, frozen, salt)
        except canonical.Quarantine as error:
            quarantine.append(
                {
                    "game_id": frozen["game_id"],
                    "group_id": frozen["group_id"],
                    "stage": "structure",
                    "reason": str(error),
                }
            )
            continue
        legacy_group_id = canonical._anonymous_ids(
            salt,
            frozen["table_id"],
            player_ids,
        )["group_id"]
        if legacy_group_id in legacy_train:
            legacy_exposure = "legacy_train"
        elif legacy_group_id in legacy_holdout:
            legacy_exposure = "consumed_legacy_holdout"
        else:
            legacy_exposure = "previously_unseen"
        source_row = snapshot["metadata"].get(frozen["table_id"])
        record = {
            "path": str(path),
            "game_id": frozen["game_id"],
            "group_id": frozen["group_id"],
            "terminal": frozen["terminal"],
            "legacy_exposure": legacy_exposure,
            "elo_low": None,
            "elo_high": None,
            "eligible": False,
        }
        if source_row is None:
            quarantine.append(
                {
                    "game_id": frozen["game_id"],
                    "group_id": frozen["group_id"],
                    "stage": "eligibility",
                    "reason": "missing_source_snapshot_row",
                }
            )
            records.append(record)
            continue
        elo_values = sorted(
            (
                float(source_row["player_1_elo_before"]),
                float(source_row["player_2_elo_before"]),
            )
        )
        record["elo_low"] = elo_values[0]
        record["elo_high"] = elo_values[1]
        try:
            canonical._eligibility_gate(frozen, capture, snapshot)
        except canonical.Quarantine as error:
            quarantine.append(
                {
                    "game_id": frozen["game_id"],
                    "group_id": frozen["group_id"],
                    "stage": "eligibility",
                    "reason": str(error),
                }
            )
            record["eligible"] = False
        else:
            record["eligible"] = True
        records.append(record)

    if capture_bytes != manifest["capture_bytes"]:
        raise AuditError("frozen capture byte count changed")
    if _semantic_hash(file_manifest_rows) != manifest["file_manifest_sha256"]:
        raise AuditError("frozen file manifest aggregate changed")
    if (
        _semantic_hash(sorted(semantic_rows, key=lambda row: row["game_id"]))
        != manifest["total_semantic_sha256"]
    ):
        raise AuditError("frozen semantic aggregate changed")
    duplicate_gamelogs = len(source_digests) - len(set(source_digests))
    duplicate_source_pairs = len(source_pairs) - len(set(source_pairs))
    if duplicate_gamelogs or duplicate_source_pairs:
        raise AuditError("frozen snapshot contains duplicate game evidence")
    if len(records) + sum(row["stage"] == "structure" for row in quarantine) != 1704:
        raise AuditError("snapshot structural audit count mismatch")
    return {
        "evidence": manifest,
        "legacy": legacy,
        "snapshot": snapshot,
        "records": records,
        "eligible": [record for record in records if record["eligible"]],
        "quarantine": quarantine,
        "capture_bytes": capture_bytes,
        "extra_capture_files": extra_capture_files,
        "duplicate_gamelogs": duplicate_gamelogs,
        "duplicate_source_pairs": duplicate_source_pairs,
        "legacy_train_groups": len(legacy_train),
        "legacy_holdout_groups": len(legacy_holdout),
    }


def _run_conversion(records, output, workers):
    games_root = output / "games"
    games_root.mkdir(mode=0o700)
    games_root.chmod(0o700)
    tasks = [
        {
            **record,
            "output_path": str(games_root / f"{record['game_id']}.jsonl"),
        }
        for record in records
    ]
    candidates = []
    quarantine = []
    completed = 0
    with ProcessPoolExecutor(max_workers=workers) as executor:
        futures = [executor.submit(_convert_worker, task) for task in tasks]
        for future in as_completed(futures):
            result = future.result()
            completed += 1
            if result["status"] == "candidate":
                candidates.append(result)
            else:
                quarantine.append(result)
            if completed % 25 == 0 or completed == len(tasks):
                print(
                    f"conversion_progress={completed}/{len(tasks)} "
                    f"candidates={len(candidates)} quarantined={len(quarantine)}",
                    flush=True,
                )
    return candidates, quarantine


def _resolve_mask_conflicts(candidates, output):
    state_masks = defaultdict(lambda: defaultdict(set))
    for game in candidates:
        for state_digest, legal_actions in game.pop("state_masks"):
            state_masks[state_digest][legal_actions].add(game["game_id"])
    conflicted = set()
    for masks in state_masks.values():
        if len(masks) > 1:
            conflicted.update(
                game_id
                for game_ids in masks.values()
                for game_id in game_ids
            )
    if not conflicted:
        return candidates, []
    quarantine_root = output / "quarantine-policy-rows"
    quarantine_root.mkdir(mode=0o700)
    quarantine_root.chmod(0o700)
    admitted = []
    quarantine = []
    for game in candidates:
        if game["game_id"] not in conflicted:
            admitted.append(game)
            continue
        source = output / game["dataset_file"]
        destination = quarantine_root / source.name
        source.replace(destination)
        quarantine.append(
            {
                "status": "quarantine",
                "game_id": game["game_id"],
                "group_id": game["group_id"],
                "stage": "canonical",
                "reason": "same_information_state_different_legal_masks",
            }
        )
    return admitted, quarantine


def audit(arguments):
    output = arguments.output.resolve()
    _new_private_root(output)
    verified = _verify_snapshot(arguments)
    eligible = sorted(verified["eligible"], key=lambda record: record["game_id"])
    scope = "full"
    if arguments.limit is not None:
        eligible = eligible[: arguments.limit]
        scope = "smoke"
    candidates, conversion_quarantine = _run_conversion(
        eligible,
        output,
        arguments.workers,
    )
    admitted, mask_quarantine = _resolve_mask_conflicts(candidates, output)
    admitted.sort(key=lambda game: game["game_id"])
    quarantine = sorted(
        verified["quarantine"] + conversion_quarantine + mask_quarantine,
        key=lambda row: (row["game_id"], row["stage"], row["reason"]),
    )
    reason_counts = _stage_reason_counts(quarantine)
    dataset_files = [
        {
            "game_id": game["game_id"],
            "dataset_file": game["dataset_file"],
            "dataset_sha256": game["dataset_sha256"],
        }
        for game in admitted
    ]
    dataset_sha256 = _semantic_hash(dataset_files)
    dataset_counts = _aggregate_games(admitted)
    schema_path = ROOT / "cpp/generated/schema_manifest.json"
    schema = json.loads(schema_path.read_text(encoding="utf-8"))
    import pyspiel

    pyspiel_path = Path(pyspiel.__file__).resolve()
    runtime_lock = json.loads(arguments.runtime_lock.read_text(encoding="utf-8"))
    if arguments.image_id != runtime_lock["derived_image"]["id"]:
        raise AuditError("runtime image ID does not match runtime lock")
    manifest = {
        "contract_id": CONTRACT_ID,
        "schema_version": 1,
        "audit_scope": scope,
        "policy_only_contract": {
            "role": "expert_action_policy_supervision_and_policy_regularization_only",
            "value_labels_present": False,
            "development_validation_test_eligible": False,
            "strength_gate_eligible": False,
            "partition_frozen": False,
        },
        "contracts": {
            "repository_head": arguments.source_commit,
            "snapshot_contract_id": SNAPSHOT_CONTRACT_ID,
            "snapshot_evidence_sha256": _file_sha256(arguments.evidence_manifest),
            "snapshot_file_manifest_sha256": verified["evidence"]["file_manifest_sha256"],
            "snapshot_total_semantic_sha256": verified["evidence"]["total_semantic_sha256"],
            "legacy_manifest_sha256": _file_sha256(arguments.legacy_manifest),
            "audit_tool_sha256": _file_sha256(Path(__file__)),
            "converter_version": canonical.CONVERTER_VERSION,
            "converter_sha256": _file_sha256(Path(canonical.__file__)),
            "schema_version": schema["schema_version"],
            "schema_manifest_sha256": _file_sha256(schema_path),
            "action_count": schema["action_count"],
            "action_registry_sha256": schema["action_sha256"],
            "runtime_lock_sha256": _file_sha256(arguments.runtime_lock),
            "runtime_image_id": arguments.image_id,
            "pyspiel_sha256": _file_sha256(pyspiel_path),
            "source_snapshot_sha256": verified["snapshot"]["hashes"],
            "salt_sha256": hashlib.sha256(arguments.salt.read_bytes()).hexdigest(),
        },
        "source_audit": {
            "frozen_capture_files": verified["evidence"]["capture_count"],
            "frozen_capture_bytes": verified["capture_bytes"],
            "exact_manifest_matches": verified["evidence"]["capture_count"],
            "snapshot_external_capture_files_excluded": verified["extra_capture_files"],
            "duplicate_gamelogs": verified["duplicate_gamelogs"],
            "duplicate_source_pairs": verified["duplicate_source_pairs"],
            "structural_passed": (
                verified["evidence"]["capture_count"]
                - sum(row["stage"] == "structure" for row in quarantine)
            ),
            "eligible_for_reconstruction": len(verified["eligible"]),
            "converted_in_scope": len(eligible),
            "canonical_admitted": len(admitted),
            "quarantined": len(quarantine),
            **reason_counts,
            "quarantine": quarantine,
        },
        "grouping": {
            "definition": "all games for one unordered player pair",
            "snapshot_groups": len({record["group_id"] for record in verified["records"]}),
            "eligible_groups": len({record["group_id"] for record in verified["eligible"]}),
            "admitted_groups": len({game["group_id"] for game in admitted}),
            "legacy_train_groups": verified["legacy_train_groups"],
            "consumed_legacy_holdout_groups": verified["legacy_holdout_groups"],
            "legacy_exposure_snapshot": _legacy_exposure(verified["records"]),
            "legacy_exposure_eligible": _legacy_exposure(verified["eligible"]),
            "legacy_exposure_admitted": _legacy_exposure(admitted),
            "new_partition": {
                "status": "not_frozen",
                "cross_partition_group_leakage": None,
                "reason": "the demonstration/self-play data contract freezes any new partition",
            },
        },
        "elo": {
            "snapshot": _elo_distribution(verified["records"]),
            "eligible": _elo_distribution(verified["eligible"]),
            "admitted": _elo_distribution(admitted),
        },
        "coverage": {
            "snapshot_terminal_games": dict(
                sorted(Counter(record["terminal"] for record in verified["records"]).items())
            ),
            "eligible_terminal_games": dict(
                sorted(Counter(record["terminal"] for record in verified["eligible"]).items())
            ),
            "admitted": dataset_counts,
        },
        "dataset": {
            "format": "per-game-policy-jsonl-v1",
            "hash_definition": "sha256 of canonical sorted game/file/hash descriptors",
            "schema": {
                "game_id": "HMAC-SHA256 anonymous ID",
                "decision_index": "source decision order",
                "information_state": {"dtype": "int16", "shape": [18134]},
                "legal_action_ids": "sorted-unique-int32",
                "expert_action_id": "int32",
                "actor": [0, 1],
                "phase": "int32 diagnostic metadata",
                "age": "int32 diagnostic metadata",
                "action_family": "canonical expert subdecision family",
                "forbidden": sorted(FORBIDDEN_POLICY_FIELDS),
            },
            "dataset_sha256": dataset_sha256,
            "dataset_bytes": sum(game["dataset_bytes"] for game in admitted),
            "counts": dataset_counts,
            "games": [
                {
                    key: game[key]
                    for key in (
                        "game_id",
                        "group_id",
                        "terminal",
                        "trajectory_sha256",
                        "completion_witnesses",
                        "dataset_file",
                        "dataset_sha256",
                        "dataset_bytes",
                        "samples",
                        "counts",
                    )
                }
                for game in admitted
            ],
        },
    }
    manifest["manifest_sha256"] = _semantic_hash(manifest)
    public_summary = {
        "contract_id": CONTRACT_ID,
        "audit_scope": scope,
        "policy_only": True,
        "value_labels_present": False,
        "snapshot": {
            "captures": manifest["source_audit"]["frozen_capture_files"],
            "bytes": manifest["source_audit"]["frozen_capture_bytes"],
            "exact_manifest_matches": manifest["source_audit"]["exact_manifest_matches"],
            "external_capture_files_excluded": manifest["source_audit"][
                "snapshot_external_capture_files_excluded"
            ],
            "groups": manifest["grouping"]["snapshot_groups"],
            "duplicate_gamelogs": manifest["source_audit"]["duplicate_gamelogs"],
            "duplicate_source_pairs": manifest["source_audit"]["duplicate_source_pairs"],
        },
        "audit": {
            key: manifest["source_audit"][key]
            for key in (
                "structural_passed",
                "eligible_for_reconstruction",
                "converted_in_scope",
                "canonical_admitted",
                "quarantined",
                "stage_counts",
                "reason_counts",
            )
        },
        "grouping": {
            key: manifest["grouping"][key]
            for key in (
                "snapshot_groups",
                "eligible_groups",
                "admitted_groups",
                "legacy_train_groups",
                "consumed_legacy_holdout_groups",
                "legacy_exposure_snapshot",
                "legacy_exposure_eligible",
                "legacy_exposure_admitted",
                "new_partition",
            )
        },
        "elo": manifest["elo"],
        "coverage": manifest["coverage"],
        "dataset": {
            "format": manifest["dataset"]["format"],
            "dataset_sha256": dataset_sha256,
            "dataset_bytes": manifest["dataset"]["dataset_bytes"],
            "counts": dataset_counts,
        },
        "contracts": manifest["contracts"],
        "manifest_sha256": manifest["manifest_sha256"],
    }
    _write_new_json(output / "manifest.json", manifest)
    _write_new_json(output / "aggregate-summary.json", public_summary, pretty=True)
    print(
        json.dumps(
            {
                "audit_scope": scope,
                "canonical_admitted": len(admitted),
                "quarantined": len(quarantine),
                "samples": dataset_counts["samples"],
                "groups": dataset_counts["groups"],
                "dataset_sha256": dataset_sha256,
                "manifest_sha256": manifest["manifest_sha256"],
            },
            indent=2,
            sort_keys=True,
        )
    )
    return manifest


def parser():
    result = argparse.ArgumentParser()
    result.add_argument(
        "--capture-root",
        type=Path,
        default=ROOT / "training-games/bga",
    )
    result.add_argument(
        "--evidence-manifest",
        type=Path,
        default=(
            ROOT
            / "artifacts/ai-training/replay-migration-v1/private-freeze-manifest.json"
        ),
    )
    result.add_argument(
        "--legacy-manifest",
        type=Path,
        default=ROOT / "artifacts/bga-canonical/corpus/manifest.json",
    )
    result.add_argument(
        "--summary",
        type=Path,
        default=ROOT / "training-games/bga/alltime-elo-top100-1y/summary.json",
    )
    result.add_argument(
        "--games",
        type=Path,
        default=ROOT / "training-games/bga/alltime-elo-top100-1y/games.csv",
    )
    result.add_argument(
        "--targets",
        type=Path,
        default=(
            ROOT
            / "training-games/bga/alltime-elo-top100-1y"
            / "capture-targets-elo-gt-1800.txt"
        ),
    )
    result.add_argument(
        "--salt",
        type=Path,
        default=ROOT / "training-games/bga/.corpus-hmac-salt",
    )
    result.add_argument(
        "--runtime-lock",
        type=Path,
        default=ROOT / "tools/ai/dgx-spark/runtime.lock.json",
    )
    result.add_argument("--source-commit", required=True)
    result.add_argument("--image-id", required=True)
    result.add_argument(
        "--output",
        type=Path,
        default=ROOT / "artifacts/ai-training/replay-policy-audit-v1",
    )
    result.add_argument("--workers", type=int, default=min(8, os.cpu_count() or 1))
    result.add_argument("--limit", type=int)
    return result


def main(argv=None):
    arguments = parser().parse_args(argv)
    if arguments.workers < 1:
        raise SystemExit("audit failed: workers must be positive")
    if arguments.limit is not None and arguments.limit < 1:
        raise SystemExit("audit failed: limit must be positive")
    try:
        audit(arguments)
    except (AuditError, OSError, KeyError, TypeError, ValueError) as error:
        print(f"audit failed: {error}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
