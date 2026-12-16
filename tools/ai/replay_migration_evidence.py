import argparse
import copy
import hashlib
import hmac
import json
import math
import os
import stat
import subprocess
import sys
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path


ROOT = Path(__file__).resolve().parents[2]
CONTRACT_ID = "migrated-replay-evidence-v1"
CAPTURE_KIND = "seven-wonders-duel-bga-replay"
CAPTURE_TERMINALS = (
    "civilian",
    "military",
    "scientific",
    "political",
    "draw",
    "concession",
    "abandoned",
    "administrative",
)
SAMPLE_SIZE = 64
SUBSTITUTES_PER_SLOT = 64
SNAPSHOT_NAMES = (
    "summary.json",
    "games.csv",
    "capture-targets-elo-gt-1800.txt",
)


class EvidenceError(RuntimeError):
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


def _private_root(path):
    path.mkdir(parents=True, exist_ok=True, mode=0o700)
    path.chmod(0o700)
    if path.is_symlink() or _mode(path) != 0o700:
        raise EvidenceError(f"evidence root must be a private directory: {path}")


def _write_new(path, payload):
    path.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
    descriptor = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
    with os.fdopen(descriptor, "w", encoding="utf-8") as target:
        target.write(payload)
    path.chmod(0o600)


def _write_new_json(path, value):
    _write_new(path, f"{json.dumps(value, ensure_ascii=False, indent=2, sort_keys=True)}\n")


def _write_private_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
    temporary = path.with_suffix(f"{path.suffix}.tmp")
    descriptor = os.open(
        temporary,
        os.O_WRONLY | os.O_CREAT | os.O_TRUNC,
        0o600,
    )
    with os.fdopen(descriptor, "w", encoding="utf-8") as target:
        target.write(f"{json.dumps(value, ensure_ascii=False, indent=2, sort_keys=True)}\n")
    temporary.chmod(0o600)
    temporary.replace(path)
    path.chmod(0o600)


def _anonymous_ids(salt, table_id, player_ids):
    players = ":".join(str(value) for value in sorted(int(value) for value in player_ids))

    def digest(kind, value):
        message = f"{CONTRACT_ID}:{kind}:{value}".encode()
        return hmac.new(salt, message, hashlib.sha256).hexdigest()

    return {
        "game_id": digest("game", int(table_id)),
        "group_id": digest("group", players),
    }


def _valid_sha256(value):
    return (
        isinstance(value, str)
        and len(value) == 64
        and all(character in "0123456789abcdef" for character in value)
    )


def _load_capture(path, salt):
    if path.is_symlink() or _mode(path) != 0o600:
        raise EvidenceError("capture is symlinked or not mode 0600")
    try:
        table_id = int(path.stem)
        capture = json.loads(path.read_text(encoding="utf-8"))
        players = capture["players"]
        player_ids = tuple(int(player["source_id"]) for player in players)
        captured_at = datetime.fromisoformat(
            capture["source"]["captured_at"].replace("Z", "+00:00")
        )
    except (KeyError, TypeError, ValueError, json.JSONDecodeError) as error:
        raise EvidenceError("capture schema is invalid") from error
    if (
        capture.get("kind") != CAPTURE_KIND
        or capture.get("schema_version") != 1
        or capture.get("source", {}).get("table_id") != table_id
        or capture.get("ruleset")
        != {"base_game": True, "pantheon": True, "agora": True}
        or len(players) != 2
        or len(set(player_ids)) != 2
        or {int(player["local_id"]) for player in players} != {1, 2}
        or set(capture.get("replay", {}).get("initial_states", {})) != {"1", "2"}
        or capture.get("training", {}).get("perspectives") != [1, 2]
    ):
        raise EvidenceError("capture contract is invalid")
    terminal = capture.get("result", {}).get("victory")
    if terminal not in CAPTURE_TERMINALS:
        raise EvidenceError("capture terminal is unknown")
    integrity = capture.get("integrity", {})
    hash_names = (
        "selected_source_sha256",
        "opponent_source_sha256",
        "replay_html_sha256",
        "gamelogs_sha256",
    )
    if any(not _valid_sha256(integrity.get(name)) for name in hash_names):
        raise EvidenceError("capture integrity digest is invalid")
    identities = _anonymous_ids(salt, table_id, player_ids)
    return {
        "relative_path": path.name,
        "table_id": table_id,
        **identities,
        "mode": f"{_mode(path):04o}",
        "size": path.stat().st_size,
        "file_sha256": _file_sha256(path),
        "semantic_sha256": _semantic_hash(capture),
        "captured_at": captured_at.astimezone(timezone.utc).isoformat(),
        "captured_at_epoch": captured_at.timestamp(),
        "terminal": terminal,
        "integrity": {name: integrity[name] for name in hash_names},
        "player_logs_identical": integrity.get("player_logs_identical"),
    }


def _assign_quartiles(records, field, output):
    for index, record in enumerate(sorted(records, key=lambda row: (row[field], row["game_id"]))):
        record[output] = min(3, index * 4 // len(records))


def _terminal_targets(records, sample_size):
    counts = Counter(record["terminal"] for record in records)
    exact = {
        terminal: counts[terminal] * sample_size / len(records)
        for terminal in CAPTURE_TERMINALS
        if counts[terminal]
    }
    targets = {terminal: max(1, math.floor(value)) for terminal, value in exact.items()}
    while sum(targets.values()) > sample_size:
        eligible = [terminal for terminal, count in targets.items() if count > 1]
        terminal = min(eligible, key=lambda name: (exact[name] - targets[name], name))
        targets[terminal] -= 1
    while sum(targets.values()) < sample_size:
        terminal = max(
            targets,
            key=lambda name: (exact[name] - targets[name], counts[name], name),
        )
        targets[terminal] += 1
    return targets


def _stable_rank(record, namespace):
    return hashlib.sha256(f"{CONTRACT_ID}:{namespace}:{record['game_id']}".encode()).hexdigest()


def _select_sample(records, sample_size=SAMPLE_SIZE):
    targets = _terminal_targets(records, sample_size)
    remaining = dict(targets)
    chosen = []
    used_groups = set()
    time_counts = Counter()
    size_counts = Counter()
    joint_counts = Counter()
    available = list(records)
    marginal_target = sample_size // 4
    joint_target = sample_size // 16
    for _slot in range(sample_size):
        candidates = [row for row in available if remaining.get(row["terminal"], 0) > 0]
        if not candidates:
            raise EvidenceError("sample terminal quotas cannot be satisfied")

        def score(row):
            time_bin = row["time_bin"]
            size_bin = row["size_bin"]
            return (
                row["group_id"] in used_groups,
                time_counts[time_bin] >= marginal_target,
                size_counts[size_bin] >= marginal_target,
                joint_counts[(time_bin, size_bin)] >= joint_target,
                time_counts[time_bin],
                size_counts[size_bin],
                joint_counts[(time_bin, size_bin)],
                _stable_rank(row, "primary"),
            )

        selected = min(candidates, key=score)
        chosen.append(selected)
        available.remove(selected)
        remaining[selected["terminal"]] -= 1
        used_groups.add(selected["group_id"])
        time_counts[selected["time_bin"]] += 1
        size_counts[selected["size_bin"]] += 1
        joint_counts[(selected["time_bin"], selected["size_bin"])] += 1
    return chosen, targets


def _sample_plan(records):
    primary, targets = _select_sample(records)
    primary_game_ids = {record["game_id"] for record in primary}
    primary_groups = {record["group_id"] for record in primary}
    reserve = [record for record in records if record["game_id"] not in primary_game_ids]
    slots = []
    for index, selected in enumerate(primary, 1):
        def substitute_score(row):
            return (
                row["terminal"] != selected["terminal"],
                row["time_bin"] != selected["time_bin"],
                row["size_bin"] != selected["size_bin"],
                row["group_id"] in primary_groups,
                _stable_rank(row, f"substitute:{index}"),
            )

        substitutes = sorted(reserve, key=substitute_score)[:SUBSTITUTES_PER_SLOT]
        slots.append(
            {
                "slot": index,
                "primary": {
                    key: selected[key]
                    for key in (
                        "table_id",
                        "game_id",
                        "group_id",
                        "terminal",
                        "time_bin",
                        "size_bin",
                    )
                },
                "substitutes": [
                    {
                        key: row[key]
                        for key in (
                            "table_id",
                            "game_id",
                            "group_id",
                            "terminal",
                            "time_bin",
                            "size_bin",
                        )
                    }
                    for row in substitutes
                ],
            }
        )
    return {
        "contract_id": CONTRACT_ID,
        "sample_size": SAMPLE_SIZE,
        "substitutes_per_slot": SUBSTITUTES_PER_SLOT,
        "selection": (
            "fixed terminal quotas; greedy unique-group and balanced time/size quartiles; "
            "stable SHA-256 tie-break"
        ),
        "substitution": (
            "only replay-unavailable or recorded quota failure; first unused entry in the "
            "slot list; order prefers same terminal, time quartile, size quartile, and a "
            "group outside the primary sample; never substitute after comparison"
        ),
        "terminal_targets": targets,
        "slots": slots,
    }


def _git_output(*args):
    result = subprocess.run(
        ["git", *args],
        cwd=ROOT,
        check=True,
        capture_output=True,
        text=True,
    )
    return result.stdout.strip()


def freeze(args):
    capture_root = args.capture_root.resolve()
    evidence_root = args.evidence_root.resolve()
    _private_root(evidence_root)
    salt_path = capture_root / ".corpus-hmac-salt"
    if salt_path.is_symlink() or _mode(salt_path) != 0o600:
        raise EvidenceError("corpus HMAC salt is missing or exposed")
    salt = salt_path.read_bytes()
    paths = sorted(
        (path for path in capture_root.glob("[0-9]*.json") if path.stem.isdecimal()),
        key=lambda path: int(path.stem),
    )
    if len(paths) != args.expected_count:
        raise EvidenceError(f"expected {args.expected_count} captures, found {len(paths)}")
    records = []
    for path in paths:
        try:
            records.append(_load_capture(path, salt))
        except EvidenceError as error:
            raise EvidenceError(f"capture validation failed for a private source: {error}") from error
    digests = [record["integrity"]["gamelogs_sha256"] for record in records]
    source_pairs = [
        tuple(
            sorted(
                (
                    record["integrity"]["selected_source_sha256"],
                    record["integrity"]["opponent_source_sha256"],
                )
            )
        )
        for record in records
    ]
    if len(set(digests)) != len(digests) or len(set(source_pairs)) != len(source_pairs):
        raise EvidenceError("duplicate gamelog or raw-source pair detected")
    _assign_quartiles(records, "captured_at_epoch", "time_bin")
    _assign_quartiles(records, "size", "size_bin")
    plan = _sample_plan(records)
    snapshot_root = capture_root / "alltime-elo-top100-1y"
    snapshot_files = {
        name: {
            "relative_path": str((snapshot_root / name).relative_to(ROOT)),
            "size": (snapshot_root / name).stat().st_size,
            "sha256": _file_sha256(snapshot_root / name),
        }
        for name in SNAPSHOT_NAMES
    }
    source_lists = {
        path.name: {
            "relative_path": str(path.relative_to(ROOT)),
            "size": path.stat().st_size,
            "sha256": _file_sha256(path),
        }
        for path in sorted(capture_root.glob("corpus-source-v*.txt"))
    }
    archives = [
        {
            "path": str(path.resolve()),
            "size": path.stat().st_size,
            "mode": f"{_mode(path):04o}",
            "sha256": _file_sha256(path),
        }
        for path in args.archive
    ]
    if len(archives) != 2 or len({entry["sha256"] for entry in archives}) != 1:
        raise EvidenceError("exactly two byte-identical archives are required")
    tool_paths = (
        ROOT / "tools/ai/capture_bga_replay.cjs",
        ROOT / "tools/ai/replay_migration_evidence.py",
    )
    private_manifest = {
        "contract_id": CONTRACT_ID,
        "created_at": datetime.now(timezone.utc).isoformat(),
        "repository": {
            "head": _git_output("rev-parse", "HEAD"),
            "status_paths": _git_output("status", "--short").splitlines(),
            "tools": {
                str(path.relative_to(ROOT)): _file_sha256(path) for path in tool_paths
            },
        },
        "capture_root": str(capture_root),
        "capture_count": len(records),
        "capture_bytes": sum(record["size"] for record in records),
        "file_manifest_sha256": _semantic_hash(
            [
                {
                    key: record[key]
                    for key in (
                        "relative_path",
                        "size",
                        "mode",
                        "file_sha256",
                        "semantic_sha256",
                    )
                }
                for record in records
            ]
        ),
        "total_semantic_sha256": _semantic_hash(
            [
                {"game_id": record["game_id"], "semantic_sha256": record["semantic_sha256"]}
                for record in sorted(records, key=lambda row: row["game_id"])
            ]
        ),
        "source_snapshot": snapshot_files,
        "source_lists": source_lists,
        "archives": archives,
        "records": records,
    }
    sample_records = [slot["primary"] for slot in plan["slots"]]
    public_summary = {
        "contract_id": CONTRACT_ID,
        "capture_count": len(records),
        "capture_bytes": sum(record["size"] for record in records),
        "mode_counts": dict(sorted(Counter(record["mode"] for record in records).items())),
        "terminal_counts": dict(sorted(Counter(record["terminal"] for record in records).items())),
        "unique_groups": len({record["group_id"] for record in records}),
        "duplicate_gamelogs": 0,
        "duplicate_source_pairs": 0,
        "capture_time_range": [
            min(record["captured_at"] for record in records),
            max(record["captured_at"] for record in records),
        ],
        "file_size_range": [
            min(record["size"] for record in records),
            max(record["size"] for record in records),
        ],
        "sample": {
            "count": len(sample_records),
            "unique_groups": len({record["group_id"] for record in sample_records}),
            "terminal_counts": dict(
                sorted(Counter(record["terminal"] for record in sample_records).items())
            ),
            "time_quartile_counts": dict(
                sorted(Counter(record["time_bin"] for record in sample_records).items())
            ),
            "size_quartile_counts": dict(
                sorted(Counter(record["size_bin"] for record in sample_records).items())
            ),
        },
        "archive_copies": 2,
        "archive_hashes_equal": True,
    }
    _write_new_json(evidence_root / "private-freeze-manifest.json", private_manifest)
    _write_new_json(evidence_root / "private-sample-plan.json", plan)
    _write_new_json(evidence_root / "public-freeze-summary.json", public_summary)
    queue = "".join(f"{slot['primary']['table_id']}\n" for slot in plan["slots"])
    _write_new(evidence_root / "recapture-queue.txt", queue)
    print(json.dumps(public_summary, indent=2, sort_keys=True))


def _without_capture_time(capture):
    normalized = copy.deepcopy(capture)
    normalized.get("source", {}).pop("captured_at", None)
    return normalized


def compare(args):
    evidence_root = args.evidence_root.resolve()
    private_manifest = json.loads(
        (evidence_root / "private-freeze-manifest.json").read_text(encoding="utf-8")
    )
    plan = json.loads((evidence_root / "private-sample-plan.json").read_text(encoding="utf-8"))
    original_by_game = {record["game_id"]: record for record in private_manifest["records"]}
    details = []
    missing = 0
    mismatched = 0
    for slot in plan["slots"]:
        selected = slot["primary"]
        original_record = original_by_game[selected["game_id"]]
        original_path = Path(private_manifest["capture_root"]) / original_record["relative_path"]
        recaptured_path = args.recapture_root / f"{selected['table_id']}.json"
        if not recaptured_path.is_file():
            missing += 1
            details.append({"slot": slot["slot"], "game_id": selected["game_id"], "status": "missing"})
            continue
        original = json.loads(original_path.read_text(encoding="utf-8"))
        recaptured = json.loads(recaptured_path.read_text(encoding="utf-8"))
        raw_hash_match = (
            original["integrity"]["selected_source_sha256"]
            == recaptured["integrity"]["selected_source_sha256"]
            and original["integrity"]["opponent_source_sha256"]
            == recaptured["integrity"]["opponent_source_sha256"]
        )
        checks = {
            "raw_source_hashes_equal": raw_hash_match,
            "replay_html_sha256_equal": (
                original["integrity"]["replay_html_sha256"]
                == recaptured["integrity"]["replay_html_sha256"]
            ),
            "gamelogs_sha256_equal": (
                original["integrity"]["gamelogs_sha256"]
                == recaptured["integrity"]["gamelogs_sha256"]
            ),
            "player_logs_identical": recaptured["integrity"].get("player_logs_identical") is True,
            "initial_states_equal": original["replay"]["initial_states"]
            == recaptured["replay"]["initial_states"],
            "consolidated_semantics_equal_except_captured_at": (
                _semantic_hash(_without_capture_time(original))
                == _semantic_hash(_without_capture_time(recaptured))
            ),
        }
        status_value = "matched" if all(checks.values()) else "mismatch_stop"
        if status_value != "matched":
            mismatched += 1
        details.append(
            {
                "slot": slot["slot"],
                "game_id": selected["game_id"],
                "status": status_value,
                "checks": checks,
            }
        )
    status_value = "passed" if missing == 0 and mismatched == 0 else (
        "mismatch_stop" if mismatched else "incomplete"
    )
    report = {
        "contract_id": CONTRACT_ID,
        "status": status_value,
        "expected": len(plan["slots"]),
        "matched": sum(detail["status"] == "matched" for detail in details),
        "missing": missing,
        "mismatched": mismatched,
        "details": details,
    }
    _write_private_json(evidence_root / "private-comparison-report.json", report)
    print(
        json.dumps(
            {key: report[key] for key in ("contract_id", "status", "expected", "matched", "missing", "mismatched")},
            indent=2,
            sort_keys=True,
        )
    )
    return 0 if status_value == "passed" else (1 if mismatched else 2)


def parser():
    result = argparse.ArgumentParser()
    subparsers = result.add_subparsers(dest="command", required=True)
    freeze_parser = subparsers.add_parser("freeze")
    freeze_parser.add_argument(
        "--capture-root",
        type=Path,
        default=ROOT / "training-games/bga",
    )
    freeze_parser.add_argument("--evidence-root", type=Path, required=True)
    freeze_parser.add_argument("--expected-count", type=int, default=1704)
    freeze_parser.add_argument("--archive", type=Path, action="append", required=True)
    freeze_parser.set_defaults(action=freeze)
    compare_parser = subparsers.add_parser("compare")
    compare_parser.add_argument("--evidence-root", type=Path, required=True)
    compare_parser.add_argument("--recapture-root", type=Path, required=True)
    compare_parser.set_defaults(action=compare)
    return result


def main(argv=None):
    args = parser().parse_args(argv)
    try:
        return args.action(args) or 0
    except (EvidenceError, FileExistsError, OSError, subprocess.CalledProcessError) as error:
        print(f"evidence error: {error}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
