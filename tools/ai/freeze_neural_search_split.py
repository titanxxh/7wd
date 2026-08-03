#!/usr/bin/env python3
from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from tools.ai.audit_migrated_replays import (  # noqa: E402
    CONTRACT_ID as AUDIT_CONTRACT_ID,
    _file_sha256,
    _private_file,
    _verify_snapshot,
)
from tools.ai.neural_search.split import (  # noqa: E402
    RUN_SEED,
    SplitError,
    build_group_profiles,
    create_split_manifest,
    freeze_demonstration_split,
    semantic_sha256,
)


def _load_audit_manifest(path: Path) -> dict[str, object]:
    _private_file(path)
    try:
        manifest = json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as error:
        raise SplitError("replay policy audit manifest is invalid JSON") from error
    claimed = manifest.get("manifest_sha256")
    identity = {key: value for key, value in manifest.items() if key != "manifest_sha256"}
    if claimed != semantic_sha256(identity):
        raise SplitError("replay policy audit manifest SHA256 does not match")
    if (
        manifest.get("contract_id") != AUDIT_CONTRACT_ID
        or manifest.get("audit_scope") != "full"
        or manifest.get("policy_only_contract", {}).get("partition_frozen") is not False
    ):
        raise SplitError("replay policy audit is not the unfrozen full policy corpus")
    counts = manifest.get("dataset", {}).get("counts", {})
    if counts.get("games") != 1519 or counts.get("groups") != 521:
        raise SplitError("replay policy audit no longer contains 1,519 games / 521 groups")
    games = manifest.get("dataset", {}).get("games")
    if not isinstance(games, list) or len(games) != 1519:
        raise SplitError("replay policy audit game descriptors are incomplete")
    return manifest


def _write_private_once(path: Path, value: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
    path.parent.chmod(0o700)
    descriptor = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
    with os.fdopen(descriptor, "w", encoding="utf-8") as target:
        target.write(json.dumps(value, ensure_ascii=False, indent=2, sort_keys=True))
        target.write("\n")
    path.chmod(0o600)


def freeze(arguments: argparse.Namespace) -> dict[str, object]:
    if arguments.run_seed != RUN_SEED:
        raise SplitError(f"run seed must remain frozen at {RUN_SEED}")
    output = arguments.output.resolve()
    if output.exists():
        raise SplitError(f"split output already exists: {output}")
    audit_manifest = _load_audit_manifest(arguments.audit_manifest)
    verified = _verify_snapshot(arguments)
    contracts = audit_manifest["contracts"]
    if contracts["snapshot_evidence_sha256"] != _file_sha256(arguments.evidence_manifest):
        raise SplitError("audit and current migration snapshot evidence differ")
    if contracts["legacy_manifest_sha256"] != _file_sha256(arguments.legacy_manifest):
        raise SplitError("audit and current legacy exposure manifest differ")

    dataset_games = audit_manifest["dataset"]["games"]
    dataset_ids = {str(game["game_id"]) for game in dataset_games}
    metadata = {
        str(record["game_id"]): record
        for record in verified["records"]
        if record["game_id"] in dataset_ids
    }
    if set(metadata) != dataset_ids or not all(record["eligible"] for record in metadata.values()):
        raise SplitError("an admitted demonstration lost its audited eligible metadata")
    profiles = build_group_profiles(dataset_games, metadata)
    split = freeze_demonstration_split(profiles, run_seed=arguments.run_seed)
    manifest = create_split_manifest(
        profiles,
        split,
        source_audit_manifest_sha256=str(audit_manifest["manifest_sha256"]),
        source_dataset_sha256=str(audit_manifest["dataset"]["dataset_sha256"]),
        run_seed=arguments.run_seed,
    )

    output.mkdir(parents=True, mode=0o700)
    output.chmod(0o700)
    _write_private_once(output / "manifest.json", manifest)
    if (output / "manifest.json").stat().st_mode & 0o077:
        raise SplitError("frozen split manifest permissions are exposed")
    return manifest


def parser() -> argparse.ArgumentParser:
    result = argparse.ArgumentParser(
        description=(
            "Freeze the one-time 457/64 neural-search demonstration split without "
            "opening any policy sample JSONL payload."
        )
    )
    result.add_argument(
        "--audit-manifest",
        type=Path,
        default=ROOT / "artifacts/ai-training/replay-policy-audit-v1/manifest.json",
    )
    result.add_argument(
        "--capture-root", type=Path, default=ROOT / "training-games/bga"
    )
    result.add_argument(
        "--evidence-manifest",
        type=Path,
        default=ROOT / "artifacts/ai-training/replay-migration-v1/private-freeze-manifest.json",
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
    result.add_argument("--run-seed", type=int, default=RUN_SEED)
    result.add_argument(
        "--output",
        type=Path,
        default=(
            ROOT
            / "artifacts/ai-training/rapid-da-is-exit-v1/demonstration-split-v1"
        ),
    )
    return result


def main(argv: list[str] | None = None) -> int:
    arguments = parser().parse_args(argv)
    try:
        manifest = freeze(arguments)
    except (KeyError, OSError, SplitError, TypeError, ValueError) as error:
        print(f"split freeze failed: {error}", file=sys.stderr)
        return 1
    print(
        json.dumps(
            {
                "contract_id": manifest["contract_id"],
                "train_groups": manifest["train"]["groups"],
                "recovery_heldout_groups": manifest["recovery_supervised_heldout"][
                    "groups"
                ],
                "heldout_sample_payloads_read": manifest[
                    "recovery_supervised_heldout"
                ]["sample_payloads_read"],
                "manifest_sha256": manifest["manifest_sha256"],
            },
            indent=2,
            sort_keys=True,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
