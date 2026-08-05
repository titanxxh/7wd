from __future__ import annotations

import hashlib
import json
import os
import stat
import subprocess
import time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Mapping

from .bundle import RAPID_SEARCH_CONTRACT, load_bundle
from .gpu_owner import GpuInferenceOwner
from .runtime import runtime_snapshot
from .selfplay import (
    _OwnerThread,
    _build_training_shard,
    _sha256_file,
    derive_self_play_root,
    validate_self_play_game,
)
from .split import semantic_sha256


CONTRACT_ID = "rapid-v27-current-parent-on-policy-value-corpus-v1"
SCHEMA_VERSION = 1
RUN_SEED = 20260805
ACTOR_COUNT = 16
COLLECTIONS = {
    "stage-a": {"token": 27, "pairs": 64, "games": 128},
    "stage-b": {"token": 28, "pairs": 128, "games": 256},
}
EXPECTED_PARENT_BUNDLE_SHA256 = (
    "a5432019bfae41c11b3376f84aba35624bbd08f5e4161432443278608ee95b31"
)
EXPECTED_PARENT_POLICY_SHA256 = (
    "9c2740f4fba26b1f2e74eb4184b6eac3cf5cb0ccbe8627e6c36365a3ed493071"
)
EXPECTED_RUNNER_SHA256 = (
    "35509ffb0a0de099ec0ea8edf48c4f16a3ea8c1f1c1add6937298799a189c611"
)
FIRST_GAME_DEADLINE_SECONDS = 180
TOTAL_DEADLINE_SECONDS = 1_200
MINIMUM_GAMES_PER_SECOND = 0.10
MAXIMUM_QUEUE_WAIT_P95_MS = 10.0
RESERVED_EVALUATION_RANGES = ((40_000, 48_192), (60_000, 61_536))


class OnPolicyValueCollectionError(RuntimeError):
    pass


def root_schedule(collection: str) -> tuple[tuple[int, int, int], ...]:
    if collection not in COLLECTIONS:
        raise OnPolicyValueCollectionError(
            "on-policy value collection identity is invalid"
        )
    config = COLLECTIONS[collection]
    schedule = []
    for pair_index in range(config["pairs"]):
        root_seed = derive_self_play_root(
            config["token"], pair_index, run_seed=RUN_SEED
        )
        schedule.append((pair_index, 0, root_seed))
        schedule.append((pair_index, 1, root_seed))
    return tuple(schedule)


def root_collision_proof() -> dict[str, object]:
    stage_a = {item[2] for item in root_schedule("stage-a")}
    stage_b = {item[2] for item in root_schedule("stage-b")}
    historical = {
        derive_self_play_root(generation, pair, run_seed=20260803)
        for generation in range(1, 5)
        for pair in range(128)
    }
    reserved_collision = sorted(
        root
        for root in stage_a | stage_b
        if any(lower <= root < upper for lower, upper in RESERVED_EVALUATION_RANGES)
    )
    proof = {
        "stage_a_unique_roots": len(stage_a),
        "stage_b_unique_roots": len(stage_b),
        "historical_unique_roots": len(historical),
        "stage_a_stage_b_intersection": len(stage_a & stage_b),
        "stage_a_historical_intersection": len(stage_a & historical),
        "stage_b_historical_intersection": len(stage_b & historical),
        "reserved_evaluation_intersection": len(reserved_collision),
    }
    proof["passed"] = all(
        (
            proof["stage_a_unique_roots"] == COLLECTIONS["stage-a"]["pairs"],
            proof["stage_b_unique_roots"] == COLLECTIONS["stage-b"]["pairs"],
            proof["historical_unique_roots"] == 512,
            proof["stage_a_stage_b_intersection"] == 0,
            proof["stage_a_historical_intersection"] == 0,
            proof["stage_b_historical_intersection"] == 0,
            proof["reserved_evaluation_intersection"] == 0,
        )
    )
    proof["proof_sha256"] = semantic_sha256(proof)
    return proof


def source_identity(root: Path) -> dict[str, object]:
    commit = subprocess.run(
        ["git", "rev-parse", "HEAD"],
        cwd=root,
        check=True,
        capture_output=True,
        text=True,
    ).stdout.strip()
    dirty = subprocess.run(
        ["git", "status", "--porcelain", "--untracked-files=all"],
        cwd=root,
        check=True,
        capture_output=True,
        text=True,
    ).stdout.strip()
    if dirty:
        raise OnPolicyValueCollectionError(
            "on-policy value collection requires clean source"
        )
    return {"source_commit": commit, "clean_worktree": True}


def _validate_runner(path: Path) -> str:
    path = Path(path).resolve()
    if (
        not path.is_file()
        or path.is_symlink()
        or not (stat.S_IMODE(path.stat().st_mode) & 0o111)
    ):
        raise OnPolicyValueCollectionError(
            "on-policy value runner is missing, symlinked, or not executable"
        )
    digest = _sha256_file(path)
    if digest != EXPECTED_RUNNER_SHA256:
        raise OnPolicyValueCollectionError(
            "on-policy value runner identity differs"
        )
    return digest


def collect_on_policy_value_corpus(
    *,
    root: Path,
    runner: Path,
    bundle_root: Path,
    output: Path,
    collection: str,
    progress=None,
) -> dict[str, object]:
    root = Path(root).resolve()
    runner = Path(runner).resolve()
    bundle_root = Path(bundle_root).resolve()
    output = Path(output).resolve()
    if collection not in COLLECTIONS:
        raise OnPolicyValueCollectionError(
            "on-policy value collection identity is invalid"
        )
    if output.exists():
        raise OnPolicyValueCollectionError(
            "on-policy value collection output already exists"
        )
    source = source_identity(root)
    runner_sha256 = _validate_runner(runner)
    bundle = load_bundle(bundle_root)
    if (
        bundle.get("bundle_sha256") != EXPECTED_PARENT_BUNDLE_SHA256
        or bundle.get("model", {}).get("sha256") != EXPECTED_PARENT_POLICY_SHA256
    ):
        raise OnPolicyValueCollectionError(
            "on-policy value parent identity differs"
        )
    collision = root_collision_proof()
    if not collision["passed"]:
        raise OnPolicyValueCollectionError(
            "on-policy value root domains collide"
        )
    schedule = root_schedule(collection)
    config = COLLECTIONS[collection]
    schedule_sha256 = semantic_sha256(
        [
            {"pair_index": pair, "seat_swap": seat, "root_seed": seed}
            for pair, seat, seed in schedule
        ]
    )
    started = time.monotonic()
    building = output.with_name(f"{output.name}.building-{os.getpid()}")
    if building.exists():
        raise OnPolicyValueCollectionError(
            "stale on-policy value build root exists"
        )
    games_root = building / "games"
    games_root.mkdir(parents=True, mode=0o700)
    building.chmod(0o700)
    games_root.chmod(0o700)
    socket_path = Path(
        f"/tmp/duel-v27-owner-{os.getpid()}-{config['token']}.sock"
    )
    owner = GpuInferenceOwner(
        socket_path=socket_path,
        model_path=bundle_root / bundle["model"]["file"],
        expected_clients=config["games"],
        use_bfloat16=False,
        maximum_batch_size=ACTOR_COUNT,
        batch_delay_ms=2.0,
    )
    owner_thread = _OwnerThread(owner)
    owner_thread.start()

    def run_game(item: tuple[int, int, int]):
        pair_index, seat_swap, root_seed = item
        relative = Path("games") / f"pair-{pair_index:06d}-seat-{seat_swap}.jsonl"
        path = building / relative
        result = subprocess.run(
            [
                str(runner),
                "--mode",
                "self-play-actor",
                "--policy-bundle",
                str(bundle_root),
                "--inference-socket",
                str(socket_path),
                "--root-seed",
                str(root_seed),
                "--seat-swap",
                str(seat_swap),
                "--output",
                str(path),
            ],
            check=False,
            capture_output=True,
            text=True,
            timeout=900,
        )
        if result.returncode:
            raise OnPolicyValueCollectionError(
                f"on-policy actor failed for {pair_index}/{seat_swap}: "
                f"stdout={result.stdout!r} stderr={result.stderr!r}"
            )
        summary = json.loads(result.stdout)
        if not summary.get("ok"):
            raise OnPolicyValueCollectionError(
                "on-policy value actor did not return ok"
            )
        return item, relative, summary

    completed = []
    actor_error = None
    first_game_seconds = None
    with ThreadPoolExecutor(max_workers=ACTOR_COUNT) as executor:
        futures = [executor.submit(run_game, item) for item in schedule]
        for future in as_completed(futures):
            try:
                completed.append(future.result())
                if first_game_seconds is None:
                    first_game_seconds = time.monotonic() - started
                if progress is not None:
                    progress(len(completed), config["games"], time.monotonic() - started)
            except BaseException as error:
                actor_error = error
                break
    if actor_error is not None:
        owner_thread.stop()
    owner_stats = owner_thread.join()
    if actor_error is not None or len(completed) != config["games"]:
        raise OnPolicyValueCollectionError(
            f"on-policy value collection incomplete: {actor_error}; "
            f"completed={len(completed)}/{config['games']}"
        )
    if (
        owner_stats["accepted_clients"] != config["games"]
        or owner_stats["stopped"]
    ):
        raise OnPolicyValueCollectionError(
            "on-policy value GPU owner did not serve the complete actor set"
        )
    games = []
    terminals = Counter()
    decisions = 0
    for item, relative, summary in sorted(completed):
        pair_index, seat_swap, root_seed = item
        validated = validate_self_play_game(
            building / relative,
            expected_policy_hash=bundle["bundle_sha256"],
            expected_root_seed=root_seed,
            expected_seat_swap=seat_swap,
        )
        if summary["player_decisions"] != validated["decisions"]:
            raise OnPolicyValueCollectionError(
                "on-policy value actor summary and game differ"
            )
        terminals[validated["terminal_reason"]] += 1
        decisions += validated["decisions"]
        games.append({"pair_index": pair_index, "file": str(relative), **validated})
    training_shard = _build_training_shard(building, games)
    if training_shard["rows"] != decisions:
        raise OnPolicyValueCollectionError(
            "on-policy value training shard decision count differs"
        )
    elapsed = time.monotonic() - started
    games_per_second = config["games"] / elapsed
    resource_gates = {
        "first_game": (
            first_game_seconds is not None
            and first_game_seconds < FIRST_GAME_DEADLINE_SECONDS
        ),
        "total_deadline": elapsed < TOTAL_DEADLINE_SECONDS,
        "games_per_second": games_per_second >= MINIMUM_GAMES_PER_SECOND,
        "accepted_clients": owner_stats["accepted_clients"] == config["games"],
        "maximum_batch_size": owner_stats["maximum_batch_size"] == ACTOR_COUNT,
        "queue_wait_p95": (
            owner_stats["queue_wait_p95_ms"] < MAXIMUM_QUEUE_WAIT_P95_MS
        ),
        "owner_not_stopped": not owner_stats["stopped"],
    }
    resource_gates["passed"] = all(resource_gates.values())
    if not resource_gates["passed"]:
        raise OnPolicyValueCollectionError(
            f"on-policy value resource gates failed: {resource_gates}"
        )
    manifest: dict[str, object] = {
        "contract_id": CONTRACT_ID,
        "schema_version": SCHEMA_VERSION,
        **source,
        "collection": collection,
        "collection_token": config["token"],
        "run_seed": RUN_SEED,
        "root_schedule_sha256": schedule_sha256,
        "root_collision_proof": collision,
        "source_bundle_sha256": bundle["bundle_sha256"],
        "source_policy_sha256": bundle["model"]["sha256"],
        "source_model_generation": bundle["training"]["generation"],
        "runner_sha256": runner_sha256,
        "search": RAPID_SEARCH_CONTRACT,
        "sampling": {
            "root_derivation": "domain-separated-splitmix64-v1",
            "symmetric_pairs": config["pairs"],
            "temperature": {
                "first_branching_choices": 24,
                "early": 1.0,
                "late": 0.25,
            },
        },
        "execution": {
            "actor_count": ACTOR_COUNT,
            "single_gpu_owner": True,
            "use_bfloat16": False,
            "first_game_seconds": first_game_seconds,
            "inference_requests": owner_stats["requests"],
            "inference_batches": owner_stats["batches"],
            "maximum_observed_batch_size": owner_stats["maximum_batch_size"],
            "mean_batch_size": owner_stats["mean_batch_size"],
            "queue_wait_p50_ms": owner_stats["queue_wait_p50_ms"],
            "queue_wait_p95_ms": owner_stats["queue_wait_p95_ms"],
            "accepted_clients": owner_stats["accepted_clients"],
            "owner_stopped": owner_stats["stopped"],
            "elapsed_seconds": elapsed,
            "games_per_second": games_per_second,
            "decisions_per_second": decisions / elapsed,
            "maximum_actor_peak_rss_kb": max(
                summary["peak_rss_kb"] for _, _, summary in completed
            ),
            "resource_gates": resource_gates,
            "runtime": runtime_snapshot(),
        },
        "admission": {
            "complete": True,
            "games": config["games"],
            "pairs": config["pairs"],
            "decisions": decisions,
            "quarantined_games": 0,
            "terminal_games": dict(sorted(terminals.items())),
            "value_target": "complete_terminal_return_actor_perspective",
            "policy_target": "full_root_visit_distribution",
            "belief_target": "absent",
        },
        "training_shard": training_shard,
        "games": games,
    }
    manifest["manifest_sha256"] = semantic_sha256(manifest)
    manifest_path = building / "manifest.json"
    descriptor = os.open(
        manifest_path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600
    )
    with os.fdopen(descriptor, "w", encoding="utf-8") as target:
        target.write(json.dumps(manifest, ensure_ascii=False, indent=2, sort_keys=True))
        target.write("\n")
    manifest_path.chmod(0o600)
    output.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
    output.parent.chmod(0o700)
    os.rename(building, output)
    return manifest
