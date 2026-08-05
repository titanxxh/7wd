from __future__ import annotations

import json
import os
import stat
import subprocess
import time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

from .bundle import RAPID_SEARCH_CONTRACT, load_bundle
from .gpu_owner import GpuInferenceOwner
from .paired_outcome_policy import (
    CANDIDATE_LOCK_CONTRACT_ID,
    EXPECTED_PARENT_BUNDLE_SHA256,
    EXPECTED_PARENT_MODEL_STATE_SHA256,
    EXPECTED_PARENT_POLICY_SHA256,
    EXPECTED_BGA_SPLIT_SHA256,
    EXPECTED_DEMONSTRATION_SHA256,
    EXPECTED_FROZEN_VALUE_STATE_SHA256,
    EXPECTED_V27_MANIFEST_SHA256,
    RUN_SEED,
    private_regular_file,
    sha256_file,
)
from .runtime import runtime_snapshot
from .selfplay import (
    _OwnerThread,
    _build_training_shard,
    _sha256_file,
    derive_self_play_root,
    validate_self_play_game,
)
from .split import semantic_sha256


CONTRACT_ID = "rapid-v28-paired-outcome-audit-corpus-v1"
SCHEMA_VERSION = 1
COLLECTION_TOKEN = 29
PAIR_COUNT = 64
GAME_COUNT = 128
ACTOR_COUNT = 16
EXPECTED_RUNNER_SHA256 = (
    "35509ffb0a0de099ec0ea8edf48c4f16a3ea8c1f1c1add6937298799a189c611"
)
FIRST_GAME_DEADLINE_SECONDS = 180
TOTAL_DEADLINE_SECONDS = 1_200
MINIMUM_GAMES_PER_SECOND = 0.10
MAXIMUM_QUEUE_WAIT_P95_MS = 10.0
RESERVED_EVALUATION_RANGES = ((40_000, 48_192), (60_000, 61_536))


class PairedOutcomeCollectionError(RuntimeError):
    pass


def root_schedule() -> tuple[tuple[int, int, int], ...]:
    schedule = []
    for pair_index in range(PAIR_COUNT):
        root_seed = derive_self_play_root(
            COLLECTION_TOKEN, pair_index, run_seed=RUN_SEED
        )
        schedule.append((pair_index, 0, root_seed))
        schedule.append((pair_index, 1, root_seed))
    return tuple(schedule)


def root_collision_proof() -> dict[str, object]:
    audit = {item[2] for item in root_schedule()}
    token_27 = {
        derive_self_play_root(27, pair, run_seed=RUN_SEED)
        for pair in range(64)
    }
    token_28 = {
        derive_self_play_root(28, pair, run_seed=RUN_SEED)
        for pair in range(128)
    }
    historical = {
        derive_self_play_root(generation, pair, run_seed=20260803)
        for generation in range(1, 5)
        for pair in range(128)
    }
    reserved_collision = sorted(
        root
        for root in audit
        if any(lower <= root < upper for lower, upper in RESERVED_EVALUATION_RANGES)
    )
    proof = {
        "audit_unique_roots": len(audit),
        "historical_unique_roots": len(historical),
        "token_27_unique_roots": len(token_27),
        "token_28_unique_roots": len(token_28),
        "audit_historical_intersection": len(audit & historical),
        "audit_token_27_intersection": len(audit & token_27),
        "audit_token_28_intersection": len(audit & token_28),
        "reserved_evaluation_intersection": len(reserved_collision),
    }
    proof["passed"] = all(
        (
            proof["audit_unique_roots"] == PAIR_COUNT,
            proof["historical_unique_roots"] == 512,
            proof["token_27_unique_roots"] == 64,
            proof["token_28_unique_roots"] == 128,
            proof["audit_historical_intersection"] == 0,
            proof["audit_token_27_intersection"] == 0,
            proof["audit_token_28_intersection"] == 0,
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
        raise PairedOutcomeCollectionError(
            "paired-outcome audit collection requires clean source"
        )
    return {"source_commit": commit, "clean_worktree": True}


def validate_candidate_lock(
    path: Path, *, source_commit: str
) -> tuple[dict[str, object], str]:
    path = Path(path).resolve()
    private_regular_file(path)
    file_sha256 = sha256_file(path)
    lock = json.loads(path.read_text(encoding="utf-8"))
    claimed = lock.get("candidate_lock_sha256")
    identity = {
        key: value
        for key, value in lock.items()
        if key != "candidate_lock_sha256"
    }
    if (
        claimed != semantic_sha256(identity)
        or lock.get("contract_id") != CANDIDATE_LOCK_CONTRACT_ID
        or lock.get("schema_version") != SCHEMA_VERSION
        or lock.get("source_commit") != source_commit
        or lock.get("run_seed") != RUN_SEED
        or lock.get("selected_update") != 16
        or lock.get("parent_bundle_sha256")
        != EXPECTED_PARENT_BUNDLE_SHA256
        or lock.get("parent_model_state_sha256")
        != EXPECTED_PARENT_MODEL_STATE_SHA256
        or lock.get("v27_collection_sha256")
        != EXPECTED_V27_MANIFEST_SHA256
        or lock.get("demonstration_sha256")
        != EXPECTED_DEMONSTRATION_SHA256
        or lock.get("bga_split_sha256") != EXPECTED_BGA_SPLIT_SHA256
        or lock.get("value_state_sha256")
        != EXPECTED_FROZEN_VALUE_STATE_SHA256
        or lock.get("candidate_file") != "policy.ts"
        or lock.get("candidate_scope")
        != "private-provisional-audit-only-not-a-bundle"
        or lock.get("regression_gates", {}).get("passed") is not True
        or lock.get("reproducible") is not True
    ):
        raise PairedOutcomeCollectionError(
            "paired-outcome candidate lock identity differs"
        )
    policy = path.parent / "policy.ts"
    private_regular_file(policy)
    if sha256_file(policy) != lock.get("candidate_policy_sha256"):
        raise PairedOutcomeCollectionError(
            "paired-outcome locked candidate policy differs"
        )
    return lock, file_sha256


def _validate_runner(path: Path) -> str:
    path = Path(path).resolve()
    if (
        not path.is_file()
        or path.is_symlink()
        or not (stat.S_IMODE(path.stat().st_mode) & 0o111)
    ):
        raise PairedOutcomeCollectionError(
            "paired-outcome audit runner is missing, symlinked, or not executable"
        )
    digest = _sha256_file(path)
    if digest != EXPECTED_RUNNER_SHA256:
        raise PairedOutcomeCollectionError(
            "paired-outcome audit runner identity differs"
        )
    return digest


def collect_paired_outcome_audit_corpus(
    *,
    root: Path,
    runner: Path,
    bundle_root: Path,
    candidate_lock_path: Path,
    output: Path,
    progress=None,
) -> dict[str, object]:
    root = Path(root).resolve()
    runner = Path(runner).resolve()
    bundle_root = Path(bundle_root).resolve()
    output = Path(output).resolve()
    if output.exists():
        raise PairedOutcomeCollectionError(
            "paired-outcome audit collection output already exists"
        )
    source = source_identity(root)
    candidate_lock, candidate_lock_file_sha256 = validate_candidate_lock(
        candidate_lock_path, source_commit=str(source["source_commit"])
    )
    runner_sha256 = _validate_runner(runner)
    bundle = load_bundle(bundle_root)
    if (
        bundle.get("bundle_sha256") != EXPECTED_PARENT_BUNDLE_SHA256
        or bundle.get("model", {}).get("sha256")
        != EXPECTED_PARENT_POLICY_SHA256
    ):
        raise PairedOutcomeCollectionError(
            "paired-outcome audit parent identity differs"
        )
    collision = root_collision_proof()
    if not collision["passed"]:
        raise PairedOutcomeCollectionError(
            "paired-outcome audit root domains collide"
        )
    schedule = root_schedule()
    schedule_sha256 = semantic_sha256(
        [
            {"pair_index": pair, "seat_swap": seat, "root_seed": seed}
            for pair, seat, seed in schedule
        ]
    )
    started = time.monotonic()
    building = output.with_name(f"{output.name}.building-{os.getpid()}")
    if building.exists():
        raise PairedOutcomeCollectionError(
            "stale paired-outcome audit build root exists"
        )
    games_root = building / "games"
    games_root.mkdir(parents=True, mode=0o700)
    building.chmod(0o700)
    games_root.chmod(0o700)
    socket_path = Path(f"/tmp/duel-v28-owner-{os.getpid()}-{COLLECTION_TOKEN}.sock")
    owner = GpuInferenceOwner(
        socket_path=socket_path,
        model_path=bundle_root / bundle["model"]["file"],
        expected_clients=GAME_COUNT,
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
            raise PairedOutcomeCollectionError(
                f"paired-outcome audit actor failed for {pair_index}/{seat_swap}: "
                f"stdout={result.stdout!r} stderr={result.stderr!r}"
            )
        try:
            summary = json.loads(result.stdout)
        except json.JSONDecodeError as error:
            raise PairedOutcomeCollectionError(
                "paired-outcome audit actor returned invalid JSON"
            ) from error
        if not summary.get("ok"):
            raise PairedOutcomeCollectionError(
                "paired-outcome audit actor did not return ok"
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
                    progress(len(completed), GAME_COUNT, time.monotonic() - started)
            except BaseException as error:
                actor_error = error
                break
    if actor_error is not None:
        owner_thread.stop()
    owner_stats = owner_thread.join()
    if actor_error is not None or len(completed) != GAME_COUNT:
        raise PairedOutcomeCollectionError(
            f"paired-outcome audit collection incomplete: {actor_error}; "
            f"completed={len(completed)}/{GAME_COUNT}"
        )
    if owner_stats["accepted_clients"] != GAME_COUNT or owner_stats["stopped"]:
        raise PairedOutcomeCollectionError(
            "paired-outcome audit GPU owner did not serve the complete actor set"
        )
    games = []
    terminals = Counter()
    decisions = 0
    for item, relative, summary in sorted(completed):
        pair_index, seat_swap, root_seed = item
        if stat.S_IMODE((building / relative).stat().st_mode) != 0o600:
            raise PairedOutcomeCollectionError(
                "paired-outcome audit raw game is exposed"
            )
        validated = validate_self_play_game(
            building / relative,
            expected_policy_hash=bundle["bundle_sha256"],
            expected_root_seed=root_seed,
            expected_seat_swap=seat_swap,
        )
        if summary["player_decisions"] != validated["decisions"]:
            raise PairedOutcomeCollectionError(
                "paired-outcome audit actor summary and game differ"
            )
        terminals[validated["terminal_reason"]] += 1
        decisions += validated["decisions"]
        games.append({"pair_index": pair_index, "file": str(relative), **validated})
    training_shard = _build_training_shard(building, games)
    if training_shard["rows"] != decisions:
        raise PairedOutcomeCollectionError(
            "paired-outcome audit training shard decision count differs"
        )
    elapsed = time.monotonic() - started
    games_per_second = GAME_COUNT / elapsed
    resource_gates = {
        "first_game": (
            first_game_seconds is not None
            and first_game_seconds < FIRST_GAME_DEADLINE_SECONDS
        ),
        "total_deadline": elapsed < TOTAL_DEADLINE_SECONDS,
        "games_per_second": games_per_second >= MINIMUM_GAMES_PER_SECOND,
        "accepted_clients": owner_stats["accepted_clients"] == GAME_COUNT,
        "maximum_batch_size": owner_stats["maximum_batch_size"] == ACTOR_COUNT,
        "queue_wait_p95": (
            owner_stats["queue_wait_p95_ms"] < MAXIMUM_QUEUE_WAIT_P95_MS
        ),
        "owner_not_stopped": not owner_stats["stopped"],
    }
    resource_gates["passed"] = all(resource_gates.values())
    if not resource_gates["passed"]:
        raise PairedOutcomeCollectionError(
            f"paired-outcome audit resource gates failed: {resource_gates}"
        )
    manifest: dict[str, object] = {
        "contract_id": CONTRACT_ID,
        "schema_version": SCHEMA_VERSION,
        **source,
        "collection": "audit",
        "collection_token": COLLECTION_TOKEN,
        "run_seed": RUN_SEED,
        "root_schedule_sha256": schedule_sha256,
        "root_collision_proof": collision,
        "candidate_lock_sha256": candidate_lock["candidate_lock_sha256"],
        "candidate_lock_file_sha256": candidate_lock_file_sha256,
        "candidate_locked_before_collection": True,
        "collection_policy": "original-v6-parent-not-candidate",
        "source_bundle_sha256": bundle["bundle_sha256"],
        "source_policy_sha256": bundle["model"]["sha256"],
        "source_model_generation": bundle["training"]["generation"],
        "runner_sha256": runner_sha256,
        "search": RAPID_SEARCH_CONTRACT,
        "sampling": {
            "root_derivation": "domain-separated-splitmix64-v1",
            "symmetric_pairs": PAIR_COUNT,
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
            "games": GAME_COUNT,
            "pairs": PAIR_COUNT,
            "decisions": decisions,
            "quarantined_games": 0,
            "terminal_games": dict(sorted(terminals.items())),
            "value_target": "complete_terminal_return_actor_perspective",
            "chosen_action_target": "raw_sampled_action",
            "search_visit_target": "not_used_by_v28",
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
