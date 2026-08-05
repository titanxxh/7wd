from __future__ import annotations

import hashlib
import json
import os
import stat
import subprocess
import threading
import time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

from .bundle import (
    ACTION_COUNT,
    INFORMATION_STATE_SIZE,
    RAPID_SEARCH_CONTRACT,
    SEARCH_CONTRACT,
    load_bundle,
)
from .gpu_owner import GpuInferenceOwner
from .sampling import SelfPlayReference, SelfPlayWindowSampler
from .runtime import runtime_snapshot
from .split import RUN_SEED, SplitError, semantic_sha256, splitmix64


SELF_PLAY_GAME_CONTRACT_ID = "neural-search-self-play-game-v1"
SELF_PLAY_GENERATION_CONTRACT_ID = "neural-search-self-play-generation-v1"
SELF_PLAY_ROOT_DOMAIN = 0x53454C46504C4159
FULL_GENERATION_GAMES = 256


class SelfPlayError(RuntimeError):
    pass


def _new_private_binary(path: Path):
    descriptor = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
    return os.fdopen(descriptor, "wb")


def _binary_descriptor(path: Path, *, dtype: str, shape: list[int], digest) -> dict[str, object]:
    path.chmod(0o600)
    return {
        "file": path.name,
        "dtype": dtype,
        "shape": shape,
        "bytes": path.stat().st_size,
        "sha256": digest.hexdigest(),
    }


def derive_self_play_root(
    collection_generation: int, pair_index: int, *, run_seed: int = RUN_SEED
) -> int:
    if collection_generation < 1 or pair_index < 0:
        raise SelfPlayError("self-play generation and pair index are invalid")
    value = splitmix64(run_seed ^ SELF_PLAY_ROOT_DOMAIN)
    value = splitmix64(value ^ collection_generation)
    return splitmix64(value ^ pair_index)


def self_play_schedule(
    collection_generation: int, game_count: int = FULL_GENERATION_GAMES
) -> tuple[tuple[int, int, int], ...]:
    if game_count < 2 or game_count % 2:
        raise SelfPlayError("self-play game count must be positive and even")
    schedule = []
    for pair_index in range(game_count // 2):
        root_seed = derive_self_play_root(collection_generation, pair_index)
        schedule.append((pair_index, 0, root_seed))
        schedule.append((pair_index, 1, root_seed))
    return tuple(schedule)


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as source:
        while chunk := source.read(1024 * 1024):
            digest.update(chunk)
    return digest.hexdigest()


def validate_self_play_game(
    path: Path, *, expected_policy_hash: str, expected_root_seed: int, expected_seat_swap: int
) -> dict[str, object]:
    if (
        not path.is_file()
        or path.is_symlink()
        or stat.S_IMODE(path.stat().st_mode) != 0o600
    ):
        raise SelfPlayError("self-play game is missing, symlinked, or exposed")
    with path.open(encoding="utf-8") as source:
        try:
            header = json.loads(next(source))
        except (StopIteration, json.JSONDecodeError) as error:
            raise SelfPlayError("self-play game has no valid header") from error
        if (
            header.get("kind") != "header"
            or header.get("contract_id") != SELF_PLAY_GAME_CONTRACT_ID
            or header.get("policy_hash") != expected_policy_hash
            or header.get("root_seed") != expected_root_seed
            or header.get("seat_swap") != expected_seat_swap
            or header.get("search_contract") != RAPID_SEARCH_CONTRACT["id"]
        ):
            raise SelfPlayError("self-play game header contract differs")
        decision_count = 0
        branching_count = 0
        terminal = None
        for line in source:
            try:
                row = json.loads(line)
            except json.JSONDecodeError as error:
                raise SelfPlayError("self-play game contains invalid JSON") from error
            if row.get("kind") == "terminal":
                if terminal is not None:
                    raise SelfPlayError("self-play game contains multiple terminals")
                terminal = row
                continue
            if terminal is not None or row.get("kind") != "decision":
                raise SelfPlayError("self-play game contains data after terminal")
            legal = row.get("legal_action_ids")
            root_actions = row.get("root_actions")
            if (
                row.get("decision_index") != decision_count
                or row.get("actor") not in (0, 1)
                or not isinstance(row.get("information_state"), list)
                or len(row["information_state"]) != INFORMATION_STATE_SIZE
                or not isinstance(legal, list)
                or not legal
                or legal != sorted(set(legal))
                or legal != [action.get("action") for action in root_actions]
                or any(action < 0 or action >= ACTION_COUNT for action in legal)
                or sum(action.get("visits", -1) for action in root_actions)
                != SEARCH_CONTRACT["simulations"]
                or row.get("chosen_action_id") not in legal
            ):
                raise SelfPlayError(
                    f"self-play decision contract differs at {decision_count}"
                )
            expected_temperature = 1.0 if branching_count < 24 else 0.25
            if row.get("temperature") != expected_temperature:
                raise SelfPlayError("self-play temperature schedule differs")
            if len(legal) > 1:
                if row.get("branching_index") != branching_count:
                    raise SelfPlayError("self-play branching index differs")
                branching_count += 1
            decision_count += 1
        if (
            terminal is None
            or terminal.get("root_seed") != expected_root_seed
            or terminal.get("seat_swap") != expected_seat_swap
            or terminal.get("player_decisions") != decision_count
            or terminal.get("search_decisions") != decision_count
            or terminal.get("branching_choices") != branching_count
            or terminal.get("terminal_reason")
            not in {"civilian", "military", "science", "political", "draw"}
            or not isinstance(terminal.get("returns"), list)
            or len(terminal["returns"]) != 2
            or any(value < -1 or value > 1 for value in terminal["returns"])
        ):
            raise SelfPlayError("self-play terminal contract differs")
    return {
        "root_seed": expected_root_seed,
        "seat_swap": expected_seat_swap,
        "decisions": decision_count,
        "branching_choices": branching_count,
        "terminal_reason": terminal["terminal_reason"],
        "returns": terminal["returns"],
        "transcript_hash": terminal["transcript_hash"],
        "bytes": path.stat().st_size,
        "sha256": _sha256_file(path),
    }


def _build_training_shard(
    building: Path, games: list[dict[str, object]]
) -> dict[str, object]:
    import numpy as np

    names = {
        "information_state": "information_state.i16",
        "actor": "actor.i8",
        "terminal_return": "terminal_return.i8",
        "visit_offsets": "visit_offsets.i64",
        "visit_actions": "visit_actions.i32",
        "visit_counts": "visit_counts.u16",
    }
    paths = {name: building / filename for name, filename in names.items()}
    digests = {name: hashlib.sha256() for name in names}
    row_count = 0
    visit_count = 0
    game_rows = []
    with (
        _new_private_binary(paths["information_state"]) as information_target,
        _new_private_binary(paths["actor"]) as actor_target,
        _new_private_binary(paths["terminal_return"]) as return_target,
        _new_private_binary(paths["visit_offsets"]) as offset_target,
        _new_private_binary(paths["visit_actions"]) as action_target,
        _new_private_binary(paths["visit_counts"]) as count_target,
    ):
        initial = np.asarray([0], dtype="<i8").tobytes()
        offset_target.write(initial)
        digests["visit_offsets"].update(initial)
        for game in games:
            path = building / game["file"]
            rows = [json.loads(line) for line in path.read_text().splitlines()]
            decisions = rows[1:-1]
            terminal = rows[-1]
            start = row_count
            actors = []
            for decision in decisions:
                state = np.asarray(decision["information_state"], dtype="<i2")
                actor = int(decision["actor"])
                roots = decision["root_actions"]
                actions = np.asarray([root["action"] for root in roots], dtype="<i4")
                visits = np.asarray([root["visits"] for root in roots], dtype="<u2")
                if state.shape != (INFORMATION_STATE_SIZE,) or int(visits.sum()) != 256:
                    raise SelfPlayError("self-play training shard row is invalid")
                visit_count += len(roots)
                payloads = {
                    "information_state": state.tobytes(),
                    "actor": np.asarray([actor], dtype="i1").tobytes(),
                    "visit_actions": actions.tobytes(),
                    "visit_counts": visits.tobytes(),
                    "visit_offsets": np.asarray([visit_count], dtype="<i8").tobytes(),
                }
                information_target.write(payloads["information_state"])
                actor_target.write(payloads["actor"])
                action_target.write(payloads["visit_actions"])
                count_target.write(payloads["visit_counts"])
                offset_target.write(payloads["visit_offsets"])
                for name, payload in payloads.items():
                    digests[name].update(payload)
                actors.append(actor)
                row_count += 1
            returns = terminal["returns"]
            targets = np.asarray([returns[actor] for actor in actors], dtype="i1")
            if any(float(value) not in (-1.0, 0.0, 1.0) for value in targets):
                raise SelfPlayError("self-play terminal return target is invalid")
            payload = targets.tobytes()
            return_target.write(payload)
            digests["terminal_return"].update(payload)
            game_rows.append(
                {
                    "pair_index": game["pair_index"],
                    "seat_swap": game["seat_swap"],
                    "root_seed": game["root_seed"],
                    "row_start": start,
                    "decisions": len(decisions),
                }
            )
    files = {
        "information_state": _binary_descriptor(
            paths["information_state"],
            dtype="int16-le",
            shape=[row_count, INFORMATION_STATE_SIZE],
            digest=digests["information_state"],
        ),
        "actor": _binary_descriptor(
            paths["actor"], dtype="int8", shape=[row_count], digest=digests["actor"]
        ),
        "terminal_return": _binary_descriptor(
            paths["terminal_return"],
            dtype="int8",
            shape=[row_count],
            digest=digests["terminal_return"],
        ),
        "visit_offsets": _binary_descriptor(
            paths["visit_offsets"],
            dtype="int64-le",
            shape=[row_count + 1],
            digest=digests["visit_offsets"],
        ),
        "visit_actions": _binary_descriptor(
            paths["visit_actions"],
            dtype="int32-le",
            shape=[visit_count],
            digest=digests["visit_actions"],
        ),
        "visit_counts": _binary_descriptor(
            paths["visit_counts"],
            dtype="uint16-le",
            shape=[visit_count],
            digest=digests["visit_counts"],
        ),
    }
    return {
        "id": "neural-search-self-play-memmap-v1",
        "rows": row_count,
        "visit_entries": visit_count,
        "files": files,
        "games": game_rows,
        "policy_target": "visit_count_divided_by_256",
        "value_target": "terminal_return_for_actor",
    }


class MappedSelfPlayGeneration:
    def __init__(self, root: Path, *, verify_hashes: bool = False) -> None:
        import numpy as np

        self.root = Path(root).resolve()
        manifest_path = self.root / "manifest.json"
        if not manifest_path.is_file() or manifest_path.is_symlink():
            raise SelfPlayError("self-play generation manifest is missing or symlinked")
        self.manifest = json.loads(manifest_path.read_text())
        claimed = self.manifest.get("manifest_sha256")
        identity = {
            key: value for key, value in self.manifest.items() if key != "manifest_sha256"
        }
        if claimed != semantic_sha256(identity):
            raise SelfPlayError("self-play generation manifest SHA256 differs")
        shard = self.manifest["training_shard"]
        rows = int(shard["rows"])
        visits = int(shard["visit_entries"])
        files = shard["files"]
        for descriptor in files.values():
            path = self.root / descriptor["file"]
            if (
                not path.is_file()
                or path.is_symlink()
                or stat.S_IMODE(path.stat().st_mode) != 0o600
                or path.stat().st_size != descriptor["bytes"]
                or verify_hashes
                and _sha256_file(path) != descriptor["sha256"]
            ):
                raise SelfPlayError("self-play training shard file differs")
        self.information_state = np.memmap(
            self.root / files["information_state"]["file"],
            dtype="<i2",
            mode="r",
            shape=(rows, INFORMATION_STATE_SIZE),
        )
        self.actor = np.memmap(
            self.root / files["actor"]["file"], dtype="i1", mode="r", shape=(rows,)
        )
        self.terminal_return = np.memmap(
            self.root / files["terminal_return"]["file"],
            dtype="i1",
            mode="r",
            shape=(rows,),
        )
        self.visit_offsets = np.memmap(
            self.root / files["visit_offsets"]["file"],
            dtype="<i8",
            mode="r",
            shape=(rows + 1,),
        )
        self.visit_actions = np.memmap(
            self.root / files["visit_actions"]["file"],
            dtype="<i4",
            mode="r",
            shape=(visits,),
        )
        self.visit_counts = np.memmap(
            self.root / files["visit_counts"]["file"],
            dtype="<u2",
            mode="r",
            shape=(visits,),
        )

    def policy_batch(self, rows) -> tuple[object, object, object]:
        import numpy as np

        indices = np.asarray(rows, dtype=np.int64)
        if indices.ndim != 1 or len(indices) < 1 or np.any(indices < 0) or np.any(indices >= len(self.actor)):
            raise SelfPlayError("self-play batch rows are invalid")
        information = np.asarray(self.information_state[indices], dtype=np.float32)
        legal_mask = np.zeros((len(indices), ACTION_COUNT), dtype=np.bool_)
        visit_distribution = np.zeros((len(indices), ACTION_COUNT), dtype=np.float32)
        for batch_index, row in enumerate(indices):
            start = int(self.visit_offsets[row])
            end = int(self.visit_offsets[row + 1])
            actions = self.visit_actions[start:end]
            counts = self.visit_counts[start:end]
            legal_mask[batch_index, actions] = True
            visit_distribution[batch_index, actions] = counts.astype(np.float32) / 256.0
        if not np.allclose(visit_distribution.sum(axis=1), 1.0):
            raise SelfPlayError("self-play mapped visits do not sum to one")
        return information, legal_mask, visit_distribution

    def batch(self, rows) -> tuple[object, object, object, object]:
        import numpy as np

        indices = np.asarray(rows, dtype=np.int64)
        policy = self.policy_batch(indices)
        returns = np.asarray(self.terminal_return[indices], dtype=np.float32)
        return *policy, returns


class MappedSelfPlayWindow:
    def __init__(self, roots: list[Path], *, verify_hashes: bool = False) -> None:
        import numpy as np

        self._np = np
        self.generations = {
            int(mapped.manifest["collection_generation"]): mapped
            for mapped in (
                MappedSelfPlayGeneration(root, verify_hashes=verify_hashes)
                for root in roots
            )
        }
        if len(self.generations) != len(roots):
            raise SelfPlayError("self-play window generations must be unique")
        generation_games = {
            generation: tuple(
                (int(game["row_start"]), int(game["decisions"]))
                for game in mapped.manifest["training_shard"]["games"]
            )
            for generation, mapped in self.generations.items()
        }
        self.sampler = SelfPlayWindowSampler(generation_games)

    def batch(self, references: tuple[SelfPlayReference, ...]):
        np = self._np
        if not references:
            raise SelfPlayError("self-play window batch cannot be empty")
        count = len(references)
        information = np.empty((count, INFORMATION_STATE_SIZE), dtype=np.float32)
        legal_mask = np.empty((count, ACTION_COUNT), dtype=np.bool_)
        visits = np.empty((count, ACTION_COUNT), dtype=np.float32)
        returns = np.empty((count,), dtype=np.float32)
        grouped: dict[int, list[tuple[int, int]]] = {}
        for output_index, reference in enumerate(references):
            grouped.setdefault(reference.generation, []).append(
                (output_index, reference.row)
            )
        for generation, items in grouped.items():
            mapped = self.generations.get(generation)
            if mapped is None:
                raise SelfPlayError("self-play reference is outside the active window")
            batch = mapped.batch([row for _, row in items])
            for local, (output_index, _) in enumerate(items):
                information[output_index] = batch[0][local]
                legal_mask[output_index] = batch[1][local]
                visits[output_index] = batch[2][local]
                returns[output_index] = batch[3][local]
        return information, legal_mask, visits, returns

    def policy_batch(self, references: tuple[SelfPlayReference, ...]):
        np = self._np
        if not references:
            raise SelfPlayError("self-play window policy batch cannot be empty")
        count = len(references)
        information = np.empty((count, INFORMATION_STATE_SIZE), dtype=np.float32)
        legal_mask = np.empty((count, ACTION_COUNT), dtype=np.bool_)
        visits = np.empty((count, ACTION_COUNT), dtype=np.float32)
        grouped: dict[int, list[tuple[int, int]]] = {}
        for output_index, reference in enumerate(references):
            grouped.setdefault(reference.generation, []).append(
                (output_index, reference.row)
            )
        for generation, items in grouped.items():
            mapped = self.generations.get(generation)
            if mapped is None:
                raise SelfPlayError(
                    "self-play policy reference is outside the active window"
                )
            batch = mapped.policy_batch([row for _, row in items])
            for local, (output_index, _) in enumerate(items):
                information[output_index] = batch[0][local]
                legal_mask[output_index] = batch[1][local]
                visits[output_index] = batch[2][local]
        return information, legal_mask, visits


class _OwnerThread:
    def __init__(self, owner: GpuInferenceOwner) -> None:
        self.owner = owner
        self.result = None
        self.error = None
        self.thread = threading.Thread(target=self._run)

    def _run(self) -> None:
        try:
            self.result = self.owner.serve()
        except BaseException as error:
            self.error = error

    def start(self) -> None:
        import time

        self.thread.start()
        deadline = time.monotonic() + 10
        while not self.owner.socket_path.exists():
            if not self.thread.is_alive():
                raise SelfPlayError(f"GPU owner failed before ready: {self.error}")
            if time.monotonic() >= deadline:
                raise SelfPlayError("GPU owner did not become ready")
            time.sleep(0.01)

    def join(self) -> dict[str, object]:
        self.thread.join(timeout=60)
        if self.thread.is_alive() or self.error is not None:
            raise SelfPlayError(f"GPU owner did not stop cleanly: {self.error}")
        return self.result

    def stop(self) -> None:
        self.owner.stop()


def generate_self_play_generation(
    *,
    runner: Path,
    bundle_root: Path,
    output: Path,
    collection_generation: int,
    actor_count: int,
    game_count: int = FULL_GENERATION_GAMES,
    use_bfloat16: bool = False,
    actor_timeout_seconds: int = 900,
    progress=None,
) -> dict[str, object]:
    runner = Path(runner).resolve()
    bundle_root = Path(bundle_root).resolve()
    output = Path(output).resolve()
    if not runner.is_file() or runner.is_symlink():
        raise SelfPlayError("self-play runner is missing or symlinked")
    if actor_count not in (8, 12, 16) and game_count == FULL_GENERATION_GAMES:
        raise SelfPlayError("full generation actor count must be 8, 12, or 16")
    if actor_count < 1 or actor_count > game_count:
        raise SelfPlayError("self-play actor count is invalid")
    if output.exists():
        raise SelfPlayError("self-play generation output already exists")
    bundle_manifest = load_bundle(bundle_root)
    expected_collection = bundle_manifest["training"]["generation"] + 1
    if collection_generation != expected_collection:
        raise SelfPlayError("self-play collection generation does not follow its bundle")
    schedule = self_play_schedule(collection_generation, game_count)
    started = time.monotonic()
    building = output.with_name(f"{output.name}.building-{os.getpid()}")
    if building.exists():
        raise SelfPlayError("stale self-play generation build root exists")
    games_root = building / "games"
    games_root.mkdir(parents=True, mode=0o700)
    building.chmod(0o700)
    games_root.chmod(0o700)
    socket_path = Path(f"/tmp/duel-gpu-owner-{os.getpid()}-{collection_generation}.sock")
    owner = GpuInferenceOwner(
        socket_path=socket_path,
        model_path=bundle_root / bundle_manifest["model"]["file"],
        expected_clients=game_count,
        use_bfloat16=use_bfloat16,
        maximum_batch_size=actor_count,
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
            timeout=actor_timeout_seconds,
        )
        if result.returncode:
            raise SelfPlayError(
                f"self-play actor failed for pair {pair_index}/{seat_swap}: "
                f"stdout={result.stdout!r} stderr={result.stderr!r}"
            )
        summary = json.loads(result.stdout)
        if not summary.get("ok"):
            raise SelfPlayError("self-play actor did not return ok")
        return item, relative, summary

    completed = []
    actor_error = None
    with ThreadPoolExecutor(max_workers=actor_count) as executor:
        futures = [executor.submit(run_game, item) for item in schedule]
        for future in as_completed(futures):
            try:
                completed.append(future.result())
                if progress is not None:
                    progress(len(completed), game_count)
            except BaseException as error:
                actor_error = error
                break
    if actor_error is not None:
        owner_thread.stop()
    owner_stats = owner_thread.join()
    if actor_error is not None or len(completed) != game_count:
        raise SelfPlayError(
            f"self-play generation is incomplete: {actor_error}; "
            f"completed={len(completed)}/{game_count}"
        )
    if (
        owner_stats["accepted_clients"] != game_count
        or owner_stats["stopped"]
    ):
        raise SelfPlayError("GPU owner did not serve the complete actor set")
    games = []
    terminals = Counter()
    decisions = 0
    for item, relative, summary in sorted(completed):
        pair_index, seat_swap, root_seed = item
        validated = validate_self_play_game(
            building / relative,
            expected_policy_hash=bundle_manifest["bundle_sha256"],
            expected_root_seed=root_seed,
            expected_seat_swap=seat_swap,
        )
        if summary["player_decisions"] != validated["decisions"]:
            raise SelfPlayError("self-play actor summary and game differ")
        terminals[validated["terminal_reason"]] += 1
        decisions += validated["decisions"]
        games.append(
            {
                "pair_index": pair_index,
                "file": str(relative),
                **validated,
            }
        )
    training_shard = _build_training_shard(building, games)
    if training_shard["rows"] != decisions:
        raise SelfPlayError("self-play training shard decision count differs")
    elapsed = time.monotonic() - started
    manifest: dict[str, object] = {
        "contract_id": SELF_PLAY_GENERATION_CONTRACT_ID,
        "schema_version": 1,
        "run_seed": RUN_SEED,
        "collection_generation": collection_generation,
        "source_bundle_sha256": bundle_manifest["bundle_sha256"],
        "source_model_generation": bundle_manifest["training"]["generation"],
        "search": RAPID_SEARCH_CONTRACT,
        "sampling": {
            "root_derivation": "domain-separated-splitmix64-v1",
            "symmetric_pairs": game_count // 2,
            "temperature": {"first_branching_choices": 24, "early": 1.0, "late": 0.25},
        },
        "execution": {
            "actor_count": actor_count,
            "single_gpu_owner": True,
            "use_bfloat16": use_bfloat16,
            "inference_requests": owner_stats["requests"],
            "inference_batches": owner_stats["batches"],
            "maximum_observed_batch_size": owner_stats["maximum_batch_size"],
            "mean_batch_size": owner_stats["mean_batch_size"],
            "queue_wait_p50_ms": owner_stats["queue_wait_p50_ms"],
            "queue_wait_p95_ms": owner_stats["queue_wait_p95_ms"],
            "accepted_clients": owner_stats["accepted_clients"],
            "owner_stopped": owner_stats["stopped"],
            "elapsed_seconds": elapsed,
            "games_per_second": game_count / elapsed,
            "decisions_per_second": decisions / elapsed,
            "maximum_actor_peak_rss_kb": max(
                summary["peak_rss_kb"] for _, _, summary in completed
            ),
            "runtime": runtime_snapshot(),
        },
        "admission": {
            "complete": True,
            "games": game_count,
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
    descriptor = os.open(manifest_path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
    with os.fdopen(descriptor, "w", encoding="utf-8") as target:
        target.write(json.dumps(manifest, ensure_ascii=False, indent=2, sort_keys=True))
        target.write("\n")
    manifest_path.chmod(0o600)
    output.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
    output.parent.chmod(0o700)
    os.rename(building, output)
    return manifest
