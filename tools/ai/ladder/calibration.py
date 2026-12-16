"""Compare rule bots with human choices. No policy updates or holdout reads."""

import hashlib
import json
import os
from collections import Counter
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import pyspiel

from tools.ai import bga_canonical as canonical


def development_games(corpus, captures):
    # The frozen live corpus calls its only non-holdout partition bc_train.
    manifest = json.loads((corpus / "manifest.json").read_text())
    digest = manifest.pop("manifest_sha256")
    if canonical.semantic_hash(manifest) != digest:
        raise ValueError("canonical manifest hash mismatch")
    source = captures / "corpus-live-source-v2.txt"
    salt = (captures / ".corpus-hmac-salt").read_bytes()
    for field, data in (
        ("source_list_sha256", source.read_bytes()),
        ("salt_sha256", salt),
        ("converter_sha256", Path(canonical.__file__).read_bytes()),
        (
            "schema_manifest_sha256",
            (canonical.ROOT / "cpp/generated/schema_manifest.json").read_bytes(),
        ),
    ):
        if hashlib.sha256(data).hexdigest() != manifest["contracts"][field]:
            raise ValueError(f"canonical contract mismatch: {field}")

    train = manifest["split"]["bc_train"]
    held = manifest["split"]["bc_holdout"]
    if set(train["game_ids"]) & set(held["game_ids"]) or set(train["group_ids"]) & set(
        held["group_ids"]
    ):
        raise ValueError("overlapping corpus partitions")
    # Resolve anonymous IDs from the frozen list before opening any capture.
    paths = {
        canonical._anonymous_ids(salt, int(table), ())["game_id"]: captures / f"{table}.json"
        for table in source.read_text().splitlines()
    }
    records = {g["game_id"]: g for g in manifest["dataset"]["games"]}
    groups = set(train["group_ids"])
    tasks = []
    for game_id in train["game_ids"]:
        record = records[game_id]
        if record["split"] != "bc_train" or record["group_id"] not in groups:
            raise ValueError("unexpected canonical game partition")
        tasks.append((record, paths[game_id], corpus / "games" / f"{game_id}.jsonl"))
    if len(tasks) != len(set(train["game_ids"])) or len(tasks) != train["counts"]["games"]:
        raise ValueError("duplicate or missing Development game")
    if sum(record["samples"] for record, _, _ in tasks) != train["counts"]["samples"]:
        raise ValueError("Development decision count mismatch")
    return digest, tasks


def _measure(task):
    record, path, rows_path = task
    data = rows_path.read_bytes()
    if hashlib.sha256(data).hexdigest() != record["dataset_sha256"]:
        raise ValueError("canonical game hash mismatch")

    # A projected tensor alone cannot initialize the engine. Reconstruct the
    # converter's first accepted witness and check every human decision against
    # the frozen projection before asking either bot to act.
    world = canonical.replay_worlds(json.loads(path.read_bytes()))[0]
    history = world["cpp"].state.history()
    game = pyspiel.load_game("seven_wonders_duel")
    state = game.new_initial_state()
    bots = {
        (name, seat): pyspiel.load_bot(f"duel_{name}", game, seat)
        for name in ("greedy", "one_step")
        for seat in range(2)
    }
    rows = map(json.loads, data.splitlines())
    row = next(rows, None)
    counts = Counter(games=1)
    for action in history:
        if not state.is_chance_node():
            actor = state.current_player()
            if row is not None and row["expert_action_id"] == action:
                legal = sorted(state.legal_actions())
                if (
                    row["game_id"] != record["game_id"]
                    or row["actor"] != actor
                    or row["legal_action_ids"] != legal
                    or action not in legal
                    or row["information_state"] != state.information_state_tensor(actor)
                ):
                    raise ValueError("canonical decision projection mismatch")
                counts["decisions"] += 1
                counts["branching"] += len(legal) > 1
                for name in ("greedy", "one_step"):
                    choice = bots[name, actor].step(state)
                    if choice not in legal:
                        raise ValueError("illegal bot action")
                    counts[name] += choice == action
                    counts[name + "_branching"] += len(legal) > 1 and choice == action
                row = next(rows, None)
            else:
                name = state.action_to_string(actor, action)
                if not (
                    name.startswith("choose_payment_symbol(")
                    or name == "skip_trigger_unprepared_conspiracy()"
                ):
                    raise ValueError("unexpected non-canonical decision")
        state.apply_action(action)
    if not state.is_terminal() or row is not None or counts["decisions"] != record["samples"]:
        raise ValueError("incomplete canonical replay")
    return counts


def _configure_worker():
    os.environ["DUEL_BOT_SERIAL"] = "1"


def calibrate(corpus, captures, jobs):
    digest, tasks = development_games(corpus, captures)
    counts = Counter()
    with ProcessPoolExecutor(max_workers=jobs, initializer=_configure_worker) as pool:
        futures = {pool.submit(_measure, task): i for i, task in enumerate(tasks)}
        for index, future in enumerate(as_completed(futures), 1):
            try:
                counts.update(future.result())
            except Exception as error:
                for pending in futures:
                    pending.cancel()
                raise ValueError(f"failed at Development game index {futures[future]}") from error
            if index % 100 == 0:
                print(f"calibration {index}/{len(tasks)}", flush=True)
    return {
        "manifest_sha256": digest,
        "partition": "bc_train",
        **counts,
        "agreement": {
            name: counts[name] / counts["decisions"] for name in ("greedy", "one_step")
        },
        "branching_agreement": {
            name: counts[name + "_branching"] / counts["branching"]
            for name in ("greedy", "one_step")
        },
    }


if __name__ == "__main__":
    import argparse
    import time

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--corpus", type=Path, default=Path("artifacts/bga-canonical/live-corpus-v2")
    )
    parser.add_argument("--captures", type=Path, default=Path("training-games/bga"))
    parser.add_argument("--jobs", type=int, default=12)
    args = parser.parse_args()
    start = time.perf_counter()
    report = calibrate(args.corpus, args.captures, args.jobs)
    report["seconds"] = time.perf_counter() - start
    print(json.dumps(report, sort_keys=True))
