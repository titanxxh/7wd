"""S1 PPO. Each completed update can be resumed before its next match or evaluation."""

import argparse
import json
import os
import time
from dataclasses import asdict, dataclass, replace
from pathlib import Path

import torch

from . import DEFAULT_RUN
from .__main__ import emit
from .opponents import TunedGreedy, tuned_opponent
from .optimization import optimize, summarize, verify_sample
from .perspective import Learner
from .progress import assess
from .rollouts import Features, Pool


@dataclass(frozen=True)
class Schedule:
    seed: int = 20261216
    first_game: int = 2026121700000
    games_per_update: int = 2560
    one_step_games: int = 10
    snapshot_every: int = 16
    evaluate_every: int = 64
    epochs: int = 4
    minibatch: int = 4096
    learning_rate: float = 3e-4
    horizon: int = 2_000_000
    tuned: TunedGreedy | None = None

    def pilot(self):
        return replace(self, first_game=self.first_game - 10_000_000,
                       horizon=2 * self.games_per_update, snapshot_every=1)

    def rate(self, games):
        # Keep a nonzero step for a rising curve at the two-million-game review.
        return self.learning_rate * max(0.1, 1.0 - 0.9 * games / self.horizon)

    def next_batch(self, games):
        size = min(self.games_per_update, self.horizon - games)
        if size <= 0 or size % 8:
            raise ValueError("invalid training game count")
        n = max(2, 2 * round(self.one_step_games * size / (2 * self.games_per_update)))
        return size, n


def initialize(schedule, device):
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    torch.backends.cuda.matmul.fp32_precision = "ieee"
    torch.manual_seed(schedule.seed)
    model = Learner().eval().to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=schedule.learning_rate, eps=1e-5,
                                 fused=next(model.parameters()).is_cuda)
    return model, optimizer


def atomic_save(data, path):
    tmp = path.with_suffix(".tmp")
    torch.save(data, tmp)
    tmp.replace(path)


def save_games(matches, path):
    tmp = path.with_suffix(".tmp")
    with tmp.open("w") as out:
        for match in matches:
            ep = match.episode
            out.write(json.dumps([
                ep.seed, ep.history, ep.returns, ep.reason, ep.difference,
                match.learner, match.opponent, match.snapshot,
            ], allow_nan=False, separators=(",", ":")) + "\n")
    tmp.replace(path)


def snapshot(model):
    return {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}


def checkpoint(directory, schedule, model, optimizer, row):
    # A latest update always points to complete history and transcript files.
    index = row["update"]
    if index % schedule.snapshot_every == 0:
        atomic_save(snapshot(model), directory / f"history-{index:05}.pt")
    atomic_save({
        "schedule": asdict(schedule),
        "model": model.state_dict(),
        "optimizer": optimizer.state_dict(),
        "row": row,
    }, directory / "latest.pt")


def restore(directory, schedule, model, optimizer):
    latest = directory / "latest.pt"
    log = directory / "updates.jsonl"
    if latest.exists():
        state = torch.load(latest, map_location="cpu", weights_only=True)
        if state["schedule"] != asdict(schedule):
            raise ValueError("resume schedule differs from the saved run")
        model.load_state_dict(state["model"])
        optimizer.load_state_dict(state["optimizer"])
        row = state["row"]
    else:
        if log.exists():
            raise ValueError("missing checkpoint for an existing training log")
        row = {"update": 0, "train_games": 0, "train_decisions": 0}
        checkpoint(directory, schedule, model, optimizer, row)
    # If interrupted after replacement of latest.pt, recover its unlogged row.
    records = [] if not log.exists() else [json.loads(s) for s in log.read_text().splitlines()]
    if [r["update"] for r in records] != list(range(1, len(records) + 1)):
        raise ValueError("inconsistent update sequence")
    if len(records) == row["update"] - 1:
        emit(log, row)
    elif len(records) != row["update"] or (
        records and any(records[-1].get(k) != v for k, v in row.items())
    ):
        raise ValueError("training log differs from checkpoint")
    snapshots = {
        i: torch.load(directory / f"history-{i:05}.pt", map_location="cpu", weights_only=True)
        for i in range(0, row["update"] + 1, schedule.snapshot_every)
    }
    return row, snapshots


def train(directory, board, runner, jobs, schedule, *, device="cuda", pilot=False, previous=None):
    directory.mkdir(exist_ok=True, parents=True)
    (directory / "episodes").mkdir(exist_ok=True)
    model, optimizer = initialize(schedule, device)
    active = next(model.parameters()).device
    if active.type == "cuda":
        free, total = torch.cuda.mem_get_info(active)
        print(json.dumps({"device": str(active), "gpu": torch.cuda.get_device_name(active),
                          "free_bytes": free, "total_bytes": total, "cpu_workers": jobs}),
              flush=True)
    row, snapshots = restore(directory, schedule, model, optimizer)

    def evaluate_due():
        if pilot or (row["update"] % schedule.evaluate_every and row["train_games"] < schedule.horizon):
            return False
        checks = assess(
            model, directory, board, runner, jobs, row["update"], row["train_games"], previous,
            tuned=schedule.tuned,
        )
        # Pause for terminal-distribution review and the two post-S1 checks.
        return all(checks.values())

    if evaluate_due() or row["train_games"] == schedule.horizon:
        return row
    with Pool(model, jobs) as pool:
        while row["train_games"] < schedule.horizon:
            start = time.monotonic()
            update = row["update"] + 1
            done = row["train_games"]
            if active.type == "cuda":
                torch.cuda.reset_peak_memory_stats(active)
            n, one_step = schedule.next_batch(done)
            rate = schedule.rate(done)
            for group in optimizer.param_groups:
                group["lr"] = rate
            cache = Features()
            matches, timing = pool.collect(
                model, schedule.first_game + done, n, one_step, snapshots, cache=cache,
                tuned=schedule.tuned,
            )
            save_games(matches, directory / "episodes" / f"{update:05}.jsonl")
            checked = verify_sample(matches, all_games=pilot and n <= 128)
            stats = summarize(matches)
            learning = time.monotonic()
            losses = optimize(
                model, optimizer, matches, schedule.seed + update,
                epochs=schedule.epochs, minibatch=schedule.minibatch, cache=cache,
            )
            row = {
                "update": update,
                "train_games": done + n,
                "train_decisions": row["train_decisions"] + losses["decisions"],
                "first_seed": schedule.first_game + done,
                "games": n,
                "learning_rate": rate,
                "verified": checked,
                "pool": stats,
                "history": sorted({m.snapshot for m in matches if m.snapshot is not None}),
                "ppo": losses,
                **timing,
                "optimization_seconds": time.monotonic() - learning,
                "update_seconds": time.monotonic() - start,
            }
            if schedule.tuned is not None:
                row["tuned_bot_hash"] = schedule.tuned.policy_hash
            if active.type == "cuda":
                row["cuda_peak_bytes"] = torch.cuda.max_memory_allocated(active)
                row["cuda_reserved_peak_bytes"] = torch.cuda.max_memory_reserved(active)
            del matches, cache
            checkpoint(directory, schedule, model, optimizer, row)
            if update % schedule.snapshot_every == 0:
                snapshots[update] = snapshot(model)
            emit(directory / "updates.jsonl", row)
            if evaluate_due():
                break
    return row


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--directory", type=Path, default=DEFAULT_RUN)
    parser.add_argument("--runner", type=Path, default=Path(os.environ.get(
        "DUEL_AI_RUNNER", "/workspace/build/duel_evaluation_runner"
    )))
    parser.add_argument("--board", type=Path, default=Path(
        os.environ.get("DUEL_LADDER_OUTPUT", "/out")
    ) / "scoreboard.jsonl")
    parser.add_argument("--previous", type=Path)
    parser.add_argument("--tuned", type=tuned_opponent, metavar="s1|PATH",
                        help="also play the S1 tuned Greedy or a saved policy")
    parser.add_argument("--jobs", type=int, default=18)
    parser.add_argument("--pilot", action="store_true", help="isolated 2-update throughput check")
    args = parser.parse_args()
    if args.jobs < 1:
        parser.error("jobs must be positive")
    schedule = Schedule(tuned=args.tuned)
    directory = args.directory
    if args.pilot:
        schedule = schedule.pilot()
        directory = directory / "pilot"
    train(directory, args.board, args.runner, args.jobs, schedule,
          pilot=args.pilot, previous=args.previous)


if __name__ == "__main__":
    main()
