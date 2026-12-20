"""Resumable PPO for the Greedy and OneStep stages of the ladder."""

import argparse
import json
import os
import time
from dataclasses import asdict, dataclass, replace
from pathlib import Path

import torch

from . import DEFAULT_RUN, S2_RUN
from .__main__ import emit
from .opponents import BOT_HASHES, TunedGreedy, tuned_opponent
from .optimization import TrainingFeatures, optimize, summarize, verify_sample
from .perspective import Learner
from .progress import S2_REVIEW_GAMES, Milestone, assess, s1_milestone
from .rollouts import Pool, _ladder
from .terminal_heads import TerminalHeads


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
    s1: Milestone | None = None

    @classmethod
    def for_s2(cls, board):
        return cls(horizon=S2_REVIEW_GAMES, tuned=tuned_opponent("s1"),
                   s1=s1_milestone(DEFAULT_RUN, board))

    def pilot(self):
        return replace(self, first_game=self.first_game - 10_000_000,
                       horizon=2 * self.games_per_update, snapshot_every=1)

    def rate(self, games):
        # Extending the review horizon must not restart S1's learning-rate decay.
        decay = Schedule.horizon if self.s1 else self.horizon
        factor = 1.0 - 0.9 * games / decay
        # The S2 run reduced the step after update 384. Preserve both the
        # original prefix and the 3e-5 floor when reproducing the run.
        if self.s1 and games >= 983_040:
            factor *= 0.5
        return self.learning_rate * max(0.1, factor)

    def next_batch(self, games):
        size = min(self.games_per_update, self.horizon - games)
        if size <= 0 or size % 8:
            raise ValueError("invalid training game count")
        n = max(2, 2 * round(self.one_step_games * size / (2 * self.games_per_update)))
        return size, n


def initialize(schedule, device, *, heads=TerminalHeads()):
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    torch.backends.cuda.matmul.fp32_precision = "ieee"
    torch.manual_seed(schedule.seed)
    model = Learner(heads).eval().to(device)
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


def rule_bot_hashes():
    # The optional tuned policy is determined by Greedy and the saved multipliers.
    names = ("Greedy", "OneStep")
    hashes = dict(zip(names, _ladder.reply_opponent_hashes(), strict=True))
    if any(hashes[name] != BOT_HASHES[name] for name in names):
        raise ValueError("rule opponents differ from this checkout, rebuild pyspiel")
    return hashes


def checkpoint(directory, schedule, model, optimizer, row):
    if model.policy.terminal_heads != TerminalHeads():
        raise ValueError("use TerminalTrial for non-default terminal supervision")
    # A latest update always points to complete history and transcript files.
    hashes = rule_bot_hashes()
    index = row["update"]
    if index % schedule.snapshot_every == 0:
        atomic_save(snapshot(model), directory / f"history-{index:05}.pt")
    atomic_save({
        "schedule": asdict(schedule),
        "rule_bot_hashes": hashes,
        "model": model.state_dict(),
        "optimizer": optimizer.state_dict(),
        "row": row,
    }, directory / "latest.pt")


def restore(directory, schedule, model, optimizer):
    if model.policy.terminal_heads != TerminalHeads():
        raise ValueError("use TerminalTrial for non-default terminal supervision")
    latest = directory / "latest.pt"
    log = directory / "updates.jsonl"
    base = schedule.s1
    offset = base.update if base else 0
    source = Path(base.actor).parent if base else None
    if source and directory.resolve() == source.resolve():
        raise ValueError("S2 output would overwrite S1")
    resume = latest.exists()
    if not resume and log.exists():
        raise ValueError("missing checkpoint for an existing training log")
    if resume or base:
        path = latest if resume else source / "latest.pt"
        state = torch.load(path, map_location="cpu", weights_only=True)
        if "terminal_heads" in state or "terminal_heads" in state["optimizer"]:
            raise ValueError("terminal trial checkpoint cannot resume as an official run")
        expected = schedule if resume else Schedule()
        # The original S1 checkpoints predate the optional parent milestone.
        if {"s1": None, **state["schedule"]} != asdict(expected):
            raise ValueError("resume schedule differs from the saved run")
        # A run may have stopped between evaluations. Do not wait for its
        # next scoreboard entry to detect a change in the training opponents.
        current = rule_bot_hashes()
        if resume and state.get("rule_bot_hashes") != current:
            raise ValueError("saved rule opponents missing or changed, use the original build")
        row = state["row"]
        if "learning_rate" in row and row["learning_rate"] != expected.rate(
            row["train_games"] - row["games"]
        ):
            raise ValueError("saved learning rate differs from the schedule")
        if not resume and (
            row["update"] != base.update or row["train_games"] != base.train_games
            or row["train_decisions"] != base.train_decisions
            or base.train_games != base.update * schedule.games_per_update
        ):
            raise ValueError("S1 training state does not match the milestone")
        model.load_state_dict(state["model"])
        optimizer.load_state_dict(state["optimizer"])
    else:
        row = {"update": 0, "train_games": 0, "train_decisions": 0}
        checkpoint(directory, schedule, model, optimizer, row)
    # If interrupted after replacement of latest.pt, recover its unlogged row.
    records = [] if not log.exists() else [json.loads(s) for s in log.read_text().splitlines()]
    end = offset + len(records)
    if [r["update"] for r in records] != list(range(offset + 1, end + 1)):
        raise ValueError("inconsistent update sequence")
    if end == row["update"] - 1:
        emit(log, row)
    elif end != row["update"] or (
        records and any(records[-1].get(k) != v for k, v in row.items())
    ):
        raise ValueError("training log differs from checkpoint")
    return row, load_history(directory, schedule, row["update"], state["model"] if base else None)


def load_history(directory, schedule, update, weights):
    """Read the snapshot pool without creating or repairing any training files."""
    base = schedule.s1
    offset = base.update if base else 0
    source = Path(base.actor).parent if base else None
    snapshots = {}
    for i in range(0, update + 1, schedule.snapshot_every):
        folder = source if base and i <= offset else directory
        snapshots[i] = torch.load(folder / f"history-{i:05}.pt", map_location="cpu", weights_only=True)
    if base:
        exported = torch.jit.load(base.actor, map_location="cpu").state_dict()
        check = [snapshots[offset]]
        if update == offset:
            check.append(weights)
        for weights in check:
            if weights.keys() != exported.keys() or not all(
                torch.equal(weights[k], v) for k, v in exported.items()
            ):
                raise ValueError("S1 weights differ from the verified actor")
    return snapshots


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
        if schedule.s1 and row["update"] == schedule.s1.update:
            return False  # Already evaluated under S1. Never score it against itself.
        if pilot or (row["update"] % schedule.evaluate_every and row["train_games"] < schedule.horizon):
            return False
        checks = assess(
            model, directory, board, runner, jobs, row["update"], row["train_games"], previous,
            tuned=schedule.tuned, s1=schedule.s1,
        )
        # A numerical pass still needs a review of the terminal distribution.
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
            cache = TrainingFeatures()
            matches, timing = pool.collect(
                model, schedule.first_game + done, n, one_step, snapshots, cache=cache,
                tuned=schedule.tuned, on_neural_ready=cache.prepare,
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
    parser.add_argument("--directory", type=Path)
    parser.add_argument("--stage", choices=("S1", "S2"), default="S1")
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
    if args.stage == "S2":
        if args.pilot or args.previous or args.tuned:
            parser.error("S2 continues the verified S1 run with its milestone and tuned opponent")
        schedule = Schedule.for_s2(args.board)
        directory = args.directory or S2_RUN
    else:
        schedule = Schedule(tuned=args.tuned)
        directory = args.directory or DEFAULT_RUN
    if args.pilot:
        schedule = schedule.pilot()
        directory = directory / "pilot"
    train(directory, args.board, args.runner, args.jobs, schedule,
          pilot=args.pilot, previous=args.previous)


if __name__ == "__main__":
    main()
