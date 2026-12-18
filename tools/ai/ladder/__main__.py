"""Run S0 gates separately so benchmarks can be scheduled on an idle machine."""

import argparse
import json
import os
import time
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

from .evaluation import evaluate
from .opponents import BOTS, REFERENCE_BOTS, tuned_opponent


def emit(path, row):
    record = {"recorded_at": datetime.now(timezone.utc).isoformat(), **row}
    line = json.dumps(record, sort_keys=True, allow_nan=False)
    with path.open("a", encoding="utf-8") as out:
        out.write(line + "\n")
    print(line, flush=True)


def match(args, candidate, opponent):
    row = evaluate(args.runner, candidate, opponent, args.jobs)
    emit(args.output / "scoreboard.jsonl", row)
    return row


def baselines(args):
    rows = [
        match(args, *pair)
        for pair in (
            ("Greedy", "Random"),
            ("OneStep", "Random"),
            ("OneStep", "Greedy"),
        )
    ]
    if any(not row.get("covers_reference", True) for row in rows):
        raise RuntimeError("archived score outside the paired 95% interval")


def run_evaluation(args):
    for opponent in [*BOTS, args.tuned, *args.reference, args.previous]:
        if opponent:
            match(args, args.candidate, opponent)


def initialize(device):
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    import torch
    from .model import ActorCritic

    torch.set_num_threads(1)
    torch.manual_seed(20261216)
    torch.use_deterministic_algorithms(True)
    torch.backends.cuda.matmul.fp32_precision = "ieee"
    return ActorCritic().eval().to(device)


def benchmark(args):
    from .selfplay import REASONS, play

    for policy in ("random", "network"):
        model = initialize(args.device) if policy == "network" else None
        play(range(args.seed - args.batch, args.seed), model)
        start = time.perf_counter()
        games = 0
        counts = Counter()
        for offset in range(0, args.games, args.batch):
            first = args.seed + offset
            episodes = play(range(first, min(first + args.batch, args.seed + args.games)), model)
            counts.update(REASONS[g.reason] for g in episodes)
            games += len(episodes)
        seconds = time.perf_counter() - start
        emit(
            args.output / "benchmark.jsonl",
            {
                "policy": policy,
                "device": args.device if model else "cpu",
                "seed": args.seed,
                "games": games,
                "batch": args.batch,
                "seconds": seconds,
                "games_per_second": games / seconds,
                "terminal_counts": counts,
            },
        )
        if policy == "network" and games / seconds < 50:
            raise RuntimeError("network self-play below 50 complete games/s")


def sample(args):
    from .selfplay import play

    model = initialize(args.device)
    episodes = play(range(args.seed, args.seed + args.games), model)
    transcript = b"".join(g.transcript() for g in episodes)
    return model, episodes, transcript


def dry_run(args):
    from .selfplay import dry_loss
    import torch

    start = time.perf_counter()
    model, episodes, transcript = sample(args)
    if sample(args)[2] != transcript:
        raise ValueError("same-seed transcripts differ")
    (args.output / "episodes.jsonl").write_bytes(transcript)
    before = [p.detach().clone() for p in model.parameters()]
    losses = dry_loss(model, episodes)
    if any(not torch.equal(p, old) for p, old in zip(model.parameters(), before)):
        raise ValueError("dry run changed model weights")
    if losses["ratio_error"] > 1e-4:
        raise ValueError("on-policy probabilities changed without an update")
    emit(
        args.output / "dry-run.jsonl",
        {
            "seed": args.seed,
            "games": len(episodes),
            "device": args.device,
            "parameters": sum(p.numel() for p in model.parameters()),
            "decisions_by_seat": Counter(s.seat for g in episodes for s in g.decisions),
            "verified_bytes": len(transcript),
            "losses": losses,
            "seconds_before_evaluation": time.perf_counter() - start,
        },
    )
    candidate = args.output / "initial.ts"
    torch.jit.script(model.cpu()).save(str(candidate))
    row = match(args, candidate, "Greedy")
    if row["wall_seconds"] > 600:
        raise RuntimeError("Greedy evaluation exceeded ten minutes")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output",
        type=Path,
        default=Path(os.environ.get("DUEL_LADDER_OUTPUT", "artifacts/restart-s0")),
    )
    parser.add_argument(
        "--runner", type=Path, default=Path("/workspace/build/duel_evaluation_runner")
    )
    parser.add_argument("--jobs", type=int, default=4)
    commands = parser.add_subparsers(required=True)
    commands.add_parser("baselines").set_defaults(run=baselines)
    evaluation = commands.add_parser("evaluate")
    evaluation.add_argument("candidate", type=Path)
    evaluation.add_argument("--previous", type=Path)
    evaluation.add_argument("--tuned", type=tuned_opponent, metavar="s1|PATH")
    evaluation.add_argument("--reference", action="append", default=[],
                            choices=sorted(REFERENCE_BOTS),
                            help="also play an opt-in reference bot (repeatable)")
    evaluation.set_defaults(run=run_evaluation)
    for name, run, games in (("benchmark", benchmark, 2048), ("dry-run", dry_run, 128)):
        command = commands.add_parser(name)
        command.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
        command.add_argument("--seed", type=int, default=20261216)
        command.add_argument("--games", type=int, default=games)
        command.set_defaults(run=run)
        if name == "benchmark":
            command.add_argument("--batch", type=int, default=256)
    args = parser.parse_args()
    if min(args.jobs, getattr(args, "games", 1), getattr(args, "batch", 1)) < 1:
        parser.error("jobs, games and batch must be positive")
    args.output.mkdir(parents=True, exist_ok=True)
    args.run(args)


if __name__ == "__main__":
    main()
