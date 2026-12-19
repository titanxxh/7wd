"""Measure S3b collectors on fixed training deals. No updates or evaluation games."""

import argparse
import hashlib
import os
from pathlib import Path
import time

import torch

from .. import S2_RUN
from ..rollouts import DEFAULT_GRAPH_LIMIT
from ..s3a import FROZEN, JOBS, STRATEGIST, check, check_weights, load_704, save, sha256
from ..student_fit import file_hash
from ..train import Schedule, load_history
from . import BASE, GAMES, plan, storage
from .dispatch import MAX_ROWS, MERGE, SCHEDULES
from .objective import validate
from .rollout import Collector


# games.jsonl and SHA-256 of the concatenated binary example digests, in
# original shard and column order. These are training batches, never holdouts.
ARCHIVE = {
    "search": (  # s3b/search/00705/step.json
        "0bd472f5547e36b88293cf15f6079594f0526f3fa1b34d5bbcdfef9053b7b44c",
        "adf8443140925579ed6395bcbc8acd2099b81525aae6ce83f8deda2d189673a1",
    ),
    "political": (  # student-fit/data/train/01/batch.json
        "034ce29ed94d4b9f3eda02e94de6003c54f804cb924710d71693b6ce12ae3c13",
        "7c7208ebd9fe5ec7df1cc1e37c17be640e78c009eb28db26175063fb91faa166",
    ),
}


def fingerprint(row):
    groups = row["example_sha256"]
    check(groups and all(len(group) == 6 for group in groups), "incomplete example shard")
    raw = b"".join(bytes.fromhex(d) for group in groups for d in group)
    return row["trajectory"], hashlib.sha256(raw).hexdigest()


def memory_stalls():
    path = Path("/proc/pressure/memory")
    if path.exists():
        for line in path.read_text().splitlines():
            if line.startswith("full "):
                return int(line.split("total=")[1])
    return None


def measure(folder, collector, blocks, tuned, history):
    folder.mkdir(exist_ok=False)
    path = folder / "games.jsonl"
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    allocated = torch.cuda.memory_allocated()
    pressure = memory_stalls()
    load = storage.meter()
    start = time.perf_counter_ns()
    batch, stats = collector.collect(blocks, tuned, history, path)
    torch.cuda.synchronize()
    wall = time.perf_counter_ns() - start
    usage = storage.load_since(load)
    usage["start_bytes"] = allocated
    end_pressure = memory_stalls()
    if pressure is not None and end_pressure is not None:
        usage["psi_full_us"] = end_pressure - pressure
    # Match S3b's accounting. Include writes, fsync and packing, remove only
    # the hash computation. Revalidate the delivered tensors off the clock.
    seconds = (wall - stats["times"]["example_hash_ns"]) / 1e9
    error, values = validate(collector.current.net.policy, batch)
    check(torch.isfinite(values).all() and stats["max_width"] <= MAX_ROWS,
          "invalid teacher prediction or batch width")
    check(not any(t.is_inference() for t in batch), "learner received inference tensors")
    check_weights(history[BASE], {k: v.cpu() for k, v in collector.current.net.state_dict().items()})
    n = len(batch.labels)
    cache = collector.current.graphs
    return dict(stats, trajectory=file_hash(path), machine=usage, wall_ns=wall, seconds=seconds,
                current_graph_limit=cache.limit, graphs=len(cache.graphs),
                games_per_second=GAMES / seconds, rows=n, learner_rows_per_second=n / seconds,
                logit_error=error)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--teacher", choices=ARCHIVE, default="search")
    parser.add_argument("--variants", choices=("overlap64", *SCHEDULES[1:]), nargs="+",
                        default=["overlap"])
    parser.add_argument("--repeats", type=int, default=5, help="hot cycles after one cold cycle")
    args = parser.parse_args()
    if args.repeats < 0 or len(set(args.variants)) != len(args.variants):
        parser.error("expected distinct schedules and nonnegative repeats")
    check(os.sched_getaffinity(0) == set(range(20)) - {4, 14} and JOBS == 18,
          "expected the 18-core S3b configuration")
    os.environ["DUEL_BOT_SERIAL"] = "1"
    root = Path(os.environ["DUEL_LADDER_OUTPUT"]) / f"collector-{time.time_ns()}"
    root.mkdir(exist_ok=False)
    model = load_704()
    schedule = Schedule.for_s2(FROZEN / "scoreboard.jsonl")
    history = load_history(S2_RUN, schedule, BASE, None)
    # Replay a training batch that has already been seen, never a holdout.
    check((BASE, GAMES) == (704, 2560), "expected the original S3b batch size and teacher")
    first = 2026422400000 if args.teacher == "political" else 2026123502240
    blocks = plan(first, history, schedule.tuned)
    save(root / "run.json", dict(storage.identity(), teacher=args.teacher, first=first,
                                 strategist=STRATEGIST, cuda=torch.version.cuda,
                                 variants=args.variants, repeats=args.repeats,
                                 numpy_madvise_hugepage=os.getenv("NUMPY_MADVISE_HUGEPAGE"),
                                 benchmark=sha256(Path(__file__)), archive=ARCHIVE[args.teacher]))
    names = ["serial", *args.variants]
    collectors = {}
    for name in names:
        mode = "overlap" if name == "overlap64" else name
        collectors[name] = Collector(model, teacher=args.teacher, schedule=mode)
        if name == "overlap64":
            collectors[name].current.graphs.limit = DEFAULT_GRAPH_LIMIT
    previous = {}
    for cycle in range(1 + args.repeats):
        for name in names if cycle % 2 == 0 else reversed(names):
            dest = root / f"{cycle:02}-{name}"
            row = measure(dest, collectors[name], blocks, schedule.tuned, history)
            evidence = fingerprint(row)
            same = evidence == previous.setdefault(name, evidence)
            exact = evidence == previous["serial"]
            archived = evidence == ARCHIVE[args.teacher]
            save(dest / "result.json", dict(row, cold=cycle == 0, repeatable=same,
                                            matches_serial=exact, matches_archive=archived))
            print(dest, row["seconds"], row["forwards"], row["machine"]["foreign_cpu"],
                  "exact" if archived else "changed", flush=True)
            check(same, "nondeterministic collector")
            check(archived or name in MERGE, "collector differs from archived training batch")
            check(row["machine"]["foreign_cpu"] <= 4, "external CPU load invalidates timing")


if __name__ == "__main__":
    main()
