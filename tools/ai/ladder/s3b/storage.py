"""Append-only, recoverable S3b checkpoints. Only numbered directories count."""

import json
import math
import os
from pathlib import Path
import time

import pyspiel
import torch

from .. import DEFAULT_RUN, S2_RUN
from ..s3a import DIGEST, FROZEN, check, check_weights, save, sha256
from ..train import snapshot
from . import BASE, CAP, END, GAMES, LIMIT_NS, PILOT, VERSION, plan


def identity():
    folder = Path(__file__).parent
    sources = [folder / f"{name}.py" for name in
               ("__init__", "dispatch", "objective", "rollout", "storage", "train")]
    sources.extend(folder.parent / name for name in (
        "train.py", "model.py", "optimization.py", "rollouts.py", "selfplay.py", "terminal_heads.py",
        "perspective.py", "opponents.py", "gb10.py", "s3a/runner.py"))
    contract = {
        "version": VERSION, "base": BASE, "end": END, "games": GAMES,
        "cap": CAP, "limit_ns": LIMIT_NS, "actor": DIGEST,
        "source": {str(p.relative_to(folder.parent)): sha256(p) for p in sources},
        "pyspiel": sha256(Path(pyspiel.__file__)), "torch": str(torch.__version__),
        "device": torch.cuda.get_device_name(), "cores": sorted(os.sched_getaffinity(0)),
        "base_sha256": sha256(FROZEN / "latest.pt"),
        "history": {str(i): sha256((DEFAULT_RUN if i <= 192 else S2_RUN) /
                                  f"history-{i:05}.pt") for i in range(0, BASE + 1, 16)},
    }
    return contract


def read(file):
    return json.loads(file.read_text())


def bind(folder, contract):
    folder.mkdir(exist_ok=True, parents=True)
    file = folder / "contract.json"
    if file.exists():
        check(read(file) == contract, "training inputs or runtime changed")
    else:
        check(not any(p.name.isdigit() for p in folder.iterdir()), "unbound run")
        save(file, contract)
    return sha256(file)


def checkpoint(folder, update):
    return folder / f"{update:05}"


def synced(file):
    with file.open("rb") as stream:
        os.fsync(stream.fileno())


def sync_directory(folder):
    fd = os.open(folder, os.O_DIRECTORY | os.O_RDONLY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


def start_row(contract):
    return {"update": BASE, "train_games": 1_802_240, "train_decisions": 150_617_888,
            "elapsed_ns": 0, "digest": contract}


def rate(arm, update, schedule):
    if arm == "search":
        return 3e-5 * min((update - BASE) / 8, 1.)
    return schedule.rate((update - 1) * GAMES)


def check_steps(optimizer, expected):
    states = optimizer.state.values()
    if not expected:
        check(not optimizer.state, "expected a fresh search optimizer")
    else:
        check(len(optimizer.state) == 38 and
              all(float(s["step"]) == expected for s in states), "incorrect Adam steps")


def files(update):
    return ["games.jsonl", "state.pt"] + (["history.pt"] if update % 16 == 0 else [])


def persist(folder, model, optimizer, progress):
    # Serialize and sync within the timed interval. The step envelope, including
    # this duration and file hashes, is written after stopping the clock.
    if progress["update"] % 16 == 0:
        torch.save(snapshot(model), folder / "history.pt")
        synced(folder / "history.pt")
    torch.save({"model": model.state_dict(), "optimizer": optimizer.state_dict(),
                "progress": progress}, folder / "state.pt")
    synced(folder / "state.pt")
    sync_directory(folder)


def write_step(staging, row):
    row["files"] = {name: sha256(staging / name) for name in files(row["update"])}
    save(staging / "step.json", row)
    synced(staging / "step.json")
    sync_directory(staging)
    return dict(row, digest=sha256(staging / "step.json"))


def publish(staging, target):
    check(not target.exists(), "refusing to overwrite an update")
    staging.rename(target)
    sync_directory(target.parent)


def check_files(folder, row):
    check({name: sha256(folder / name) for name in files(row["update"])} == row["files"],
          f"corrupt checkpoint in {folder}")


def timeline(folder, arm, schedule, *, pilot=False, verify=False, initial=None):
    first = start_row(sha256(folder / "contract.json")) if initial is None else initial
    rows = [first]
    for directory in sorted(p for p in folder.iterdir() if p.name.isdigit()):
        prev = rows[-1]
        row = read(directory / "step.json")
        u = prev["update"] + 1
        n, one = (64, 2) if pilot else (GAMES, 10)
        seed = (PILOT + 1024 + (u - BASE - 1) * n if pilot
                else schedule.first_game + prev["train_games"])
        audit_ns = row["times"]["example_hash_ns"] if arm == "search" else 0
        check(directory == checkpoint(folder, u) and row["arm"] == arm
              and row["previous"] == prev["digest"] and row["update"] == u
              and row["duration_ns"] > 0 and row["pilot"] == pilot
              and row["wall_ns"] == row["duration_ns"] + audit_ns and audit_ns >= 0
              and row["elapsed_ns"] == prev["elapsed_ns"] + row["duration_ns"]
              and row["learning_rate"] == rate(arm, u, schedule)
              and row["games"] == n and row["train_games"] == prev["train_games"] + n
              and row["first_seed"] == seed and row["next_seed"] == seed + n
              and row["train_decisions"] == prev["train_decisions"] + row["loss"]["decisions"]
              and row["history"] == [x.snapshot for x in plan(
                  seed, range(0, u, 16), schedule.tuned, n, one) if x.name == "history"],
              f"broken S3b step at {directory}")
        prior_steps = prev.get("adam", 0 if arm == "search" else 148_516)
        check(row["adam"] == prior_steps + (2 if arm == "search" else 4)
              * math.ceil(row["loss"]["decisions"] / 4096), "invalid Adam clock")
        if verify:
            check_files(directory, row)
        rows.append(dict(row, digest=sha256(directory / "step.json")))
    return rows


def load_state(folder, row, model, optimizer):
    if row["update"] == BASE:
        source = FROZEN / "latest.pt"
    else:
        previous = checkpoint(folder, row["update"])
        check_files(previous, row)
        source = previous / "state.pt"
    saved = torch.load(source, map_location="cpu", weights_only=True)
    if row["update"] > BASE:
        check(all(row[k] == v for k, v in saved["progress"].items()),
              "checkpoint and step disagree")
    model.load_state_dict(saved["model"])
    check_weights(saved["model"], snapshot(model))
    if row["update"] > BASE or folder.name == "ppo":
        optimizer.load_state_dict(saved["optimizer"])
    else:
        optimizer.state.clear()
    check_steps(optimizer, row.get("adam", 148_516 if folder.name == "ppo" else 0))


def same_result(first, second):
    check(sha256(first / "games.jsonl") == sha256(second / "games.jsonl"),
          "repeated trajectories differ")
    a, b = [torch.load(folder / "state.pt", map_location="cpu", weights_only=True)
            for folder in (first, second)]
    check_weights(a["model"], b["model"])
    x, y = a["optimizer"], b["optimizer"]
    check(x["param_groups"] == y["param_groups"] and x["state"].keys() == y["state"].keys(),
          "repeated optimizer structure changed")
    for i, state in x["state"].items():
        check_weights(state, y["state"][i])


def meter():
    # Exclude idle and iowait. Compare
    # total host CPU use with this container, including the PPO worker pool.
    with open("/proc/stat") as stream:
        ticks = list(map(int, stream.readline().split()[1:]))
    with open("/sys/fs/cgroup/cpu.stat") as stream:
        usage = dict(line.split() for line in stream)
    busy = (sum(ticks[:3]) + sum(ticks[5:8])) / os.sysconf("SC_CLK_TCK")
    return time.time_ns(), busy, int(usage["usage_usec"]) / 1e6


def load_since(start):
    (wall, busy, ours), (t, b, c) = meter(), start
    elapsed = (wall - t) / 1e9
    return {"start_ns": t, "end_ns": wall, "cpu": (ours - c) / elapsed,
            "foreign_cpu": (busy - b - ours + c) / elapsed,
            "peak_bytes": torch.cuda.max_memory_allocated(),
            "reserved_bytes": torch.cuda.max_memory_reserved()}
