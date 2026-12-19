"""S3b training and restart. No Development evaluator is reachable here."""

from concurrent.futures import ProcessPoolExecutor
from contextlib import ExitStack
import fcntl
import json
import multiprocessing as mp
import os
from pathlib import Path
import tempfile
import time

import torch

from .. import S2_RUN, optimization
from ..rollouts import Pool
from ..s3a import FROZEN, JOBS, check, check_weights, load_704, save, sha256
from ..train import Schedule, initialize, load_history, save_games, snapshot
from . import BASE, END, GAMES, PILOT, ROOT, expected, plan, stop
from . import objective, storage
from .rollout import Collector


def samples(matches):
    # First real non-forced decision per opponent and learner seat. Store
    # its position in the seat's stream, not an absolute ply number.
    probes = {}
    for match in matches:
        episode = match.episode
        seats = (0, 1) if match.learner is None else (match.learner,)
        missing = {p for p in seats if (match.opponent, p) not in probes}
        if not missing:
            continue
        ordinal = [0, 0]
        for d in episode.decisions:
            p = d.seat
            if p in missing and len(d.legal) > 1:
                probes[match.opponent, p] = [episode.seed, p, ordinal[p], d.legal,
                                             d.action, d.logp, d.value]
                missing.remove(p)
            ordinal[p] += 1
            if not missing:
                break
    return list(probes.values())


class Training(ExitStack):
    def __init__(self, root, arm, contract, *, pilot=False):
        super().__init__()
        check(arm in ("search", "ppo"), "expected search or PPO")
        self.arm = arm
        self.pilot = pilot
        self.folder = root / arm
        storage.bind(self.folder, contract)
        self.schedule = Schedule.for_s2(FROZEN / "scoreboard.jsonl")
        self.model, self.optimizer = initialize(self.schedule, "cuda")
        self.setup()
        if arm == "ppo":
            self.worker = self.enter_context(Pool(self.model, JOBS))
        else:
            self.worker = Collector(self.model)

    def setup(self):
        self.previous = storage.timeline(self.folder, self.arm, self.schedule, pilot=self.pilot)[-1]
        self.restore()
        self.history = load_history(S2_RUN, self.schedule, BASE, None)
        check_weights(self.history[BASE], torch.load(
            FROZEN / "history-00704.pt", weights_only=True, map_location="cpu"))
        if self.previous["update"] == BASE:
            check_weights(self.history[BASE], snapshot(self.model))
        for u in range(BASE + 16, self.previous["update"] + 1, 16):
            self.history[u] = torch.load(storage.checkpoint(self.folder, u) / "history.pt",
                                         weights_only=True, map_location="cpu")

    def check_optimizer(self, steps):
        storage.check_steps(self.optimizer, steps)

    def restore(self):
        storage.load_state(self.folder, self.previous, self.model, self.optimizer)
        self.model.eval()

    def sample(self, first, games, one, work, seed):
        model, tuned = self.model, self.schedule.tuned
        blocks = plan(first, self.history, tuned, games, one)
        info = {"history": [b.snapshot for b in blocks if b.name == "history"],
                "tuned_bot_hash": tuned.policy_hash}
        file = work / "games.jsonl"
        if self.arm == "search":
            batch, timing = self.worker.collect(blocks, tuned, self.history, file)
            start = time.monotonic()
            loss = objective.optimize(model, self.optimizer, batch, seed)
        else:
            cache = optimization.TrainingFeatures()
            matches, timing = self.worker.collect(
                model, first, games, one, self.history, cache=cache,
                tuned=tuned, on_neural_ready=cache.prepare)
            check([(m.episode.seed, m.learner, m.opponent, m.snapshot) for m in matches]
                  == list(expected(blocks)), "wrong PPO matchup, role, or seed")
            save_games(matches, file)
            storage.synced(file)
            info["pool"] = optimization.summarize(matches)
            info["probes"] = samples(matches)
            start = time.monotonic()
            loss = optimization.optimize(
                model, self.optimizer, matches, seed, epochs=self.schedule.epochs,
                minibatch=self.schedule.minibatch, cache=cache)
        torch.cuda.synchronize()
        return {**timing, **info, "loss": loss, "optimization_seconds": time.monotonic() - start}

    def warm(self):
        # Prime the actual workers and CUDA kernels, then restore the complete
        # starting state. No lottery, weights or examples are carried forward.
        with tempfile.TemporaryDirectory(dir=self.folder) as folder:
            self.sample(PILOT + 512, 64, 2, Path(folder), self.schedule.seed)
        self.restore()
        torch.cuda.synchronize()

    def step(self, repeat=False):
        prev = self.previous
        u = prev["update"] + 1
        directory = storage.checkpoint(self.folder, u)
        staging = self.folder / f".pending-{u:05}-{time.time_ns()}"
        staging.mkdir()
        if self.pilot:
            games, one = 64, 2
            first = PILOT + 1024 + (u - BASE - 1) * games
        else:
            games, one = self.schedule.next_batch(prev["train_games"])
            check((games, one) == (GAMES, 10), "invalid S2 matchup budget")
            first = self.schedule.first_game + prev["train_games"]
        rate = storage.rate(self.arm, u, self.schedule)
        for group in self.optimizer.param_groups:
            group["lr"] = rate
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
        meter = storage.meter()
        start = time.monotonic_ns()
        stats = self.sample(first, games, one, staging, self.schedule.seed + u)
        adam = int(next(iter(self.optimizer.state.values()))["step"])
        progress = {
            "arm": self.arm, "pilot": self.pilot, "update": u, "previous": prev["digest"],
            "train_games": prev["train_games"] + games, "games": games, "adam": adam,
            "train_decisions": prev["train_decisions"] + stats["loss"]["decisions"],
            "first_seed": first, "next_seed": first + games, "learning_rate": rate,
        }
        writing = time.monotonic_ns()
        storage.persist(staging, self.model, self.optimizer, progress)
        if u % 16 == 0:
            self.history[u] = snapshot(self.model)
        torch.cuda.synchronize()
        end = time.monotonic_ns()
        usage = storage.load_since(meter)
        expected_steps = prev.get("adam", 0 if self.arm == "search" else 148_516)
        expected_steps += (2 if self.arm == "search" else 4) * (
            (stats["loss"]["decisions"] + 4095) // 4096)
        self.check_optimizer(expected_steps)
        check(all(p.isfinite().all() for p in self.model.parameters()), "non-finite weights")
        duration = end - start - stats.get("times", {}).get("example_hash_ns", 0)
        row = storage.write_step(staging, {
            **progress, **stats, "machine": usage, "wall_ns": end - start,
            "duration_ns": duration, "elapsed_ns": prev["elapsed_ns"] + duration,
            "save_ns": end - writing,
        })
        if repeat:
            storage.same_result(directory, staging)
            staging.rename(self.folder / f"repeat-{u:05}")
            return row
        if not self.pilot and usage["foreign_cpu"] > 4:
            staging.rename(self.folder / f".loaded-{u:05}-{time.time_ns()}")
            raise RuntimeError(f"external load during {u}: {usage}, preserved for idle rerun")
        for disputed in self.folder.glob(f".loaded-{u:05}-*"):
            storage.same_result(disputed, staging)
        storage.publish(staging, directory)
        self.previous = row
        print(json.dumps({
            "arm": self.arm, "pilot": self.pilot, "update": u,
            "seconds": row["duration_ns"] / 1e9, "accumulated": row["elapsed_ns"] / 1e9,
            "cpu": usage["cpu"], "foreign": usage["foreign_cpu"],
            "rollout": row["rollout_seconds"], "optimizer": row["optimization_seconds"],
            "save": row["save_ns"] / 1e9, "rows": row["loss"]["decisions"],
            "loss": row["loss"]["total"], "grad": row["loss"]["gradient_norm"],
            "error": row["loss"]["behavior_error"],
        }), flush=True)
        return row


def restart(root, arm, contract, saved):
    check(storage.identity() == contract, "pilot inputs changed before restart")
    with Training(root, arm, contract, pilot=True) as resumed:
        resumed.previous = saved
        resumed.restore()
        resumed.step(repeat=True)


def pilot_run(root, contract):
    root.mkdir(exist_ok=False)
    for arm in ("search", "ppo"):
        with Training(root, arm, contract, pilot=True) as session:
            session.step()
            saved = session.previous
            session.step()
        # A new worker pool and fresh Adam must produce identical continuation
        # from a deserialized checkpoint, including every tensor of the optimizer.
        del session
        with ProcessPoolExecutor(1, mp_context=mp.get_context("spawn")) as worker:
            worker.submit(restart, root, arm, contract, saved).result()
    report = {arm: sha256(root / arm / "contract.json") for arm in ("search", "ppo")}
    save(root / "restart.json", report)
    print(json.dumps(report), flush=True)


def train(arm, contract, pilot_root):
    restarts = storage.read(pilot_root / "restart.json")
    for name in ("search", "ppo"):
        file = pilot_root / name / "contract.json"
        check(restarts[name] == sha256(file) and storage.read(file) == contract,
              "restart proof missing or stale")
    target = None
    if arm == "ppo":
        search = ROOT / "search"
        storage.bind(search, contract)
        final = storage.timeline(search, "search", Schedule.for_s2(FROZEN / "scoreboard.jsonl"))[-1]
        check(final["update"] == END, "PPO timing needs the Search endpoint")
        target = final["elapsed_ns"]
    with Training(ROOT, arm, contract) as session:
        if stop(arm, session.previous, target):
            print(f"{arm} already stopped at {session.previous['update']}")
            return
        session.warm()
        while not stop(arm, session.previous, target):
            if (ROOT / "pause").exists():
                print(f"Paused before update {session.previous['update'] + 1}", flush=True)
                return
            session.step()


def launch(arm, pilot_root):
    os.environ["DUEL_BOT_SERIAL"] = "1"
    ROOT.mkdir(exist_ok=True, parents=True)
    with (ROOT / "train.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_NB | fcntl.LOCK_EX)
        load_704()
        contract = storage.identity()
        check(len(contract["cores"]) == JOBS, "expected the 18-core S3b configuration")
        if arm == "pilot":
            pilot_run(pilot_root, contract)
        else:
            train(arm, contract, pilot_root)
