"""Two separately bound PPO continuations. The training process never reads scores."""

import math
from pathlib import Path

import torch

from .. import DEFAULT_RUN, S2_RUN
from ..s3a import FROZEN, check, check_weights, save, sha256
from ..s3b import BASE as MILESTONE, GAMES, storage
from ..s3b.train import Training
from ..train import Schedule, snapshot
from . import ACTOR, ARCHIVE, BASE, DIGEST, END, FIRST, OLD, ROOT, archive, origin, senate

BASE_STEPS = 274172
ARMS = ("control", "senate")


def actor_path(arm):
    return ROOT / arm / f"actor-{END:05}.ts"


def source_snapshot(u):
    if u <= MILESTONE:
        return (DEFAULT_RUN if u <= 192 else S2_RUN) / f"history-{u:05}.pt"
    return storage.checkpoint(OLD, u) / "history.pt"


def contract(arm, initial):
    check(arm in ARMS and initial["update"] == BASE, "invalid continuation")
    runtime = storage.identity()
    old = storage.read(OLD / "contract.json")
    for field in ("history", "device", "torch", "cores", "base_sha256", "games"):
        check(runtime[field] == old[field], f"different 1289 runtime: {field}")
    hashes = archive()
    history = dict(runtime["history"])
    for u in range(MILESTONE + 16, BASE + 1, 16):
        file = source_snapshot(u)
        history[str(u)] = sha256(file)
        check(history[str(u)] == hashes[file], "corrupt original history")
    check(sorted(map(int, history)) == list(range(0, BASE, 16)), "incomplete history")
    for name in ("__init__", "senate", "train"):
        runtime["source"][f"ppo_growth/{name}.py"] = sha256(Path(__file__).with_name(name+".py"))
    return dict(version="ppo-growth-v1", arm=arm, archive=ARCHIVE, actor=DIGEST,
                origin=initial["digest"], base=BASE, end=END, history=history,
                first=FIRST, environment=runtime)


def entry(folder, initial):
    # The contract binds the source step. Start a new clock and checksum chain.
    return dict(initial, elapsed_ns=0, digest=sha256(folder / "contract.json"))


def timeline(folder, initial, *, verify=False):
    schedule = Schedule.for_s2(FROZEN / "scoreboard.jsonl")
    rows = storage.timeline(folder, "ppo", schedule, initial=entry(folder, initial), verify=verify)
    check(rows[-1]["update"] <= END, "training ran past the fixed endpoint")
    for row in rows[1:]:
        check(row["machine"]["foreign_cpu"] <= 4 and row["tuned_bot_hash"] == schedule.tuned.policy_hash
              and all(math.isfinite(x) for x in row["loss"].values())
              and row["loss"]["behavior_error"] <= 5e-4, "bad PPO update")
    return rows


def restore_model(model, optimizer, folder, row, extra):
    u = row["update"]
    parent = storage.checkpoint(OLD if u == BASE else folder, u)
    storage.check_files(parent, row)
    data = torch.load(parent / "state.pt", map_location="cpu", weights_only=True)
    check(all(row[k] == v for k, v in data["progress"].items()), "wrong checkpoint progress")
    weights, moments = data["model"], data["optimizer"]
    if u == BASE:
        check_weights(weights, torch.jit.load(str(ACTOR), map_location="cpu").state_dict())
        if extra:
            weights = senate.lift(weights)
            check(len(moments["param_groups"]) == 1, "wrong source optimizer")
            moments["param_groups"].append(optimizer.state_dict()["param_groups"][1])
    model.load_state_dict(weights)
    check_weights(weights, snapshot(model))
    optimizer.load_state_dict(moments)
    model.eval()


class Continuation(Training):
    """Reuse the original sampler, PPO update, recording and idle-load checks."""

    def __init__(self, arm, initial, inputs):
        self.initial = initial
        self.extra = arm == "senate"
        super().__init__(ROOT / arm, "ppo", inputs)

    def setup(self):
        self.previous = timeline(self.folder, self.initial)[-1]
        if self.extra:
            senate.extend(self.model, self.optimizer)
        self.restore()
        self.history = {}
        for u in range(0, self.previous["update"] + 1, 16):
            path = source_snapshot(u) if u <= BASE else storage.checkpoint(self.folder, u) / "history.pt"
            if u > BASE:
                check(sha256(path) == storage.read(path.parent / "step.json")["files"]["history.pt"],
                      "different continuation snapshot")
            state = torch.load(path, map_location="cpu", weights_only=True)
            self.history[u] = senate.lift(state) if self.extra and u <= BASE else state

    def restore(self):
        restore_model(self.model, self.optimizer, self.folder, self.previous, self.extra)
        self.check_optimizer(self.previous["adam"])

    def check_optimizer(self, steps):
        if self.extra:
            senate.check_clocks(self.optimizer, steps, BASE_STEPS)
        else:
            super().check_optimizer(steps)


def first_batch(arm, folder):
    path = storage.checkpoint(folder, BASE + 1)
    ref = storage.checkpoint(OLD, BASE + 1)
    hashes = archive()
    for name in ("state.pt", "step.json", "games.jsonl"):
        check(sha256(ref / name) == hashes[ref / name], "original boundary batch changed")
    if arm == "control":
        storage.same_result(ref, path)
    else:
        control = storage.checkpoint(ROOT / "control/ppo", BASE + 1)
        check(sha256(path / "games.jsonl") == sha256(control / "games.jsonl")
              == hashes[ref / "games.jsonl"], "zero projection changed first games")
        state = torch.load(path / "state.pt", map_location="cpu", weights_only=True)
        check(bool(state["model"][senate.KEY].count_nonzero()), "projection did not learn")
    check(storage.read(path / "step.json")["probes"] == storage.read(ref / "step.json")["probes"],
          "initial behavior changed")


def restart_proof(folder):
    path = folder / f"repeat-{BASE + 2:05}"
    reference = storage.checkpoint(folder, BASE + 2)
    storage.same_result(reference, path)
    for directory in (path, reference):
        storage.check_files(directory, storage.read(directory / "step.json"))
    return dict(repeat=sha256(path / "step.json"), original=sha256(reference / "step.json"))


def require_review(arm):
    check(arm in ARMS, "unknown PPO arm")
    stage, expected_games = ("online", 12608) if arm == "control" else ("control", 9168)
    gate = ROOT / stage / "verified.json"
    proof = storage.read(gate)
    previous_actor = ACTOR if stage == "online" else actor_path(stage)
    check(proof["stage"] == stage and proof["games"] == expected_games
          and proof["origin"] == DIGEST and proof["actor"] == sha256(previous_actor)
          and proof["verified"] is True
          and proof["report"] == sha256(gate.parent / "result.json"), "previous review incomplete")


def run(arm, prefix):
    require_review(arm)
    initial = origin()
    inputs = contract(arm, initial)
    with Continuation(arm, initial, inputs) as session:
        folder = session.folder
        index = session.previous["update"]
        if not prefix:
            check(index >= BASE + 2, "run the first two updates before the restart")
        if index > BASE:
            first_batch(arm, folder)
        if (prefix and index >= BASE + 2) or index == END:
            return
        session.warm()
        if not prefix:
            if index == BASE + 2 and not (folder / f"repeat-{BASE + 2:05}").exists():
                session.previous = timeline(folder, initial)[1]
                session.restore()
                session.step(repeat=True)
                # No snapshot boundary occurs between 1290 and 1291.
                session.previous = timeline(folder, initial)[-1]
                session.restore()
            verified = restart_proof(folder)
            save(folder.parent / "restart.json", verified)
            print("verified restart", arm, verified, flush=True)
        limit = BASE + 2 if prefix else END
        while session.previous["update"] < limit:
            check(not (ROOT / "pause").exists(), "paused between updates")
            row = session.step()
            if row["update"] == BASE + 1:
                first_batch(arm, folder)
                print("first batch matched", arm, flush=True)
        if not prefix:
            check(session.previous["train_games"] == END * GAMES, "unexpected game count")
