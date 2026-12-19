"""Lock equal-game and equal-time checkpoints before any Development scores."""

import os
import time

import torch

from ..opponents import tuned_opponent
from ..perspective import Learner
from ..progress import save_actor
from ..s3a import ACTOR, DIGEST, FROZEN, JOBS, check, check_weights, load_704, save, sha256
from ..s3a.audit import NetworkCheck, audit
from ..s3a.runner import Runner
from ..s3a.stages import SEARCH
from ..train import Schedule
from . import BASE, END, ROOT, SPEED, VERSION, stop
from .audit import weights
from .storage import checkpoint, check_files, identity, load_since, meter, read, timeline


REVIEW = ROOT / "review"
LOCK = REVIEW / "locked.json"
REFERENCES = {"704": FROZEN / ACTOR, "Random": "Random", "Greedy": "Greedy",
              "OneStep": "OneStep", "TunedGreedy": tuned_opponent("s1")}


def select(search, ppo):
    check(search[-1]["update"] == END, "unfinished search training")
    t = search[-1]["elapsed_ns"]
    check(stop("ppo", ppo[-1], t) and not any(stop("ppo", row, t) for row in ppo[:-1]),
          "incomplete or overrun PPO bracket")
    endpoints = {"search": search[-1]}
    before = after = None
    for row in ppo:
        if row["update"] == END:
            endpoints["equal_games"] = row
        if row["elapsed_ns"] <= t:
            before = row
        elif after is None:
            after = row
    if before and before["update"] > BASE and after:
        endpoints["equal_time"] = before
    return endpoints, {
        "target_ns": t,
        "bracket": [None if row is None else {**{k: row[k] for k in ("update", "elapsed_ns")},
                                              "difference_ns": row["elapsed_ns"] - t}
                    for row in (before, after)],
    }


def locked():
    lock = read(LOCK)
    check(lock["version"] == VERSION and sha256(FROZEN / ACTOR) == lock["base"] == DIGEST,
          "wrong review source")
    for name, meta in lock["actors"].items():
        check(sha256(REVIEW / f"{name}.ts") == meta["sha256"], "evaluation actor changed")
        directory = checkpoint(ROOT / meta["arm"], meta["update"])
        check(sha256(directory / "step.json") == meta["digest"], "endpoint changed")
    return lock


def freeze():
    load_704()
    contract = identity()
    schedule = Schedule.for_s2(FROZEN / "scoreboard.jsonl")
    arms = []
    for arm in ("search", "ppo"):
        folder = ROOT / arm
        check(read(folder / "contract.json") == contract, "stale training runtime")
        rows = timeline(folder, arm, schedule)
        check(all(x["machine"]["foreign_cpu"] <= 4 for x in rows[1:]), "contended time")
        arms.append(rows)
    endpoints, timing = select(*arms)
    REVIEW.mkdir(exist_ok=True)
    result = {"version": VERSION, "base": DIGEST, **timing, "actors": {}, "groups": {}}
    for group, row in endpoints.items():
        arm, u = row["arm"], row["update"]
        name = f"{arm}-{u:05}"
        result["groups"][group] = name
        if name in result["actors"]:
            continue
        check_files(checkpoint(ROOT / arm, u), row)
        actor = REVIEW / f"{name}.ts"
        state = weights(ROOT / arm, u)
        if not actor.exists():
            model = Learner()
            model.load_state_dict(state)
            save_actor(model, actor)
        exported = torch.jit.load(str(actor), map_location="cpu").eval()
        check_weights(state, exported.state_dict())
        result["actors"][name] = {
            **{k: row[k] for k in ("arm", "update", "train_games", "train_decisions",
                                   "adam", "digest", "elapsed_ns")},
            "sha256": sha256(actor),
        }
    if LOCK.exists():
        check(locked() == result, "endpoints have changed")
    else:
        save(LOCK, result)
    return result


def speed_deals(index):
    check(index in (-1, 0, 1, 2), "invalid speed batch")
    first, n = (SPEED, 128) if index == -1 else (SPEED + 128 + 512 * index, 512)
    return [(s, s % 2) for s in range(first, first + n)]


def speed():
    load_704()
    lock = locked()
    name = lock["groups"]["search"]
    meta = lock["actors"][name]
    model = Learner()
    model.load_state_dict(weights(ROOT / "search", END))
    check_weights(torch.jit.load(str(REVIEW / f"{name}.ts")).state_dict(), model.state_dict())
    service = Runner(model.eval().requires_grad_(False).cuda(), JOBS)
    root = REVIEW / "speed"
    root.mkdir(exist_ok=False)
    runs = []
    for i in (-1, 0, 1, 2):
        start = meter()
        run = service.play(root / str(i), speed_deals(i), 512, SEARCH,
                           actor=meta["sha256"], version=VERSION)
        run["machine"] = load_since(start)
        runs.append(run)
        print(i, run["games_per_second"], run["machine"], flush=True)
    check(all(r["machine"]["foreign_cpu"] <= 4 for r in runs), "contended benchmark")
    elapsed = sum(r["elapsed_ns"] for r in runs[1:])
    result = dict(actor=meta["sha256"], elapsed_ns=elapsed, games=1536,
                  games_per_second=1536 * 1e9 / elapsed, passed=elapsed <= 307_200_000_000,
                  rounds=[{k: r[k] for k in ("machine", "elapsed_ns", "trajectory_sha256")}
                          for r in runs])
    save(root / "timing.json", result)
    return result


def audit_speed():
    load_704()
    lock = locked()
    name = lock["groups"]["search"]
    actor = REVIEW / f"{name}.ts"
    network = NetworkCheck("cuda", actor)
    root = REVIEW / "speed"
    timing = read(root / "timing.json")
    results = []
    total = 0
    for i, proof in zip((-1, 0, 1, 2), timing["rounds"], strict=True):
        run = read(root / str(i) / "run.json")
        check(run["width"] == 512 and run["jobs"] == JOBS and run["audit"] is False
              and run["elapsed_ns"] == proof["elapsed_ns"]
              and run["trajectory_sha256"] == proof["trajectory_sha256"]
              and proof["machine"]["foreign_cpu"] <= 4, "benchmark timing mismatch")
        if i >= 0:
            total += run["elapsed_ns"]
        results.append(audit(root / str(i), speed_deals(i), SEARCH, network,
                             actor=sha256(actor), version=VERSION))
    check(total == timing["elapsed_ns"] and sha256(actor) == timing["actor"] and
          timing["passed"] == (total <= 307_200_000_000), "wrong benchmark gate")
    save(root / "audit.json", {"verified": True, "reports": results, "timing": timing})
    return timing


def evaluate_all(jobs=JOBS):
    from ..evaluation import evaluate
    lock = locked()
    torch.set_num_threads(1)
    check(read(REVIEW / "speed/audit.json")["verified"], "speed replay required")
    check(read(ROOT / "audit/summary.json")["search"]["updates"] == END - BASE,
          "missing training audit")
    for name, meta in lock["actors"].items():
        folder = REVIEW / name
        for key, opponent in REFERENCES.items():
            file = folder / f"{key}.json"
            if file.exists():
                old = read(file)
                check(old["actor"] == meta["sha256"]
                      and old["sha256"] == sha256(folder / f"{key}.jsonl.gz"), "stale score")
                continue
            path = folder / f"{key}.jsonl.gz"
            if path.exists():
                path.rename(path.with_suffix(f".partial-{time.time_ns()}"))
            result = evaluate(os.environ["DUEL_AI_RUNNER"], REVIEW / f"{name}.ts", opponent,
                              jobs, games_path=path)
            result.update(actor=meta["sha256"], sha256=sha256(path))
            save(file, result)
            print(name, key, result["wdl"], result["score"], result["ci95"], flush=True)
