"""Durable stage boundaries for the frozen 602 intervention experiment."""

import gzip
import json
import os
import time
from collections import Counter
from pathlib import Path

from .audit import check
from .games import Engine, chance_action, observation
from .runtime import Actor, BATCH, EXPECTED, OUTPUT, Pool, digest, native
from .streams import BLOCK, FIRST, QUOTA, REPEATS, ROLLOUT, TOPICS, Replay, Stratum, coupled


def canonical(obj):
    return json.dumps(obj, allow_nan=False, ensure_ascii=False, sort_keys=True, separators=(",", ":"))


def read(name):
    return json.loads((OUTPUT / name).read_text())


def write(name, doc):
    path = OUTPUT / name
    if path.exists():
        check(read(name) == doc, f"refusing to overwrite {name}")
        return
    tmp = path.with_suffix(".tmp")
    tmp.write_text(canonical(doc) + "\n")
    tmp.replace(path)


def packed(name, records):
    path = OUTPUT / name
    content = (canonical(records) + "\n").encode()
    if path.exists():
        check(gzip.decompress(path.read_bytes()) == content, "conflicting saved trajectory")
        return
    tmp = path.with_suffix(".tmp")
    tmp.write_bytes(gzip.compress(content, compresslevel=1, mtime=0))
    tmp.replace(path)


def unpack(name):
    return json.loads(gzip.decompress((OUTPUT / name).read_bytes()))


def preflight():
    import re
    import numpy as np
    import torch
    from .rules import catalog

    check(2026121700000 + 10_000_000 < 2026221700000 and 2026221700000 + 81920 < FIRST
          and FIRST + 16*BLOCK <= ROLLOUT and ROLLOUT + 16*BLOCK*REPEATS < 2027121700000,
          "overlapping training, intervention or tuning seeds")
    header = Path("cpp/evaluation/protocol.h").read_text()
    ranges = re.findall(r"return \{(\d+), (\d+)\};", header.split("EvaluationRootDomain(EvaluationSet set) {")[1]
                        .split('throw std::invalid_argument')[0])
    check(len(ranges) >= 40 and all(int(end) <= FIRST for _, end in ranges), "evaluation overlap")
    os.environ["DUEL_BOT_SERIAL"] = "1"
    rng = native()
    for seat in (0, 1):
        for seed in range(4096):
            for candidates in ([1, 4], [2]):
                args = (seed, seat, [1, 2, 4], [0.2, 0.5, 0.3], candidates)
                args = (*args[:3], np.log(args[3]).tolist(), args[4])
                actual, expected = (coupled(protocol, *args) for protocol in (rng, Replay))
                check(actual == expected, "native conditional sampling differs from independent draws")
        _, _, restricted = rng.policy(7, seat, 3, 0, np.log([0.2, 0.3]).tolist())
        np.testing.assert_allclose(restricted + [0.0], [0.4, 0.6, 0], rtol=1e-14)

    engine = Engine(rng)
    actor = Actor()
    hands, cpus, bot_hashes = [], 0, []
    for seed in (FIRST - 77, FIRST - 76):
        state = engine.game.new_initial_state()
        while state.is_chance_node():
            step = chance_action(rng, state, seed)
            check(step == chance_action(Replay, state, seed), "semantic chance mismatch")
            state.apply_action(step[1])
            cpus += 1
        seen = set()
        while len(seen) < 2:
            p = state.current_player()
            seen.add(p)
            hands.append((observation(state, p), sorted(state.legal_actions())))
            action, verbose = engine.bots[p].step_verbose(state)
            bot_hashes.append(json.loads(verbose)["policy_hash"])
            check(action == engine.bots[p].step(state), "bot policy mismatch")
            state.apply_action(action)
    check(set(bot_hashes) == {"770259415840d80e"}, "OneStep hash changed")
    rows = actor.predict(hands, check_forward=True)
    larger = actor.predict((hands * BATCH)[:BATCH], check_forward=True)
    check(larger == (rows * BATCH)[:BATCH], "batch position affects logits")
    actor.check()
    report = dict(checkpoint=EXPECTED, gpu=torch.cuda.get_device_name(),
                  torch=str(torch.__version__), precision=torch.backends.cuda.matmul.fp32_precision,
                  policy_hash=bot_hashes[0], paired_draws=2*2*4096, chance_draws=cpus,
                  evaluation_domains=len(ranges), forward_rows=len(rows)+len(larger),
                  actions=len(catalog()[0]), cpuset=sorted(os.sched_getaffinity(0)))
    write("preflight.json", report)
    print(canonical(report), flush=True)


def grouped(items, n=8):
    return [items[i:i+n] for i in range(0, len(items), n)]


def screen(pool):
    check(read("preflight.json")["checkpoint"] == EXPECTED, "preflight required")
    check(not (OUTPUT/"locked.json").exists(), "do not rescreen a locked experiment")
    history = [[] for _ in range(16)]
    # Never speculate past quota. In each round even 100% eligibility cannot
    # exceed 32 acceptances per stratum. Sort results by seed after each round.
    while True:
        jobs = []
        for group, rows in enumerate(history):
            missing = QUOTA - sum(r["status"] == "accepted" for r in rows)
            jobs.extend(dict(group=group, index=i) for i in
                        range(len(rows), min(len(rows)+missing, BLOCK)))
        if not jobs:
            break
        for _, rows in pool.run("screen", grouped(jobs)):
            for row in rows:
                history[row["group"]].append(row)
        for group, rows in enumerate(history):
            rows.sort(key=lambda r: r["root"])
            check([r["root"] for r in rows] == [Stratum(group).root(i) for i in range(len(rows))],
                  "incomplete screening order")
        print("screened", sum(map(len, history)), "selected",
              [sum(r["status"] == "accepted" for r in rows) for rows in history], flush=True)
    packed("screen.json.gz", history)
    summary = [dict(**Stratum(g).fields(), screened=len(rows), counts=dict(Counter(
        r["status"] for r in rows))) for g, rows in enumerate(history)]
    write("coverage.json", summary)
    check(all(row["counts"].get("accepted", 0) == QUOTA for row in summary),
          "incomplete strata, no continuations allowed")


def lock(pool):
    check(not any((OUTPUT/topic).exists() for topic in TOPICS), "rollout already started")
    history = unpack("screen.json.gz")
    check(len(history) == 16, "wrong stratum count")
    accepted = []
    for g, rows in enumerate(history):
        check([r["root"] for r in rows] == [Stratum(g).root(i) for i in range(len(rows))],
              "nonsequential screen")
        valid = [r for r in rows if r["status"] == "accepted"]
        check(len(valid) == QUOTA and rows[-1] == valid[-1], "selection was not the first 32")
        accepted.extend(valid)
    all_rows = [row for group in history for row in group]
    verified = []
    for _, rows in pool.run("verify_openings", grouped(all_rows)):
        verified.extend(rows)
    verified.sort(key=lambda row: row["root"])
    check([(r["root"], r["status"]) for r in verified] ==
          [(r["root"], r["status"]) for r in all_rows], "missing independent prefix audit")
    hidden = []
    for _, rows in pool.run("hidden", grouped(accepted)):
        hidden.extend(rows)
    hidden.sort(key=lambda row: row["root"])
    check([r["root"] for r in hidden] == [r["root"] for r in accepted], "incomplete hidden swaps")
    write("checks/prefix.json", verified)
    write("checks/hidden.json", hidden)
    packed("openings.json.gz", accepted)
    lockfiles = ["screen.json.gz", "coverage.json", "openings.json.gz", "preflight.json",
                 "checks/prefix.json", "checks/hidden.json", "approved-plan.md", "method.sha256"]
    doc = dict(files={name: digest(OUTPUT/name) for name in lockfiles},
               screened=len(verified), accepted=len(accepted), hidden=len(hidden),
               steps=sum(r["steps"] for r in verified), checkpoint=EXPECTED,
               timestamp=time.time())
    check(len({r["root"] for r in accepted}) == 16*QUOTA, "repeated root")
    write("locked.json", doc)
    print("locked before continuations", canonical(doc), flush=True)


def openings(topic):
    manifest = read("locked.json")
    check(manifest["accepted"] == manifest["hidden"] == 16*QUOTA, "missing lock")
    for name, sha in manifest["files"].items():
        check(digest(OUTPUT/name) == sha, "changed locked input: " + name)
    rows = [r for r in unpack("openings.json.gz") if r["topic"] == topic]
    check(len(rows) == 8*QUOTA, "incomplete topic")
    return rows


def archive(topic, root):
    return f"{topic}/{root}.json.gz"


def check_pairs(record, games):
    check(len(games) == REPEATS*2, "wrong continuation count")
    same = 0
    for i, (left, right) in enumerate(zip(games[::2], games[1::2])):
        check(left["root"] == right["root"] == record["root"] and
              left["repeat"] == right["repeat"] == i and not left["forced"] and right["forced"]
              and left["pick"] == right["pick"] and left["seed"] == right["seed"], "broken pair")
        if left["first"] == right["first"]:
            check(dict(left, forced=True) == right, "equal first moves diverged")
            same += 1
    return same


def play(pool, topic):
    if topic == "science":
        check(read("checks/politics.json")["verified"] == 4096, "audit politics first")
    rows = openings(topic)
    (OUTPUT/topic).mkdir(exist_ok=True)
    pending = [r for r in rows if not (OUTPUT/archive(topic, r["root"])).exists()]
    start = time.monotonic()
    for count, (i, batch) in enumerate(pool.run("play", pending), 1):
        r = pending[i]
        packed(archive(topic, r["root"]), batch)
        check_pairs(r, batch)
        if count % 16 == 0 or count == len(pending):
            print(topic, "saved", count, "/", len(pending), "seconds", round(time.monotonic()-start, 2),
                  flush=True)
    files = [archive(topic, r["root"]) for r in rows]
    write(f"{topic}.json", dict(locked=digest(OUTPUT/"locked.json"),
                                files={f: digest(OUTPUT/f) for f in files}))


def verified_games(topic, record):
    path = archive(topic, record["root"])
    manifest = read(f"{topic}.json")
    check(manifest["locked"] == digest(OUTPUT/"locked.json"), "changed sample lock")
    check(manifest["files"][path] == digest(OUTPUT/path), "trajectory checksum mismatch")
    games = unpack(path)
    check_pairs(record, games)
    return games


def verify(pool, topic):
    rows = openings(topic)
    audit, results = Counter(), []
    start = time.monotonic()

    def jobs():
        for r in rows:
            games = verified_games(topic, r)
            audit["identical_pairs"] += check_pairs(r, games)
            yield r, games

    for count, (i, receipts) in enumerate(pool.run("verify", jobs()), 1):
        check([(r["root"], r["repeat"], r["forced"]) for r in receipts] ==
              [(rows[i]["root"], j, flag) for j in range(REPEATS) for flag in (False, True)],
              "missing replay")
        for r in receipts:
            audit.update({k: r.get(k, 0) for k in ("chance", "bot", "policy")})
        results.extend(receipts)
        if count % 16 == 0:
            print(topic, "verified", count, "/", len(rows), "seconds", round(time.monotonic()-start, 2),
                  flush=True)
    check(len(results) == 4096 and len({r["root"] for r in results}) == 256, "incomplete verification")
    results.sort(key=lambda r: (r["root"], r["repeat"], r["forced"]))
    write(f"checks/{topic}-replays.json", results)
    summary = dict(verified=len(results), pairs=len(results)//2, **audit,
                   trajectories=digest(OUTPUT/f"{topic}.json"),
                   receipts=digest(OUTPUT/f"checks/{topic}-replays.json"))
    write(f"checks/{topic}.json", summary)
    print(canonical(summary), flush=True)
