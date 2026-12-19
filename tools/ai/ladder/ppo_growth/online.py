"""Play and independently audit the pre-registered 1289 online comparisons."""

from collections import Counter, defaultdict
from pathlib import Path
import time

import numpy as np

from ..evaluation import ROOTS
from ..opponents import BOT_HASHES
from ..political_reply import RULES, WIDTH
from ..political_reply.questions import check_bot
from ..rollouts import Observer, _ladder
from ..s3a import JOBS, REFERENCE_ROOTS, STRATEGIST, check, save, sha256
from ..s3a.audit import NetworkCheck, audit
from ..s3a.runner import Runner, games
from ..s3a.stages import development, summary
from ..s3b.review import delta, short_lines
from ..s3b.storage import read
from . import ACTOR, DIGEST, ROOT, frozen
from .pilot import POLICIES, VERSION, verified

FOLDER = ROOT / "online"


def plan():
    for rival in ("bare", *RULES, "strategist"):
        roots = REFERENCE_ROOTS if rival == "strategist" else ROOTS
        for arm in POLICIES:
            if (arm, rival) != ("bare", "bare"):
                yield arm, rival, roots


def contract():
    bots = dict(zip(RULES.values(), _ladder.reply_opponent_hashes(), strict=True))
    check(all(BOT_HASHES[k] == v for k, v in bots.items()) and
          _ladder.strategist_hash() == STRATEGIST, "reference drift")
    return dict(pilot=verified(), version=VERSION, actor=DIGEST, width=WIDTH, jobs=JOBS,
                games=sum(2 * n for _, _, n in plan()), bots=bots, strategist=STRATEGIST)


def check_run(path, arm, rival, roots):
    data = read(path / "run.json")
    check(data["actor"] == DIGEST and data["policies"] == [arm, rival] and
          data["version"] == VERSION and data["games"] == 2 * roots and
          data["width"] == WIDTH and data["jobs"] == JOBS and not data["audit"] and
          data["strategist"] == (STRATEGIST if rival == "strategist" else None)
          and data["trajectory_sha256"] == sha256(path / "games.jsonl")
          and data["timing_sha256"] == sha256(path / "timing.jsonl"), "stale online match")
    return data


def play():
    runner = Runner(frozen())
    identity = contract()
    lock = FOLDER / "contract.json"
    if not lock.exists():
        FOLDER.mkdir(exist_ok=False)
        save(lock, identity)
    check(read(lock) == identity, "different online inputs")
    for arm, rival, roots in plan():
        path = FOLDER / rival / arm
        if not (path / "run.json").exists():
            if path.exists():
                path.rename(path.with_name(f".partial-{arm}-{time.time_ns()}"))
            print("playing", arm, rival, 2*roots, flush=True)
            runner.play(path, development(roots), WIDTH, (arm, rival),
                        actor=DIGEST, version=VERSION)
        run = check_run(path, arm, rival, roots)
        print("recorded", arm, rival, run["games"], run["seconds"], flush=True)


def routes(game, path):
    observer = Observer(game)
    by_seat = defaultdict(Counter)
    losses = []
    for row in games(path):
        s = game.new_initial_state()
        seat = row["candidate_seat"]
        keys = ["candidate" if p == seat else "opponent" for p in (0, 1)]
        reached, events = set(), []
        tape = row["transcript"]
        for i, (p, a) in enumerate(tape):
            if p >= 0:
                observer.buffer.set_from(s, p)
                short_lines(s, observer.view, s.legal_actions(), tape, i, p, keys, reached, events)
            s.apply_action(a)
        for role, label in reached:
            by_seat[f"{role}-{keys.index(role)}"][label] += 1
        for event in events:
            k, topic = event["player"], event["topic"]
            stats = by_seat[f"{k}-{keys.index(k)}"]
            stats[topic] += 1
            stats[topic + "_start"] += event["start"]
            stats[topic + "_won"] += event["won"]
        losses.append(int(row["terminal_reason"] == "political" and row["candidate_score"] == 0))
    return dict(by_seat), np.array(losses).reshape(-1, 2)


def review_match(runner, net, path, arm, rival, roots):
    run = check_run(path, arm, rival, roots)
    result = path / "summary.json"
    seal = path / "checked.json"
    source = sha256(Path(__file__))
    if seal.exists():
        record = read(seal)
        check(record["source"] == source and record["summary"] == sha256(result)
              and record["run"] == sha256(path / "run.json"), "stale online audit")
        stats = read(result)
        check(stats["audit"] == read(path / "audit.json"), "replay audit changed")
        return stats, np.array(record["scores"]), np.array(record["losses"])
    print("checking", arm, rival, flush=True)
    info = audit(path, development(roots), (arm, rival), net,
                 actor=DIGEST, version=VERSION)
    check(info.get("political_reply", 0) == info.get("verified_political_reply", 0),
          "unchecked political proof")
    stats, scores = summary(path, roots)
    stats["routes"], losses = routes(runner.game, path)
    check(int(losses.sum()) == stats["terminal_wdl"]["political"][2],
          "political loss indicators do not match terminal counts")
    if rival != "bare":
        stats["bot_checks"] = check_bot(runner.game, path, rival)
        check(stats["bot_checks"] > 0, "missing registered bot check")
    stats.update(seconds=run["seconds"], audit=info)
    save(result, stats)
    save(seal, dict(source=source, summary=sha256(result), run=sha256(path / "run.json"),
                    scores=scores.tolist(), losses=losses.tolist()))
    print("audited", arm, rival, stats["wdl"], stats["score"], stats["ci95"], flush=True)
    return stats, scores, losses


def review():
    runner = Runner(frozen())
    identity = contract()
    check(read(FOLDER / "contract.json") == identity, "changed play contract")
    net = NetworkCheck(runner.device, ACTOR)
    results, differences, scores, losses = defaultdict(dict), {}, {}, {}
    for arm, rival, roots in plan():
        path = FOLDER / rival / arm
        if not (path / "run.json").exists():
            print("partial review, next pending match:", arm, rival, flush=True)
            return
        results[rival][arm], scores[arm, rival], losses[arm, rival] = review_match(
            runner, net, path, arm, rival, roots)
        if arm == "political":
            pairs = [("political", "search")]
            if rival != "bare":
                pairs.extend([("search", "bare"), ("political", "bare")])
            differences[rival] = {
                f"{a}-{b}": dict(score=delta(scores[a, rival], scores[b, rival]),
                                 political_loss=delta(losses[a, rival], losses[b, rival]))
                for a, b in pairs}
    primary = results["bare"]["political"]["comparison"]
    check(sum(x["games"] for group in results.values() for x in group.values())
          == identity["games"] == 12608, "incomplete online study")
    save(FOLDER / "result.json", dict(contract=identity, matches=dict(results),
                                     differences=differences, primary=primary))
    print("online", primary, differences["one_step"]["political-search"], flush=True)
