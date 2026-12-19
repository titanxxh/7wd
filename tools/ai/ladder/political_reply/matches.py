"""Gated paired Development matches. No validation or test seeds."""

from collections import Counter

import numpy as np

from ..evaluation import ROOTS, paired_interval
from ..s3a import check, save, sha256
from ..s3a.audit import NetworkCheck, proof
from ..s3a.audit import audit as replay
from ..s3a.runner import games
from ..s3a.stages import development, summary
from . import ARMS, RULES, WIDTH
from .probes import gate
from .questions import check_bot
from .stages import complete, read, require


def admission(root):
    require(root / "verify", "verified")
    timed = require(root / "speed", "measured")
    verified = require(root / "speed/audit", "passed")
    locked = require(root / "source", "locked")
    selected = require(root / "probe", "passed")
    check(sha256(root / "speed/result.json") == verified["timing"]
          and all(timed["reports"][m]["elapsed_ns"] <= 307_200_000_000 for m in ARMS)
          and locked["digest"] == selected["source_digest"] == sha256(root / "source/questions.json"),
          "stale timing or changed questions")
    for name, digest in selected["checks"]["files"].items():
        check(sha256(root / "probe" / name) == digest, "changed primary scores")
    judgment = gate(read(root / "probe/paired.json"))
    check(judgment["passed"] and all(selected[k] == v for k,v in judgment.items()),
          "insufficient paired defense evidence")


def opportunities(game, path):
    """Count decision-level publicly provable single-action wins, by seat.

    Conditional conversions and frequency are both reported. A position
    offering both types contributes to both opportunity denominators.
    """
    counts = {role: [Counter(), Counter()] for role in ("candidate", "opponent")}
    for g in games(path):
        s = game.new_initial_state()
        rows = iter(g["rows"])
        for p, a in g["transcript"]:
            if p >= 0:
                r = next(rows)
                check(p == s.current_player() and a == r["action"], "wrong decision")
                stats = counts["candidate" if p == g["candidate_seat"] else "opponent"][p]
                stats["choices"] += 1
                if len(r["legal"]) > 1 and p == g["candidate_seat"]:
                    wins = r["wins"]
                else:
                    wins = proof(s)
                types = {x: int(s.child(x).observation_tensor(p)[12])-1 for x in wins}
                for reason, name in ((1, "military"), (2, "science")):
                    if reason in types.values():
                        stats[name+"_offered"] += 1
                        stats[name+"_converted"] += types.get(a) == reason
            s.apply_action(a)
    return counts


def evaluate(runner, root):
    admission(root)
    folder = root / "matches"
    folder.mkdir(exist_ok=False)
    results, comparisons = {}, {}
    net = NetworkCheck(runner.device)
    deals = development(ROOTS)
    for rival in ("bare", *RULES):
        scores = {}
        results[rival] = {}
        for policy, version in ARMS.items():
            path = folder / rival / policy
            mode = (policy, rival)
            print("Evaluating", mode, len(deals), flush=True)
            run = runner.play(path, deals, WIDTH, mode, version=version)
            review = replay(path, deals, mode, net, version=version)
            check(review.get("political_reply", 0) == review.get("verified_political_reply", 0),
                  "unverified political win")
            stats, scores[policy] = summary(path, ROOTS)
            stats["opportunities"] = opportunities(runner.game, path)
            if rival in RULES:
                stats["checked_bot_actions"] = check_bot(runner.game, path, rival)
            stats["seconds"] = run["seconds"]
            results[rival][policy] = stats
            save(path / "summary.json", stats)
            print(mode, stats["wdl"], stats["score"], flush=True)
        delta = scores["political"] - scores["search"]
        lo, hi = paired_interval(delta)
        comparisons[rival] = dict(delta=float(delta.mean()), by_seat=delta.mean(0).tolist(),
                                  ci95=[lo, hi], regression=hi < 0)
        print(rival, comparisons[rival], flush=True)
    return complete(folder, matches=results, differences=comparisons, evaluated=True)
