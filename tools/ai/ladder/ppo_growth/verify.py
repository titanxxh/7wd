"""Recount both seats from raw transcripts before closing a stage."""

from collections import Counter
import gzip
import json

import numpy as np

from ..evaluation import DOMAIN, FIRST_ROOT, ROOTS, TERMINALS
from ..s3a import check, save, sha256
from ..s3b.storage import read
from . import ACTOR, DIGEST, NAME, ROOT, SOURCE
from .online import check_run, contract, plan
from .review import decide, gates, opponents
from .train import actor_path


def numbers(pairs):
    # Independently sample indices and score half-points, not individual seats.
    indices = np.random.default_rng(20261216).integers(len(pairs), size=(10000, len(pairs)))
    boot = pairs.sum(1)[indices].sum(1) / (2 * len(pairs))
    return float(pairs.mean()), np.percentile(boot, [2.5, 97.5]).tolist()


def recount(path, report, n=ROOTS):
    check(sha256(path) == report["audit"].get("trajectory_sha256", report["audit"].get("sha256")),
          "recount source differs from replay")
    check((report["domain"], report["first_root"], report["roots"]) == (DOMAIN, FIRST_ROOT, n),
          "wrong development slice")
    counts, rows = Counter(), []
    with (gzip.open(path, "rb") if path.suffix == ".gz" else path.open("rb")) as f:
        for i, line in enumerate(f):
            g = json.loads(line)
            seat = i % 2
            check((g["root_seed"], g["candidate_seat"]) == (FIRST_ROOT + i//2, seat),
                  "unpaired evaluation")
            reward = g["returns"][seat]
            check(reward in (-1, 0, 1) and reward == -g["returns"][1-seat],
                  "inconsistent returns")
            points = (reward + 1) / 2
            why = g["terminal_reason"]
            check(why in TERMINALS and (points == .5) == (why == "draw") and
                  g["candidate_score"] == points, "inconsistent game")
            counts[why, points] += 1
            rows.append((points, float(why == "political" and points == 0)))
    check(len(rows) == report["games"] == n*2, "missing deals")
    scores, losses = np.array(rows).T.reshape(2, n, 2)
    wdl = {k: [counts[k, v] for v in (1, .5, 0)] for k in TERMINALS}
    mean, interval = numbers(scores)
    verdict = "stronger" if interval[0] > .5 else "weaker" if interval[1] < .5 else "inconclusive"
    check(report["comparison"] == verdict and report["terminal_wdl"] == wdl and
          report["terminals"] == {k: sum(v) for k, v in wdl.items()} and
          report["wdl"] == list(map(sum, zip(*wdl.values(), strict=True))) and
          report["seat_scores"] == scores.mean(0).tolist() and
          (report["score"], report["ci95"]) == (mean, interval), "score disagrees")
    return scores, losses


def compare(left, right, result):
    for a, b, name in zip(left, right, ("score", "political_loss"), strict=True):
        d = a - b
        item = result[name]
        mean, interval = numbers(d)
        verdict = "higher" if interval[0] > 0 else "lower" if interval[1] < 0 else "inconclusive"
        check(item["verdict"] == verdict and (item["score"], item["ci95"]) == (mean, interval)
              and item["seats"] == d.mean(0).tolist(), "wrong paired difference")


def verify_online(root, report):
    probes = read(ROOT / "questions/result.json")
    check(report["contract"] == contract() and probes["actor"] == DIGEST
          and probes["pilot"] == report["contract"]["pilot"]
          and probes["repeats"] == 32 and max(probes["max_export_errors"]) <= 5e-4,
          "different online conditions")
    for mode in ("search", "political"):
        counts = probes["checks"][mode]
        check(counts["reply_stops"] == counts.get("verified_political_reply", 0),
              "unverified question reply")
    check(report["primary"] == report["matches"]["bare"]["political"]["comparison"],
          "incorrect online verdict")
    arrays = {}
    for arm, rival, n in plan():
        path = root / rival / arm
        check_run(path, arm, rival, n)
        result = report["matches"][rival][arm]
        arrays[arm, rival] = recount(path / "games.jsonl", result, n)
        if arm == "political":
            pairs = {"political-search"}
            if rival != "bare":
                pairs.update(("political-bare", "search-bare"))
            check(set(report["differences"][rival]) == pairs, "missing paired comparison")
            for pair, diff in report["differences"][rival].items():
                a, b = pair.split("-")
                compare(arrays[a, rival], arrays[b, rival], diff)
    return sum(s.size for s, _ in arrays.values())


def verify_endpoint(root, report):
    arm = root.name
    check(report["arm"] == arm and report["meta"] == read(root / "locked.json"),
          "wrong endpoint review")
    old = SOURCE / "review"
    previous = read(old / "result.json")["actors"][NAME]["results"]
    for name in opponents(arm):
        file = f"{name}.jsonl.gz"
        scores = recount(root / "review" / file, report["matches"][name])
        if name not in previous:
            continue
        baseline = recount(old / NAME / file, previous[name])
        compare(scores, baseline, report["versus_1289"][name])
        if arm == "senate":
            control = ROOT / "control"
            other = read(control / "result.json")["matches"][name]
            baseline = recount(control / "review" / file, other)
        compare(scores, baseline, report["changes"][name])
    regression = gates(report["matches"], report["meta"], arm)
    check(regression == report["gates"] and report["decision"] ==
          decide(arm, report["matches"], report["changes"], regression),
          "incorrect endpoint verdict")
    return len(opponents(arm))*2*ROOTS


def run(stage):
    root = ROOT / stage
    data = read(root / "result.json")
    n = (verify_online if stage == "online" else verify_endpoint)(root, data)
    check(n == {"online": 12608, "control": 9168, "senate": 10696}[stage],
          "wrong review size")
    actor = DIGEST if stage == "online" else data["meta"]["actor"]
    check(sha256(ACTOR if stage == "online" else actor_path(stage)) == actor,
          "the reviewed actor changed")
    record = dict(stage=stage, origin=DIGEST, actor=actor, verified=True, games=n,
                  report=sha256(root / "result.json"))
    save(root / "verified.json", record)
    print(record, flush=True)
