"""Frozen pilot, throughput gate and paired Development matches."""

import json

import numpy as np

from ..evaluation import FIRST_ROOT, ROOTS, paired_interval, paired_scores
from . import DIGEST, REFERENCE_ROOTS, ROOT, VERSION, WIDTHS, check, save
from .audit import NetworkCheck, audit
from .runner import games


SEARCH = ("search", "search")
BARE = ("bare", "bare")
MAIN = ("search", "bare")
REFERENCE = (("search", "strategist"), ("bare", "strategist"))


def pilot_deals(offset, count):
    check(offset >= 0 and count > 0 and offset + count <= 2240, "outside S3a pilot")
    return [(seed, seed % 2) for seed in range(ROOT + offset, ROOT + offset + count)]


def development(roots):
    check(roots in (ROOTS, REFERENCE_ROOTS), "unregistered Development match")
    return [(FIRST_ROOT + i, p) for i in range(roots) for p in (0, 1)]


def require_report(directory, field):
    data = json.loads((directory / "result.json").read_text())
    check(data.get("version") == VERSION and data.get("actor") == DIGEST
          and data.get(field) is True, f"missing {field} evidence")
    return data


def complete(directory, **fields):
    result = {"version": VERSION, "actor": DIGEST, **fields}
    save(directory / "result.json", result)
    print(json.dumps(result, ensure_ascii=False), flush=True)
    return result


def verify(runner, pilot):
    directory = pilot / "verify"
    directory.mkdir(parents=True, exist_ok=False)
    deals = pilot_deals(0, 64)
    network = NetworkCheck(runner.device)
    checks = {}
    for name, mode in (("first", SEARCH), ("repeat", SEARCH), ("bare", BARE)):
        path = directory / name
        print("Checking", name, flush=True)
        runner.play(path, deals, 64, mode, audit=True)
        checks[name] = audit(path, deals, mode, network, all_roots=True)
        if mode == BARE:
            check(checks[name]["bare_replayed"] == checks[name]["decisions"],
                  "incomplete bare comparison")
    check(checks["first"]["trajectory_sha256"] == checks["repeat"]["trajectory_sha256"],
          "non-deterministic search transcript")
    return complete(directory, verified=True, checks=checks)


def throughput(runner, pilot):
    verified = require_report(pilot / "verify", "verified")
    directory = pilot / "throughput"
    directory.mkdir(parents=True, exist_ok=False)
    network = NetworkCheck(runner.device)
    warm = pilot_deals(0, 64)
    tune = pilot_deals(64, 512)
    rates = {}
    # Each width gets a fresh graph cache and the same warm-up. No labels or
    # game outcomes are available to the width selection.
    for width in WIDTHS:
        service = type(runner)(runner.net, runner.jobs)
        path = directory / str(width)
        replay = service.play(path / "warm", warm, width, SEARCH)
        check(replay["trajectory_sha256"] == verified["checks"]["first"]["trajectory_sha256"],
              "fast and audited paths differ")
        trial = service.play(path / "calibration", tune, width, SEARCH)
        del service  # Release these CUDA graphs before timing the next configuration.
        audit(path / "warm", warm, SEARCH, network)
        audit(path / "calibration", tune, SEARCH, network)
        rates[width] = trial["games_per_second"]
        print("Calibration", width, rates[width], flush=True)
    width = max(WIDTHS, key=lambda w: (rates[w], -w))
    save(directory / "selection.json", {"rates": rates, "width": width})
    print("Locked width", width, flush=True)
    warm = pilot_deals(576, 128)
    runner.play(directory / "warm", warm, width, SEARCH)
    runs = []
    for i in range(3):
        deals = pilot_deals(704 + 512*i, 512)
        run = runner.play(directory / str(i), deals, width, SEARCH)
        runs.append(run)
        print("Measured", i, run["seconds"], flush=True)
    audit(directory / "warm", warm, SEARCH, network)
    for i in range(3):
        audit(directory / str(i), pilot_deals(704 + 512*i, 512), SEARCH, network)
    seconds = sum(r["elapsed_ns"] for r in runs) / 1e9
    return complete(directory, width=width, games=1536, seconds=seconds,
                    games_per_second=1536 / seconds, passed=seconds <= 307.2)


def summary(path, roots):
    records = []
    for g in games(path):
        del g["rows"], g["transcript"]
        records.append(g)
    scores = np.array([g["candidate_score"] for g in records]).reshape(-1, 2)
    return paired_scores(records, roots), scores


def evaluate(runner, root):
    gate = require_report(root / "pilot" / "throughput", "passed")
    width = gate["width"]
    check(width in WIDTHS and gate["games"] == 1536 and gate["seconds"] <= 307.2,
          "invalid throughput evidence")
    directory = root / "evaluations"
    directory.mkdir(parents=True, exist_ok=False)
    network = NetworkCheck(runner.device)
    scores = {}
    results = {}
    for policies in (MAIN, *REFERENCE):
        name = "-".join(policies)
        path = directory / name
        roots = ROOTS if policies == MAIN else REFERENCE_ROOTS
        deals = development(roots)
        print("Evaluating", name, len(deals), flush=True)
        run = runner.play(path, deals, width, policies)
        audit(path, deals, policies, network)
        stats, scores[policies] = summary(path, roots)
        stats.update(policies=policies, actor=DIGEST, version=VERSION, simulations=16,
                     diagnostic=policies != MAIN, opponent_hash=run["strategist"] or DIGEST,
                     width=width, seconds=run["seconds"])
        save(path / "paired.json", stats)
        results[name] = stats
        print(name, stats["wdl"], stats["score"], stats["ci95"], flush=True)
    delta = scores[REFERENCE[0]] - scores[REFERENCE[1]]
    return complete(directory, evaluated=True, matches=results,
                    reference_delta=delta.mean().item(), reference_ci95=paired_interval(delta),
                    online_stronger=results["search-bare"]["ci95"][0] > .5)
