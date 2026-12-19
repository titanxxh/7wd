"""Pre-registered head-to-head comparisons of the two search-free endpoints."""

from concurrent.futures import ProcessPoolExecutor
import gzip
import json
import multiprocessing as mp
import os
from pathlib import Path
import time

import numpy as np
import pyspiel

from ..evaluation import ROOTS, evaluate, paired_scores
from ..s3a import check, save, sha256
from ..s3a.diagnosis import questions
from ..s3b import GAMES, storage
from ..s3b.measure import REFERENCES
from ..s3b.review import delta, fixed, gates, verify_match
from . import ACTOR, BASE, END, NAME, ROOT, SOURCE, archive, origin
from .train import ARMS, actor_path, contract, timeline


def opponents(arm):
    check(arm in ARMS, "unregistered candidate")
    rivals = {"1289": ACTOR, **REFERENCES}
    if arm == "senate":
        rivals["control"] = actor_path("control")
    return rivals


def verify_lock(arm, initial):
    folder = ROOT / arm
    lock = folder / "locked.json"
    meta, audit = storage.read(lock), storage.read(folder / "audit.json")
    check(meta["arm"] == arm and meta["actor"] == sha256(actor_path(arm)) and
          meta["contract"] == sha256(folder / "ppo/contract.json") and
          meta["update"] == END and meta["train_games"] == END * GAMES and
          meta["updates"] == END - BASE and audit["locked"] == sha256(lock) and
          storage.read(folder / "ppo/contract.json") == contract(arm, initial),
          "unverified endpoint")
    rows = timeline(folder / "ppo", initial)
    check(meta["step"] == rows[-1]["digest"] and
          audit["counts"]["games"] == (END-BASE)*GAMES and
          audit["counts"]["learner"] == meta["train_decisions"] - initial["train_decisions"],
          "training audit disagrees")
    for row in rows[1:]:
        report = storage.read(folder / "audit/ppo" / f"{row['update']:05}.json")
        check(report["step"] == row["digest"] and report["counts"]["games"] == GAMES,
              "wrong replay evidence")
    return meta


def run(arm, jobs):
    initial = origin()
    if arm == "senate":
        verify_lock("control", initial)
    meta = verify_lock(arm, initial)
    folder = ROOT / arm / "review"
    path = actor_path(arm)
    runner = Path(os.environ["DUEL_AI_RUNNER"])
    binary = sha256(runner)
    for key, opponent in opponents(arm).items():
        rows = folder / f"{key}.jsonl.gz"
        file = folder / f"{key}.json"
        if not file.exists():
            if rows.exists():
                rows.rename(rows.with_name(f".partial-{key}-{time.time_ns()}"))
            score = evaluate(runner, path, opponent, jobs, games_path=rows)
            score.update(actor=meta["actor"], sha256=sha256(rows), runner=binary,
                         opposing_actor=sha256(opponent) if isinstance(opponent, Path) else None)
            save(file, score)
        score = storage.read(file)
        check(score["actor"] == meta["actor"] and score["runner"] == binary and
              score["opponent"] == str(opponent) and score["sha256"] == sha256(rows) and
              score["opposing_actor"] == (sha256(opponent) if isinstance(opponent, Path) else None),
              "stale result")
        print(arm, key, score["wdl"], score["score"], score["ci95"], flush=True)


def indicators(file):
    with gzip.open(file, "rb") as source:
        data = [json.loads(line) for line in source]
    stats = paired_scores(data, ROOTS)
    scores = np.asarray([g["candidate_score"] for g in data]).reshape(-1, 2)
    lost = np.asarray([int(g["candidate_score"] == 0 and g["terminal_reason"] == "political")
                       for g in data]).reshape(-1, 2)
    check(lost.sum() == stats["terminal_wdl"]["political"][2], "political denominator changed")
    return scores, lost


def decide(arm, matches, changes, regression):
    primary = "1289" if arm == "control" else "control"
    result = matches[primary]["comparison"]
    healthy = all(regression.values()) and all(
        changes[k]["score"]["verdict"] != "lower" for k in ("OneStep", "Greedy"))
    defense = changes["OneStep"]["political_loss"]["verdict"] == "lower"
    return dict(primary=primary, comparison=result, regression_ok=healthy,
                fewer_political_losses=defense,
                recommend=healthy and result == "stronger" and (arm == "control" or defense))


def review(arm, jobs):
    initial = origin()
    if arm == "senate":
        verify_lock("control", initial)
    meta = verify_lock(arm, initial)
    actor = actor_path(arm)
    folder = ROOT / arm / "review"
    old = SOURCE / "review" / NAME
    hashes = archive()
    references = opponents(arm)
    matches, changes, baseline = {}, {}, {}
    start = time.monotonic()
    with ProcessPoolExecutor(jobs, mp_context=mp.get_context("spawn")) as pool:
        for name, opponent in references.items():
            data = folder / f"{name}.jsonl.gz"
            saved = storage.read(folder / f"{name}.json")
            reference = opponent if name in ("1289", "control") else name
            stats, scores = verify_match(pool, actor, reference, data, folder)
            check(all(saved[k] == v for k,v in stats.items() if k != "audit") and
                  saved["sha256"] == stats["audit"]["sha256"] and
                  saved["runner"] == sha256(Path(os.environ["DUEL_AI_RUNNER"])) and
                  saved["actor"] == sha256(actor) == meta["actor"] and
                  saved["opponent"] == str(opponent) and
                  saved["opposing_actor"] == (sha256(opponent) if isinstance(opponent, Path) else None),
                  "recorded score disagrees with replay")
            matches[name] = stats
            save(folder / f"{name}.audit.json", stats)
            print("reviewed", arm, name, stats["wdl"], stats["audit"]["samples"], flush=True)
            if name not in REFERENCES:
                continue
            _, lost = indicators(data)
            existing = old / f"{name}.jsonl.gz"
            check(sha256(existing) == hashes[existing], "original baseline changed")
            previous, political = indicators(existing)
            baseline[name] = dict(score=delta(scores, previous), political_loss=delta(lost, political))
            if arm == "control":
                changes[name] = baseline[name]
            else:
                control = ROOT / "control/review" / data.name
                rival = storage.read(ROOT / "control/result.json")["matches"][name]
                check(sha256(control) == rival["audit"]["sha256"], "control changed")
                previous, political = indicators(control)
                changes[name] = dict(score=delta(scores, previous), political_loss=delta(lost, political))
    diagnostics, sources = questions(pyspiel.load_game("seven_wonders_duel"))
    fixed_results = fixed(actor, diagnostics, folder)
    regression = gates(matches, meta, arm)
    decision = decide(arm, matches, changes, regression)
    result = dict(arm=arm, meta=meta, matches=matches, changes=changes, versus_1289=baseline,
                  gates=regression, decision=decision, fixed=fixed_results, sources=sources,
                  seconds=time.monotonic()-start)
    save(ROOT / arm / "result.json", result)
    print(decision, changes["OneStep"], flush=True)
