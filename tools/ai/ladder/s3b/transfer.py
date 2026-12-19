"""Read-only transfer checks on independent training-domain starts."""

from collections import Counter, defaultdict
import hashlib
import json
import os
from statistics import mean
import time

import numpy as np
import torch

from ..layout.rules import Board, catalog
from ..model import MASKED_LOGIT
from ..opponents import tuned_opponent
from ..perspective import Learner
from ..s3a import check, load_704, save, sha256
from ..s3a.diagnosis import RISKS, risk, routes
from . import END, HOLDOUT, ROOT, expected, plan
from .audit import BatchHash, network, search_game, weights
from .measure import REVIEW, locked
from .objective import diagnostics, predictions, validate
from .rollout import Collector, groups
from .storage import checkpoint, read


def conflict(features, ids, targets):
    # Key by precisely the FP32 data seen by the policy and the legal list.
    # Separate the count of duplicates from the count with differing targets.
    prior, repeats, changes = {}, 0, 0
    for i, (x, legal, pi) in enumerate(zip(features, ids, targets, strict=True)):
        h = hashlib.sha256(x)
        h.update(legal)
        key = h.digest()
        if key in prior:
            repeats += 1
            changes += int(np.max(np.abs(targets[prior[key]] - pi)) > 1e-6)
        else:
            prior[key] = i
    return dict(distinct=len(prior), duplicates=repeats, different_targets=changes)


def openings(s, obs, p, topic):
    if not any(risk(a) == topic for a in s.legal_actions()):
        return set()
    board = Board.observe(obs)
    if topic == "science" and len(board.signs[p]) < 5:
        return set()
    if topic == "political" and board.controlled(p) < 3:
        return set()
    return {line[0] for line in routes(s, topic, p)}


def signals(game, entry, learner, offset):
    """Record both creating a short win and allowing one via a deterministic discard."""
    state = game.new_initial_state()
    records = []
    discards = catalog()[1]
    for p, action in entry["transcript"]:
        if p >= 0 and learner in (p, None):
            legal = state.legal_actions()
            obs = np.asarray(state.observation_tensor(p))
            for topic in RISKS:
                good = openings(state, obs, p, topic)
                if good:
                    records.append((offset, topic + "_finish", good))
            board = Board.observe(obs)
            choices = discards.intersection(legal)
            for topic in RISKS:
                if len(choices) < 2 or (len(board.signs[1-p]) < 5 if topic == "science"
                                        else board.controlled(1-p) < 3):
                    continue
                safe, dangerous = set(), set()
                for a in choices:
                    child = state.child(a)
                    if child.current_player() != 1 - p:
                        continue
                    public = np.asarray(child.observation_tensor(1-p))
                    if openings(child, public, 1-p, topic):
                        dangerous.add(a)
                    else:
                        safe.add(a)
                if safe and dangerous:
                    records.append((offset, topic + "_defense", safe, dangerous))
            offset += 1
        state.apply_action(action)
    return records


def measure(folder, origin, teacher_update, first, n, jobs):
    start = time.monotonic()
    teacher, student = Learner(), Learner()
    teacher.load_state_dict(weights(folder, teacher_update))
    student.load_state_dict(weights(folder, teacher_update + 1))
    for net in (teacher, student):
        net.requires_grad_(False).eval().cuda()
    tuned = tuned_opponent("s1")
    blocks = plan(first, range(0, teacher_update + 1, 16), tuned, n, 2)
    history = {x.snapshot: weights(folder, x.snapshot) for x in blocks if x.snapshot is not None}
    collector = Collector(teacher, jobs)
    folder_out = origin / "transfer"
    folder_out.mkdir(exist_ok=False)
    file = folder_out / "games.jsonl"
    batch, timing = collector.collect(blocks, tuned, history, file)
    error, old_values = validate(teacher.policy, batch)
    summary = diagnostics(student.policy, batch, old_values)
    pred, _ = predictions(student.policy, batch)
    probabilities = [batch.prior.masked_fill(batch.ids < 0, MASKED_LOGIT).softmax(1),
                     batch.target, pred.softmax(1)]
    probabilities = [x.cpu().numpy() for x in probabilities]
    ids = batch.ids.cpu().numpy()
    overlap = conflict(batch.features.cpu().numpy(), ids, probabilities[1])
    current = network(folder, teacher_update)
    game = collector.current.game
    probes, counts, samples = {}, Counter(), []
    with file.open("rb") as source:
        for group, hashes in zip(groups(list(expected(blocks))), timing["example_sha256"], strict=True):
            arrays = BatchHash(game)
            idx = group[0][3]
            past = network(folder, idx) if idx is not None else None
            for deal in group:
                entry = json.loads(next(source))
                offset = counts["learner"]
                search_game(game, entry, deal, arrays, current, past, counts, probes)
                for i, key, *subsets in signals(game, entry, deal[1], offset):
                    record = dict(seed=deal[0], row=i, signal=key)
                    for field, actions in zip(("good", "bad"), subsets):
                        mask = np.isin(ids[i], list(actions))
                        check(int(mask.sum()) == len(actions), "missing public signal")
                        record[field] = [float(p[i, mask].sum()) for p in probabilities]
                    samples.append(record)
            if past:
                past.flush()
            check(arrays.finish() == hashes, "holdout input mismatch")
        check(not source.read(1), "unexpected extra holdout games")
    current.flush()
    by_key = defaultdict(list)
    for row in samples:
        by_key[row["signal"]].append(row)
    signals_summary = {}
    for key, rows in by_key.items():
        item = {"count": len(rows)}
        for field in ("good", "bad"):
            if field in rows[0]:
                item[field] = [mean(row[field][i] for row in rows) for i in range(3)]
        signals_summary[key] = item
    train = read(checkpoint(folder, teacher_update + 1) / "step.json")["loss"]["by_root"]
    result = dict(first=first, games=n, teacher=teacher_update, student=teacher_update+1,
                  order=["prior", "target", "student"], by_root=summary, in_sample=train,
                  sha256=sha256(file), signals=signals_summary, overlap=overlap,
                  replay=counts, probes=probes, error=error, timing=timing,
                  seconds=time.monotonic() - start)
    save(folder_out / "signals.json", samples)
    save(folder_out / "summary.json", result)
    return result


def transfer(jobs):
    os.environ["DUEL_BOT_SERIAL"] = "1"
    load_704()
    locked()
    return measure(ROOT / "search", REVIEW, END - 1, HOLDOUT, 512, jobs)
