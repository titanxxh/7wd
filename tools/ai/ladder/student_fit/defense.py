"""Post-lock political diagnostics. Condition only on a replayed decision prefix."""

from collections import Counter
import json
import os
import time

import numpy as np
import pyspiel
import torch

from ...generate import expand_actions, load_material, load_schema
from ..layout.rules import PLAYER_TURN
from ..opponents import tuned_opponent
from ..political_reply.questions import classify
from ..political_reply.rules import control, senators
from ..s3a import check, save, sha256
from ..s3b import expected, storage
from . import ROOT, batch_path, check_file, roster, staging
from .data import metadata

OPPONENTS = ("one_step", "greedy", "tuned_greedy", "self", "history")
CONDITIONS = ("F", "H", "recruit", "discard")


def discarded_senators():
    actions = expand_actions(load_schema(), load_material())
    ids = {actions[k].arguments[0] for k in senators()}
    return {i for i, a in enumerate(actions)
            if a.kind == "discard_building" and a.arguments[0] in ids}


def inspect(state, discards, counts):
    legal = state.legal_actions()
    recruits = set(legal).intersection(senators())
    if not recruits or len(recruits) == len(legal):
        return
    p = state.current_player()
    obs = state.observation_tensor(p)
    if obs[3] != PLAYER_TURN or sum(v > 0 for v in control(obs, 1-p)) < 4:
        return
    counts["high"] += 1
    # The broader recruitment diagnostic includes positions with an immediate
    # win or hidden decree. Only the exact public definition contributes F/H.
    question = classify(state, counts)
    selected = dict(recruit=sorted(recruits), discard=sorted(discards.intersection(legal)))
    if question:
        selected.update(F=sorted({seq[0] for seq in question["safe"]}),
                        H=sorted(question["danger"]))
        check(set(selected["F"]) <= recruits and recruits.isdisjoint(selected["H"]),
              "bad defense or threat")
    return dict(legal=legal, selected=selected, lines=question)


def prefix_dir(split, index):
    return ROOT / "review" / "prefix" / split / f"{index:02d}"


def enumerate_prefixes(split, index, item, review_id):
    start = time.monotonic()
    torch.set_num_threads(1)
    folder = prefix_dir(split, index)
    row = metadata(split, index, item["batch"])
    file = batch_path(split, index) / "games.jsonl"
    check_file(file, row["trajectory"])
    if folder.exists():
        record = storage.read(folder / "report.json")
        check((record["review"], record["batch"]) == (review_id, item["batch"]),
              "prefix analysis changed")
        check_file(folder / "prefixes.jsonl", record["prefixes"])
        return record
    game = pyspiel.load_game("seven_wonders_duel")
    counts = Counter()
    deals = expected(roster(split, index, tuned_opponent("s1")))
    discards = discarded_senators()
    spans = []
    with staging(folder) as tmp:
        path = tmp / "prefixes.jsonl"
        with file.open("rb") as src, path.open("x") as dst:
            for line, deal in zip(src, deals, strict=True):
                seed, seat, name, version = deal
                data = json.loads(line)
                check((seed, name, version) ==
                      (data["root_seed"], data["opponent"], data["snapshot"]), "different deal")
                s = game.new_initial_state()
                first = counts["rows"]
                for step, (p, action) in enumerate(data["transcript"]):
                    check(s.current_player() == p, "prefix actor changed")
                    if p >= 0 and seat in (None, p):
                        doc = inspect(s, discards, counts)
                        if doc:
                            doc.update(seed=seed, player=p, index=step, row=counts["rows"])
                            dst.write(json.dumps(doc, separators=(",", ":")) + "\n")
                        counts["rows"] += 1
                    s.apply_action(action)
                check(s.is_terminal() and counts["rows"] > first, "incomplete political replay")
                spans.append([seed, OPPONENTS.index(name), first, counts["rows"]-first])
            os.posix_fadvise(src.fileno(), 0, 0, os.POSIX_FADV_DONTNEED)
        check(counts["rows"] == row["rows"] and len(spans) == row["games"],
              "prefixes do not cover corpus")
        record = dict(counts=counts, spans=spans, prefixes=sha256(path), review=review_id,
                      batch=item["batch"], seconds=time.monotonic()-start)
        save(tmp / "report.json", record)
    return record


def membership(split, index, batch, report):
    path = prefix_dir(split, index) / "prefixes.jsonl"
    check_file(path, report["prefixes"])
    labels, ids, visits = [x.cpu().numpy() for x in (batch.labels, batch.ids, batch.visits)]
    marked = {key: [] for key in CONDITIONS}
    flags = {key: np.zeros(len(labels), dtype=np.int64)
             for key in ("defense", "high", "covered_F", "covered_H", "any_F", "any_H", "F", "H")}
    previous = -1
    with path.open() as f:
        for line in f:
            doc = json.loads(line)
            i = doc["row"]
            legal = ids[i, ids[i] >= 0].tolist()
            check(previous < i and [doc["seed"], doc["player"]] == labels[i, :2].tolist()
                  and legal == doc["legal"], "misaligned public question")
            previous = i
            flags["high"][i] = 1
            flags["defense"][i] = int(doc["lines"] is not None)
            for name, actions in doc["selected"].items():
                columns = [legal.index(a) for a in actions]
                marked[name].extend((i, k) for k in columns)
                if name in ("F", "H"):
                    count = int((visits[i, columns] > 0).sum())
                    flags[name][i] = len(columns)
                    flags["covered_" + name][i] = count
                    flags["any_" + name][i] = int(count > 0)
    check(flags["high"].sum() == report["counts"].get("high", 0)
          and flags["defense"].sum() == report["counts"].get("selected", 0),
          "political question total changed")
    return flags, {k: np.asarray(x, dtype=np.int64).reshape(-1, 2).T for k, x in marked.items()}
