"""Paired frozen-704 questions. The runner receives states and random words only."""

from collections import Counter, defaultdict
import json
from statistics import mean

import numpy as np

from ..layout.streams import normalize
from ..rollouts import _ladder
from ..s3a import check, save, sha256
from ..s3a.audit import (POLITICAL_REPLY, PROOF, TERMINAL, NetworkCheck, gumbel,
                         proof, verify_root, verify_tree)
from ..s3a.diagnosis import REPEATS, probe_word
from . import ARMS, RULES, WIDTH
from .audit import Check, check_replies
from .questions import frozen
from .rules import lines, senators
from .stages import complete


def clustered_interval(seeds, differences):
    """Resample entire deals while retaining equal weight per question."""
    check(len(seeds) == len(differences), "unpaired questions")
    unique, groups, size = np.unique(seeds, return_inverse=True, return_counts=True)
    if len(unique) < 2:
        return None
    sums = np.bincount(groups, weights=differences)
    picks = np.random.default_rng(20261216).integers(len(unique), size=(10000, len(unique)))
    samples = sums[picks].sum(axis=1) / size[picks].sum(axis=1)
    return np.quantile(samples, [0.025, 0.975]).tolist()


def gate(records):
    check(all(r["repeats"] == REPEATS for r in records), "incomplete pairing")
    fields = ("target_F", "target_H", "played_H", "played_F", "complete_F", "missed_F")
    stats = {mode: {field: mean(r[mode][field] for r in records) for field in fields}
             for mode in ARMS} if records else {}
    differences = [r["political"]["target_F"] - r["search"]["target_F"] for r in records]
    seeds = [r["seed"] for r in records]
    prior = mean(r["prior_F"] for r in records) if records else None
    interval = clustered_interval(seeds, differences)
    valid = interval is not None and {r["mode"] for r in records} == set(RULES)
    primary = ("inconclusive" if not valid else "improved" if interval[0] > 0
               else "worse" if interval[1] < 0 else "inconclusive")
    passed = (primary == "improved" and stats["political"]["target_F"] >= prior and
              stats["political"]["played_H"] <= stats["search"]["played_H"])
    return dict(questions=len(records), deals=len(set(seeds)), prior_F=prior, stats=stats,
                delta=mean(differences) if records else None, ci95=interval,
                counts=dict(Counter(r["mode"] for r in records)), primary=primary,
                passed=passed)


def candidates(row):
    if row["kind"] != "search":
        return ()
    return tuple(sorted(row["legal"], key=lambda a:
                        -row["L"][row["legal"].index(a)]-gumbel(row["word"], a))[:4])


def signature(row):
    return tuple(row.get(k) for k in ("word", "player", "L", "v", "legal", "knowledge", "belief",
                                      "wins")) + (candidates(row), [t[0] for t in row.get("trials", [])])


def checked_decisions(runner, group, mode, network, counts):
    """Validate root math on every decision, sample exact tree replay per batch/seat."""
    states, words = zip(*group, strict=True)
    rows = runner.decisions(list(states), list(words), mode)
    samples = set()
    for (state, word), row in zip(group, rows, strict=True):
        check(row["player"] == state.current_player() and row["word"] == word and
              row["legal"] == state.legal_actions(), "wrong probe")
        verify_root(row, True, political=mode == "political")
        key = (row["player"], row["kind"])
        counts[row["kind"]] += 1
        if key not in samples:
            samples.add(key)
            network.add(state, row["legal"], row["L"], row["v"])
            if row["kind"] == "search":
                verify_tree(state, row, network)
                counts["tree_checks"] += 1
            elif row["kind"] == "win":
                check(proof(state) == row["wins"], "root proof changed")
                counts["proof_checks"] += 1
        if "replies" in row:
            check_replies(state, row, counts, samples)
    return rows


class AnswerCheck:
    """Ground truth for H in each sampled world, independent of any detector status."""

    def __init__(self, state, q):
        self.q = q
        self.player = state.current_player()
        self.key, self.digest, self.worlds = _ladder.legacy_worlds(state)
        self.checked = {}

    def verify(self, row, i):
        world, path, _, stop, _, _ = row["trials"][i][:6]
        check(self.key == row["knowledge"] and self.digest == row["belief"], "unexpected worlds")
        a = path[0]
        if (world, a) not in self.checked:
            other = self.worlds[world][2].child(a)
            check(other.current_player() == 1-self.player and len(other.legal_actions()) > 1
                  and not proof(other), "H did not hand over as expected")
            supported = {seq for seq, cost, _ in lines(other, max_choices=4)}
            check(supported == set(self.q["danger"][a]), "unstable public answer")
            self.checked[world, a] = supported
        c = Check(*row["replies"][i])
        check(c.offset == c.depth == 1, "no check after dangerous action")
        check(c.reason == "limit" or
              (stop == POLITICAL_REPLY and tuple(path[1:]) in self.checked[world, a]),
              "missed in-budget refutation")
        return c.reason == "limit"


def measure(row, q, judge=None):
    legal = row["legal"]
    f = {seq[0] for seq in q["safe"]}
    h = q["danger"]
    target = dict(zip(legal, row["target"], strict=True))
    shortlist = candidates(row)
    info = dict(target_F=sum(target[a] for a in sorted(f)), target_H=sum(target[a] for a in h),
                played_H=int(row["action"] in h), played_F=int(row["action"] in f),
                missed_F=int(not f.intersection(shortlist)), complete_F=0)
    details = {}
    for a, routes in h.items():
        j = legal.index(a)
        n = row["N"][j]
        details[a] = dict(candidate=a in shortlist, visits=n, q=row["W"][j]/n if n else None,
                          target=target[a], chosen=a == row["action"], found=0,
                          activated=0, limited=0, missed_limit=0)
    for i, record in enumerate(row.get("trials", [])):
        _, path, _, stop, player, result = record[:6]
        a = path[0]
        if a not in h:
            continue
        record = details[a]
        if "replies" in row and row["replies"][i]:
            c = Check(*row["replies"][i])
            record["activated"] += 1
            record["limited"] += c.reason == "limit"
        if judge:
            record["missed_limit"] += judge.verify(row, i)
        if tuple(path[1:]) in h[a]:
            check(stop in (TERMINAL, PROOF, POLITICAL_REPLY)
                  and (result if player == row["player"] else -result) == -1,
                  "incorrect refutation backup")
            record["found"] += 1
    return info, details


def continue_defense(state, q, path, record, a):
    child = state.child(a)
    chosen = (*path, a)
    if chosen in q["safe"]:
        check(child.current_player() == 1-q["seat"], "invalid defense endpoint")
        record["complete_F"] = 1
        return None
    # Keep making real decisions even after a losing continuation. End
    # the bounded question if a skip, conspiracy, military intervention,
    # another turn, hidden operation or chance node leaves its scope.
    if len(chosen) == 4 or child.current_player() != q["seat"]:
        return None
    obs = child.observation_tensor(q["seat"])
    if obs[3] not in (16,17,18,19,20) or obs[5] != senators()[chosen[0]]:
        return None
    return child, chosen


def summarize(records, details):
    per_case = {k: mean(r[k] for r in records) for k in records[0]}
    counts = Counter()
    for a in details[0]:
        entries = [r[a] for r in details]
        counts["actions"] += 1
        counts["visited_actions"] += any(r["visits"] for r in entries)
        counts["refuted_actions"] += any(r["found"] for r in entries)
        for field in ("visits", "activated", "limited", "found", "missed_limit"):
            counts[field] += sum(r[field] for r in entries)
    return per_case, counts


def paired(runner, questions, folder, *, strict=True, offset=0):
    folder.mkdir(exist_ok=False)
    network = NetworkCheck(runner.device)
    counts = {m: Counter() for m in ARMS}
    totals = {m: Counter() for m in ARMS}
    reports = []
    # Full-state probes and their answers stay separate. Search gets no
    # reference opponent, labels, actual move or deal identifier.
    with (folder / "rows.jsonl").open("x") as log, (folder / "actions.jsonl").open("x") as detail:
        for base in range(0, len(questions), WIDTH // REPEATS):
            block = questions[base:base+WIDTH//REPEATS]
            first = [(i, j, s, ()) for i, (s, q) in enumerate(block) for j in range(REPEATS)]
            signatures, priors = {}, {}
            reviews = [dict(seed=q["seed"], seat=q["seat"], index=q["index"], mode=q["mode"],
                            repeats=REPEATS) for _, q in block]
            for mode in ARMS:
                group = first
                results, actions = defaultdict(list), defaultdict(list)
                judges = {}
                for step in range(4):
                    if not group:
                        break
                    inputs = [(s, probe_word(offset+base+i, j, step)) for i,j,s,_ in group]
                    rows = checked_decisions(runner, inputs, mode, network, counts[mode])
                    following = []
                    for (i, j, state, path), row in zip(group, rows, strict=True):
                        q = block[i][1]
                        log.write(json.dumps([base+i,j,step,mode,row], separators=(",",":"))+"\n")
                        if not step:
                            if mode == "search":
                                signatures[i,j] = signature(row)
                                starts = {line[0] for line in q["safe"]}
                                priors[i,j] = sum(v for a,v in zip(row["legal"],normalize(row["L"]),
                                                                  strict=True) if a in starts)
                            else:
                                check(signature(row) == signatures[i,j], "unpaired root or draws")
                                if strict and i not in judges:
                                    judges[i] = AnswerCheck(state, q)
                            item, risks = measure(row, q, judges.get(i))
                            check(len(results[i]) == j, "out-of-order repetition")
                            results[i].append(item)
                            actions[i].append(risks)
                            detail.write(json.dumps([base+i,j,mode,risks], separators=(",",":"))+"\n")
                            if not item["played_F"]:
                                continue
                        after = continue_defense(state, q, path, results[i][j], row["action"])
                        if after:
                            following.append((i,j,*after))
                    group = following
                check(not group, "unfinished defense continuation")
                for i, dst in enumerate(reviews):
                    check(len(results[i]) == REPEATS, "wrong repetition count")
                    dst["prior_F"] = mean(priors[i,j] for j in range(REPEATS))
                    dst[mode], hits = summarize(results[i], actions[i])
                    dst[mode]["danger"] = dict(hits)
                    totals[mode].update(hits)
            reports.extend(reviews)
            print("Paired", folder.name, len(reports), "/", len(questions), flush=True)
    network.flush()
    for mode, data in counts.items():
        check(data["verified_political_reply"] == data["reply_political_reply"], "unverified proof")
    check(len(reports) == len(questions), "missing question")
    save(folder / "paired.json", reports)
    return reports, dict(audit=counts, danger=totals, export_rows=network.count,
                         export_errors=network.max_error,
                         files={file: sha256(folder / file)
                                for file in ("rows.jsonl", "actions.jsonl", "paired.json")})


def compare(runner, root):
    questions, digest = frozen(runner.game, root)
    folder = root / "probe"
    records, audit = paired(runner, questions, folder)
    judgment = gate(records)
    print("Political defense", judgment, audit["danger"], flush=True)
    return complete(folder, **judgment, checks=audit, source_digest=digest)
