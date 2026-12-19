"""Development-only probes. No question, answer or route enters the search."""

import gzip
import json
from collections import Counter, defaultdict
from functools import lru_cache
from statistics import mean

import numpy as np
import torch

from tools.ai.generate import expand_actions, load_material, load_schema

from .. import S2_RUN
from ..model import ACTIONS
from ..layout.rules import Board, catalog
from ..layout.streams import mix
from . import ACTOR, FROZEN, ROOTS, check, save, sha256
from .audit import LIMIT, NEW, POLITICAL_REPLY, PROOF, TERMINAL, verify_root
from .runner import games
from .stages import complete, development, require_report


SOURCE = S2_RUN.parent / "diagnosis" / "defense"
REPEATS = 32
RISKS = ("science", "political")
FOLLOW = {"choose_conspirator_place_influence", "place_influence", "move_influence"}


@lru_cache(maxsize=1)
def cards():
    return {i: a.arguments[0] for i, a in enumerate(expand_actions(load_schema(), load_material()))
            if a.kind in {"construct_building", "discard_building", "construct_wonder",
                          "prepare_conspiracy"}}


def risk(action):
    building = catalog()[0].get(action)
    if building:
        if building["type"] == "Green":
            return "science"
        if building["subType"] in ("Politician", "Conspirator"):
            return "political"
    return None


def routes(state, topic, seat, path=()):
    """Only immediate green construction or a senator plus up to three operations."""
    if state.is_terminal():
        if (state.returns()[seat] == 1 and
                json.loads(state.observation_string(seat))["terminal"][0] == RISKS.index(topic) + 2):
            yield path
        return
    if state.current_player() != seat or len(path) >= (1 if topic == "science" else 4):
        return
    for a in state.legal_actions():
        if (risk(a) == topic if not path else catalog()[5].get(a) in FOLLOW):
            yield from routes(state.child(a), topic, seat, (*path, a))


def restore(game, prefix):
    s = game.new_initial_state()
    for p, a in prefix:
        check(s.current_player() == p and a in s.legal_actions(), "wrong probe prefix")
        s.apply_action(a)
    return s


def swap(prefix, q):
    # Decode the decreasing pool indices of just the age's final setup
    # shuffle. Re-encode after swapping the two specified face-up cards.
    age = q["age"]
    lengths = (16, 8, 4, 4, 13, 23, 25, 23, 25, 20, 5, 20, 23)
    group = {1: 6, 2: 8, 3: 12}[age]
    start = sum(n - 1 for n in lengths[:group])
    widths = {1: (3, 4, 5, 6, 7), 2: (7, 6, 5, 4, 3), 3: (2, 3, 4, 5, 4, 3, 2)}
    slots = sorted([age * 1000 + 100*r + c for r, w in enumerate(widths[age], 1)
                    for c in range(8-w, 7+w, 2)], reverse=True)
    i, j = (slots.index(p) for p in q["positions"])
    remaining = list(range(len(slots)))
    stop = start + len(slots) - 1
    order = [remaining.pop(a) for _, a in prefix[start:stop]] + remaining
    order[i], order[j] = order[j], order[i]
    pool = list(range(len(slots)))
    swapped = list(prefix)
    for k, item in enumerate(order[:-1], start):
        swapped[k] = [-1, pool.index(item)]
        pool.remove(item)
    return swapped


@torch.inference_mode()
def policy(model, state):
    obs = torch.tensor([state.observation_tensor(state.current_player())])
    legal = state.legal_actions()
    mask = torch.zeros(1, ACTIONS, dtype=torch.bool)
    mask[0, legal] = True
    pi = model(obs, mask)[0][0, legal].double().softmax(0)
    return dict(zip(legal, pi.tolist(), strict=True))


def mass(model, state, lines):
    if () in lines:
        return 1., 1.
    probabilities = policy(model, state)
    by_first = defaultdict(list)
    for a, *rest in lines:
        by_first[a].append(tuple(rest))
    return (sum(probabilities[a] for a in by_first),
            sum(probabilities[a] * mass(model, state.child(a), rest)[1]
                for a, rest in by_first.items()))


def questions(game):
    paths = [SOURCE / "summary.json", SOURCE / "verified-pairs.json",
             FROZEN.parent / "fixed-704.json", S2_RUN / "evaluations/00576-OneStep.jsonl.gz"]
    strict = set(json.loads(paths[0].read_text())["strict_pairs"])
    pairs = [r for r in json.loads(paths[1].read_text()) if r["feat"] in strict]
    fixed = json.loads(paths[2].read_text())["704"]
    with gzip.open(paths[3], "rt") as rows:
        logs = {(g["root_seed"], g["candidate_seat"]): g["transcript"] for g in map(json.loads, rows)}
    check(list(logs) == development(ROOTS), "wrong Development source")
    model = torch.jit.load(str(FROZEN / ACTOR), map_location="cpu").eval()
    check(Counter(q["risk"] for q in pairs) == dict(science=13, political=57)
          and len(strict) == 70, "wrong swap set")
    check(Counter(q["risk"] for q in fixed["finish"]) == dict(science=153, political=277),
          "wrong finishing set")
    probes = []
    for i, (q, old) in enumerate(zip(pairs, fixed["pairs"], strict=True)):
        check(q["feat"] == old["feat"], "wrong pair order")
        h = logs[q["seed"], q["seat"]][:q["i"]]
        x = restore(game, h)
        y = restore(game, swap(h, q))
        for side, s in enumerate((x, y)):
            check(s.current_player() == q["seat"] and s.legal_actions() == q["legal"],
                  "swap changed legal actions")
            danger, safe = (q["left"], q["right"])[::1 - 2*side]
            bad, good = [next(a for a in q["legal"] if a in catalog()[1] and cards()[a] == c)
                         for c in (danger, safe)]
            pi = policy(model, s)
            original = old["layouts"][side]
            check(abs(pi[bad] - original["risky"]) < 1e-8 and
                  abs(pi[good] - original["blocked"]) < 1e-8, "wrong bare preference")
            for a in (bad, good):
                child = s.child(a)
                check(child.current_player() == 1 - q["seat"] and
                      bool(list(routes(child, q["risk"], child.current_player()))) == (a == bad),
                      "swap did not reverse the threat")
            probes.append((s, dict(index=i, risk=q["risk"], feat=q["feat"], side=side,
                                   seed=q["seed"], seat=q["seat"], bad=bad, good=good,
                                   danger=danger, behind=q["behind"],
                                   exact=dict(risky=pi[bad], blocked=pi[good]))))
    for i, old in enumerate(fixed["finish"], len(pairs)):
        h = logs[old["seed"], old["seat"]]
        seat = 1 - old["seat"]
        start = max(j for j, (p, _) in enumerate(h) if p != seat and p >= 0) + 1
        state = restore(game, h[:start])
        lines = list(routes(state, old["risk"], seat))
        check(tuple(a for _, a in h[start:]) in lines, "old answer not reachable")
        opening, finish = mass(model, state, lines)
        check(abs(opening - old["opening"]) < 1e-8 and abs(finish - old["complete"]) < 1e-8,
              "incorrect 704 finishing mass")
        probes.append((state, dict(index=i, seed=old["seed"], seat=seat, risk=old["risk"],
                                   lines=lines, exact=dict(opening=opening, complete=finish))))
    return probes, {p.name: sha256(p) for p in paths}


def probe_word(index, repeat, step):
    # Deliberately independent of board side, policy, seat and source deal.
    return mix(mix(mix(mix(20261216) ^ index) ^ repeat) ^ step)


def assess_pair(q, row, result):
    legal = row["legal"]
    bad, good = legal.index(q["bad"]), legal.index(q["good"])
    for i, label in ((bad, "bad"), (good, "good")):
        result["target_" + label] += row["target"][i]
        result["played_" + label] += int(row["action"] == legal[i])
        result["visits_" + label] += row["N"][i]
        result["sum_" + label] += row["W"][i]
    result["removed_danger"] += int(cards().get(row["action"]) == q["danger"])
    tried = int(row["N"][bad] > 0) + int(row["N"][good] > 0)
    result[f"coverage_{tried}"] += 1
    for trial in row.get("trials", []):
        _, actions, depth, stop, player, value = trial[:6]
        if actions[0] != q["bad"]:
            continue
        result["response_trials"] += 1
        if ((player != q["seat"] and stop in (PROOF, POLITICAL_REPLY))
                or (stop == TERMINAL and value == -1)):
            result["lost_in_search"] += 1
        if len(actions) >= 2 and cards().get(actions[1]) in q["behind"]:
            result["key_reply"] += 1
        if stop in (NEW, LIMIT):
            result[f"evaluated_depth_{depth}"] += 1


def assess_start(q, row, result):
    starts = {line[0] for line in q["lines"]}
    result["opening"] += int(row["action"] in starts)
    result["target_opening"] += sum(pi for a, pi in zip(row["legal"], row["target"], strict=True)
                                    if a in starts)
    result["win_root"] += int(row["kind"] == "win")
    if row["kind"] != "search":
        return
    visits = sum(n for a, n in zip(row["legal"], row["N"], strict=True) if a in starts)
    result["missed_start"] += int(not visits)
    for trial in row["trials"]:
        _, actions, _, stop = trial[:4]
        if actions[0] not in starts:
            continue
        result["winning_starts_tried"] += 1
        if tuple(actions) in q["lines"]:
            result["saw_complete_route"] += 1
        elif stop in (NEW, LIMIT) and any(tuple(actions) == line[:len(actions)] for line in q["lines"]):
            result["cut_before_win"] += 1
        else:
            result["other_continuation"] += 1


def probe(runner, probes, width, directory, mode, *, decide=None):
    results = [Counter() for _ in probes]
    active = [(i, s, rep, ()) for i, (s, _) in enumerate(probes) for rep in range(REPEATS)]
    with (directory / (mode + ".jsonl")).open("x") as out:
        for depth in range(4):
            todo = []
            for offset in range(0, len(active), width):
                group = active[offset:offset + width]
                words = [probe_word(probes[i][1]["index"], rep, depth) for i, _, rep, _ in group]
                # Pass states and random words only. Labels are consulted
                # after the entire batch has returned a decision.
                rows = (decide or runner.decisions)([s for _, s, _, _ in group], words, mode)
                for (i, s, rep, prefix), row, word in zip(group, rows, words, strict=True):
                    q = probes[i][1]
                    result = results[i]
                    check(row["word"] == word and row["legal"] == s.legal_actions()
                          and s.current_player() == row["player"] == q["seat"], "wrong probe")
                    verify_root(row, mode in ("search", "political"), political=mode == "political")
                    out.write(json.dumps([i, rep, depth, row], separators=(",", ":")) + "\n")
                    if "feat" in q:
                        assess_pair(q, row, result)
                        continue
                    if not depth:
                        assess_start(q, row, result)
                    chosen = (*prefix, row["action"])
                    if chosen in q["lines"]:
                        child = s.child(row["action"])
                        check(child.is_terminal() and child.returns()[q["seat"]] == 1,
                              "invalid winning continuation")
                        result["complete"] += 1
                    elif any(line[:len(chosen)] == chosen for line in q["lines"]):
                        todo.append((i, s.child(row["action"]), rep, chosen))
            active = todo
        check(not active, "unfinished probe")
    return results


def aggregate(records):
    summary = {}
    for topic in RISKS:
        selected = [r for r in records if r["risk"] == topic]
        pairs = [r for r in selected if "feat" in r]
        finish = [r for r in selected if "lines" in r]
        by_id = defaultdict(list)
        for q in pairs:
            by_id[q["feat"]].append(q)
        for both in by_id.values():
            check([q["side"] for q in both] == [0, 1], "missing paired layout")

        def counts(method, field):
            correct, flips = 0, 0
            for both in by_id.values():
                if method == "exact":
                    diff = [q["exact"]["blocked"] - q["exact"]["risky"] for q in both]
                else:
                    diff = [q[method][field+"_good"] - q[method][field+"_bad"] for q in both]
                correct += int(min(diff) > 0)
                flips += int(diff[0] * diff[1] > 0)  # Safe action swaps identity.
            return dict(correct=correct, flips=flips)

        output = dict(pairs=len(by_id), finishes=len(finish),
                      exact=counts("exact", ""), teacher=counts("search", "target"),
                      opening=mean(q["exact"]["opening"] for q in finish),
                      complete=mean(q["exact"]["complete"] for q in finish))

        def totals(items, mode):
            total = Counter()
            for q in items:
                total.update(q[mode])
            return dict(total)

        for mode in ("bare", "search"):
            output[mode] = dict(
                played=counts(mode, "played"),
                removed_danger=mean(q[mode]["removed_danger"]/REPEATS for q in pairs),
                pair_totals=totals(pairs, mode),
                opening=mean(q[mode]["opening"]/REPEATS for q in finish),
                complete=mean(q[mode].get("complete", 0)/REPEATS for q in finish),
                finish_totals=totals(finish, mode),
                never_tried=sum(q[mode].get("missed_start", 0) == REPEATS for q in finish))
        summary[topic] = output
    return summary


def matches(runner, path, directory):
    """Count opportunities and conversions in real play, indexed by role and seat."""
    outcomes = defaultdict(Counter)
    errors = defaultdict(list)
    with (directory / "opportunities.jsonl").open("x") as output:
        for game in games(path):
            state = runner.game.new_initial_state()
            rows = iter(game["rows"])
            tape = game["transcript"]
            keys = [("search" if seat == game["candidate_seat"] else "bare") + str(seat)
                    for seat in range(2)]
            five = set()
            for i, (p, a) in enumerate(tape):
                if p >= 0:
                    row = next(rows)
                    key = keys[p]
                    check(row["action"] == a and state.current_player() == p, "game divergence")
                    errors[key].append(row["v"] - game["returns"][p])
                    board = Board.observe(np.asarray(state.observation_tensor(p)))
                    for player in (0, 1):
                        if len(board.signs[player]) >= 5:
                            five.add((keys[player], "science_five"))
                        if board.controlled(player) >= 5:
                            five.add((keys[player], "political_five"))
                    for topic in {risk(move) for move in row["legal"]} - {None}:
                        # A green building can add one symbol. Each Senate
                        # operation can gain at most one extra chamber.
                        if topic == "science" and len(board.signs[p]) < 5:
                            continue
                        if topic == "political" and board.controlled(p) < 3:
                            continue
                        lines = list(routes(state, topic, p))
                        if not lines:
                            continue
                        won = any(tape[i:i+len(line)] == [[p, move] for move in line]
                                  for line in lines)
                        found = any(tuple(t[1]) in lines for t in row.get("trials", []))
                        stats = outcomes[key]
                        stats[topic+"_opportunities"] += 1
                        stats[topic+"_converted"] += int(won)
                        stats[topic+"_direct"] += int(won and row["kind"] == "win")
                        stats[topic+"_tree_seen"] += int(found)
                        stats[topic+"_missed"] += int(not won)
                        output.write(json.dumps(dict(seed=game["root_seed"], key=key, i=i,
                                                     topic=topic, won=won, found=found,
                                                     action=a, lines=lines)) + "\n")
                state.apply_action(a)
            for key, metric in five:
                outcomes[key][metric] += 1
            for player, key in enumerate(keys):
                stats = outcomes[key]
                stats["games"] += 1
                if game["returns"][player] == -1:
                    stats[game["terminal_reason"]+"_losses"] += 1
    result = {}
    for role in ("bare", "search"):
        seats = [role + str(p) for p in (0, 1)]
        for key in [*seats, role]:
            group = seats if key == role else [key]
            stats = sum((outcomes[name] for name in group), Counter())
            values = np.concatenate([errors[name] for name in group])
            result[key] = dict(stats, value_rows=len(values), value_mse=float(np.mean(values**2)),
                               value_bias=float(np.mean(values)))
            for topic in RISKS:
                n = stats[topic+"_opportunities"]
                result[key][topic+"_conversion"] = stats[topic+"_converted"]/n if n else None
    return result


def diagnose(runner, root):
    require_report(root / "evaluations", "evaluated")
    width = require_report(root / "pilot" / "throughput", "passed")["width"]
    directory = root / "diagnosis"
    directory.mkdir(exist_ok=False)
    probes, sources = questions(runner.game)
    records = [q for _, q in probes]
    for mode in ("bare", "search"):
        print("Old Development probes", mode, flush=True)
        results = probe(runner, probes, width, directory, mode)
        for record, result in zip(records, results, strict=True):
            check(mode not in record, "probe results would overwrite question metadata")
            record[mode] = result
    save(directory / "questions.json", records)
    print("Real opportunities", flush=True)
    path = root / "evaluations" / "search-bare"
    check(sha256(path / "games.jsonl") == json.loads((path / "audit.json").read_text())[
        "trajectory_sha256"], "real games changed after audit")
    return complete(directory, sources=sources, repeats=REPEATS, probes=aggregate(records),
                    real=matches(runner, path, directory))
