"""Replay S3b trajectories from seeds. Never supply replay labels to a learner."""

from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
import hashlib
import json
import multiprocessing as mp
import os
import random
import time

import numpy as np
import pyspiel
import torch

from .. import DEFAULT_RUN, S2_RUN
from ..layout.streams import Replay
from ..opponents import tuned_opponent
from ..replay import replay
from ..rollouts import Observer
from ..s3a import ACTOR, FROZEN, check, save
from ..s3a.audit import NetworkCheck, proof, verify_root, verify_tree
from ..selfplay import REASONS, inputs, terminal
from ..train import Schedule
from . import BASE, expected, plan
from .rollout import groups
from .storage import checkpoint, check_files, timeline


def weights(folder, update):
    if update <= BASE:
        path = (DEFAULT_RUN if update <= 192 else S2_RUN) / f"history-{update:05}.pt"
        return torch.load(path, map_location="cpu", mmap=True, weights_only=True)
    return torch.load(checkpoint(folder, update) / "state.pt", map_location="cpu",
                      mmap=True, weights_only=True)["model"]


def network(folder, update):
    net = NetworkCheck("cpu")
    net.exports[0].load_state_dict(weights(folder, update))
    return net


class BatchHash:
    """Reconstruct the actual learner arrays without using the native packer."""

    def __init__(self, game):
        self.observer = Observer(game)
        self.obs = hashlib.sha256()
        self.rows = []
        self.labels = []

    def add(self, s, row):
        self.observer.buffer.set_from(s, s.current_player())
        self.obs.update(self.observer.view)
        self.rows.append((row["legal"], row["L"], row["target"], row["N"]))

    def finish(self):
        result = [self.obs.hexdigest()]
        width = max(len(x[0]) for x in self.rows)
        for j in range(4):
            x = np.full((len(self.rows), width), 0 if j else -1,
                        dtype=np.float32 if j else np.int64)
            for i, row in enumerate(self.rows):
                x[i, :len(row[j])] = row[j]
            result.append(hashlib.sha256(x).hexdigest())
        result.append(hashlib.sha256(np.asarray(self.labels, dtype=np.int64)).hexdigest())
        return result


def bot(game, name, p):
    args = {"token": tuned_opponent("s1").token} if name == "tuned_greedy" else {}
    return pyspiel.load_bot("duel_" + name, game, p, args)


def search_game(game, data, deal, arrays, current, history, counts, probes, *, replies=None):
    seed, learner, opponent, snapshot = deal
    seat = seed % 2
    check((data["root_seed"], data["candidate_seat"], data["opponent"], data["snapshot"])
          == (seed, seat, opponent, snapshot), "wrong seat, opponent or training deal")
    s, rng = game.new_initial_state(), random.Random(seed)
    ordinal = [0, 0]
    examples = []
    for p, a in data["transcript"]:
        check(not s.is_terminal() and s.current_player() == p, "invalid real turn")
        if s.is_chance_node():
            check(rng.choice(s.chance_outcomes())[0] == a, "S2 chance stream changed")
            counts["chance"] += 1
            s.apply_action(a)
            continue
        r = data["rows"][sum(ordinal)]
        legal = s.legal_actions()
        check((r["player"], r["action"], r["legal"]) == (p, a, legal) and a in legal,
              "wrong public legal set or action")
        training = learner is None or learner == p
        kind = r["kind"]
        key = f"{opponent}/{p}/{kind}"
        if training or opponent == "history":
            word = Replay.policy(seed, p, 2026121601 + int(p != seat), ordinal[p], r["L"])[0]
            check(word == r["word"], "wrong search or history random key")
            verify_root(r, training, political=training and replies is not None)
            if training:
                if replies is not None and kind == "search":
                    from ..political_reply.audit import check_replies
                    check_replies(s, r, counts, replies)
                arrays.add(s, r)
                examples.append((p, int(kind == "win")))
                counts[kind] += 1
                counts["trials"] += len(r.get("trials", []))
            if not training:
                key += f"/{snapshot}"
            if key not in probes:
                service = current if training else history
                service.add(s, legal, r["L"], r["v"])
                if kind == "search":
                    verify_tree(s, r, current)
                    counts["trees"] += 1
                elif kind == "win":
                    check(proof(s) == r["wins"], "invalid instant-win target")
                    counts["proofs"] += 1
                probes[key] = [seed, ordinal[p]]
        else:
            check(kind == opponent, "rule seat changed")
            if key not in probes and len(legal) > 1:
                check(bot(game, opponent, p).step(s) == a, "rule bot action changed")
                probes[key] = [seed, ordinal[p]]
                counts["rule_checks"] += 1
        ordinal[p] += 1
        s.apply_action(a)
    z, reason, diff = terminal(s)
    winner = int(pyspiel.PlayerId.INVALID) if reason == 5 else z.index(1)
    check(len(data["rows"]) == sum(ordinal) and z == data["returns"]
          and data["terminal_reason"] == REASONS[reason]
          and data["winner"] == winner and data["candidate_score"] == (z[seat] + 1) / 2
          and data["candidate_score_difference"] == diff * (1 - 2 * seat),
          "terminal label or trajectory length changed")
    for p, win in examples:
        arrays.labels.append([seed, p, z[p], reason, (1 - 2 * p)*diff, win])
    counts["actions"] += sum(ordinal)
    counts["learner"] += len(examples)
    counts["games"] += 1
    counts[REASONS[reason]] += 1


def audit_search(folder, row, roster, source):
    game = pyspiel.load_game("seven_wonders_duel")
    current = network(folder, row["update"] - 1)
    probes, counts = {}, Counter()
    for group, expected_hash in zip(groups(roster), row["example_sha256"], strict=True):
        arrays = BatchHash(game)
        version = group[0][3]
        history = network(folder, version) if version is not None else None
        for deal in group:
            search_game(game, json.loads(next(source)), deal, arrays, current, history,
                        counts, probes)
        if history:
            history.flush()
            counts["history_checks"] += history.count
        check(arrays.finish() == expected_hash, "optimizer inputs differ from replay")
    current.flush()
    check(not source.read(1) and counts["trials"] == 16 * counts["search"]
          and counts["learner"] == counts["search"] + counts["win"] + counts["forced"],
          "extra search data or missing decisions")
    for k in ("search", "forced", "win"):
        check(row["loss"]["by_root"][k]["count"] == counts[k], "learner root count")
    return counts, probes, current.max_error


@torch.inference_mode()
def verify_ppo_probe(record, probe, model, game):
    seed, player, number, legal, chosen, logp, value = probe
    state = game.new_initial_state()
    rng = random.Random(f"{seed}/{player}")
    n = 0
    for a in record[1]:
        if state.current_player() == player:
            if n == number:
                check(a == chosen and legal == state.legal_actions(), "PPO sample mismatch")
                obs = [state.observation_tensor(player)]
                logits, v = model(*inputs(obs, [legal], "cpu"))
                scores = logits[0, legal].double().log_softmax(0)
                error = [abs(float(scores[legal.index(a)]) - logp), abs(float(v[0]) - value)]
                check(max(error) <= 5e-4 and rng.choices(legal, scores.exp().tolist())[0] == a,
                      "PPO sample policy changed")
                return error
            rng.random()
            n += 1
        state.apply_action(a)
    raise ValueError("missing PPO sample")


def audit_ppo(folder, row, roster, source, *, model=None):
    game = pyspiel.load_game("seven_wonders_duel")
    if model is None:
        model = torch.jit.load(str(FROZEN / ACTOR), map_location="cpu").eval()
        model.load_state_dict(weights(folder, row["update"] - 1))
    samples = defaultdict(list)
    for probe in row["probes"]:
        samples[probe[0]].append(probe)
    counts, probes, error = Counter(), {}, [0., 0.]
    by_name = defaultdict(Counter)
    for line, (seed, learner, name, version) in zip(source, roster, strict=True):
        record = json.loads(line)
        check(record[0] == seed and record[5:] == [learner, name, version], "wrong PPO seat or seed")
        result = replay(record, native=True)
        for probe in samples.pop(seed, []):
            key = f"{name}/{probe[1]}"
            check(key not in probes and (learner is None or learner == probe[1]), "invalid PPO probe")
            probes[key] = [seed, probe[2]]
            local = verify_ppo_probe(record, probe, model, game)
            error = list(map(max, error, local))
        counts["chance"] += result["chance"]
        counts["actions"] += sum(result["decisions"])
        counts["games"] += 1
        counts[result["terminal"]] += 1
        stats = by_name[name]
        stats["games"] += 1
        stats[result["terminal"]] += 1
        for p, n in enumerate(result["decisions"]):
            if learner is None or learner == p:
                counts["learner"] += n
                stats[p] += n
                stats["z"] += result["rewards"][p]
    check(not samples and len(probes) == 10, "incomplete PPO probes")
    for name, stats in by_name.items():
        pool = row["pool"][name]
        score = None if name == "self" else (1 + stats["z"] / stats["games"]) / 2
        check(stats["games"] == pool["games"] and [stats[0], stats[1]] == pool["decisions"]
              and score == pool["score"] and all(stats[k] == pool["terminals"].get(k, 0)
                                                for k in REASONS[1:]), "wrong PPO pool counts")
    return counts, probes, error


def audit_step(folder, row, *, ppo_model=None):
    os.environ["DUEL_BOT_SERIAL"] = "1"
    torch.set_num_threads(1)
    start = time.monotonic()
    u = row["update"]
    directory = checkpoint(folder, u)
    check_files(directory, row)
    tuned = tuned_opponent("s1")
    check(row["tuned_bot_hash"] == tuned.policy_hash, "wrong rule version")
    roster = list(expected(plan(row["first_seed"], range(0, u, 16), tuned,
                                row["games"], 2 if row["pilot"] else 10)))
    with (directory / "games.jsonl").open("rb") as source:
        if row["arm"] == "search":
            counts, probes, error = audit_search(folder, row, roster, source)
        else:
            counts, probes, error = audit_ppo(folder, row, roster, source, model=ppo_model)
    check(counts["games"] == row["games"] and counts["learner"] == row["loss"]["decisions"],
          "inconsistent training example count")
    result = dict(update=u, step=row["digest"], counts=counts, probes=probes, max_error=error,
                  seconds=time.monotonic() - start)
    save(folder.parent / "audit" / folder.name / f"{u:05}.json", result)
    return result


def training(root, jobs, pilot=False):
    schedule = Schedule.for_s2(FROZEN / "scoreboard.jsonl")
    start = time.monotonic()
    result = {}
    with ProcessPoolExecutor(jobs, mp_context=mp.get_context("spawn")) as pool:
        for arm in ("search", "ppo"):
            folder = root / arm
            rows = timeline(folder, arm, schedule, pilot=pilot)
            check(len(rows) > 1, "empty arm")
            tasks = [pool.submit(audit_step, folder, row) for row in rows[1:]]
            counts, maxima = Counter(), [0., 0.]
            for i, task in enumerate(tasks, 1):
                report = task.result()
                counts.update(report["counts"])
                maxima = list(map(max, maxima, report["max_error"]))
                if i % 16 == 0 or i == len(tasks):
                    print(arm, i, len(tasks), counts["games"], maxima, flush=True)
            result[arm] = dict(counts=counts, max_error=maxima, updates=len(tasks))
    result["seconds"] = time.monotonic() - start
    save(root / "audit" / "summary.json", result)
    return result
