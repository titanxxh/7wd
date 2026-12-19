"""Independent S3a replay, including a Python reconstruction of sampled trees."""

import json
import math
import time
from collections import Counter
from itertools import zip_longest

import numpy as np
import pyspiel
import torch

from ..layout.games import chance_action, decode_terminal
from ..layout.streams import Replay, mix, normalize, sample
from ..model import ACTIONS, INFORMATION, MASKED_LOGIT
from ..rollouts import _ladder, padded_actions
from . import ACTOR, DIGEST, FROZEN, STRATEGIST, VERSION, check, save, sha256
from .runner import games


REASONS = ("", "military", "science", "political", "civilian", "draw")
TERMINAL, PROOF, NEW, LIMIT, POLITICAL_REPLY = range(5)


def completed(logits, v, n, w):
    indices = [i for i, count in enumerate(n) if count]
    total = sum(n)
    if not indices:
        return normalize(logits)
    weights = normalize([logits[i] for i in indices])
    mean = sum(weight * (w[i] / n[i]) for i, weight in zip(indices, weights, strict=True))
    fallback = (v + total * mean) / (1 + total)
    scale = .1 * (50 + max(n))
    return normalize([x + scale * (w[i] / n[i] if n[i] else fallback)
                      for i, x in enumerate(logits)])


def gumbel(word, action):
    u = ((mix(word ^ action) >> 12) + .5) / 2**52
    return -math.log(-math.log(u))


def close(a, b):
    return len(a) == len(b) and all(math.isfinite(x) and abs(x-y) < 1e-11
                                    for x, y in zip(a, b, strict=True))


def verify_root(row, enabled, *, political=False):
    legal, logits, v = row["legal"], row["L"], row["v"]
    word, p, a = row["word"], row["player"], row["action"]
    n, w = row["N"], row["W"]
    check(legal == sorted(set(legal)) and a in legal and -1 <= v <= 1 and
          len(legal) == len(logits) == len(n) == len(w) and
          all(math.isfinite(x) for x in logits), "bad legal row")
    trials = row.get("trials", [])
    check(("replies" in row) == (political and bool(trials)) and
          ("replies" not in row or len(row["replies"]) == len(trials)),
          "wrong reply trace coverage")
    wins = row["wins"]
    if len(legal) == 1 or not enabled:
        pi = normalize(logits)
        kind = "forced" if len(legal) == 1 else "policy"
        check(not trials and not wins and a == legal[sample(word, pi)], "bare move")
    elif wins:
        kind = "win"
        check(not trials and sorted(set(wins)) == wins and set(wins) <= set(legal),
              "invalid winning set")
        part = normalize([logits[legal.index(x)] for x in wins])
        pi = [0.] * len(legal)
        for x, prob in zip(wins, part, strict=True):
            pi[legal.index(x)] = prob
        check(max(wins, key=lambda x: logits[legal.index(x)] + gumbel(word, x)) == a,
              "wrong winning action")
    else:
        kind = "search"
        check(len(trials) == 16, "ordinary root lacks 16 trials")
        noisy = [x + gumbel(word, y) for x, y in zip(logits, legal, strict=True)]
        order = sorted(range(len(legal)), key=lambda i: -noisy[i])[:4]
        counts, sums = [0] * len(legal), [0.] * len(legal)

        def rank(i):
            return (noisy[i] + .1 * (50 + max(counts)) * (sums[i] / counts[i]), -i)

        for t, trial in enumerate(trials):
            if len(order) > 2 and t == 2 * len(order):
                order = sorted(order, key=rank, reverse=True)[:2]
            i = order[t % len(order)]
            world, path, depth, stop, source, value = trial[:6]
            check(0 <= world < 16 and path[0] == legal[i] and 1 <= depth <= 5 and
                  stop in range(5 if political else 4) and source in (0, 1) and -1 <= value <= 1 and
                  (stop != PROOF or value == 1) and (stop != LIMIT or depth == 5),
                  "invalid simulation or candidate schedule")
            if stop == POLITICAL_REPLY:
                check(source == 1-p and value == 1 and len(trial) == 6,
                      "wrong political reply backup")
            counts[i] += 1
            sums[i] += value if source == p else -value
        check(n == counts and close(w, sums) and a == legal[max(order, key=rank)],
              "invalid visits, backup or final action")
        pi = completed(logits, v, n, w)
        check(min(pi) > 0, "lost unvisited mass")
    if not trials:
        check(not any(n) and not any(w), "unexpected visit without search")
    check(kind == row["kind"] and close(pi, row["target"])
          and abs(sum(row["target"]) - 1) < 1e-10, "wrong target or kind")


def identities(state, player):
    obs = state.observation_tensor(player)
    return set(obs[139:1236:6]) - {0}


def proof(state):
    p = state.current_player()
    wins = []
    for a in state.legal_actions():
        child = state.child(a)
        if not child.is_terminal() or child.returns()[p] != 1:
            continue
        reason = json.loads(child.observation_string(p))["terminal"][0]
        if reason in (1, 2, 3) and identities(child, p) <= identities(state, p):
            wins.append(a)
    return wins


def branch_word(key, lane, trial, ordinal=0):
    return mix(mix(mix(key ^ lane) ^ trial) ^ ordinal)


def verify_tree(root, row, network):
    key, digest, worlds = _ladder.legacy_worlds(root)
    check((key, digest) == (row["knowledge"], row["belief"]), "world set changed")
    check(not proof(root), "missed immediate root win")
    weights = [w for _, w, _ in worlds]
    nodes = {}
    for t, record in enumerate(row["trials"]):
        world, path, depth, stop, source, value = record[:6]
        index = sample(branch_word(key, 0x42454C4945460001, t), weights)
        check(index == world, "world draw changed")
        s = worlds[index][2].child(path[0])
        edges = []
        draws, choices, cursor = 0, 1, 1
        checked = False
        while True:
            if s.is_terminal():
                check(stop == TERMINAL and source == row["player"]
                      and s.returns()[source] == value, "terminal backup")
                break
            p = s.current_player()
            legal = s.legal_actions()
            if s.is_chance_node():
                word = branch_word(key, 0x4348414E43450001, t, draws)
                outcomes = sorted(s.chance_outcomes())
                action = outcomes[sample(word, [q for _, q in outcomes])][0]
                draws += 1
            elif len(legal) == 1:
                action = legal[0]
            else:
                identity = (p, s.information_state_string(p), tuple(legal))
                if choices < 5 and p != row["player"] and not checked and "replies" in row:
                    trace = row["replies"][t]
                    check(trace and trace[:2] == [cursor, choices], "misplaced reply check")
                    checked = True
                    if stop == POLITICAL_REPLY:
                        from ..political_reply.audit import check_line
                        check_line(s, record, trace)
                        choices, cursor = depth, len(path)
                        break
                if choices < 5 and (wins := proof(s)):
                    check(path[cursor:] == [wins[0]] and source == p and stop == PROOF
                          and value == 1, "missing tactical proof")
                    cursor += 1
                    choices += 1
                    break
                if choices == 5 or identity not in nodes:
                    check(stop == (LIMIT if choices == 5 else NEW)
                          and source == p and len(record) == 7, "wrong leaf")
                    network.add(s, legal, record[6], value)
                    if choices < 5:
                        nodes[identity] = (record[6], value, [0]*len(legal), [0.]*len(legal))
                    break
                logits, v, n, w = nodes[identity]
                pi = completed(logits, v, n, w)
                i = max(range(len(legal)), key=lambda j: pi[j] - n[j] / (1 + sum(n)))
                action = legal[i]
                edges.append((p, n, w, i))
                choices += 1
            check(cursor < len(path) and path[cursor] == action, "simulation diverged")
            cursor += 1
            s.apply_action(action)
        check((choices, cursor) == (depth, len(path)), "unexpected continuation")
        if "replies" in row:
            check(checked == (row["replies"][t] is not None), "unexpected reply check")
        for p, n, w, i in edges:
            n[i] += 1
            w[i] += value if source == p else -value


class NetworkCheck:
    """Compare the recorded compact GPU rows with both full-mask exports."""

    def __init__(self, device, actor=FROZEN / ACTOR):
        self.exports = [torch.jit.load(str(actor), map_location=where).eval()
                        for where in dict.fromkeys(["cpu", str(device)])]
        self.inputs = []
        self.max_error = [0., 0.]
        self.count = self.bare = 0

    def add(self, state, legal, logits, v, bare=None):
        p = state.current_player()
        check(legal == state.legal_actions(), "network legal set")
        self.inputs.append((np.asarray(state.information_state_tensor(p), dtype=np.float32),
                            legal, logits, v, bare))
        if len(self.inputs) >= 128:
            self.flush()

    @torch.inference_mode()
    def flush(self):
        if not self.inputs:
            return
        obs, legal, logits, v, bare = zip(*self.inputs, strict=True)
        info = torch.from_numpy(np.stack(obs))
        check(info.shape[1] == INFORMATION, "wrong exported input width")
        ids = torch.from_numpy(padded_actions(legal))
        mask = torch.zeros((len(info), ACTIONS + 1), dtype=torch.bool)
        mask.scatter_(1, torch.where(ids < 0, ACTIONS, ids), True)
        mask = mask[:, :-1].contiguous()
        expected = torch.full(ids.shape, MASKED_LOGIT, dtype=torch.float64)
        expected[ids >= 0] = torch.tensor([x for row in logits for x in row], dtype=torch.float64)
        for model in self.exports:
            device = next(model.parameters()).device
            raw, val = model(info.to(device), mask.to(device))
            raw = raw.cpu()
            check(torch.equal(raw != MASKED_LOGIT, mask), "export legal columns changed")
            local = raw.gather(1, ids.clamp_min(0)).double().masked_fill(ids < 0, MASKED_LOGIT)
            err = (expected.log_softmax(1) - local.log_softmax(1)).abs()[ids >= 0].max()
            dv = (val.cpu().double() - torch.tensor(v, dtype=torch.float64)).abs().max()
            check(err.item() <= 5e-4 and dv.item() <= 5e-4, "export exceeds tolerance")
            self.max_error = [max(self.max_error[0], err.item()), max(self.max_error[1], dv.item())]
            # Replay the original export's move using the original seat stream.
            for i, move in enumerate(bare):
                if move is None:
                    continue
                word, action = move
                z = local[i, :len(legal[i])].tolist()
                check(legal[i][sample(word, normalize(z))] == action, "bare export diverged")
        self.count += len(self.inputs)
        self.bare += sum(move is not None for move in bare)
        self.inputs.clear()


def replay(game, rowset, policies, network, probes, counts, all_roots=False):
    seed = rowset["root_seed"]
    seat = rowset["candidate_seat"]
    s = game.new_initial_state()
    decisions = [0, 0]
    for player, action in rowset["transcript"]:
        check(not s.is_terminal() and player == s.current_player(), "wrong real seat")
        if s.is_chance_node():
            if all_roots:
                expected = chance_action(Replay, s, seed)[1]
            else:
                scope, invocation, ids = _ladder.chance_descriptor(s)
                outcomes = sorted(s.chance_outcomes())
                _, index = Replay.chance(seed, scope, invocation, ids, [p for _, p in outcomes])
                expected = outcomes[index][0]
            check(action == expected, "incorrect real chance")
            counts["chance"] += 1
        else:
            row = rowset["rows"][sum(decisions)]
            legal = s.legal_actions()
            check(row["player"] == player and legal == row["legal"]
                  and action in legal and action == row["action"], "wrong action or legal set")
            mode = policies[int(player != seat)]
            kind = row["kind"]
            counts[kind] += 1
            if mode in ("strategist", "greedy", "one_step"):
                check(kind == mode, "reference replaced")
            else:
                word, _, _ = Replay.policy(seed, player, 2026121601 + int(player != seat),
                                           decisions[player], row["L"])
                check(word == row["word"], "real policy word")
                political = mode in ("political", "political_uncached")
                verify_root(row, mode == "search" or political, political=political)
                counts["inference"] += 1
                counts["legal"] += len(legal)
                if kind == "search":
                    counts["unvisited"] += row["N"].count(0)
                    counts["search_legal"] += len(legal)
                    counts["changed_top"] += int(np.argmax(row["target"]) != np.argmax(row["L"]))
                    for trial in row["trials"]:
                        counts["trials"] += 1
                        counts[f"depth_{trial[2]}"] += 1
                        counts[("terminal", "proof", "new", "limit", "political_reply")[trial[3]]] += 1
                        counts["inference"] += int(trial[3] in (NEW, LIMIT))
                    if political:
                        from ..political_reply.audit import check_replies
                        check_replies(s, row, counts, probes)
                probe = (player, kind) not in probes
                if all_roots or probe:
                    move = (word, action) if mode == "bare" else None
                    network.add(s, legal, row["L"], row["v"], move)
                if probe:
                    probes.add((player, kind))
                    if kind == "search":
                        verify_tree(s, row, network)
                        counts["tree_checks"] += 1
                    elif kind == "win":
                        check(proof(s) == row["wins"], "public win changed")
                        counts["proof_checks"] += 1
            decisions[player] += 1
        s.apply_action(action)
    check(s.is_terminal() and sum(decisions) == len(rowset["rows"]), "incomplete game")
    terminal = decode_terminal(s, seat)
    check(REASONS[terminal["reason"]] == rowset["terminal_reason"]
          and terminal["winner"] == rowset["winner"] and rowset["returns"] == s.returns()
          and rowset["candidate_score"] == terminal["points"]
          and rowset["candidate_score_difference"] == terminal["margin"],
          "wrong terminal, reward or score")
    counts["decisions"] += sum(decisions)
    counts["games"] += 1


def audit(directory, deals, policies, network, *, all_roots=False, actor=DIGEST, version=VERSION):
    start = time.monotonic()
    run = json.loads((directory / "run.json").read_text())
    check(run["actor"] == actor and run["version"] == version
          and run["policies"] == list(policies) and run["games"] == len(deals)
          and run["trajectory_sha256"] == sha256(directory / "games.jsonl")
          and run["timing_sha256"] == sha256(directory / "timing.jsonl"),
          "wrong search run or corrupted files")
    if "strategist" in policies:
        check(run["strategist"] == STRATEGIST, "wrong reference hash")
    game = pyspiel.load_game("seven_wonders_duel")
    counts = Counter()
    old_rows = network.count
    old_bare = network.bare
    for i, (g, pair) in enumerate(zip_longest(games(directory), deals)):
        check(g is not None and pair == (g["root_seed"], g["candidate_seat"]),
              "unexpected or missing root")
        if i % run["width"] == 0:
            probes = set()
        replay(game, g, policies, network, probes, counts, all_roots)
    network.flush()
    check(counts["inference"] == run["rows"] and counts["trials"] == 16 * counts["search"],
          "incomplete inference accounting")
    result = {**counts, "export_rows": network.count - old_rows,
              "bare_replayed": network.bare - old_bare, "max_export_errors": network.max_error.copy(),
              "seconds": time.monotonic() - start, "trajectory_sha256": run["trajectory_sha256"]}
    save(directory / "audit.json", result)
    return result
