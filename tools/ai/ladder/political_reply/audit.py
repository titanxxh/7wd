"""Verify the native traces against actual sampled worlds and a complete rule walk."""

from collections import Counter
from typing import NamedTuple

from ..layout.rules import PLAYER_TURN
from ..layout.streams import sample
from ..rollouts import _ladder
from ..s3a import check
from ..s3a.audit import POLITICAL_REPLY, PROOF, branch_word, proof
from .rules import control, lines, public_decrees, senators


class Check(NamedTuple):
    offset: int
    depth: int
    reason: str
    advances: int
    pruned: int
    merged: int
    excluded: int
    cached: int
    exhausted: int


SKIPPED = ("phase", "depth", "no_senator", "hidden_decree", "deficit", "immediate")
CHECKED = ("political_reply", "exhausted", "limit", "outside")


def check_line(state, trial, trace):
    """The child's hidden allocation must not contribute to the victory."""
    c = Check(*trace)
    _, path, depth, stop, player, value = trial
    check(c.reason == "political_reply" and stop == POLITICAL_REPLY and
          player == state.current_player() and value == 1 and not proof(state),
          "false reply or displaced immediate win")
    line = tuple(path[c.offset:])
    check(2 <= len(line) <= 4 and any(seq == line and cost + c.depth == depth
          for seq, cost, _ in lines(state, max_choices=5-c.depth)), "unproved political line")


def origin(root, row, worlds, weights, i):
    """Reconstruct the first opponent choice, including forced and chance nodes."""
    world, path = row["trials"][i][:2]
    key = row["knowledge"]
    check(sample(branch_word(key, 0x42454C4945460001, i), weights) == world,
          "reply on wrong belief draw")
    s = worlds[world][2].child(path[0])
    choices, draws = 1, 0
    for offset in range(1, len(path)+1):
        check(not s.is_terminal(), "reply past terminal")
        if s.is_chance_node():
            word = branch_word(key, 0x4348414E43450001, i, draws)
            moves = sorted(s.chance_outcomes())
            expected = moves[sample(word, [v for _, v in moves])][0]
            check(offset < len(path) and path[offset] == expected, "changed chance draw")
            draws += 1
        else:
            legal = s.legal_actions()
            if len(legal) > 1 and s.current_player() != root.current_player():
                check(choices < 5 and row["replies"][i][:2] == [offset, choices],
                      "not first opponent choice")
                return s
            check(offset < len(path) and path[offset] in legal, "illegal prefix")
            choices += int(len(legal) > 1)
        s.apply_action(path[offset])
    raise ValueError("no opponent decision in recorded path")


def eligibility(state, trial, c):
    wins = proof(state)
    if wins:
        check(trial[3] == PROOF and trial[1][c.offset:] == [wins[0]], "missed immediate win")
        return "immediate"
    seat = state.current_player()
    obs = state.observation_tensor(seat)
    if obs[3] != PLAYER_TURN:
        return "phase"
    if c.depth == 4:
        return "depth"
    if not senators().keys() & set(state.legal_actions()):
        return "no_senator"
    if public_decrees(obs) != 6:
        return "hidden_decree"
    if sum(max(0, 1-x) for x in control(obs, seat)) > 3:
        return "deficit"
    return None


def check_replies(root, row, counts, samples):
    """Replay every success and cutoff. Sample each other status per batch."""
    chosen = []
    for i, (trace, trial) in enumerate(zip(row["replies"], row["trials"], strict=True)):
        if trace is None:
            check(trial[3] != POLITICAL_REPLY, "missing proof trace")
            continue
        c = Check(*trace)
        check(0 < c.offset <= len(trial[1]) and 1 <= c.depth <= min(4, trial[2])
              and c.reason in SKIPPED + CHECKED and 0 <= c.advances <= 256
              and min(c.pruned, c.merged, c.excluded) >= 0 and -1 <= c.cached < i
              and 0 <= c.exhausted <= 4
              and (c.reason == "political_reply") == (trial[3] == POLITICAL_REPLY)
              and (c.reason != "limit" or c.advances == 256)
              and (c.reason not in SKIPPED or c.advances == 0),
              "invalid reply trace")
        counts["reply_" + c.reason] += 1
        counts["advances"] += c.advances
        counts["pruned"] += c.pruned
        counts["merged"] += c.merged
        counts["outside_edges"] += c.excluded
        if c.cached >= 0:
            earlier = Check(*row["replies"][c.cached])
            check(not c.advances and earlier.cached == -1 and c.exhausted == earlier.exhausted,
                  "invalid cache reference")
            if c.reason == "political_reply":
                saved = row["trials"][c.cached]
                check(earlier.reason == c.reason and trial[1][c.offset:] == saved[1][earlier.offset:]
                      and trial[2]-c.depth == saved[2]-earlier.depth, "wrong cached proof")
            else:
                check(c.reason == "exhausted" and c.exhausted >= 5-c.depth,
                      "non-exhaustive negative reuse")
            counts["cache_" + c.reason] += 1
        elif c.reason == "political_reply":
            counts["fresh_hits"] += 1
            counts["under_30"] += c.advances < 30
        tag = ("reply", c.reason, c.cached >= 0)
        if c.reason in ("political_reply", "limit") or tag not in samples:
            samples.add(tag)
            chosen.append((i, c))
    if not chosen:
        return
    key, digest, worlds = _ladder.legacy_worlds(root)
    check((key, digest) == (row["knowledge"], row["belief"]), "different reply world set")
    weights = [weight for _, weight, _ in worlds]
    for i, c in chosen:
        s = origin(root, row, worlds, weights, i)
        trial = row["trials"][i]
        if c.cached >= 0:
            prev = origin(root, row, worlds, weights, c.cached)
            p = s.current_player()
            check(prev.current_player() == p and prev.legal_actions() == s.legal_actions()
                  and prev.information_state_string(p) == s.information_state_string(p),
                  "reply cache crossed information sets")
        if c.reason == "political_reply":
            check_line(s, trial, row["replies"][i])
        else:
            expected = eligibility(s, trial, c)
            check(expected == (c.reason if c.reason in SKIPPED else None), "wrong reply eligibility")
            if expected not in ("immediate", "phase", "no_senator", "hidden_decree"):
                win = any(lines(s, max_choices=5-c.depth))
                check(not win or c.reason == "limit", "unexplained missed reply")
                counts["cutoff_missed"] += int(win)
        counts["verified_" + c.reason] += 1
