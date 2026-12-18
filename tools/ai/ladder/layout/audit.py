"""Replay saved decisions in fresh engines with independent Python draws."""

import json
import math
from collections import Counter

from .games import observation, policy_hash, view_hash
from .rules import Board, catalog, eligible, regular
from .streams import BLOCK, FIRST, REPEATS, ROLLOUT, Replay, Stratum, normalize, sample


def check(ok, message):
    if not ok:
        raise ValueError(message)


def apply_recorded(engine, state, spec, seed, step, counts):
    actor, action = step[:2]
    check(state.current_player() == actor and not state.is_terminal(), "seat or state mismatch")
    legal = sorted(state.legal_actions())
    check(action in legal, "recorded move is illegal")
    if actor == -1:
        ids = []
        for a in legal:
            tag, scope, invocation, card = state.action_to_string(-1, a).split(":")
            check(tag == "chance" and [int(scope), int(invocation)] == step[2:4],
                  "chance scope or invocation mismatch")
            ids.append(int(card))
        check(ids == sorted(set(ids)), "unsorted materials")
        distribution = dict(state.chance_outcomes())
        word, index = Replay.chance(seed, step[2], step[3], ids, [distribution[a] for a in legal])
        check(legal[index] == action and word == step[4], "chance key or draw mismatch")
    elif actor != spec.seat and spec.opponent == "OneStep":
        check(len(step) == 2 and engine.bots[actor].step(state) == action, "different OneStep move")
    else:
        obs = observation(state, actor)
        logits = yield obs, legal
        word, index, _ = Replay.policy(seed, actor, 1, counts[actor], logits)
        check([counts[actor], word, policy_hash(legal, logits)] == step[2:],
              "network counter, key or logit digest mismatch")
        check(legal[index] == action, "network draw mismatch")
        counts[actor] += 1
    state.apply_action(action)


def verify_opening(engine, record):
    spec = Stratum((record["root"] - FIRST) // BLOCK)
    check(all(record[k] == v for k, v in spec.fields().items()), "stratum mismatch")
    state = engine.game.new_initial_state()
    counts = [0, 0]
    entered = False
    for step in record["trace"]:
        if not state.is_chance_node():
            actor = state.current_player()
            obs = observation(state, actor)
            check(obs[6] <= spec.age, "continued beyond the target age")
            if obs[6] == spec.age:
                entered = True
                if actor == spec.seat:
                    check(not eligible(spec.topic, obs, state.legal_actions()), "skipped first eligible pick")
        yield from apply_recorded(engine, state, spec, record["root"], step, counts)
    if record["status"] != "accepted":
        check(state.is_terminal() or observation(state, state.current_player())[6] > spec.age,
              "stopped before screening finished")
        check(record["status"] == ("no_eligible_pick" if entered else "age_not_reached"),
              "wrong exclusion reason")
    else:
        check(state.current_player() == spec.seat, "wrong fork seat")
        obs = observation(state, spec.seat)
        legal = sorted(state.legal_actions())
        check(obs[6] == spec.age and legal == record["legal"] and view_hash(obs) == record["observation"],
              "wrong fork observation or legal set")
        candidates = eligible(spec.topic, obs, legal)
        check(candidates and candidates == record["choices"], "eligibility mismatch")
        check(record["candidates"] == sorted(set(c["action"] for c in candidates)), "duplicate card")
        logits = yield obs, legal
        check(logits == record["logits"], "fork logits mismatch")
        mass = sum(normalize(logits)[legal.index(a)] for a in record["candidates"])
        check(math.isclose(mass, record["mass"], abs_tol=1e-14), "mass mismatch")
    return dict(root=record["root"], status=record["status"], steps=len(record["trace"]),
                chance=sum(x[0] == -1 for x in record["trace"]))


def verify_hidden(engine, record):
    # At an Age I/II opening, flip the final binary choice of the setup
    # shuffle for the Age III tableau. All earlier and later actions are fixed.
    seat = record["seat"]
    normal, swapped = (engine.game.new_initial_state() for _ in range(2))
    flipped = 0
    for step in record["trace"]:
        move = step[1]
        alternate = move
        if step[0] == -1 and step[2] == 12 and len(normal.legal_actions()) == 2:
            alternate = 1 - move
            flipped += 1
        check(alternate in swapped.legal_actions(), "hidden swap invalidated prefix")
        normal.apply_action(move)
        swapped.apply_action(alternate)
    check(flipped == 1 and normal.serialize() != swapped.serialize(), "no hidden variation")
    x, y = (observation(st, seat) for st in (normal, swapped))
    l1, l2 = (sorted(st.legal_actions()) for st in (normal, swapped))
    check(x.tobytes() == y.tobytes() and l1 == l2, "hidden variation changed player's view")
    check(eligible(record["topic"], y, l2) == record["choices"], "hidden-dependent reason")
    orig = yield x, l1
    changed = yield y, l2
    check(orig == changed == record["logits"], "hidden-dependent logits")
    return dict(root=record["root"], group=record["group"], seat=seat, scope=12)


def verify_end(state, seat, saved):
    check(state.is_terminal(), "incomplete game")
    view = json.loads(state.observation_string(1-seat))
    reason, winner = view["terminal"]
    left, right = view["referee_players"]
    delta = (left["score_total"] - right["score_total"]) * (1 - 2 * seat)
    points = 0.5 if reason == 5 else float(winner == seat)
    check(state.returns()[seat] == 2 * points - 1 and sum(state.returns()) == 0, "return mismatch")
    check(saved == dict(reason=reason, winner=winner, margin=delta, points=points), "bad terminal")
    board = Board.observe(observation(state, seat))
    check([len(v) for v in board.signs] == [left["science_symbols"], right["science_symbols"]],
          "public symbol count disagrees with engine")


def verify_progress(record, game, snapshots, follow, before, final):
    """Reconstruct immediate effects and all once-per-game threshold indicators."""
    saved = game["details"]
    seat = record["seat"]
    after = snapshots[0][1] if snapshots else final
    check(saved["early"] == (not snapshots), "boundary mismatch")
    for p, key in ((seat, "coins"), (1-seat, "rival_coins")):
        check(saved[key] == after.coins[p] - before.coins[p], "coin change mismatch")
    delta = after.conflict - before.conflict
    check(saved["conflict_delta"] == delta and
          saved["military"] == (delta if seat == before.start_player else -delta), "track delta")
    for p in range(2):
        own = [board for actor, board in snapshots if p == actor]
        signs = max((len(b.signs[p]) for b in own), default=0)
        halls = max((sum(x > y for x, y in zip(b.halls[p], b.halls[1-p])) for b in own), default=0)
        check([signs, halls] == saved["peaks"][p] and len(own) == saved["picks"][p], "peak mismatch")
    target = next(c for c in record["choices"] if c["action"] == game["pick"]["assigned"])
    taken = game["first"] in record["candidates"]
    check(saved["taken"] == taken, "wrong first card")
    if "symbol" in target:
        check(saved["goal"] == (target["symbol"] in after.signs[seat]), "new symbol mismatch")
        return
    choices = {t["action"]: t["to"] - 1 for t in target["targets"]}
    op, which = ("none" if taken else "not_taken"), None
    if taken:
        for a in follow:
            kind = catalog()[5].get(a)
            if kind in ("skip_move_influence", "conspire", "place_influence", "move_influence"):
                which = a
                op = {"skip_move_influence": "skip", "conspire": "conspire"}.get(
                    kind, "target" if a in choices else "other")
                break
    check((op, which) == (saved["first"], saved["operation"]), "first operation mismatch")
    changes = {i: (before.gaps(seat)[i], after.gaps(seat)[i]) for i in choices.values()}
    achieved = {i for i, (v, w) in changes.items() if (v == 0 and w > 0) or (v == -1 and w >= 0)}
    check(bool(achieved) == saved["goal"] and (choices.get(which) in achieved) == saved["held_first"],
          "senate target mismatch")
    check(saved["tied_to_ours"] == any(a == 0 and b > 0 for a, b in changes.values())
          and saved["theirs_to_tied"] == any(a == -1 and b == 0 for a, b in changes.values())
          and saved["theirs_to_ours"] == any(a == -1 and b > 0 for a, b in changes.values()),
          "senate transition mismatch")


def verify_branch(engine, record, game):
    spec = Stratum(record["group"])
    seat = spec.seat
    seed = ROLLOUT + (record["root"] - FIRST) * REPEATS + game["repeat"]
    check(game["root"] == record["root"] and game["seed"] == seed, "seed mismatch")
    state = engine.game.new_initial_state()
    # Every prefix has already been checked through the independent RNG pass.
    for step in record["trace"]:
        check(state.current_player() == step[0] and step[1] in state.legal_actions(), "bad prefix")
        state.apply_action(step[1])
    obs, legal = observation(state, seat), sorted(state.legal_actions())
    check(state.current_player() == seat and view_hash(obs) == record["observation"]
          and legal == record["legal"], "wrong locked prefix")
    logits = yield obs, legal
    check(logits == record["logits"], "changed first distribution")
    pick = game["pick"]
    key, column, probs = Replay.policy(seed, seat, 2, 0, logits)
    raw = legal[column]
    candidates = record["candidates"]
    check(pick["draw"] == key and raw == pick["raw"], "first draw mismatch")
    check(math.isclose(pick["mass"], sum(probs[legal.index(a)] for a in candidates), abs_tol=1e-14),
          "first mass mismatch")
    if raw in candidates:
        check(pick["redraw"] is None and raw == pick["assigned"], "lost coupling")
    else:
        restricted = [logits[legal.index(a)] for a in candidates]
        second_key, j, _ = Replay.policy(seed, seat, 3, 0, restricted)
        check(pick["redraw"] == second_key and candidates[j] == pick["assigned"], "bad redraw")
    first = pick["assigned"] if game["forced"] else raw
    check(first == game["first"] and first in legal, "wrong fork move")
    before = Board.observe(obs)
    state.apply_action(first)
    counts, snapshots, follow = [0, 0], [], []
    for step in game["trace"]:
        actor = state.current_player()
        if actor in (0, 1):
            x, actions = observation(state, actor), state.legal_actions()
            if regular(x, actions):
                snapshots.append((actor, Board.observe(x)))
            elif actor == seat and not snapshots:
                follow.append(step[1])
        yield from apply_recorded(engine, state, spec, seed, step, counts)
    verify_end(state, seat, game["terminal"])
    verify_progress(record, game, snapshots, follow, before, Board.observe(observation(state, seat)))
    tally = Counter("chance" if s[0] == -1 else "bot" if len(s) == 2 else "policy" for s in game["trace"])
    return dict(root=record["root"], repeat=game["repeat"], forced=game["forced"], **tally)


def audit_tasks(engine, mode, data):
    if mode == "verify_openings":
        return (verify_opening(engine, r) for r in data)
    if mode == "hidden":
        return (verify_hidden(engine, r) for r in data)
    if mode == "verify":
        record, games = data
        return (verify_branch(engine, record, g) for g in games)
    raise ValueError(mode)
