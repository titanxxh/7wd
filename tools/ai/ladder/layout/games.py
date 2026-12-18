"""Natural opening selection and one-card interventions. No replay corpus is read."""

import hashlib
import json

import numpy as np
import pyspiel

from .rules import Board, catalog, eligible, execution, regular
from .streams import REPEATS, Stratum, continuation, coupled, normalize


def observation(state, seat):
    return np.asarray(state.observation_tensor(seat), dtype=np.float32)


def view_hash(obs):
    return hashlib.sha256(obs.tobytes()).hexdigest()


def policy_hash(legal, logits):
    h = hashlib.blake2b(digest_size=16)
    h.update(np.asarray(legal, dtype="<i4").tobytes())
    h.update(np.asarray(logits, dtype="<f4").tobytes())
    return h.hexdigest()


def chance_action(protocol, state, seed):
    # Action strings are the engine's public API for semantic chance descriptors.
    # Material identities here are consumed only by the dealer, never by an actor.
    outcomes = sorted(state.chance_outcomes())
    labels = [state.action_to_string(-1, a).split(":") for a, _ in outcomes]
    _, scope, invocation, _ = labels[0]
    ids = [int(label[3]) for label in labels]
    if ids != sorted(set(ids)) or any(x[:3] != ["chance", scope, invocation] for x in labels):
        raise ValueError("inconsistent chance descriptor")
    word, index = protocol.chance(seed, int(scope), int(invocation), ids, [p for _, p in outcomes])
    return [-1, outcomes[index][0], int(scope), int(invocation), word]


def decode_terminal(state, seat):
    result = json.loads(state.observation_string(seat))
    reason, winner = result["terminal"]
    players = result["referee_players"]
    margin = players[seat]["score_total"] - players[1-seat]["score_total"]
    points = (1 + state.returns()[seat]) / 2
    if reason not in range(1, 6) or points != (0.5 if reason == 5 else int(winner == seat)):
        raise ValueError("terminal outcome mismatch")
    return dict(reason=reason, winner=winner, points=points, margin=margin)


class Measures:
    def __init__(self, before, seat, choice, taken):
        self.before = before
        self.seat = seat
        self.choice = choice
        self.taken = taken
        self.follow = []
        self.after = None
        self.peaks = [[0, 0], [0, 0]]
        self.picks = [0, 0]

    def record(self, actor, obs, legal, action):
        if regular(obs, legal):
            board = Board.observe(obs)
            if self.after is None:
                self.after = board
            self.picks[actor] += 1
            peak = self.peaks[actor]
            peak[0] = max(peak[0], len(board.signs[actor]))
            peak[1] = max(peak[1], board.controlled(actor))
        elif actor == self.seat and self.after is None:
            self.follow.append(action)

    def finish(self, state):
        seat = self.seat
        after = self.after or Board.observe(observation(state, seat))
        details = execution(self.choice, self.before, after, seat, self.taken, self.follow)
        details.update(early=self.after is None, peaks=self.peaks, picks=self.picks)
        return details


class Engine:
    def __init__(self, protocol):
        self.protocol = protocol
        self.game = pyspiel.load_game("seven_wonders_duel")
        self.bots = [pyspiel.load_bot("duel_one_step", self.game, p) for p in (0, 1)]
        catalog()

    def tasks(self, mode, data):
        if mode == "screen":
            return (self.screen(**job) for job in data)
        if mode == "play":
            return (self.branch(data, repeat, forced)
                    for repeat in range(REPEATS) for forced in (False, True))
        from .audit import audit_tasks
        return audit_tasks(self, mode, data)

    def decision(self, state, group, seed, counts, obs, legal):
        actor = state.current_player()
        if group.opponent == "OneStep" and actor != group.seat:
            action = self.bots[actor].step(state)
            if action not in legal:
                raise ValueError("OneStep chose an illegal action")
            return [actor, action]
        logits = yield obs, legal
        index = counts[actor]
        word, column, _ = self.protocol.policy(seed, actor, 1, index, logits)
        counts[actor] += 1
        return [actor, legal[column], index, word, policy_hash(legal, logits)]

    def screen(self, group, index):
        spec = Stratum(group)
        seed = spec.root(index)
        state = self.game.new_initial_state()
        history, counts = [], [0, 0]
        record = dict(root=seed, **spec.fields(), trace=history)
        entered = False
        while not state.is_terminal():
            if state.is_chance_node():
                step = chance_action(self.protocol, state, seed)
            else:
                actor = state.current_player()
                obs = observation(state, actor)
                age = int(obs[6])
                if age > spec.age:
                    break
                entered |= age == spec.age
                legal = sorted(state.legal_actions())
                if age == spec.age and actor == spec.seat:
                    choices = eligible(spec.topic, obs, legal)
                    if choices:
                        # Stop before any ordinary draw at this decision.
                        logits = yield obs, legal
                        candidates = [entry["action"] for entry in choices]
                        mass = sum(p for a, p in zip(legal, normalize(logits)) if a in candidates)
                        return dict(**record, status="accepted", legal=legal, choices=choices,
                                    candidates=candidates, logits=logits, mass=mass,
                                    observation=view_hash(obs))
                step = yield from self.decision(state, spec, seed, counts, obs, legal)
            history.append(step)
            state.apply_action(step[1])
        return dict(**record, status="no_eligible_pick" if entered else "age_not_reached")

    def branch(self, record, repeat, forced):
        spec = Stratum(record["group"])
        seat = spec.seat
        root = record["root"]
        seed = continuation(root, repeat)
        state = self.game.new_initial_state()
        for step in record["trace"]:
            state.apply_action(step[1])
        obs = observation(state, seat)
        legal = sorted(state.legal_actions())
        if (state.current_player() != seat or view_hash(obs) != record["observation"]
                or legal != record["legal"] or eligible(spec.topic, obs, legal) != record["choices"]):
            raise ValueError("fork no longer matches locked sample")
        logits = yield obs, legal
        if logits != record["logits"]:
            raise ValueError("inconsistent FP32 output for a locked prefix")
        pick = coupled(self.protocol, seed, seat, legal, logits, record["candidates"])
        choice = next(c for c in record["choices"] if c["action"] == pick["assigned"])
        first = pick["assigned"] if forced else pick["raw"]
        measures = Measures(Board.observe(obs), seat, choice, first == pick["assigned"])
        state.apply_action(first)
        history, counts = [], [0, 0]
        while not state.is_terminal():
            if state.is_chance_node():
                step = chance_action(self.protocol, state, seed)
            else:
                actor = state.current_player()
                obs = observation(state, actor)
                legal = sorted(state.legal_actions())
                step = yield from self.decision(state, spec, seed, counts, obs, legal)
                measures.record(actor, obs, legal, step[1])
            history.append(step)
            state.apply_action(step[1])
        return dict(root=root, repeat=repeat, seed=seed, forced=forced, pick=pick,
                    first=first, trace=history, terminal=decode_terminal(state, seat),
                    details=measures.finish(state))
