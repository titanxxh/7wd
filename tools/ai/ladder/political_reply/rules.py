"""Offline rule oracle. Walk every legal line, with no detector, cutoff or cache."""

from functools import lru_cache

from ..layout.rules import PLAYER_TURN, catalog
from ..s3a.audit import identities, proof
from ..s3a.diagnosis import FOLLOW


@lru_cache(maxsize=1)
def senators():
    return {a: card["id"] + 16 for a, card in catalog()[0].items()
            if card["subType"] in ("Politician", "Conspirator")}


def public_decrees(obs):
    return sum(155 <= obs[i+1] <= 170 and obs[i+2] == 4 and int(obs[i+5]) & 1
               for i in range(138, 1236, 6))


def control(obs, p):
    return tuple(obs[22 + p*6 + i] - obs[22 + (1-p)*6 + i] for i in range(6))


def lines(state, *, defend=False, max_choices=4):
    """Yield (action sequence, non-forced depth, end state) for one senator.

    Build the exhaustive set independently of the native ordering, deficit
    and transposition rules. No skipped, extra-turn or military-token actions.
    """
    p = state.current_player()
    obs = state.observation_tensor(p)
    if obs[3] != PLAYER_TURN or public_decrees(obs) != 6:
        return
    known = identities(state, p)
    age = obs[6]

    def visit(s, path, depth, source):
        if s.is_chance_node():
            return
        x = s.observation_tensor(p)
        if x[6] != age or not (set(x[139::6]) - {0}) <= known:
            return
        if s.is_terminal():
            if not defend and x[12] == 4 and x[13] == p + 4 and s.returns()[p] == 1:
                yield path, depth, s
            return
        if s.current_player() != p:
            if defend and x[3] == PLAYER_TURN and len(path) >= 2:
                yield path, depth, s
            return
        # kChooseConspiratorAction, the three Senate sections and kPlaceInfluence.
        if len(path) >= 4 or x[3] not in (16, 17, 18, 19, 20) or x[5] != source:
            return
        legal = s.legal_actions()
        used = depth + (len(legal) > 1)
        if used <= max_choices:
            for a in legal:
                if catalog()[5][a] in FOLLOW:
                    yield from visit(s.child(a), (*path, a), used, source)

    legal = state.legal_actions()
    for a in legal:
        if a in senators() and senators()[a] in known:
            yield from visit(state.child(a), (a,), int(len(legal) > 1), senators()[a])


def answers(state):
    """Use only this decision. Do not consume a future action or outcome."""
    p = state.current_player()
    legal = state.legal_actions()
    known = identities(state, p)
    danger = {}
    for a in legal:
        if a in senators():
            continue
        other = state.child(a)
        if (other.current_player() != 1-p or len(other.legal_actions()) <= 1 or
                not identities(other, p) <= known or
                other.observation_tensor(p)[6] != state.observation_tensor(p)[6]):
            continue
        threats = [path for path, _, end in lines(other) if identities(end, p) <= known]
        if threats and not proof(other):
            danger[a] = threats
    if not danger:
        return None
    safe = []
    for path, _, other in lines(state, defend=True):
        if not proof(other) and not any(lines(other)):
            safe.append(path)
    if safe:
        return dict(danger=danger, safe=safe)
