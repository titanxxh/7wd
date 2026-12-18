"""Public eligibility and execution measures for the two frozen-policy questions."""

from dataclasses import dataclass
from functools import lru_cache

from tools.ai.generate import expand_actions, load_material, load_schema


POLITICS = "politics"
SCIENCE = "science"
PLAYER_TURN = 7
PLAYER_AREA = 7
CONSTRUCTED = 2
SNAKE_MARKED = 32
SNAKE_OWNER_CARD = 122 + 3  # Observation material codes are one-based.


@lru_cache(maxsize=1)
def catalog():
    """Read the same tables as the C++ generator, including canonical action IDs."""
    material = load_material()
    actions = expand_actions(load_schema(), material)
    buildings = {v["id"]: v for v in material["categories"]["buildings"]}
    symbols = {}
    for category, offset in (("buildings", 16), ("progress_tokens", 107), ("divinities", 122)):
        for item in material["categories"][category]:
            if item["scientificSymbol"]:
                symbols[offset + item["id"]] = item["scientificSymbol"]
    builds = {i: buildings[a.arguments[0]] for i, a in enumerate(actions)
              if a.kind == "construct_building"}
    discards = {i for i, a in enumerate(actions) if a.kind == "discard_building"}
    place, move = {}, {}
    kinds = {}
    for i, action in enumerate(actions):
        kinds[i] = action.kind
        if action.kind == "place_influence":
            place[action.arguments[0]] = i
        if action.kind == "move_influence":
            move[action.arguments[:2]] = i
    if len(builds) != 91 or len(discards) != 91 or len(place) != 6 or len(move) != 10:
        raise ValueError("inconsistent action registry")
    return builds, discards, symbols, place, move, kinds


def regular(obs, legal):
    return obs[3] == PLAYER_TURN and not catalog()[1].isdisjoint(legal)


def symbols(obs):
    """Read built symbols, owned tokens/gods, and the snake on a rival building."""
    by_code = catalog()[2]
    result = [set(), set()]
    snake, marks = None, []
    for _, code, zone, _, owner, flags in obs[138:].reshape(183, 6).tolist():
        if zone != PLAYER_AREA or owner not in (2, 3) or not code:
            continue
        seat = int(owner) - 2
        if code == SNAKE_OWNER_CARD:
            snake = seat
        symbol = by_code.get(code)
        if symbol and (code > 107 or int(flags) & CONSTRUCTED):
            result[seat].add(symbol)
            if code <= 107 and int(flags) & SNAKE_MARKED:
                marks.append((seat, symbol))
    if snake is not None:
        result[snake].update(symbol for seat, symbol in marks if seat != snake)
    return result


@dataclass(frozen=True)
class Board:
    """Only public pre-action quantities. Seat indices are absolute."""

    halls: tuple
    reserve: tuple
    signs: tuple
    coins: tuple
    conflict: int
    start_player: int

    @classmethod
    def observe(cls, obs):
        if obs.shape != (1236,) or obs[1] != 11:
            raise ValueError("unexpected observation contract")
        return cls(tuple(tuple(map(int, obs[i:i+6])) for i in (22, 28)),
                   tuple(map(int, obs[34:36])), tuple(map(frozenset, symbols(obs))),
                   tuple(map(int, obs[14:16])), int(obs[9]), int(obs[7]) - 4)

    def gaps(self, seat):
        return tuple(a - b for a, b in zip(self.halls[seat], self.halls[1 - seat]))

    def controlled(self, seat):
        return sum(d > 0 for d in self.gaps(seat))


def operations(board, seat, senator):
    """One-based target chambers, indexed by the exact legal follow-up action."""
    _, _, _, place, move, _ = catalog()
    gaps = board.gaps(seat)
    politician = senator["subType"] == "Politician"
    section = senator["senateSection"]
    result = []
    for target, gap in enumerate(gaps, 1):
        if gap not in (-1, 0):
            continue
        if board.reserve[seat] and (not politician or (target + 1) // 2 == section):
            result.append(dict(action=place[target], kind="place", to=target, gap=gap))
        if politician:
            for source in (target - 1, target + 1):
                if not 1 <= source <= 6 or not board.halls[seat][source - 1]:
                    continue
                # Removing one changes the controller only at a tie or our +1.
                if gaps[source - 1] not in (0, 1):
                    result.append(dict(action=move[source, target], kind="move",
                                       source=source, to=target, gap=gap))
    return sorted(result, key=lambda entry: entry["action"])


def eligible(topic, obs, legal):
    """Return one entry per build, never one entry per target."""
    if topic not in (POLITICS, SCIENCE):
        raise ValueError("unknown question")
    if not regular(obs, legal):
        return []
    seat = int(obs[2]) - 1
    if seat not in (0, 1) or obs[4] != seat + 5:
        raise ValueError("expected the acting player's view")
    board = Board.observe(obs)
    deficit = sum(max(0, 1 - d) for d in board.gaps(seat))
    if (topic == POLITICS and deficit <= 3) or (topic == SCIENCE and len(board.signs[seat]) >= 5):
        return []
    builds = catalog()[0]
    choices = []
    for action in sorted(legal):
        card = builds.get(action)
        if card is None:
            continue
        if topic == POLITICS and card["type"] == "Senator":
            targets = operations(board, seat, card)
            if targets:
                choices.append(dict(action=action, card=card["id"], subtype=card["subType"],
                                    deficit=deficit, targets=targets))
        if topic == SCIENCE and card["type"] == "Green":
            symbol = card["scientificSymbol"]
            if symbol and symbol not in board.signs[seat]:
                choices.append(dict(action=action, card=card["id"], symbol=symbol,
                                    held=sorted(board.signs[seat])))
    return choices if len(choices) < len(legal) else []


def first_operation(choice, follow):
    """Classify only the first senate decision, even if blue cards give extra moves."""
    kinds = catalog()[5]
    for action in follow:
        kind = kinds.get(action)
        if kind == "conspire":
            return "conspire", action
        if kind == "skip_move_influence":
            return "skip", action
        if kind in ("place_influence", "move_influence"):
            hit = any(action == target["action"] for target in choice["targets"])
            return ("target" if hit else "other"), action
    return "none", None


def execution(choice, before, after, seat, taken, follow):
    """Compare both branches against the same assigned card's predeclared goals."""
    direction = 1 if seat == before.start_player else -1
    result = dict(taken=taken,
                  coins=after.coins[seat] - before.coins[seat],
                  rival_coins=after.coins[1-seat] - before.coins[1-seat],
                  conflict_delta=after.conflict - before.conflict,
                  military=direction * (after.conflict - before.conflict))
    if "symbol" in choice:
        result["goal"] = choice["symbol"] in after.signs[seat]
        return result
    op, action = first_operation(choice, follow) if taken else ("not_taken", None)
    gaps = after.gaps(seat)
    reached = [t for t in choice["targets"] if gaps[t["to"] - 1] > t["gap"]]
    result.update(first=op, operation=action, goal=bool(reached),
                  held_first=any(t["action"] == action for t in reached),
                  tied_to_ours=any(t["gap"] == 0 for t in reached),
                  theirs_to_tied=any(t["gap"] == -1 and gaps[t["to"] - 1] == 0 for t in reached),
                  theirs_to_ours=any(t["gap"] == -1 and gaps[t["to"] - 1] > 0 for t in reached))
    return result
