"""Player-view diagnostics. Only the projected prefix or its owner's event tape enters here."""

from collections import Counter
from functools import lru_cache

import numpy as np

from ..layout.rules import catalog
from ..model import INFORMATION, OBSERVATION
from ..rollouts import _ladder
from ..s3a import check

# One-based codes in version 11, not referee material indices.
FACE, BUILT, PREPARED, TRIGGERED, LOCKED, SNAKE = 1, 2, 4, 8, 16, 32
DECK, SELECT, DRAFT, CITY, FOUNDATION, TEMPLE = 2, 3, 5, 7, 9, 10
POLITICS = (1, 2, 3, 4, 9, 11, 14, 15)
BUCKETS = dict(senate=POLITICS, disruption=(1, 2, 3, 4, 12, 13, 14, 16),
               building=(7, 8, 11), progress=(5, 10), military=(6,))
GODS = ("science", "economy", "revival", "wonder", "military")
TOKENS = ("science", "military", "politics", "other")
RESOURCES = ("clay", "wood", "stone", "glass", "papyrus")
RISKS = ("symbol", "senator", "shields")


@lru_cache(maxsize=1)
def buildings():
    return {c["id"]: c for c in catalog()[0].values()}


def token_kind(i):
    return "science" if i == 4 else "military" if i in (8, 14) else (
        "politics" if i in (11, 12) else "other")


def add_buckets(out, prefix, ids):
    for key, members in BUCKETS.items():
        out[prefix + "_" + key] = sum(i in members for i in ids)


def assets(x, rows, prices):
    """Known, face-down Pantheon slots have no owner field. Unknown slots count only."""
    me = int(x[2]) + 1
    own = [[], []]
    rival = [0, 0]
    hidden_gods, remnants, stock, locked = [], [], [], []
    unknown = acquired = choosing = 0
    for _, c, zone, pos, owner, flags in rows:
        if zone == CITY and (not c or 139 <= c <= 154):
            acquired += 1
            if flags & TRIGGERED:
                continue
            ready = int(bool(flags & PREPARED))
            if owner == me:
                check(139 <= c <= 154, "unknown own conspiracy")
                own[ready].append(c - 138)
            else:
                rival[ready] += 1
        if zone == TEMPLE and not flags & FACE:
            if c:
                check(123 <= c <= 137, "unexpected private deity")
                hidden_gods.append((GODS[(c - 123) // 3], prices[pos]))
            else:
                unknown += 1
        if zone == DECK and 123 <= c <= 137:
            remnants.append(GODS[(c - 123) // 3])
        if zone == DECK and 139 <= c <= 154:
            stock.append((pos, c - 138))
        if zone == SELECT and 1301 <= pos <= 1302:
            choosing += 1
        if zone == FOUNDATION and owner == me and flags & LOCKED and 108 <= c <= 122:
            locked.append(token_kind(c - 107))
    out = dict(in_hand=len(own[0]), prepared=len(own[1]), rival_in_hand=rival[0],
               rival_prepared=rival[1], can_trigger=int(x[3] == 14 or (x[3] == 7 and x[40] == 1)))
    add_buckets(out, "hand", own[0])
    add_buckets(out, "ready", own[1])
    out["unknown_temple"] = unknown
    out["known_temple_min_cost"] = min((cost for _, cost in hidden_gods), default=0)
    for family in GODS:
        out["known_" + family] = sum(name == family for name, _ in hidden_gods)
        out["returned_" + family] = int(family in remnants)
    # Conspiracies number 16. Position 1 is the bottom. Do not infer a
    # hidden identity from the stack or from a rival's private action.
    top = 16 - acquired - choosing
    add_buckets(out, "top", [i for pos, i in stock if pos == top])
    add_buckets(out, "bottom", [i for pos, i in stock if pos == 1])
    for category in TOKENS:
        out["locked_" + category] = locked.count(category)
    return out


def science(rows):
    pairs = [Counter(), Counter()]
    marks, snake = [], None
    symbols = catalog()[2]
    for _, c, zone, _, owner, flags in rows:
        if zone != CITY or owner < 2 or not c:
            continue
        p = owner - 2
        if c == 125:
            snake = p
        sign = symbols.get(c)
        if sign and (c > 107 or flags & BUILT):
            pairs[p][sign] += 1
            if c <= 107 and flags & SNAKE:
                marks.append((p, sign))
    if snake is not None:
        pairs[snake].update(sym for p, sym in marks if p != snake)
    return pairs


def draft(rows, age):
    """Map each removable source to the targets for which it is the last blocker."""
    board = {pos: c - 16 if c and flags & FACE else 0
             for _, c, zone, pos, _, flags in rows
             if zone == DRAFT and pos // 1000 == age}
    blockers = {pos: {pos + 99, pos + 101}.intersection(board) for pos in board}
    edges = {card: [] for pos, card in board.items() if card and not blockers[pos]}
    for pos, covers in blockers.items():
        if len(covers) == 1:
            source = board[next(iter(covers))]
            if source in edges:
                edges[source].append(board[pos])
    return board, edges


def snapshot(observation, audit=None):
    x = np.asarray(observation)
    check(x.shape == (OBSERVATION,) and x[2] in (1, 2) and x[4] == x[2] + 4,
          "expected acting seat's prefix only")
    rules = _ladder.viewer_rules(x)
    rows = x[138:].reshape(183, 6).astype(np.int32, copy=False).tolist()
    me, age = int(x[2]) - 1, int(x[6])
    other = 1 - me
    start = int(x[7]) - 4
    direction = 1 if me == start else -1
    signed = int(x[9]) * direction
    board, free = draft(rows, age)
    faces = [b for b in board.values() if b]
    gods = {pos: c - 122 for _, c, z, pos, _, flags in rows if z == TEMPLE and c and flags & FACE}
    signs = science(rows)
    out = {f"age_{a}": int(age == a) for a in range(4)}
    out.update(cards=len(board), score_delta=rules[me]["score"] - rules[other]["score"],
               blue_delta=rules[me]["blue_points"] - rules[other]["blue_points"],
               conflict=signed, minerva_present=int(x[10]), minerva=int(x[11]) * direction,
               temple_up=len(gods))
    mask = (x[18:22] == 1).tolist()[::direction]
    for i, live in enumerate(mask):
        out[f"military_{i}"] = int(live)
    gap = (x[22:28].astype(int) - x[28:34].astype(int)) * (1 - 2 * me)
    out["ties"] = int((gap == 0).sum())
    by_id = buildings()
    for side, p, ahead in (("own_", me, gap), ("rival_", other, -gap)):
        r, sig = rules[p], signs[p]
        check(len(sig) == r["symbols"], "science repacking mismatch")
        money = int(x[14+p]) + int(x[16+p])
        quotes, pantheon = r["buildings"], r["pantheon"]
        allowed = {i for i in free if quotes[i][0] <= money}
        active = {g for pos, g in gods.items() if age >= 2 and pantheon[pos] <= money}
        public = dict(score=r["score"], halls=int((ahead > 0).sum()),
                      deficit=int(np.maximum(0, 1 - ahead).sum()), reserve=int(x[34+p]),
                      blue=r["blue"], symbols=len(sig), pairs=sum(n >= 2 for n in sig.values()),
                      new_symbols=sum(by_id[i]["scientificSymbol"] not in sig
                                      for i in faces if by_id[i]["scientificSymbol"]),
                      progress=sum(108 <= c <= 122 and z == CITY and w == p+2
                                   for _, c, z, _, w, _ in rows),
                      military_steps=9 - (signed if p == me else -signed),
                      coins=int(x[14+p]), astarte=int(x[16+p]), surcharge=r["surcharge"],
                      flex_raw=r["choices"][0], flex_goods=r["choices"][1],
                      affordable=len(allowed), free_chains=sum(quotes[i][1] for i in free),
                      wonders_left=sum(1 <= c <= 16 and z == CITY and w == p+2 and not f & BUILT
                                       for _, c, z, _, w, f in rows),
                      activations=len(active))
        public.update(zip(RESOURCES, r["fixed"], strict=True))
        out.update((side + key, value) for key, value in public.items())
        if audit is not None and p == me:
            audit.update(build=allowed, take=set(free), activate=active, edges=free)
    for color in ("Green", "Senator", "Red"):
        out["take_" + color.lower()] = sum(by_id[i]["type"] == color for i in free)
    rival_money = int(x[14+other]) + int(x[16+other])
    # Aggregate per-source counts only after computing the last-blocker relation.
    risk = []
    for targets in free.values():
        counts = [0, 0, 0]
        for i in targets:
            if not i:
                continue
            card = by_id[i]
            sign = card["scientificSymbol"]
            counts[0] += int(bool(sign) and sign not in signs[other])
            counts[1] += int(card["type"] == "Senator" and
                             rules[other]["buildings"][i][0] <= rival_money)
            counts[2] += int(card["type"] == "Red" and card["military"] >= 2)
        risk.append(counts)
    for j, name in enumerate(RISKS):
        out["release_" + name] = sum(r[j] for r in risk)
        out["max_release_" + name] = max((r[j] for r in risk), default=0)
    out["risk_sources"] = sum(any(r) for r in risk)
    out["safe_sources"] = len(free) - out["risk_sources"]
    out.update(assets(x, rows, rules[me]["pantheon"]))
    return out


def history(info):
    """Events in this viewer's projected tape. Never reconstruct a private action."""
    check(info.shape == (INFORMATION,), "missing viewer events")
    mine = int(info[2]) + 3
    tape = info[OBSERVATION:].reshape(-1, 14)
    discarded, scanned, treason, box = set(), set(), set(), set()
    families, slots = [], [0] * 6
    top = bottom = last = 0
    # Action kinds are the one-based canonical registry in WriteEventTensor.
    for _, kind, actor, action, _, arg, _, _, _, c, zone, pos, owner, _ in (
            tape[:np.count_nonzero(tape[:, 0])].astype(np.int32, copy=False).tolist()):
        if kind == 3:
            if actor == 3 and zone == SELECT and pos // 100 in (26, 29, 30) and 108 <= c <= 122:
                scanned.add(c - 107)
            if actor == 3 and zone == 1 and 17 <= c <= 107:
                box.add(c - 16)
            if zone == CITY and 171 <= c <= 180 and owner == 7 - mine:
                families.append(1 + (c - 171) // 2)
        elif kind == 1 and actor == mine:
            if action in (8, 37) and scanned:
                discarded.update(scanned - {arg})
                scanned.clear()
            if action == 33 and box:
                treason.update(box - {arg})
                box.clear()
        elif kind == 2 and actor == 9 - mine and zone == TEMPLE and 1 <= pos <= 6:
            if families:
                slots[pos-1] = families.pop(0)
        elif kind == 1 and actor == 9 - mine and action == 25:
            top += int(arg == 1)
            bottom += int(arg == 0)
            last = 1 if arg == 1 else -1
    # Historical exclusions mean "seen and returned then", not guaranteed
    # continued absence. No attempt to track future private hands.
    out = {"passed_" + key: sum(token_kind(i) == key for i in discarded) for key in TOKENS}
    for color in ("Green", "Senator"):
        out["box_" + color.lower()] = sum(buildings()[i]["type"] == color for i in treason)
    for i, family in enumerate(GODS, 1):
        out["placed_" + family] = slots.count(i)
    for i, family in enumerate(slots, 1):
        out[f"slot_{i}"] = family
    out.update(rival_top=top, rival_bottom=bottom, last_direction=last)
    return out


def summarize(info):
    return snapshot(info[:OBSERVATION]), history(info)
