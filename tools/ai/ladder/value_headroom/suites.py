"""Outcome-blind sampling of replayable states at acting-player decision boundaries."""

from collections import Counter, defaultdict
from itertools import combinations
import random
import time

import numpy as np
import pyspiel
from scipy.optimize import linear_sum_assignment

from ..layout.streams import mix
from ..model import OBSERVATION
from ..s3a import check, save, sha256
from . import BOOT, ROOT, domains, read, require, write_npz
from .external import FOLDER as CALIBRATION, verify_collection
from .games import read_games, replay, restore
from .viewer import science, summarize

DIR = ROOT/"suites"
SETS = ("fit", "test", "one_step", "strategist")
COUNTS = (1400, 600, 300, 300)


def candidates(source):
    """Discard all reward, terminal and future-action fields before selection."""
    frame = read(CALIBRATION/(source+".json"))["index"]
    with np.load(CALIBRATION/(source+".npz")) as data:
        indices = np.flatnonzero((data["options"]>1) & (data["age"]>0) & (data["primary"]==1))
        columns = [data[k][indices].tolist() for k in ("game","seat","age","index","turn")]
    games = defaultdict(list)
    for game, p, age, index, turn in zip(*columns, strict=True):
        row = frame[game]
        games[game].append(dict(source=source, game=game, seed=row["cluster"], leg=row["seat"],
                                viewer=p, age=age, index=index, turn=turn))
    check(len(games) == len(frame), "no decision in a game")
    return games


def patterns(rows):
    possible = defaultdict(list)
    for a,b in combinations(rows,2):
        if b["index"]-a["index"]>=12 and a["viewer"]!=b["viewer"] and a["age"]!=b["age"]:
            possible[a["age"], b["age"], a["viewer"]].append((a,b))
    return possible


def stratified(games, roots, seed):
    """Match games to exact quotas, then draw an eligible pair uniformly."""
    rng = np.random.default_rng(seed)
    choices = [patterns(games[2*j+p]) for j in roots for p in (0,1)]
    strata = [(a,b,p) for a,b in ((1,2),(1,3),(2,3)) for p in (0,1)]
    labels = (strata * (len(choices)//6+1))[:len(choices)]
    # For the 700-game split, alternate the two extra pairs' seats.
    if len(choices)%6 == 4:
        labels[-4:] = [(1,2,0),(1,2,1),(1,3,0),(2,3,1)]
    costs = rng.random((len(choices),len(labels)))
    for j, possible in enumerate(choices):
        for k, strata_key in enumerate(labels):
            if strata_key not in possible:
                costs[j,k] = np.inf
    left, right = linear_sum_assignment(costs)
    for j,k in zip(left,right,strict=True):
        eligible = choices[j][labels[k]]
        yield from eligible[rng.integers(len(eligible))]


def sample_self(games):
    # No assignment is picked using a model, terminal type or payoff.
    viable = [j for j in range(512) if all(patterns(games[j*2+p]) for p in (0,1))]
    check(len(viable) >= 500, "insufficient well-separated pairs")
    ordered = sorted(viable,key=lambda i:mix(BOOT ^ games[i*2][0]["seed"]))
    sides = {}
    for group, roots in (("fit",ordered[:350]), ("test",ordered[350:500])):
        chosen = list(stratified(games,roots,BOOT+(group=="test")))
        cells = Counter((c["age"],c["viewer"]) for c in chosen)
        check(len(cells)==6 and max(cells.values())-min(cells.values())<=1, "unbalanced ages")
        sides[group] = chosen
    return sides


def pressure(obs):
    p = int(obs[2])-1
    gap = obs[22:28].astype(int)-obs[28:34].astype(int)
    rival = science(obs[138:].reshape(-1,6).tolist())[1-p]
    return int(((1-2*p)*gap<0).sum())>=3 or len(rival)>=3


def sample_one(games, game):
    # Prefer high pressure without using labels. Keep both legs of a deal together.
    by_leg = {}
    for j,row in enumerate(read_games("one_step")):
        candidates_by_index = {a["index"]:a for a in games[j]}
        high = []
        for i, _, s, _ in replay(game, row):
            if i in candidates_by_index:
                obs = np.asarray(s.observation_tensor(s.current_player()),dtype=np.int16)
                if pressure(obs):
                    high.append(candidates_by_index[i])
        by_leg[j] = high
    rank = lambda j: (-sum(bool(by_leg[j*2+p]) for p in (0,1)),mix(BOOT ^ games[2*j][0]["seed"]))
    roots = sorted(range(256),key=rank)[:150]
    rng = random.Random(BOOT)
    pairs = sorted(roots, key=lambda j:mix(173 ^ games[2*j][0]["seed"]))
    for k,root in enumerate(pairs):
        for j in (root*2,root*2+1):
            yield dict(rng.choice(by_leg[j] or games[j]),opp=k<100)


def sample_strong(games):
    """Split 300 observations across 64 paired deals and both players evenly."""
    rng = random.Random(BOOT)
    use_three = set(sorted(range(64),key=lambda j:mix(BOOT ^ games[2*j][0]["seed"]))[:22])
    for j in sorted(games):
        pool = games[j]
        n = 3 if j//2 in use_three else 2
        check(len(pool)>=n, "short strategist leg")
        # One per consecutive segment, including short legs. No outcome filter.
        for k in range(n):
            yield rng.choice(pool[len(pool)*k//n:len(pool)*(k+1)//n])


def check_split(rows):
    summary, earlier = {}, set()
    order = []
    intervals = domains()["new"]
    for name, n in zip(SETS,COUNTS,strict=True):
        split = [x for x in rows if x["split"]==name]
        roots = {a["seed"] for a in split}
        grouped = defaultdict(list)
        check(len(split)==n and not roots.intersection(earlier), "deal overlap or wrong count")
        earlier.update(roots)
        for sample in split:
            source = "self" if name in ("fit","test") else name
            lo,hi = intervals[source]
            check(sample["source"]==source and lo<=sample["seed"]<hi and
                  sample["leg"] in (0,1) and sample["age"] in (1,2,3) and
                  sample["game"] == 2*(sample["seed"]-lo)+sample["leg"], "foreign sample")
            grouped[sample["game"]].append(sample["index"])
            if source!="self":
                check(sample["viewer"] == sample["leg"], "opponent turn in test")
            order.append(sample["id"])
        if name in ("fit","test"):
            check(len(roots)*4 == n and all(len(t)==2 and max(t)-min(t)>=12 for t in grouped.values()),
                  "within-game dependence")
        cells = Counter(f'{x["age"]}-{x["viewer"]}' for x in split)
        if name in ("fit","test"):
            check(len(cells)==6 and max(cells.values())-min(cells.values())<=1, "age imbalance")
        check(sum(bool(x.get("opp")) for x in split)==(200 if name=="one_step" else 0),
              "opponent drift subset")
        summary[name] = dict(states=n, deals=len(roots), games=len(grouped), age_by_seat=cells,
                             pressure=sum(x["pressure"] for x in split))
    check(order == list(range(2600)) and len({(a["seed"],a["leg"],a["index"]) for a in rows})==2600,
          "duplicate sample or index order")
    return summary


def make():
    start = time.monotonic()
    require(0)
    require(1)
    verify_collection("external")
    verify_collection("self")
    game = pyspiel.load_game("seven_wonders_duel")
    selected = sample_self(candidates("self"))
    selected["one_step"] = list(sample_one(candidates("one_step"), game))
    selected["strategist"] = list(sample_strong(candidates("strategist")))
    rows, prefixes, features, memory, outcomes = [], [], [], [], []
    sources = {g:list(read_games(g)) for g in ("self","one_step","strategist")}
    columns = read(ROOT/"checks/features.json")
    for name in SETS:
        for state in selected[name]:
            source, p = state["source"], state["viewer"]
            tape = sources[source][state["game"]]
            s = restore(game,tape,state["turn"])
            check(tape["seed"] == state["seed"] and s.current_player()==p, "incorrect root")
            info = np.asarray(s.information_state_tensor(p),dtype=np.int16)
            check(info[6]==state["age"], "incorrect age")
            a,b = summarize(info)
            check(list(a)==columns["snapshot"] and list(b)==columns["history"], "feature order")
            rows.append(dict(state,id=len(rows),split=name,pressure=pressure(info[:OBSERVATION])))
            prefixes.append(info[:OBSERVATION].copy())
            features.append(list(a.values()))
            memory.append(list(b.values()))
            outcomes.append(tape["z"][p])
    summary = check_split(rows)
    DIR.mkdir(exist_ok=True,parents=True)
    save(DIR/"index.json", rows)
    write_npz(DIR/"inputs.npz", prefix=np.asarray(prefixes), snapshot=np.asarray(features,np.float32),
              history=np.asarray(memory,np.float32), z=np.asarray(outcomes,np.int8))
    save(DIR/"split.json",dict(groups=summary, seconds=time.monotonic()-start,
                              index=sha256(DIR/"index.json"), features=sha256(DIR/"inputs.npz")))
    print(summary)


def load():
    splits = read(DIR/"split.json")
    check(sha256(DIR/"index.json")==splits["index"] and sha256(DIR/"inputs.npz")==splits["features"],
          "changed state selection")
    rows = read(DIR/"index.json")
    check(check_split(rows)==splits["groups"], "changed sample grouping")
    return rows


if __name__ == "__main__":
    make()
