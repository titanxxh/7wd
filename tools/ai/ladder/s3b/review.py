"""Independent Development replays, fixed diagnostics and paired decisions."""

from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
import gzip
import json
import multiprocessing as mp
import os
from pathlib import Path
from statistics import mean
import time

import numpy as np
import pyspiel
import torch

from .. import S2_RUN
from ..evaluation import FIRST_ROOT, ROOTS, paired_interval, paired_scores
from ..layout.games import decode_terminal
from ..layout.rules import Board
from ..layout.streams import Replay
from ..model import ACTIONS, INFORMATION, MASKED_LOGIT
from ..opponents import BOT_HASHES
from ..progress import paired_gates
from ..rollouts import Observer, _ladder
from ..s3a import ACTOR, FROZEN, check, save, sha256
from ..s3a.diagnosis import RISKS, mass, policy, questions, risk, routes
from ..terminal_heads import REASONS
from ..train import Schedule
from .audit import bot
from .measure import REFERENCES, REVIEW, locked, select
from .storage import read, timeline
from . import ROOT


def delta(left, right):
    check(left.shape == right.shape and left.ndim == 2 and left.shape[1] == 2, "wrong pairs")
    diff = left - right
    low, high = paired_interval(diff)
    return dict(score=float(diff.mean()), ci95=[low, high], seats=diff.mean(0).tolist(),
                verdict="higher" if low > 0 else "lower" if high < 0 else "inconclusive")


def short_lines(s, obs, legal, tape, i, p, keys, reached, events):
    board = Board.observe(obs)
    for side in (0, 1):
        if len(board.signs[side]) >= 5:
            reached.add((keys[side], "science_five"))
        if board.controlled(side) >= 5:
            reached.add((keys[side], "political_five"))
    for topic in sorted({risk(a) for a in legal} - {None}):
        if topic == "science" and len(board.signs[p]) < 5:
            continue
        if topic == "political" and board.controlled(p) < 3:
            continue
        lines = list(routes(s, topic, p))
        if lines:
            won = any(tape[i:i+len(line)] == [[p, a] for a in line] for line in lines)
            start = tape[i][1] in {line[0] for line in lines}
            events.append(dict(index=i, player=keys[p], topic=topic, action=tape[i][1],
                               start=start, won=won, lines=lines))


class Match:
    """Use independent policy streams and only the actor-visible observation prefix."""

    def __init__(self, actor, name):
        self.game = pyspiel.load_game("seven_wonders_duel")
        self.name = name
        self.observer = Observer(self.game)
        self.mask = torch.zeros((1, ACTIONS), dtype=torch.bool)
        self.info = torch.zeros((1, INFORMATION))
        self.prefix = self.info[0, :len(self.observer.view)]
        self.nets = [torch.jit.load(str(actor), map_location="cpu").eval()]
        if name == "704" or isinstance(name, Path):
            reference = FROZEN / ACTOR if name == "704" else name
            self.nets.append(torch.jit.load(str(reference), map_location="cpu").eval())
        elif name != "Random":
            rule = {"OneStep": "one_step", "Greedy": "greedy",
                    "TunedGreedy": "tuned_greedy"}[name]
            self.bots = [bot(self.game, rule, p) for p in (0, 1)]

    @torch.inference_mode()
    def replay(self, data):
        seed, seat = data["root_seed"], data["candidate_seat"]
        s = self.game.new_initial_state()
        decisions, chance = [0, 0], 0
        keys = ["candidate" if p == seat else "opponent" for p in (0, 1)]
        tape = data["transcript"]
        reached, events, samples, error = set(), [], 0, 0.
        for i, (p, a) in enumerate(tape):
            check(not s.is_terminal() and s.current_player() == p, "invalid acting seat")
            if s.is_chance_node():
                scope, invocation, ids = _ladder.chance_descriptor(s)
                outcomes = sorted(s.chance_outcomes())
                _, k = Replay.chance(seed, scope, invocation, ids, [v for _, v in outcomes])
                check(a == outcomes[k][0], "incorrect evaluation chance")
                chance += 1
                s.apply_action(a)
                continue
            other = int(p != seat)
            legal = s.legal_actions()
            check(a in legal, "illegal evaluation action")
            if other < len(self.nets) or self.name == "OneStep":
                self.observer.buffer.set_from(s, p)
            if self.name == "OneStep":
                short_lines(s, self.observer.view, legal, tape, i, p, keys, reached, events)
            if other < len(self.nets):
                net = self.nets[other]
                self.prefix.copy_(torch.from_numpy(self.observer.view))
                self.mask.zero_()
                self.mask[0, legal] = True
                raw, value = net.ladder_cpu_logits(self.info, self.mask)
                logits = raw[0, legal].tolist()
                if not decisions[p]:
                    full = torch.tensor([s.information_state_tensor(p)])
                    x, v = net(full, self.mask)
                    check(torch.equal(x != MASKED_LOGIT, self.mask), "wrong export mask")
                    d = (x.log_softmax(1) - raw.log_softmax(1))[self.mask].abs().max()
                    error = max(error, float(d), float((v - value).abs().max()))
                    check(error <= 5e-4, "inconsistent full and compact actor")
                    samples += 1
                index = Replay.policy(seed, p, 2026121601 + other, decisions[p], logits)[1]
                move = legal[index]
            elif self.name == "Random":
                word = int(BOT_HASHES["Random"], 16)
                index = Replay.policy(seed, p, word, decisions[p], [0.] * len(legal))[1]
                move = legal[index]
            else:
                move = self.bots[p].step(s)
            check(move == a, f"policy divergence at {seed}/{seat}/{i}: {move} vs {a}")
            decisions[p] += 1
            s.apply_action(a)
        check(s.is_terminal() and data["chance_count"] == chance
              and data["candidate_decision_count"] == decisions[seat]
              and data["opponent_decision_count"] == decisions[1-seat], "evaluation length")
        result = decode_terminal(s, seat)
        check(data["returns"] == s.returns() and data["terminal_reason"] == REASONS[result["reason"]]
              and data["winner"] == result["winner"] and data["candidate_score"] == result["points"]
              and data["candidate_score_difference"] == result["margin"], "bad evaluation result")
        return dict(seed=seed, seat=seat, decisions=sum(decisions), chance=chance, events=events,
                    reached=sorted(reached), samples=samples, error=error)


def replay_slice(actor, name, data):
    os.environ["DUEL_BOT_SERIAL"] = "1"
    torch.set_num_threads(1)
    match = Match(actor, name)
    return [match.replay(d) for d in data]


def verify_match(pool, actor, name, path, output):
    start = time.monotonic()
    with gzip.open(path, "rb") as source:
        data = [json.loads(line) for line in source]
    stats = paired_scores(data, ROOTS)
    futures = [pool.submit(replay_slice, actor, name, data[i:i+48]) for i in range(0, len(data), 48)]
    keys = [(FIRST_ROOT + i, p) for i in range(ROOTS) for p in (0, 1)]
    totals, routes_by_role = Counter(), defaultdict(Counter)
    error = 0.
    events = []
    for expected, r in zip(keys, (r for f in futures for r in f.result()), strict=True):
        check(expected == (r["seed"], r["seat"]), "replayed wrong seat")
        error = max(error, r["error"])
        for key in ("decisions", "chance", "samples"):
            totals[key] += r[key]
        if name != "OneStep":
            continue
        for role, event in r["reached"]:
            routes_by_role[f"{role}-{r['seat'] if role == 'candidate' else 1-r['seat']}"][event] += 1
        for event in r["events"]:
            role = event["player"]
            record = routes_by_role[f"{role}-{r['seat'] if role == 'candidate' else 1-r['seat']}"]
            topic = event["topic"]
            record[topic] += 1
            record[topic + "_start"] += event["start"]
            record[topic + "_won"] += event["won"]
            events.append(dict(seed=r["seed"], seat=r["seat"], **event))
    if name == "OneStep":
        save(output / "short-lines.json", events)
    stats.update(audit=dict(**totals, max_error=error, routes=routes_by_role,
                            seconds=time.monotonic() - start, sha256=sha256(path)))
    scores = np.array([r["candidate_score"] for r in data]).reshape(-1, 2)
    return stats, scores


@torch.inference_mode()
def fixed(actor, probes, folder):
    net = torch.jit.load(str(actor), map_location="cpu").eval()
    rows, result = [], {}
    for s, q in probes:
        if "feat" in q:
            pi = policy(net, s)
            values = dict(risky=pi[q["bad"]], blocked=pi[q["good"]])
        else:
            start, finish = mass(net, s, q["lines"])
            values = dict(opening=start, complete=finish)
        rows.append(dict(**q, student=values))
    for topic in RISKS:
        pairs = defaultdict(list)
        finish = []
        for r in rows:
            if r["risk"] != topic:
                continue
            if "feat" in r:
                pairs[r["feat"]].append(r["student"]["blocked"] - r["student"]["risky"])
            else:
                finish.append(r["student"])
        check(all(len(d) == 2 for d in pairs.values()), "missing layout")
        result[topic] = dict(pairs=len(pairs), correct=sum(min(d) > 0 for d in pairs.values()),
                             flips=sum(d[0]*d[1] > 0 for d in pairs.values()),
                             finishes=len(finish), opening=mean(q["opening"] for q in finish),
                             complete=mean(q["complete"] for q in finish))
    save(folder / "questions.json", rows)
    return result


def gates(results, meta, candidate):
    entries = [dict(results[k], candidate=candidate, opponent=k, run=candidate, stage="S2",
                    train_games=meta["train_games"], update=meta["update"])
               for k in REFERENCES if k != "704"]
    gates = paired_gates(entries, greedy_floor=856 / 1528)
    gates["above_704"] = results["704"]["ci95"][0] > .5
    gates["multiple_winning_routes"] = all(
        sum(outcome[0] > 0 for outcome in r["terminal_wdl"].values()) > 1 for r in results.values())
    return gates


def review(jobs):
    from .measure import LOCK
    start = time.monotonic()
    torch.set_num_threads(1)
    lock = locked()
    schedule = Schedule.for_s2(FROZEN / "scoreboard.jsonl")
    histories = [timeline(ROOT / arm, arm, schedule) for arm in ("search", "ppo")]
    endpoints, timing = select(*histories)
    check(all(lock[k] == v for k, v in timing.items()), "incorrect time bracket")
    audit = read(ROOT / "audit/summary.json")
    for arm, rows in zip(("search", "ppo"), histories, strict=True):
        counts = Counter()
        for r in rows[1:]:
            report = read(ROOT / "audit" / arm / f"{r['update']:05}.json")
            check(report["step"] == r["digest"], "stale trajectory audit")
            counts.update(report["counts"])
        check(dict(counts) == audit[arm]["counts"] and
              counts["learner"] == rows[-1]["train_decisions"] - rows[0]["train_decisions"],
              "wrong training total")
    for group, row in endpoints.items():
        check(lock["actors"][lock["groups"][group]]["digest"] == row["digest"], "wrong endpoint")
    speed = read(REVIEW / "speed/audit.json")
    check(speed["verified"] and speed["timing"]["actor"] ==
          lock["actors"][lock["groups"]["search"]]["sha256"], "wrong speed actor")
    probes, sources = questions(pyspiel.load_game("seven_wonders_duel"))
    result = dict(endpoints=sha256(LOCK), timing=timing, groups=lock["groups"], comparisons={},
                  actors={}, speed=speed["timing"], questions=sources)
    scores = defaultdict(dict)
    with ProcessPoolExecutor(jobs, mp_context=mp.get_context("spawn")) as pool:
        for key, meta in lock["actors"].items():
            folder = REVIEW / key
            actor = REVIEW / f"{key}.ts"
            summary = {}
            for name in REFERENCES:
                file = folder / f"{name}.jsonl.gz"
                recorded = read(folder / f"{name}.json")
                values, scores[key][name] = verify_match(pool, actor, name, file, folder)
                check(all(recorded[k] == v for k, v in values.items() if k != "audit")
                      and recorded["sha256"] == values["audit"]["sha256"]
                      and recorded["actor"] == meta["sha256"], "wrong evaluation summary")
                summary[name] = values
                save(folder / f"{name}.audit.json", values)
                print("verified", key, name, values["audit"]["decisions"], flush=True)
            result["actors"][key] = dict(results=summary, gates=gates(summary, meta, key),
                                         questions=fixed(actor, probes, folder))
        old = S2_RUN / "evaluations/00704-OneStep.jsonl.gz"
        stats, prior = verify_match(pool, FROZEN / ACTOR, "OneStep", old, REVIEW / "baseline")
        result["baseline"] = stats
    search = lock["groups"]["search"]
    for group, key in lock["groups"].items():
        result["actors"][key]["delta_OneStep_704"] = delta(scores[key]["OneStep"], prior)
        if key != search:
            result["comparisons"][group] = {
                k: delta(scores[search][k], scores[key][k]) for k in REFERENCES}
    rule = result["comparisons"].get("equal_time", {}).get("704", {}).get("verdict")
    result["time_verdict"] = rule or "missing"
    result["stopped"] = rule == "lower"
    result["passed"] = (rule is not None and rule != "lower" and speed["timing"]["passed"]
                        and all(result["actors"][search]["gates"].values()))
    result["seconds"] = time.monotonic() - start
    save(REVIEW / "result.json", result)
    return result
