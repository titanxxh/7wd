"""Create and lock a new Development-only set before reading either search."""

from collections import Counter

import pyspiel

from ..layout.rules import PLAYER_TURN
from ..s3a import check, save, sha256
from ..s3a.audit import NetworkCheck, audit, proof
from ..s3a.diagnosis import restore
from ..s3a.runner import games
from . import ROOTS, RULES, SOURCE, VERSION, WIDTH
from .rules import answers, control, public_decrees, senators
from .stages import complete, read, require


def deals():
    return [(SOURCE+i, p) for i in range(ROOTS) for p in (0, 1)]


def classify(state, counts):
    """Only the pre-decision state is supplied. Return all admissible answers."""
    p = state.current_player()
    obs = state.observation_tensor(p)
    counts["decisions"] += 1
    if sum(x > 0 for x in control(obs, 1-p)) < 4 or proof(state):
        return
    counts["high_no_win"] += 1
    hidden = public_decrees(obs) != 6
    counts["high_hidden"] += hidden
    legal = state.legal_actions()
    if (obs[3] != PLAYER_TURN or not senators().keys() & set(legal)
            or not set(legal) - senators().keys()):
        return
    counts["with_senator"] += 1
    if hidden:
        counts["senator_hidden"] += 1
        return
    result = answers(state)
    if result:
        counts["selected"] += 1
        counts["danger"] += len(result["danger"])
        counts["defenses"] += len({path[0] for path in result["safe"]})
        counts["lines"] += len(result["safe"])
        return {**result, "legal": legal}


def screen(game, path, mode):
    questions = []
    counts = Counter()
    for g in games(path):
        s = game.new_initial_state()
        seat = g["candidate_seat"]
        for i, (p, a) in enumerate(g["transcript"]):
            check(s.current_player() == p, "screening seat changed")
            if p == seat and (result := classify(s, counts)):
                questions.append(dict(seed=g["root_seed"], mode=mode, seat=p, index=i,
                                      prefix=g["transcript"][:i], **result))
            s.apply_action(a)
        counts["games"] += 1
    return questions, counts


def check_bot(game, path, mode):
    """Cross-check one whole game per seat per batch via OpenSpiel registration."""
    count = 0
    for i, g in enumerate(games(path)):
        if i % WIDTH >= 2:
            continue
        seat = 1 - g["candidate_seat"]
        bot = pyspiel.load_bot("duel_" + mode, game, seat)
        s = game.new_initial_state()
        for p, a in g["transcript"]:
            if p == seat:
                check(bot.step(s) == a, "different rule bot action")
                count += 1
            s.apply_action(a)
    return count


def source(runner, root):
    gate = require(root / "speed/audit", "passed")
    check(gate["timing"] == sha256(root / "speed/result.json"), "speed evidence changed")
    folder = root / "source"
    folder.mkdir(exist_ok=False)
    net = NetworkCheck(runner.device)
    selected, summary = [], {}
    for mode in RULES:
        path = folder / mode
        policies = ("bare", mode)
        print("Source", mode, len(deals()), flush=True)
        run = runner.play(path, deals(), WIDTH, policies, version=VERSION)
        replay = audit(path, deals(), policies, net, version=VERSION)
        n = check_bot(runner.game, path, mode)
        print("Screening", mode, flush=True)
        batch, counts = screen(runner.game, path, mode)
        check(counts["games"] == len(deals()) and counts["decisions"] == replay["inference"],
              "incomplete source")
        summary[mode] = dict(counts, reference_checks=n, source=run["trajectory_sha256"])
        selected.extend(batch)
        print(mode, summary[mode], flush=True)
    selected.sort(key=order)
    check(len({order(q) for q in selected}) == len(selected), "duplicate source question")
    save(folder / "questions.json", selected)
    return complete(folder, locked=True, counts=summary, questions=len(selected),
                    deals=len({q["seed"] for q in selected}),
                    digest=sha256(folder / "questions.json"))


def order(q):
    return q["seed"], q["mode"], q["seat"], q["index"]


def restore_question(game, q):
    s = restore(game, q["prefix"])
    check(q["index"] == len(q["prefix"]) and s.current_player() == q["seat"]
          and s.legal_actions() == q["legal"], "damaged question")
    return s, dict(q, safe=[tuple(line) for line in q["safe"]],
                   danger={int(a): [tuple(line) for line in lines]
                           for a, lines in q["danger"].items()})


def frozen(game, root):
    folder = root / "source"
    locked = require(folder, "locked")
    path = folder / "questions.json"
    check(locked["digest"] == sha256(path), "question set changed")
    items = read(path)
    check(len(items) == locked["questions"] and items == sorted(items, key=order),
          "wrong question count or order")
    return [restore_question(game, q) for q in items], locked["digest"]
