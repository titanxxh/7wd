"""Reconstruct all continuation games and lock each actor before scoring it."""

from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
import json
import multiprocessing as mp
import time

import pyspiel
import torch

from ..model import ACTIONS, INFORMATION
from ..progress import save_actor
from ..s3a import check, check_weights, save, sha256, FROZEN
from ..s3a.audit import NetworkCheck
from ..s3a.runner import games
from ..s3b import GAMES, storage
from ..s3b.audit import audit_step, weights
from ..terminal_heads import REASONS
from ..train import Schedule, initialize
from . import BASE, END, FIRST, OLD, ROOT, origin, senate
from .train import BASE_STEPS, actor_path, contract, first_batch, restart_proof, restore_model, timeline


def age_group(lag):
    check(lag >= 0, "future snapshot")
    if not lag:
        return "same"
    if lag <= 64:
        return "1-64"
    if lag <= 128:
        return "65-128"
    return "129-256" if lag <= 256 else "257+"


def replay_step(arm, row):
    torch.set_num_threads(1)
    u = row["update"]
    folder = ROOT / arm / "ppo"
    previous = weights(OLD if u == BASE + 1 else folder, u - 1)
    if arm == "senate" and u == BASE + 1:
        previous = senate.lift(previous)
    net = torch.jit.load(str(actor_path(arm)), map_location="cpu").eval()
    net.load_state_dict(previous)
    report = audit_step(folder, row, ppo_model=net)
    hist = defaultdict(Counter)
    with (storage.checkpoint(folder, u) / "games.jsonl").open("rb") as stream:
        for line in stream:
            _, _, result, reason, _, seat, opponent, version = json.loads(line)
            keys = [opponent]
            if opponent == "history":
                keys.append("age/" + age_group(u - 1 - version))
            for group in keys:
                stats = hist[group]
                stats["games"] += 1
                label = REASONS[reason]
                if seat is not None:
                    result_sign = result[seat]
                    label += {1: "_win", -1: "_loss", 0: "_draw"}[result_sign]
                    stats["points"] += (1 + result_sign) / 2
                stats[label] += 1
    for k, pool in row["pool"].items():
        n = pool["games"]
        score = None if k == "self" else (1 + (2 * hist[k]["points"] - n) / n) / 2
        check(hist[k]["games"] == n and score == pool["score"], "pool count drift")
    return report, dict(hist)


@torch.inference_mode()
def verify_export(model, path):
    net = NetworkCheck("cuda", path)
    check_weights(net.exports[0].state_dict(), {k:v.cpu() for k,v in model.state_dict().items()})
    game = pyspiel.load_game("seven_wonders_duel")
    # Reuse the input-only pilot rather than holding out new evaluation data.
    states = []
    for row in games(ROOT / "pilot/bare-0"):
        state = game.new_initial_state()
        seen = set()
        for p, a in row["transcript"]:
            if p >= 0 and p not in seen and len(state.legal_actions()) > 1:
                states.append(state.clone())
                seen.add(p)
                if len(seen) == 2:
                    break
            state.apply_action(a)
    check(len(states) == 128, "missing pilot seat")
    x = torch.tensor([s.information_state_tensor(s.current_player()) for s in states], device="cuda")
    check(x.size(1) == INFORMATION, "wrong information width")
    mask = torch.zeros((len(states), ACTIONS), device="cuda", dtype=torch.bool)
    for i, s in enumerate(states):
        mask[i, s.legal_actions()] = True
    logits, values = model(x, mask)
    for s, z, v in zip(states, logits.cpu(), values.cpu(), strict=True):
        legal = s.legal_actions()
        net.add(s, legal, z[legal].tolist(), v.item())
    net.flush()
    return dict(rows=net.count, max_error=net.max_error)


def freeze(arm, initial, rows):
    folder = ROOT / arm
    first_batch(arm, folder / "ppo")
    check(storage.read(folder / "restart.json") == restart_proof(folder / "ppo"),
          "missing restart evidence")
    last = rows[-1]
    check(len(rows) == END - BASE + 1 and last["next_seed"] == FIRST + (END-BASE)*GAMES,
          "incomplete training window")
    model, optimizer = initialize(Schedule.for_s2(FROZEN / "scoreboard.jsonl"), "cuda")
    if arm == "senate":
        senate.extend(model, optimizer)
    restore_model(model, optimizer, folder / "ppo", last, arm == "senate")
    if arm == "senate":
        senate.check_clocks(optimizer, last["adam"], BASE_STEPS)
        control = timeline(ROOT / "control/ppo", initial)
        for x, y in zip(rows[1:], control[1:], strict=True):
            check(all(x[k] == y[k] for k in ("first_seed", "next_seed", "history",
                                             "learning_rate", "games", "tuned_bot_hash")),
                  "arms have different schedules")
    else:
        storage.check_steps(optimizer, last["adam"])
    path = actor_path(arm)
    if not path.exists():
        save_actor(model, path)
    return dict(actor=sha256(path), step=last["digest"], arm=arm, updates=len(rows)-1,
                contract=sha256(folder / "ppo/contract.json"), export=verify_export(model, path),
                **{k:last[k] for k in ("update", "train_decisions", "train_games", "next_seed",
                                       "elapsed_ns", "adam")})


def run(arm, jobs):
    initial = origin()
    folder = ROOT / arm
    check(contract(arm, initial) == storage.read(folder / "ppo/contract.json"),
          "changed training contract")
    rows = timeline(folder / "ppo", initial, verify=True)
    meta = freeze(arm, initial, rows)
    lock = folder / "locked.json"
    if lock.exists():
        check(storage.read(lock) == meta, "different endpoint")
    else:
        save(lock, meta)
    print("locked", meta, flush=True)
    started = time.monotonic()
    counts, error = Counter(), [0., 0.]
    windows = [defaultdict(Counter), defaultdict(Counter)]
    with ProcessPoolExecutor(jobs, mp_context=mp.get_context("spawn")) as pool:
        futures = [pool.submit(replay_step, arm, r) for r in rows[1:]]
        for i, task in enumerate(futures):
            report, hist = task.result()
            counts.update(report["counts"])
            error = list(map(max, error, report["max_error"]))
            for group, stats in hist.items():
                windows[i // 64][group].update(stats)
            if (i+1) % 16 == 0:
                print("replayed", arm, i+1, counts["games"], error, flush=True)
    check(counts["games"] == (END-BASE)*GAMES and counts["learner"] ==
          meta["train_decisions"] - initial["train_decisions"], "wrong training totals")
    save(folder / "audit.json", dict(locked=sha256(lock), counts=counts, errors=error,
                                    windows=windows, seconds=time.monotonic() - started))
