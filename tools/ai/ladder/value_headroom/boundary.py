"""Independent checks on the 64 held pilot games. No access to a training loop."""

from collections import Counter
import json
import time

import numpy as np
import pyspiel
import torch

from tools.ai.generate import expand_actions, load_material, load_schema
from ..model import ACTIONS, OBSERVATION
from ..ppo_growth import frozen
from ..rollouts import _ladder
from ..s3a import check, save, sha256
from . import ROOT, complete, exported, read
from .games import read_games, replay
from .preflight import contract
from .viewer import (CITY, DRAFT, FACE, PREPARED, RESOURCES, TEMPLE, TRIGGERED,
                     history, snapshot, summarize)


def legal_check(actions, legal, details, summary):
    def first(kind):
        return {actions[a].arguments[0] for a in legal if actions[a].kind == kind}
    check(first("construct_building") == details["build"], "coin/chain quote")
    check(first("discard_building") == details["take"], "draft geometry")
    check(first("activate_divinity") == details["activate"], "temple cost")
    check(len(first("trigger_conspiracy")) == summary["prepared"] * summary["can_trigger"],
          "trigger count")


def settled_check(state, player, summary):
    # Audit only. These data are never used to construct a feature or prediction.
    public = json.loads(state.observation_string(player))["referee_players"]
    for prefix, p in (("own_", player), ("rival_", 1 - player)):
        expected = public[p]
        check(summary[prefix+"score"] == expected["score_total"] and
              summary[prefix+"symbols"] == expected["science_symbols"] and
              [summary[prefix+r] for r in RESOURCES] == expected["produced_resources"],
              "score, symbols or income differ from the engine")


@torch.inference_mode()
def value_check(learner, actor, cpu, rows):
    """Training loss, environment, exported service and compact CPU path."""
    x = torch.tensor(np.stack([i for i, _ in rows]), dtype=torch.float32, device="cuda")
    mask = np.zeros((len(rows), ACTIONS), dtype=np.bool_)
    for j, (_, legal) in enumerate(rows):
        mask[j, legal] = True
    m = torch.from_numpy(mask).cuda()
    o = x[:, :OBSERVATION]
    h = learner.inputs(o)
    raw = learner(x, m)[1]
    tests = dict(training=learner.policy.training_heads(h, m)[1],
                 native=learner.policy.value(learner.policy.trunk(h)).squeeze(-1).tanh(),
                 exported=actor(x, m)[1], prefix_only=actor(o, m)[1],
                 cpu=cpu(x.cpu(), m.cpu())[1].cuda(),
                 compact=cpu.ladder_cpu_logits(x[:1].cpu(), m[:1].cpu())[1].cuda())
    errors = {k: float((pred - raw[:len(pred)]).abs().max()) for k, pred in tests.items()}
    check(all(v <= 5e-4 for v in errors.values()), f"model mismatch {errors}")
    return errors


def opportunities(x):
    """Only public metadata is used to decide which roots are worth testing."""
    for _, c, z, _, w, f in x[138:OBSERVATION].reshape(-1, 6).tolist():
        if c:
            continue
        if z == DRAFT:
            yield "draft"
        if z == TEMPLE:
            yield "temple"
        if z == CITY and w == 4 - x[2] and not f & TRIGGERED:
            yield "prepared" if f & PREPARED else "hand"


def hidden(state, player):
    """Referee-only assertion that hidden identities actually changed in the test."""
    ids = {}
    for code, (zone, pos, owner, known, flags) in enumerate(
            json.loads(state.serialize())["data"]["materials"], 1):
        if known & (1 << player):
            continue
        if 17 <= code <= 107 and zone + 1 == DRAFT:
            kind = "draft"
        elif 123 <= code <= 137 and zone + 1 == TEMPLE:
            kind = "temple"
        elif 139 <= code <= 154 and zone + 1 == CITY and owner == 1 - player:
            kind = "prepared" if flags & PREPARED else "hand"
        else:
            continue
        ids[kind, pos] = code
    return ids


@torch.inference_mode()
def substitute(s, player, info, legal, cpu, seen):
    h, d, worlds = _ladder.legacy_worlds(s)
    check(0 < len(worlds) <= 16 and abs(sum(w for _, w, _ in worlds) - 1) < 1e-10,
          "invalid belief")
    before = hidden(s, player)
    changes = set()
    a, b = summarize(info)
    mask = torch.zeros(1, ACTIONS, dtype=torch.bool)
    mask[0, legal] = True
    for _, _, alternative in worlds:
        after = hidden(alternative, player)
        changed = {k[0] for k in before if before[k] != after.get(k)} & (seen - changes)
        if not changed:
            continue
        other = np.asarray(alternative.information_state_tensor(player), dtype=np.int16)
        check(s.information_state_string(player) == alternative.information_state_string(player)
              and np.array_equal(info, other) and alternative.legal_actions() == legal,
              "public boundary changed")
        check((a, b) == summarize(other), "summary changed in another compatible world")
        def value(row):
            return cpu(torch.from_numpy(row).float().unsqueeze(0), mask)[1].item()
        check(value(info) == value(other), "value leakage")
        h2, d2, derived = _ladder.legacy_worlds(alternative)
        # Compare the full set and the order too; the draw stream must re-index
        # the same world even if ids or floating point weights were to collide.
        check((h, d) == (h2, d2) and len(derived) == len(worlds)
              and all((i, w) == (j, t) and left.serialize() == right.serialize()
                      for (i,w,left), (j,t,right) in zip(worlds, derived, strict=True)),
              "inconsistent resampling")
        yield dict(changed=sorted(changed), worlds=len(worlds), knowledge=h, belief=d)
        changes.update(changed)
        if changes == seen:
            break


def positive_controls(info, a, b, done):
    """Perturb a known identity or ablate private memories on a real input only."""
    checks = {}
    x = info.copy()
    cards = x[138:OBSERVATION].reshape(-1, 6)
    codes = set(cards[:, 1])
    for row in cards:
        _, c, z, _, owner, flags = map(int, row)
        if z == TEMPLE and 123 <= c <= 137 and not flags & FACE:
            kind, pool = "deity", range(123, 138)
        elif z == CITY and 139 <= c <= 154 and owner == 1 + x[2] and not flags & TRIGGERED:
            kind, pool = ("prepared" if flags & PREPARED else "hand"), range(139, 155)
        else:
            continue
        if kind in done or kind in checks:
            continue
        for replacement in pool:
            if replacement in codes:
                continue
            row[1] = replacement
            changed, same = summarize(x)
            row[1] = c
            check(same == b, "history read a snapshot asset")
            delta = {k: [a[k], changed[k]] for k in a if a[k] != changed[k]}
            if delta:
                checks[kind] = delta
                break
    for category, prefix, zone in (("box", "box_", 1), ("progress", "passed_", 3)):
        if category in done or not any(v for k,v in b.items() if k.startswith(prefix)):
            continue
        tape = x[OBSERVATION:].reshape(-1, 14)
        idx = (tape[:, 1] == 3) & (tape[:, 2] == 3) & (tape[:, 10] == zone)
        tape[idx, 9] = 0
        same, changed = summarize(x)
        check(same == a and any(v != changed[k] for k,v in b.items() if k.startswith(prefix)),
              "private event ablation was ignored")
        checks[category] = {k: [b[k], changed[k]] for k in b if b[k] != changed[k]}
        x[:] = info
    return checks


def verify():
    start = time.monotonic()
    base = ROOT/"checks"
    pilot = read(base/"pilot.json")
    files = [base/f for f in ("before.json","contract.json","pilot.json","corpus-schema.json")]
    check(json.loads(json.dumps(contract())) == read(base/"contract.json"), "contract changed")
    for name in ("pilot","pilot-repeat"):
        path = ROOT/"games"/(name+".jsonl.gz")
        check(sha256(path) == pilot["sha256"], "changed pilot")
        files.append(path)
    learner, actor, cpu = frozen(), exported("1289"), exported("1289", "cpu")
    registry = expand_actions(load_schema(), load_material())
    game = pyspiel.load_game("seven_wonders_duel")
    counts, coverage, differences, controls = Counter(), Counter(), Counter(), [{}, {}]
    cases, pending, errors, keys = [], [], {}, None

    def flush():
        for k, error in value_check(learner, actor, cpu, pending).items():
            errors[k] = max(errors.get(k, 0), error)
        pending.clear()

    for row in read_games("pilot"):
        counts["games"] += 1
        counts[row["reason"]] += 1
        for index, _, state, action in replay(game, row):
            p = state.current_player()
            x = np.array(state.information_state_tensor(p), dtype=np.int16)
            legal = state.legal_actions()
            details = {}
            a, b = snapshot(x[:OBSERVATION], details), history(x)
            settled_check(state, p, a)
            actual = (list(a), list(b))
            if keys is None:
                keys = actual
            check(keys == actual and set(a).isdisjoint(b), "feature schema drift")
            coverage.update(k for k,v in {**a, **b}.items() if v)
            counts["decisions"] += 1
            counts[f"seat_{p}"] += 1
            counts["start_1"] += int(x[7] == 5)
            counts["reversed_available"] += int(
                x[7] != p + 4 and not np.array_equal(x[18:22] == 1, x[18:22][::-1] == 1))
            if x[3] == 7:
                legal_check(registry, legal, details, a)
                counts["ordinary"] += 1
            pending.append((x, legal))
            if len(pending) >= 256:
                flush()
            if len(controls[p]) < 5:
                changes = positive_controls(x, a, b, controls[p])
                for kind, delta in changes.items():
                    controls[p][kind] = dict(seed=row["seed"], index=index, delta=delta)
            if index % 3 or len(legal) == 1:
                continue
            sought = {k for k in set(opportunities(x)) if differences[f"{p}_{k}"] < 16}
            if sought:
                for change in substitute(state, p, x, legal, cpu, sought):
                    cases.append(dict(seed=row["seed"], seat=p, index=index, **change))
                    differences.update(f"{p}_{k}" for k in change["changed"])
    if pending:
        flush()
    check(counts["games"] == 64 and counts["ordinary"] and all(len(c) == 5 for c in controls),
          f"insufficient controls {controls}")
    check(len(differences) == 8 and min(differences.values()) >= 1, f"hidden coverage {differences}")
    schema = base/"features.json"
    save(schema, dict(snapshot=keys[0], history=keys[1],
                      nonzero={k: coverage[k] for k in keys[0] + keys[1]}))
    proof = base/"boundaries.json"
    save(proof, dict(cases=cases, changes=differences, controls=controls))
    result = dict(counts=counts, dimensions=list(map(len, keys)), hidden=differences,
                  comparisons=len(cases), max_abs_diff=0.0, errors=errors, seconds=time.monotonic()-start)
    complete(0, files + [schema, proof], **result)
    print(json.dumps(result))


if __name__ == "__main__":
    verify()
