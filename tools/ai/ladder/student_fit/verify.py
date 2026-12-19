"""Independent recalculation from replay-checked examples and individual game records."""

from copy import deepcopy
import json
import os
import time

import numpy as np
import torch

from ..model import ACTIONS
from ..s3a import check, load_704, save, sha256
from ..s3b.storage import read
from . import ARMS, REPEATS, ROOT, SPLITS, VERSION, batch_path, check_file, shards
from .audit import locked
from .defense import prefix_dir
from .learn import folder
from .review import release
from .scores import score_dir, tag


def raw(split, step, item):
    folder = batch_path(split, step)
    check_file(folder / "batch.json", item["batch"])
    record = read(folder / "batch.json")
    with (folder / "arrays.npy").open("rb") as source:
        parts = [[np.load(source, allow_pickle=False) for _ in range(6)]
                 for _ in record["example_sha256"]]
        check(not source.read(1), "extra replay arrays")
        os.posix_fadvise(source.fileno(), 0, 0, os.POSIX_FADV_DONTNEED)
    width = max(a[1].shape[1] for a in parts)
    obs, ids, q, labels = [], [], [], []
    for x, actions, _, target, _, y in parts:
        gap = width-actions.shape[1]
        obs.append(torch.as_tensor(x, device="cuda"))
        ids.append(torch.as_tensor(np.pad(actions, ((0, 0), (0, gap)), constant_values=-1),
                                   device="cuda"))
        q.append(torch.as_tensor(np.pad(target, ((0, 0), (0, gap))), device="cuda"))
        labels.append(y)
    return torch.cat(obs), torch.cat(ids), torch.cat(q), np.concatenate(labels)


def projection(module, hidden, ids, target):
    scores = module(hidden).gather(1, ids.clamp_min(0)).double()
    scores.masked_fill_(ids < 0, -torch.inf)
    log_z = torch.logsumexp(scores, 1)
    return (log_z*target.sum(1) - (scores.masked_fill(ids < 0, 0.)*target).sum(1))


@torch.no_grad()
def forward(model, base, obs, ids, target, returns, masks):
    # Full dense export plus an independent log partition, without legal_heads,
    # score(), log_softmax(), or the optimizer's cached features.
    results = []
    for start in range(0, len(ids), 4096):
        block = slice(start, start+4096)
        x, legal, q = obs[block], ids[block], target[block].double()
        allowed = torch.zeros((len(x), ACTIONS+1), device="cuda", dtype=torch.bool)
        allowed.scatter_(1, legal.remainder(ACTIONS+1), True)
        out, value = model(x, allowed[:, :-1].contiguous())
        scores = out.gather(1, legal.clamp_min(0)).double().masked_fill(legal < 0, -torch.inf)
        logp = scores - torch.logsumexp(scores, 1, keepdim=True)
        ce = -(logp.masked_fill(legal < 0, 0.) * q).sum(1)
        mse = (value.double()-returns[block]).square()
        if base is None:
            c01 = c10 = ce
        else:
            h = model.inputs(x)
            c01 = projection(model.policy.policy, base.policy.trunk(h), legal, q)
            c10 = projection(base.policy.policy, model.policy.trunk(h), legal, q)
        extra = [(logp.exp()*m[block]).sum(1) for m in masks]
        results.append(torch.stack([ce, mse, c01, c10, *extra], 1))
    return torch.cat(results).cpu().numpy()


def question_masks(split, step, ids, labels):
    folder = prefix_dir(split, step)
    check_file(folder / "prefixes.jsonl", read(folder / "report.json")["prefixes"])
    f, h = (np.zeros(ids.shape, dtype=bool) for _ in range(2))
    with (folder / "prefixes.jsonl").open() as source:
        for line in source:
            row = json.loads(line)
            if not row["lines"]:
                continue
            i = row["row"]
            check(row["seed"] == labels[i, 0] and row["player"] == labels[i, 1],
                  "question moved to a different seat")
            for seq in row["lines"]["safe"]:
                f[i, row["legal"].index(seq[0])] = True
            for danger in row["lines"]["danger"]:
                h[i, row["legal"].index(int(danger))] = True
    check((f.any(1) == h.any(1)).all() and not (f & h).any(), "invalid political labels")
    return [torch.as_tensor(a, device="cuda") for a in (f, h)], f.any(1)


def composition(c):
    b, a, x, y = c
    return dict(c00=b, c11=a, c01=x, c10=y, head=(x+a-b-y)*.5,
                trunk=a-b-(x+a-b-y)*.5)


def close(value, reference, error, context):
    difference = float(np.max(np.abs(np.asarray(value)-np.asarray(reference))))
    check(difference < 1e-7, f"{context} failed by {difference}")
    error[context] = max(difference, error.get(context, 0.))


def verify_step(earlier, later, cohort, arm, r, step, error, *, pilot=False):
    path = folder(pilot, arm, r, step)
    row = read(path / "step.json")
    for name, mask in cohort.items():
        if name == "novel":
            continue
        for when, stats in (("before", earlier), ("after", later)):
            doc = row[when][name]
            check(int(mask.sum()) == doc["count"], "wrong minibatch root count")
            if doc["count"]:
                close(stats[mask, :2].mean(0), [doc["ce"], doc["mse"]], error, "batch_scores")
    ordinary = cohort["search"]
    mixed = list(later[ordinary, 2:4].mean(0))
    c = composition([earlier[ordinary, 0].mean(), later[ordinary, 0].mean(), *mixed])
    for key, v in c.items():
        close(v, row["composition"][key], error, "batch_composition")


def verify_pack(teacher, split, step, item, result, error):
    path = score_dir(split, step)
    check_file(path / "games.npz", result["scores"][f"{split}/{step}"])
    fields = read(path / "report.json")["fields"]
    with np.load(path / "games.npz", allow_pickle=False) as source:
        pack = dict(source)
    obs, ids, q, labels = raw(split, step, item)
    seeds, inverse, counts = np.unique(labels[:, 0], return_inverse=True, return_counts=True)
    inverse = inverse.reshape(-1)
    opponents = np.repeat(np.arange(5), [10, 316, 314, 1280, 640])
    first = SPLITS[split][0]+2560*(step-1)
    check(np.array_equal(seeds, np.arange(first, first+2560)) and
          np.array_equal(seeds, pack["seed"]) and np.array_equal(counts, pack["rows"])
          and np.array_equal(opponents, pack["opponent"]) and np.all(pack["shard"] == step),
          "game assignment changed")
    masks, defense = question_masks(split, step, ids, labels)
    won = labels[:, 5] == 1
    forced = ids[:, 1].cpu().numpy() == -1
    ordinary = ~won & ~forced
    novel = ROOT / "audit" / split / f"{step:02d}/novel.npy"
    check_file(novel, item["novel"])
    cohorts = dict(search=ordinary, forced=forced, win=won,
                   novel=ordinary & np.load(novel, allow_pickle=False))
    for key, mask in dict(cohorts, defense=defense).items():
        check(np.array_equal(np.bincount(inverse, mask), pack[key]), "cohort changed")
    for j, mask in enumerate(masks):
        close(np.bincount(inverse, (mask*q.double()).sum(1).cpu().numpy()),
              pack["target"][:, j], error, "political_target")
    body = obs, ids, q, torch.as_tensor(labels[:, 2], device="cuda"), masks

    def compare(name, values):
        def field(key, x):
            close(np.bincount(inverse, x), pack[name][:, fields.index(key)], error, "game_"+key)

        for key, scope in cohorts.items():
            field(f"{key}_ce", values[:, 0]*scope)
            field(f"{key}_mse", values[:, 1]*scope)
        if name != "704":
            field("c01", values[:, 2]*ordinary)
            field("c10", values[:, 3]*ordinary)
        field("F", values[:, 4])
        field("H", values[:, 5])

    def exported(key):
        out = ROOT / "review/exports" / f"{key}.ts"
        check_file(out, result["exports"]["models"][key]["actor"])
        return torch.jit.load(str(out), map_location="cuda").eval()

    reference = forward(exported("704"), None, *body)
    compare("704", reference)
    old, new = deepcopy(teacher), deepcopy(teacher)
    for arm in ARMS:
        for r in range(REPEATS):
            key = tag(arm, r)
            compare(key, forward(exported(key), teacher, *body))
            if split != "train":
                continue

            def read_into(model, t):
                if not t:
                    return teacher
                home = folder(False, arm, r, t)
                state = torch.load(home / "state.pt", map_location="cpu", mmap=True,
                                   weights_only=True)
                model.load_state_dict(state["model"])
                return model
            before = read_into(old, step-1)
            after = read_into(new, step)
            left = reference if step == 1 else forward(before, None, *body)
            verify_step(left, forward(after, before, *body), cohorts, arm, r, step, error)
    return pack


def verify_summary(packs, data, error):
    def merged(k):
        return np.concatenate([p[k] for p in packs])

    # The order within each root block is fixed in the games.npz contract.
    fields = read(score_dir("train", 1) / "report.json")["fields"]
    for key, stats in data["totals"].items():
        scores = merged(key)
        for group in ("search", "forced", "win", "novel"):
            n = int(merged(group).sum())
            check(stats[group]["count"] == n, "sample size changed")
            if n:
                for name in ("ce", "mse"):
                    value = scores[:, fields.index(group+"_"+name)].sum()/n
                    close(value, stats[group][name], error, "summary_"+name)
        mixed = scores[:, [fields.index(k) for k in ("c01", "c10")]].sum(0)
        c = composition([data["totals"]["704"]["search"]["ce"], stats["search"]["ce"],
                         *(mixed/stats["search"]["count"])])
        for k, v in c.items():
            close(v, stats["composition"][k], error, "final_composition")
    if "intervals" not in data:
        return

    odds = data["intervals"]
    keys = list(odds)
    offsets = {k: i for i, k in enumerate(fields)}
    cached = {}

    def values(who, field):
        index = offsets[field] if who != "target" else {"F": 0, "H": 1}[field]
        if (who, field) not in cached:
            labels = ([who]*3 if who in ("704", "target") else [tag(who, i) for i in range(3)])
            cached[who, field] = np.column_stack([merged(k)[:, index] for k in labels])
        return cached[who, field]

    pairs = dict(primary=("full", "value_off_trunk", "ce"),
                 baseline=("704", "value_off_trunk", "ce"),
                 value_cost=("value_off_trunk", "full", "mse"),
                 auxiliary=("full", "aux_off_trunk", "ce"),
                 auxiliary_without_value=("value_off_trunk", "policy_only_trunk", "ce"),
                 value_without_auxiliary=("aux_off_trunk", "policy_only_trunk", "ce"))
    opp = merged("opponent")
    keep = dict(all=np.ones(len(opp), dtype=bool), rule=opp <= 2, self=opp == 3, history=opp == 4)
    columns = []
    for key in keys:
        group, *measure, kind = key.split("/")
        if measure:
            a, b = kind.split("-")
            delta = (values(a, measure[0])-values(b, measure[0]))*keep[group][:, None]
            n = merged("defense")*keep[group]
        else:
            a, b, name = pairs[kind] if kind in pairs else (*kind.split("-"), "ce")
            delta = values(a, group+"_"+name) - values(b, group+"_"+name)
            n = merged(group)
        row = odds[key]
        check(row["rows"] == int(n.sum()) and row["games"] == int(np.count_nonzero(n)),
              "interval population changed")
        columns.extend((n, delta.sum(1)/3))
        if "repeats" in row:
            close(delta.sum(0)/n.sum(), row["repeats"], error, "repeat_points")
            close(delta.sum()/(3*n.sum()), row["mean"], error, "point")
    # Draw game IDs directly instead of converting samples into multiplicity matrices.
    matrix = np.column_stack(columns)
    rng = np.random.default_rng(20261216)
    counts = np.zeros((10_000, len(columns)))
    for shard in range(1, 5):
        for mode in range(5):
            source = np.flatnonzero((merged("shard") == shard) & (opp == mode))
            for k in range(0, 10_000, 100):
                picks = rng.choice(source, size=(100, len(source)), replace=True)
                counts[k:k+100] += matrix[picks].sum(1)
    for i, name in enumerate(keys):
        record = odds[name]
        n, diff = counts[:, 2*i:2*i+2].T
        empty = int(np.count_nonzero(n == 0))
        check(empty == record["empty"] and
              ("ci95" in record) == (record["games"] >= 2 and not empty),
              "invalid low-support interval")
        if "ci95" in record:
            close(np.percentile(diff/n, [2.5, 97.5]), record["ci95"], error, "paired_interval")


def verify():
    start = time.monotonic()
    root = ROOT / "review"
    check(not (root / "verified.json").exists(), "already verified")
    teacher = load_704()
    data = locked(False)
    contract = read(root / "contract.json")
    result = read(root / "result.json")
    digest = sha256(root / "result.json")
    check(contract["endpoints"] == release(data) and result["review"] == sha256(root / "contract.json"),
          "post-fit release changed")
    errors = {}
    packs = {"train": [], "held": []}
    for split, step in shards(False):
        item = data["batches"][split][step-1]
        packs[split].append(verify_pack(teacher, split, step, item, result, errors))
        print("recomputed", split, step, max(errors.values()), flush=True)
    for split, games in packs.items():
        verify_summary(games, result[split], errors)
    check_file(root / "result.json", digest)
    save(root / "verified.json", dict(version=VERSION, result=digest, errors=errors,
                                      seconds=time.monotonic()-start, verified=True))
    print("verified", digest, errors, flush=True)
