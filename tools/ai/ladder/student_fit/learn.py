"""Sequential matched fits. No reads of held games or examples before endpoint lock."""

from concurrent.futures import ProcessPoolExecutor
from copy import deepcopy
import hashlib
import multiprocessing as mp
import time

import numpy as np
import torch

from ..s3a import FROZEN, check, check_weights, load_704, save, sha256
from ..s3b import BASE, objective as original, storage
from ..train import Schedule, initialize
from . import (ARMS, REPEATS, ROOT, VERSION, check_file, file_hash, require, shuffle_seed,
               sources, staging, workdir)
from .audit import lock_path, locked
from .data import load_batch
from .metrics import decompose, same_batch
from .objective import steps, update


def code():
    return sources("learn", "objective", "metrics")


def arms(pilot):
    for r in range(1 if pilot else REPEATS):
        for arm in ARMS:
            yield arm, r


def folder(pilot, arm, repeat, index):
    return workdir(pilot) / arm / str(repeat) / f"{index:02d}"


def fresh(teacher):
    model, optimizer = initialize(Schedule.for_s2(FROZEN / "scoreboard.jsonl"), "cuda")
    model.load_state_dict(teacher.state_dict())
    check(all(t.requires_grad for t in model.parameters()) and
          all(not t.requires_grad for t in teacher.parameters()), "student or teacher not isolated")
    check_weights(teacher.state_dict(), model.state_dict())
    storage.check_steps(optimizer, 0)
    return model, optimizer


def rate(index):
    return storage.rate("search", BASE + index, None)


def same_state(saved, model, optimizer):
    check_weights(saved["model"], model.state_dict())
    a, b = saved["optimizer"], optimizer.state_dict()
    check(a["param_groups"] == b["param_groups"] and a["state"].keys() == b["state"].keys(),
          "optimizer settings changed")
    for i, state in a["state"].items():
        check_weights(state, b["state"][i])


def restore(dest, model, optimizer, row):
    check_file(dest / "state.pt", row["state"])
    saved = torch.load(dest / "state.pt", map_location="cuda", weights_only=True)
    check(all(row[k] == v for k, v in saved["progress"].items()), "wrong student checkpoint")
    model.load_state_dict(saved["model"])
    optimizer.load_state_dict(saved["optimizer"])
    storage.check_steps(optimizer, row["adam"])
    same_state(saved, model, optimizer)


def teacher_batch(model, split, i, item):
    batch = load_batch(model, split, i, item["batch"])
    error, values = original.validate(model.policy, batch)
    path = ROOT / "audit" / split / f"{i:02d}"
    check_file(path / "result.json", item["replay"])
    check_file(path / "values.npy", storage.read(path / "result.json")["values"])
    dv = float(np.max(np.abs(values.cpu().numpy()-np.load(path / "values.npy", allow_pickle=False))))
    check(error <= 5e-4 and dv <= 5e-4, "teacher logits or values changed")
    return batch


def fingerprint(batch):
    return [hashlib.sha256(t.contiguous().cpu().numpy()).hexdigest() for t in batch]


def schedule(optimizer, index):
    group, = optimizer.param_groups
    group["lr"] = rate(index)
    check(group["eps"] == 1e-5 and group["betas"] == (.9, .999) and group["fused"],
          "expected fused Adam")


def train_one(model, optimizer, batch, progress, dest):
    start, machine = time.monotonic(), storage.meter()
    schedule(optimizer, progress["index"])
    old = deepcopy(model.policy).eval().requires_grad_(False)
    before = same_batch(old, batch)
    loss, orders = update(model, optimizer, batch, progress["arm"], progress["seed"])
    storage.check_steps(optimizer, progress["adam"])
    after = same_batch(model.policy, batch)
    composition = decompose(old, model.policy, batch, before, after)
    with staging(dest) as tmp:
        torch.save(dict(model=model.state_dict(), optimizer=optimizer.state_dict(),
                        progress=progress), tmp / "state.pt")
        np.save(tmp / "orders.npy", orders)
        for name in ("state.pt", "orders.npy"):
            storage.synced(tmp / name)
        row = dict(progress, orders=file_hash(tmp / "orders.npy"), state=file_hash(tmp / "state.pt"),
                   before=before, after=after, composition=composition, loss=loss,
                   seconds=time.monotonic()-start, machine=storage.load_since(machine))
        save(tmp / "step.json", row)
        storage.synced(tmp / "step.json")
        storage.sync_directory(tmp)
    return row


def resume_trial():
    # Run in a separate interpreter and CUDA context. No optimizer object can survive.
    teacher = load_704()
    data = locked(True)["batches"]["pilot"]
    batches = [teacher_batch(teacher, "pilot", i, item) for i, item in enumerate(data, 1)]
    for arm, r in arms(True):
        model, optimizer = fresh(teacher)
        one, two = [folder(True, arm, r, i) for i in (1, 2)]
        row = storage.read(one / "step.json")
        if arm == "full":
            schedule(optimizer, 1)
            original.optimize(model, optimizer, batches[0], row["seed"])
            same_state(torch.load(one / "state.pt", map_location="cuda", weights_only=True),
                       model, optimizer)
            print("original first update exactly reproduced", flush=True)
            model, optimizer = fresh(teacher)
        restore(one, model, optimizer, row)
        schedule(optimizer, row["next"])
        loss, order = update(model, optimizer, batches[1], arm, shuffle_seed(row["next"], r))
        np.testing.assert_array_equal(order, np.load(two / "orders.npy", allow_pickle=False))
        check(storage.read(two / "step.json")["loss"] == loss, "resumed loss changed")
        same_state(torch.load(two / "state.pt", map_location="cuda", weights_only=True),
                   model, optimizer)
        print("resumed exactly", arm, flush=True)
    return True


def verify_chain(pilot, items, start):
    final = {}
    permutations = {}
    for arm, r in arms(pilot):
        prev, adam = start, 0
        for i, item in enumerate(items, 1):
            dest = folder(pilot, arm, r, i)
            row = storage.read(dest / "step.json")
            adam += steps(item["rows"])
            check((row["arm"], row["repeat"], row["index"], row["next"], row["previous"],
                   row["data"], row["adam"], row["lr"], row["seed"]) ==
                  (arm, r, i, i+1, prev, item["batch"], adam, rate(i), shuffle_seed(i, r)),
                  "invalid student chain")
            check_file(dest / "state.pt", row["state"])
            check_file(dest / "orders.npy", row["orders"])
            check(permutations.setdefault((i, r), row["orders"]) == row["orders"],
                  "unmatched minibatch orders")
            prev = sha256(dest / "step.json")
        final[f"{arm}/{r}"] = prev
    for i, item in enumerate(items, 1):
        seen = set()
        for r in range(1 if pilot else REPEATS):
            generator = torch.Generator(device="cuda").manual_seed(shuffle_seed(i, r))
            orders = np.load(folder(pilot, "full", r, i) / "orders.npy", allow_pickle=False)
            check(orders.shape == (2, item["rows"]), "missing epoch")
            for epoch in orders:
                expected = torch.randperm(item["rows"], device="cuda", generator=generator)
                np.testing.assert_array_equal(expected.cpu().numpy(), epoch)
            seen.add(permutations[i, r])
        check(len(seen) == (1 if pilot else REPEATS), "repeated shuffle")
    return final


def fit(pilot):
    start = time.monotonic()
    teacher = load_704()
    data = locked(pilot)
    program = code()
    split = "pilot" if pilot else "train"
    items = data["batches"][split]
    out = workdir(pilot)
    check(not (out / "result.json").exists(), "student endpoints already sealed")
    if not pilot:
        trial = require(workdir(True) / "result.json", "passed")
        check((trial["contract"], trial["code"]) == (data["contract"], program),
              "pilot did not verify this teacher or optimizer")
    first = storage.bind(out, dict(code=program, data=sha256(lock_path(pilot)), version=VERSION))
    base_weights = deepcopy(teacher.state_dict())
    runs = {run: fresh(teacher) for run in arms(pilot)}
    previous = {run: first for run in runs}
    adam = 0
    for i, item in enumerate(items, 1):
        batch = teacher_batch(teacher, split, i, item)
        hashes = fingerprint(batch)
        adam += steps(len(batch.ids))
        # One data shard resident at a time. All optimizers run serially.
        for (arm, repeat), (model, optimizer) in runs.items():
            dest = folder(pilot, arm, repeat, i)
            progress = dict(arm=arm, repeat=repeat, index=i, next=i+1, lr=rate(i), adam=adam,
                            previous=previous[arm, repeat], seed=shuffle_seed(i, repeat),
                            data=item["batch"], tensors=hashes)
            if dest.exists():
                row = storage.read(dest / "step.json")
                check(all(row[k] == v for k, v in progress.items()), "cannot resume this step")
                restore(dest, model, optimizer, row)
            else:
                row = train_one(model, optimizer, batch, progress, dest)
            previous[arm, repeat] = sha256(dest / "step.json")
            print(split, i, arm, repeat, adam, round(row["seconds"], 2), flush=True)
        check(hashes == fingerprint(batch), "students modified the teacher corpus")
        check_weights(base_weights, teacher.state_dict())
        del batch
    if pilot:
        with ProcessPoolExecutor(1, mp_context=mp.get_context("spawn")) as pool:
            check(pool.submit(resume_trial).result(), "pilot verification failed")
    endpoints = verify_chain(pilot, items, first)
    check(program == code() and data == locked(pilot), "training contract changed")
    record = dict(version=VERSION, passed=True, pilot=pilot, contract=data["contract"],
                  code=program, first=first, endpoints=endpoints, adam=adam,
                  seconds=time.monotonic()-start)
    save(out / "result.json", record)
    print("sealed", len(endpoints), adam, sha256(out / "result.json"), flush=True)
