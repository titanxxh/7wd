"""One frozen search corpus. Students only see the fitting shards."""

import hashlib
import os
from pathlib import Path
import time

import numpy as np
import torch

from .. import S2_RUN
from ..opponents import tuned_opponent
from ..political_reply.stages import identity as teacher
from ..s3a import FROZEN, check, check_weights, load_704, save, sha256
from ..s3b import BASE, storage
from ..s3b.objective import combine, encode, validate
from ..s3b.rollout import Collector
from ..train import Schedule, load_history
from . import (HISTORY, ROOT, SPLITS, VERSION, batch_path, check_file, file_hash,
               require, roster, shards, sources, staging)


def contract():
    data = storage.identity()
    data.update(version=VERSION, teacher=teacher(), study=sources("data"),
                splits={k: list(v) for k, v in SPLITS.items()},
                tuned=tuned_opponent("s1").policy_hash)
    return data


def groups_from_file(file, hashes):
    with file.open("rb") as stream:
        for expected in hashes:
            check(len(expected) == 6, "expected six arrays")
            parts = [np.load(stream, allow_pickle=False) for _ in expected]
            check([hashlib.sha256(memoryview(a)).hexdigest() for a in parts] == expected,
                  "array changed after collection")
            yield parts
        check(not stream.read(1), "extra examples")
        os.posix_fadvise(stream.fileno(), 0, 0, os.POSIX_FADV_DONTNEED)


def metadata(split, index, digest):
    folder = batch_path(split, index)
    file = folder / "batch.json"
    check_file(file, digest)
    row = storage.read(file)
    start, n, games = SPLITS[split]
    check(0 < index <= n and (row["split"], row["index"], row["games"], row["first"]) ==
          (split, index, games, start + (index-1)*games), "misplaced teacher shard")
    return row


def load_batch(model, split, index, digest):
    row = metadata(split, index, digest)
    raw = batch_path(split, index) / "arrays.npy"
    batch = combine([encode(model, group) for group in
                     groups_from_file(raw, row["example_sha256"])])
    check(batch.labels.size(0) == row["rows"] and
          torch.unique_consecutive(batch.labels[:, 0]).tolist() ==
          list(range(row["first"], row["first"] + row["games"])), "broken teacher batch")
    return batch


def collect_one(folder, collector, blocks, tuned, history, split, index):
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    start, machine = time.monotonic(), storage.meter()
    path = folder / "games.jsonl"
    with (folder / "arrays.npy").open("xb") as out:
        def store(arrays):
            for a in arrays:
                np.save(out, a, allow_pickle=False)
        batch, stats = collector.collect(blocks, tuned, history, path, store=store)
        out.flush()
        os.fsync(out.fileno())
        os.posix_fadvise(out.fileno(), 0, 0, os.POSIX_FADV_DONTNEED)
    error, values = validate(collector.current.net.policy, batch)
    check(torch.isfinite(values).all().item(), "nonfinite teacher value")
    n = sum(len(s.seeds) for s in blocks)
    return dict(split=split, index=index, first=blocks[0].seeds.start, games=n,
                history=[b.snapshot for b in blocks if b.name == "history"],
                trajectory=file_hash(path), rows=len(batch.labels), logit_error=error,
                machine=storage.load_since(machine), seconds=time.monotonic()-start, **stats)


def collect(pilot):
    home = ROOT / "data"
    model = load_704()
    tuned = tuned_opponent("s1")
    expected = contract()
    storage.bind(home, expected)
    version = sha256(home / "contract.json")
    if not pilot:
        check(require(ROOT / "pilot/result.json", "passed")["contract"] == version,
              "student pilot needs the same teacher")
    history = load_history(S2_RUN, Schedule.for_s2(FROZEN / "scoreboard.jsonl"), BASE, None)
    check(tuple(sorted(history)) == HISTORY, "unexpected historical pool")
    check_weights(history[BASE], {k: v.cpu() for k, v in model.state_dict().items()})
    collector = Collector(model, teacher="political")
    for split, index in shards(pilot):
        dest = batch_path(split, index)
        blocks = roster(split, index, tuned)
        if dest.exists():
            row = storage.read(dest / "batch.json")
            check(row["contract"] == version, "teacher changed after restart")
            check_file(dest / "games.jsonl", row["trajectory"])
            for _ in groups_from_file(dest / "arrays.npy", row["example_sha256"]):
                pass
            continue
        with staging(dest) as folder:
            row = collect_one(folder, collector, blocks, tuned, history, split, index)
            check_weights(history[BASE], {k: v.cpu() for k, v in model.state_dict().items()})
            save(folder / "batch.json", dict(row, contract=version))
        print(split, index, row["rows"], round(row["seconds"], 2), row["trajectory"], flush=True)
    check(expected == contract(), "collection inputs changed")
