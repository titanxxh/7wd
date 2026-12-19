"""Seal both halves after replay, before loading any student."""

from collections import Counter
from concurrent.futures import ProcessPoolExecutor
import hashlib
import json
import multiprocessing as mp
import os
from pathlib import Path
import time

import numpy as np
import pyspiel
import torch

from ..opponents import tuned_opponent
from ..s3a import JOBS, check, load_704, save, sha256
from ..s3b import BASE, expected, storage
from ..s3b.audit import BatchHash, network, search_game
from ..s3b.objective import validate
from ..s3b.rollout import groups
from . import (ROOT, VERSION, batch_path, check_file, file_hash, require, roster,
               shards, sources, staging)
from .data import contract, load_batch, metadata


def lock_path(pilot):
    return ROOT / "data" / ("pilot.json" if pilot else "locked.json")


def locked(pilot):
    result = require(lock_path(pilot), "sealed")
    check(result["contract"] == storage.bind(ROOT / "data", contract())
          and result["audit"] == audit_code()
          and list(result["batches"]) == sorted({k for k, _ in shards(pilot)}),
          "frozen corpus contract changed")
    return result


def audit_code():
    path = Path(__file__).parents[1]
    return dict(sources("audit"), **{
        key: sha256(path / key)
        for key in ("s3a/audit.py", "s3b/audit.py", "political_reply/audit.py",
                    "political_reply/rules.py")
    })


def replay(split, index, version, code):
    start = time.monotonic()
    torch.set_num_threads(1)
    folder = batch_path(split, index)
    digest = sha256(folder / "batch.json")
    row = metadata(split, index, digest)
    check(row["contract"] == version, "wrong collection contract")
    check_file(folder / "games.jsonl", row["trajectory"])
    dest = ROOT / "audit" / split / folder.name
    if dest.is_dir():
        result = storage.read(dest / "result.json")
        check(result["batch"] == digest and result["code"] == code, "stale replay")
        check_file(dest / "values.npy", result["values"])
        return result
    game = pyspiel.load_game("seven_wonders_duel")
    current = network(None, BASE)
    probes, replies, counts = {}, set(), Counter()
    pool, transcripts, values, max_error = Counter(), {}, [], [0., 0.]
    blocks = roster(split, index, tuned_opponent("s1"))
    check(row["history"] == [b.snapshot for b in blocks if b.name == "history"],
          "wrong snapshot draws")
    with (folder / "games.jsonl").open("rb") as source:
        for group, hashes in zip(groups(list(expected(blocks))), row["example_sha256"], strict=True):
            arrays = BatchHash(game)
            old = group[0][3]
            history = network(None, old) if old is not None else None
            for deal in group:
                data = json.loads(next(source))
                seed, learner, name, _ = deal
                search_game(game, data, deal, arrays, current, history, counts, probes,
                            replies=replies)
                key = hashlib.sha256(np.asarray(data["transcript"], dtype="<i8")).hexdigest()
                transcripts[str(seed)] = key
                pool[name] += 1
                for r in data["rows"]:
                    if learner is None or r["player"] == learner:
                        values.append(r["v"])
                        pool[f"{name}/{r['player']}/{r['kind']}"] += 1
            if history:
                history.flush()
                counts["history_checks"] += history.count
                max_error = list(map(max, max_error, history.max_error))
            check(arrays.finish() == hashes, "six training tensors differ from independent replay")
        check(not source.read(1), "extra games")
        os.posix_fadvise(source.fileno(), 0, 0, os.POSIX_FADV_DONTNEED)
    current.flush()
    check(len(values) == counts["learner"] == row["rows"] ==
          counts["search"] + counts["forced"] + counts["win"]
          and len(transcripts) == counts["games"] == row["games"]
          and counts["trials"] == 16*counts["search"], "incomplete replay")
    for reason in ("political_reply", "limit"):
        check(counts["verified_" + reason] == counts["reply_" + reason],
              "uncertified political trace")
    with staging(dest) as tmp:
        np.save(tmp / "values.npy", np.asarray(values, dtype=np.float32))
        result = dict(batch=digest, code=code, counts=counts, pool=pool, probes=probes,
                      transcripts=transcripts, values=file_hash(tmp / "values.npy"),
                      max_error=list(map(max, max_error, current.max_error)),
                      seconds=time.monotonic()-start)
        save(tmp / "result.json", result)
    return result


class Overlap:
    """Identify states by the actual transformed FP32 tensor and ordered legal IDs."""

    def __init__(self):
        self.seeds = set()
        self.games = {}
        self.first = {}

    def add_games(self, split, transcripts):
        for seed, key in transcripts.items():
            check(seed not in self.seeds and self.games.setdefault(key, split) == split,
                  "deal or complete game crosses the split")
            self.seeds.add(seed)

    def add_rows(self, split, batch):
        features, ids, target = (x.cpu().contiguous().numpy()
                                  for x in (batch.features, batch.ids, batch.target))
        out = np.ones(len(ids), dtype=bool)
        counts = Counter(rows=len(ids))
        for i, n in enumerate((ids >= 0).sum(1)):
            key = hashlib.sha256(features[i])
            key.update(ids[i, :n])
            k = key.digest()
            if k not in self.first:
                self.first[k] = split, target[i, :n].tobytes()
                counts["unique_new"] += 1
                continue
            previous, ref = self.first[k]
            across = previous != split
            out[i] = not across
            counts["repeated"] += 1
            counts["cross"] += int(across)
            if np.any(np.abs(np.frombuffer(ref, np.float32).astype(float) - target[i, :n]) > 1e-6):
                counts["conflict"] += 1
                counts["cross_conflict"] += int(across)
        return counts, out


def audit(pilot, jobs):
    check(0 < jobs <= JOBS and not lock_path(pilot).exists(), "bad jobs or sealed run")
    start = time.monotonic()
    code = audit_code()
    version = storage.bind(ROOT / "data", contract())
    keys = list(shards(pilot))
    with ProcessPoolExecutor(min(jobs, len(keys)), mp_context=mp.get_context("spawn")) as pool:
        futures = [pool.submit(replay, *key, version, code) for key in keys]
        results = []
        for key, job in zip(keys, futures, strict=True):
            result = job.result()
            results.append(result)
            print("replay", *key, result["counts"], flush=True)
    model, seen, batches = load_704(), Overlap(), {}
    for (split, index), result in zip(keys, results, strict=True):
        seen.add_games(split, result["transcripts"])
        batch = load_batch(model, split, index, result["batch"])
        error, v = validate(model.policy, batch)
        dest = ROOT / "audit" / split / f"{index:02d}"
        expected_v = np.load(dest / "values.npy", allow_pickle=False)
        dv = float(np.max(np.abs(v.cpu().numpy() - expected_v)))
        check(dv <= 5e-4, "teacher value changed")
        counts, novel = seen.add_rows(split, batch)
        np.save(dest / "novel.npy", novel)
        item = dict(batch=result["batch"], replay=sha256(dest / "result.json"),
                    novel=sha256(dest / "novel.npy"), overlap=counts, errors=[error, dv],
                    rows=len(novel))
        batches.setdefault(split, []).append(item)
        print("validated", split, index, counts, error, dv, flush=True)
        del batch
    check(code == audit_code() and version == storage.bind(ROOT / "data", contract()),
          "audit sources changed")
    save(lock_path(pilot), dict(version=VERSION, contract=version, audit=code, sealed=True,
                                batches=batches, seeds=len(seen.seeds), games=len(seen.games),
                                inputs=len(seen.first), seconds=time.monotonic()-start))
