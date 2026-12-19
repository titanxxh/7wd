"""Batched S3b collection using the frozen S3a tree, with S2 deal streams."""

from collections import Counter
from copy import deepcopy
import hashlib
import os
import random
import time

import numpy as np
import torch

from ..rollouts import _ladder
from ..s3a import JOBS, check
from ..s3a.runner import Runner
from . import expected
from .objective import combine, encode


class Collector:
    def __init__(self, model, jobs=JOBS, *, teacher="search"):
        check(teacher in ("search", "political"), "invalid learning policy")
        self.teacher = teacher
        self.current = Runner(model, jobs)
        self.past = Runner(deepcopy(model).requires_grad_(False).eval(), jobs)

    @torch.inference_mode()
    def play(self, seeds, tokens, times, widths, history=None):
        runner = self.current
        states = [runner.game.new_initial_state() for _ in seeds]
        if history is not None:
            self.past.net.load_state_dict(history)
        work = _ladder.SearchBatch(states, seeds, [s % 2 for s in seeds], self.teacher, "bare",
                                   min(runner.jobs, len(seeds)), False, False)
        work.train([random.Random(s).randbytes(8192) for s in seeds], tokens)
        result = None
        while (request := work.step(result)) is not None:
            count, width = request[1].shape
            old = work.historical() if history is not None else []
            if not old:
                result = runner.forward(request, times)
                widths[count] += 1
            elif len(old) == count:
                result = self.past.forward(request, times)
                widths[count] += 1
            else:
                current = np.ones(count, dtype=bool)
                current[old] = False
                result = np.empty((count, width + 1), dtype=np.float32)
                for rows, service in ((current, runner), (old, self.past)):
                    result[rows] = service.forward(tuple(x[rows] for x in request), times)
                widths[len(old)] += 1
                widths[count - len(old)] += 1
        records, lanes, advance, pack = work.finish()
        times.update(advance_ns=advance, pack_ns=pack)
        for lane in lanes:
            times.update({k: v for k, v in lane.items() if isinstance(v, int)})
        return records, work.examples()

    @torch.no_grad()
    def collect(self, blocks, tuned, history, file, *, store=None):
        start = time.monotonic()
        parts = []
        digests = []
        times, widths = Counter(), Counter()
        rows = list(expected(blocks))
        with file.open("xb") as out:
            for group in groups(rows):
                seeds, _, names, versions = zip(*group, strict=True)
                version = versions[0]
                tokens = [tuned.token if x == "tuned_greedy" else x for x in names]
                records, arrays = self.play(seeds, tokens, times, widths,
                                            None if version is None else history[version])
                check(len(records) == len(group), "wrong number of games")
                stamp = time.perf_counter_ns()
                marker = b'{"snapshot":' + (b"null" if version is None else str(version).encode()) + b","
                for record in records:
                    out.write(marker)
                    out.write(memoryview(record)[1:])
                times["write_ns"] += time.perf_counter_ns() - stamp
                audit = time.monotonic_ns()
                digests.append([hashlib.sha256(memoryview(x)).hexdigest() for x in arrays])
                times["example_hash_ns"] += time.monotonic_ns() - audit
                if store is not None:
                    store(arrays)
                parts.append(encode(self.current.net, arrays))
                del records, arrays
            out.flush()
            os.fsync(out.fileno())
        batch = combine(parts)
        labels = batch.labels
        actual = torch.unique_consecutive(labels[:, 0]).tolist()
        check(actual == [r[0] for r in rows], "wrong learner example order or missing game")
        elapsed = time.monotonic() - start - times["example_hash_ns"] / 1e9
        return batch, {"rollout_seconds": elapsed, "times": dict(times),
                       "forward_rows": sum(k * v for k, v in widths.items()),
                       "forwards": sum(widths.values()), "max_width": max(widths),
                       "example_sha256": digests}


def groups(rows):
    start = 0
    while start < len(rows):
        end = start + 1
        while end < min(len(rows), start + 512) and rows[end][3] == rows[start][3]:
            end += 1
        yield rows[start:end]
        start = end
