"""Batched S3b collection using the frozen S3a tree, with S2 deal streams."""

from collections import Counter, defaultdict
from copy import deepcopy
import hashlib
from itertools import chain
import os
import random
import time

import numpy as np
import torch

from ..model import gb10_runtime
from ..rollouts import _ladder
from ..s3a import JOBS, check
from ..s3a.runner import Runner
from . import expected
from .dispatch import MAX_ROWS, MERGE, SCHEDULES, Flight, interleave, routes, windows
from .objective import combine, encode


class Collector:
    def __init__(self, model, jobs=JOBS, *, teacher="search", schedule=None):
        check(teacher in ("search", "political"), "invalid learning policy")
        self.current = Runner(model, jobs)
        gb10 = gb10_runtime(self.current.device)
        if schedule is None:
            schedule = "overlap" if gb10 else "serial"
        check(schedule in SCHEDULES, "unknown search schedule")
        self.teacher = teacher
        self.schedule = schedule
        if gb10 and schedule != "serial":
            # Only the current model sees all leaf widths repeatedly. Keep the
            # smaller cache on every snapshot and never pad a graph input.
            self.current.graphs.limit = MAX_ROWS
        self.snapshots = []

    def _services(self, rows, history):
        # Every drawn version keeps its own weight storage for this collection.
        # Update slots in place between collections to preserve graph addresses.
        versions = list(dict.fromkeys(r[3] for r in rows if r[3] is not None))
        check(all(v >= 0 and v in history for v in versions)
              and all((r[2] == "history") == (r[3] is not None) for r in rows),
              "invalid historical opponent")
        services = {-1: self.current}
        while len(self.snapshots) < len(versions):
            net = deepcopy(self.current.net).requires_grad_(False).eval()
            self.snapshots.append(Runner(net, self.current.jobs))
        for version, runner in zip(versions, self.snapshots):
            runner.net.load_state_dict(history[version])
            services[version] = runner
        return services

    @torch.inference_mode()
    def _play(self, shards, tuned, pool, flight):
        rows = list(chain.from_iterable(shards))
        seeds = [r[0] for r in rows]
        snapshot = rows[0][3]
        merged = snapshot is not None and self.schedule in MERGE
        tokens = [tuned.token if r[2] == "tuned_greedy" else r[2] for r in rows]
        states = [self.current.game.new_initial_state() for _ in rows]
        work = _ladder.SearchBatch(states, seeds, [s % 2 for s in seeds],
                                    self.teacher, "bare", pool, False, False)
        work.train([random.Random(s).randbytes(8192) for s in seeds], tokens)
        if merged:
            work.schedule_history([r[3] for r in rows], MERGE[self.schedule])
        result = None
        while (request := work.step(result)) is not None:
            parts = routes(work, len(request[0]), snapshot, merged)
            result = yield from flight.predict(request, parts)
        records, lanes, advance, pack = work.finish()
        flight.times.update(advance_ns=advance, pack_ns=pack)
        for lane in lanes:
            flight.times.update({k: v for k, v in lane.items() if isinstance(v, int)})
        check(len(records) == len(rows), "wrong number of games")
        return shards, records, work, lanes

    @torch.no_grad()
    def collect(self, blocks, tuned, history, file, *, store=None):
        start = time.monotonic()
        parts, digests, delays = [], [], []
        snapshot_delays = defaultdict(list)
        times, widths = Counter(), Counter()
        networks = defaultdict(Counter)
        rows = list(expected(blocks))
        pool = _ladder.SearchWorkers(min(self.current.jobs, len(rows)))
        services = self._services(rows, history)
        tasks = (self._play(shards, tuned, pool, Flight(services, times, widths, networks))
                 for shards in windows(groups(rows), self.schedule))
        with file.open("xb") as out:
            for shards, records, work, lanes in interleave(tasks, self.schedule != "serial"):
                for row, lane in zip(chain.from_iterable(shards), lanes, strict=True):
                    delays.extend(lane["decision_ns"])
                    delays.extend(lane["opponent_decision_ns"])
                    if row[3] is not None:
                        snapshot_delays[row[3]].extend(lane["opponent_decision_ns"])
                stamp = time.perf_counter_ns()
                for row, record in zip(chain.from_iterable(shards), records, strict=True):
                    version = row[3]
                    tag = b"null" if version is None else str(version).encode()
                    out.write(b'{"snapshot":' + tag + b",")
                    out.write(memoryview(record)[1:])
                times["write_ns"] += time.perf_counter_ns() - stamp
                offset = 0
                for group in shards:
                    arrays = work.examples(offset, len(group))
                    offset += len(group)
                    audit = time.monotonic_ns()
                    digests.append([hashlib.sha256(memoryview(x)).hexdigest() for x in arrays])
                    times["example_hash_ns"] += time.monotonic_ns() - audit
                    if store is not None:
                        store(arrays)
                    parts.append(encode(self.current.net, arrays))
                    del arrays
                del records, work
            out.flush()
            os.fsync(out.fileno())
        batch = combine(parts)
        actual = torch.unique_consecutive(batch.labels[:, 0]).tolist()
        check(actual == [r[0] for r in rows], "wrong learner example order or missing game")
        check(times["queued_rows"] == sum(n * k for n, k in widths.items()),
              "incomplete inference accounting")
        elapsed = time.monotonic() - start - times["example_hash_ns"] / 1e9
        return batch, {"rollout_seconds": elapsed, "times": dict(times),
                       "schedule": self.schedule, "networks": dict(networks),
                       "latency_ms": latency_ms(delays),
                       "snapshot_latency_ms": {v: latency_ms(values)
                                               for v, values in snapshot_delays.items() if values},
                       "forward_rows": sum(k * v for k, v in widths.items()),
                       "forwards": sum(widths.values()), "max_width": max(widths),
                       "example_sha256": digests}


def latency_ms(delays):
    return (np.quantile(delays, [.5, .95, .99]) / 1e6).tolist()


def groups(rows):
    start = 0
    while start < len(rows):
        end = start + 1
        while end < min(len(rows), start + MAX_ROWS) and rows[end][3] == rows[start][3]:
            end += 1
        yield rows[start:end]
        start = end
