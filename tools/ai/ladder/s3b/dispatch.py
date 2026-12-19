"""Overlap independent S3b games, never successive requests in one game."""

from collections import deque
from itertools import groupby
import time

import numpy as np
import torch

from ..s3a import check


# Only these opt-in schedules regroup rows. GB10 FP32 can round differently
# at another batch width, even with deterministic algorithms enabled.
MERGE = {"merged": 1, "merged16": 16}
SCHEDULES = ("serial", "overlap", *MERGE)
MAX_ROWS = 512


def windows(groups, schedule):
    """Keep the original shard boundaries even when running all snapshots together."""
    for historical, run in groupby(groups, key=lambda g: g[0][3] is not None):
        if historical and schedule in MERGE:
            yield list(run)
        else:
            for group in run:
                yield [group]


def interleave(tasks, overlap):
    """Service two independent native batches, release their results in deal order."""
    incoming = enumerate(tasks)
    active = deque()
    completed = {}
    first = 0
    while True:
        while len(active) < (2 if overlap else 1) and len(completed) < 2:
            task = next(incoming, None)
            if task is None:
                break
            active.append(task)
        if not active:
            break
        index, task = active.popleft()
        try:
            next(task)
        except StopIteration as done:
            completed[index] = done.value
            while first in completed:
                yield completed.pop(first)
                first += 1
        else:
            active.append((index, task))


def routes(work, count, snapshot, merged):
    """Map network to original request rows. -1 denotes the learner, 0 is a snapshot."""
    if merged:
        offset = 0
        for key, size in work.requests():
            for start in range(offset, offset + size, MAX_ROWS):
                yield key, slice(start, min(offset + size, start + MAX_ROWS))
            offset += size
        check(offset == count, "incomplete snapshot dispatch")
        return
    old = work.historical() if snapshot is not None else []
    if not old:
        yield -1, slice(None)
    elif len(old) == count:
        yield snapshot, slice(None)
    else:
        current = np.ones(count, dtype=bool)
        current[old] = False
        yield -1, current
        yield snapshot, old


class Flight:
    """One response buffer per live batch. Native step consumes it before reuse."""

    def __init__(self, services, times, widths, networks):
        self.services = services
        self.cuda = services[-1].cuda
        self.times = times
        self.widths = widths
        self.networks = networks
        self.events = []
        self.buffer = None

    def predict(self, request, parts):
        count, width = request[1].shape
        start = time.perf_counter_ns()
        size = count * (width + 1)
        if self.buffer is None or self.buffer.numel() < size:
            self.buffer = torch.empty(size, dtype=torch.float32, pin_memory=self.cuda)
        result = self.buffer[:size].view(count, width + 1)
        offset = 0
        reorder, stats = [], []
        for index, (key, rows) in enumerate(parts):
            service = self.services[key]
            tensors = tuple(a[rows] for a in request)
            n = len(tensors[0])
            check(0 < n <= MAX_ROWS, "invalid search forward width")
            if self.cuda and index == len(self.events):
                self.events.append([torch.cuda.Event(enable_timing=True) for _ in range(4)])
            events = self.events[index] if self.cuda else None
            response = service.predict(tensors, events)
            out = slice(offset, offset + n)
            result[out].copy_(response, non_blocking=self.cuda)
            if self.cuda:
                events[-1].record()
            if not isinstance(rows, slice):
                reorder.append((out, rows))
            self.widths[n] += 1
            net = self.networks[key]
            net["calls"] += 1
            net["rows"] += n
            if self.cuda:
                net["graph_replays"] += int((service.net, n) in service.graphs.graphs)
                stats.append((net, events))
            offset += n
        check(offset == count, "missing search response rows")
        self.times["service_ns"] += time.perf_counter_ns() - start
        self.times["dispatches"] += 1
        # All results are on the same CUDA stream. While the last copy is in
        # flight, the caller can advance the other group with the shared pool.
        yield
        start = time.perf_counter_ns()
        if self.cuda:
            stats[-1][1][-1].synchronize()
            self.times["host_wait_ns"] += time.perf_counter_ns() - start
            for net, events in stats:
                for i, name in enumerate(("input_ns", "forward_ns", "output_ns")):
                    ns = round(events[i].elapsed_time(events[i + 1]) * 1e6)
                    net[name] += ns
                    self.times[name] += ns
        answer = result.numpy()
        if reorder:
            restored = np.empty_like(answer)
            for out, rows in reorder:
                restored[rows] = answer[out]
            answer = restored
        self.times["service_ns"] += time.perf_counter_ns() - start
        return answer
