"""GPU service for deterministic batches of independent search trees."""

import json
import os
import time
from collections import Counter
from pathlib import Path

import numpy as np
import pyspiel
import torch

from ..rollouts import _ladder, _RolloutGraphs
from . import DIGEST, JOBS, STRATEGIST, VERSION, check, save, sha256


class Runner:
    def __init__(self, net, jobs=JOBS):
        self.device = next(net.parameters()).device
        self.net = net
        self.jobs = jobs
        self.game = pyspiel.load_game("seven_wonders_duel")
        self.cuda = self.device.type == "cuda"
        self.graphs = _RolloutGraphs() if self.cuda else None
        if self.cuda:
            self.events = [torch.cuda.Event(enable_timing=True) for _ in range(4)]

    def predict(self, tensors, events):
        """Enqueue one prediction. Concatenate before another graph replay."""
        if self.cuda:
            first, loaded, computed, _ = events
            first.record()
        x, ids, order = (torch.from_numpy(a).to(self.device, non_blocking=self.cuda)
                         for a in tensors)
        if self.cuda:
            loaded.record()
            _, logits, values = self.graphs.forward(
                self.net, x, ids, order, retain_features=False)
        else:
            pi = self.net.policy
            logits, values = pi.legal_heads(pi.trunk(self.net.inputs(x, order)), ids)
        response = torch.cat((logits, values[:, None]), dim=1)
        if self.cuda:
            computed.record()
        return response

    def forward(self, tensors, times):
        start = time.perf_counter_ns()
        response = self.predict(tensors, self.events if self.cuda else None)
        wait = time.perf_counter_ns()
        result = response.cpu().numpy()
        if self.cuda:
            first, loaded, computed, returned = self.events
            returned.record()
            returned.synchronize()
            times["host_wait_ns"] += time.perf_counter_ns() - wait
            times["input_ns"] += round(first.elapsed_time(loaded) * 1e6)
            times["forward_ns"] += round(loaded.elapsed_time(computed) * 1e6)
            times["output_ns"] += round(computed.elapsed_time(returned) * 1e6)
        times["service_ns"] += time.perf_counter_ns() - start
        return result

    @torch.inference_mode()
    def batch(self, states, seeds, seats, policies, *, single=False, audit=False,
              sample_gpu=False):
        """For single decisions, seeds are policy words, never real game seeds."""
        work = _ladder.SearchBatch(states, seeds, seats, *policies,
                                   min(self.jobs, len(seeds)), single, audit)
        prediction = None
        widths = Counter()
        times = Counter()
        utilization = []
        tick = 0
        while True:
            request = work.step(prediction)
            if request is None:
                break
            widths[len(request[0])] += 1
            prediction = self.forward(request, times)
            if sample_gpu and self.cuda and time.monotonic() >= tick:
                utilization.append(torch.cuda.utilization(self.device))
                tick = time.monotonic() + 1
        records, lanes, times["advance_ns"], times["pack_ns"] = work.finish()
        return records, lanes, times, widths, utilization

    def decisions(self, states, words, policy):
        raw, *_ = self.batch(states, words, [s.current_player() for s in states],
                             (policy, policy), single=True)
        return [json.loads(line)["rows"][0] for line in raw]

    def play(self, directory, deals, width, policies, *, audit=False, actor=DIGEST, version=VERSION):
        """Time from state initialization through the final device and disk sync."""
        check(deals and width >= 1, "empty batch")
        directory.mkdir(parents=True, exist_ok=False)
        file = directory / "games.jsonl"
        timing = directory / "timing.jsonl"
        widths, times = Counter(), Counter()
        utilization = []
        delays = []
        if self.cuda:
            torch.cuda.synchronize(self.device)
            torch.cuda.reset_peak_memory_stats(self.device)
        start = time.perf_counter_ns()
        with file.open("xb") as games, timing.open("x") as trace:
            for offset in range(0, len(deals), width):
                group = deals[offset:offset + width]
                seeds, seats = zip(*group, strict=True)
                states = [self.game.new_initial_state() for _ in group]
                data, lanes, phase, sizes, gpu = self.batch(
                    states, seeds, seats, policies, audit=audit, sample_gpu=True)
                widths.update(sizes)
                times.update(phase)
                utilization.extend(gpu)
                stamp = time.perf_counter_ns()
                games.writelines(data)
                for lane in lanes:
                    trace.write(json.dumps(lane) + "\n")
                    delays.extend(lane.pop("decision_ns"))
                    delays.extend(lane.pop("opponent_decision_ns"))
                    times.update(lane)
                times["write_ns"] += time.perf_counter_ns() - stamp
            sync = time.perf_counter_ns()
            if self.cuda:
                torch.cuda.synchronize(self.device)
            for stream in (games, trace):
                stream.flush()
                os.fsync(stream.fileno())
            times["write_ns"] += time.perf_counter_ns() - sync
        elapsed_ns = time.perf_counter_ns() - start
        seconds = elapsed_ns / 1e9
        total_rows = sum(k * n for k, n in widths.items())
        check(times["queued_rows"] == total_rows, "missing inference queue timing")
        report = {
            "version": version, "actor": actor, "policies": policies,
            "strategist": STRATEGIST if "strategist" in policies else None,
            "audit": audit, "games": len(deals), "jobs": self.jobs,
            "width": width, "widths": dict(widths),
            "rows": total_rows, "batches": sum(widths.values()),
            "rows_per_second": total_rows / seconds, "seconds": seconds, "elapsed_ns": elapsed_ns,
            "games_per_second": len(deals) / seconds, "times": dict(times),
            "latency_ms": (np.quantile(delays, [.5, .95]) / 1e6).tolist(),
            "gpu_percent": utilization,
            "peak_bytes": torch.cuda.max_memory_allocated(self.device) if self.cuda else 0,
            "peak_reserved_bytes": torch.cuda.max_memory_reserved(self.device) if self.cuda else 0,
            "trajectory_sha256": sha256(file), "timing_sha256": sha256(timing),
        }
        save(directory / "run.json", report)
        return report


def games(directory):
    with (Path(directory) / "games.jsonl").open("rb") as source:
        for line in source:
            yield json.loads(line)
