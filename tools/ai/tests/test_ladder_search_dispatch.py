"""Independent game streams may overlap, never change seats or snapshot owners."""

from collections import Counter, defaultdict
import hashlib
import json
from pathlib import Path
import random
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import pyspiel
import torch

from tools.ai.ladder.model import OBSERVATION
from tools.ai.ladder.perspective import Learner
from tools.ai.ladder.rollouts import _ladder
from tools.ai.ladder.s3a.runner import Runner
from tools.ai.ladder.s3b import Block, PILOT
from tools.ai.ladder.s3b.benchmark import fingerprint
from tools.ai.ladder.s3b.dispatch import Flight, SCHEDULES, interleave, routes
from tools.ai.ladder.s3b.rollout import Collector


class DispatchTest(unittest.TestCase):
    @unittest.skipUnless(torch.cuda.is_available(), "requires CUDA graph capture")
    @torch.no_grad()
    def test_two_pending_copies_and_saved_features_survive_graph_replay(self):
        with torch.random.fork_rng():
            torch.manual_seed(421)
            net = Learner().eval().cuda()
        runner = Runner(net, 1)
        times, widths, networks = Counter(), Counter(), defaultdict(Counter)
        obs = np.zeros((4, OBSERVATION), dtype=np.float32)
        ids = np.tile(np.array([7, 1400, -1], dtype=np.int64), (4, 1))
        order = np.tile(np.arange(183, dtype=np.int64), (4, 1))
        obs[:, 2] = 1
        other = obs.copy()
        other[:, 2] = 2
        a, b = (obs, ids, order), (other, ids, order)
        for _ in range(8):
            first = runner.forward(a, times)
        self.assertIn((net, 4), runner.graphs.graphs)
        saved, _, _ = runner.graphs.forward(net, *(torch.as_tensor(x, device="cuda") for x in a))
        before = saved.clone()
        second = runner.forward(b, times)
        self.assertFalse(np.array_equal(first, second))
        pending = [Flight({-1: runner}, times, widths, networks).predict(
            request, [(-1, slice(None))]) for request in (a, b)]
        for task in pending:
            next(task)
        for task, expected in zip(pending, (first, second), strict=True):
            with self.assertRaises(StopIteration) as stopped:
                next(task)
            np.testing.assert_array_equal(stopped.exception.value, expected)
        self.assertTrue(torch.equal(before, saved))
        self.assertEqual(networks[-1]["graph_replays"], 2)

    def test_replay_fingerprint_includes_all_columns_in_shard_order(self):
        groups = [[f"{i:064x}" for i in range(n, n + 6)] for n in (0, 6)]
        row = {"trajectory": "a", "example_sha256": groups}
        original = fingerprint(row)
        self.assertNotEqual(original, fingerprint(dict(row, trajectory="b")))
        self.assertNotEqual(original, fingerprint(dict(row, example_sha256=groups[::-1])))
        groups[1].reverse()
        self.assertNotEqual(original, fingerprint(row))
        groups[1].pop()
        with self.assertRaises(ValueError):
            fingerprint(row)

    def test_out_of_order_completions(self):
        events = []

        def play(index, n):
            for k in range(n):
                events.append((index, k))
                yield
            return index

        for overlap in (False, True):
            events.clear()
            tasks = (play(i, n) for i, n in enumerate((7, 1, 1, 3, 0, 2)))
            self.assertEqual(list(interleave(tasks, overlap)), list(range(6)))
            self.assertEqual(events[1], (1, 0) if overlap else (0, 1))
            self.assertEqual(len(events), 14)

    def test_large_wave_splits_each_network(self):
        class Work:
            def requests(self):
                return [(-1, 617), (0, 7), (32, 16)]
        parts = list(routes(Work(), 640, 0, True))
        self.assertEqual(parts, [(-1, slice(0, 512)), (-1, slice(512, 617)),
                                 (0, slice(617, 624)), (32, slice(624, 640))])
        with self.assertRaisesRegex(ValueError, "incomplete"):
            list(routes(Work(), 641, 0, True))

    def test_shared_pool_and_invalid_schedules(self):
        for n in (0, 19):
            with self.assertRaises(ValueError):
                _ladder.SearchWorkers(n)
        g = pyspiel.load_game("seven_wonders_duel")
        seeds = [PILOT, PILOT + 1]
        pool = _ladder.SearchWorkers(2)

        def batch(names):
            w = _ladder.SearchBatch([g.new_initial_state() for _ in seeds], seeds,
                                    [0, 1], "search", "bare", pool, False, False)
            w.train([random.Random(s).randbytes(8192) for s in seeds], names)
            return w

        a = batch(["history", "self"])
        b = batch(["history", "history"])
        with self.assertRaises(ValueError):
            a.schedule_history([16, 0], 1)
        for versions, limit in (([0], 1), ([0, -1], 16), ([0, 0], 0), ([0, 0], 513)):
            with self.assertRaises(ValueError):
                b.schedule_history(versions, limit)
        b.schedule_history([0, 16], 16)
        with self.assertRaises(ValueError):
            b.schedule_history([0, 16], 16)
        with self.assertRaises(RuntimeError):
            b.requests()
        del pool
        self.assertEqual(len(a.step(None)[0]), 2)
        with self.assertRaises(ValueError):
            a.schedule_history([0, 16], 1)
        self.assertIsNotNone(b.step(None))
        self.assertTrue(b.requests())
        with self.assertRaises(RuntimeError):
            b.examples(0, 1)


class FixedPolicy(torch.nn.Module):
    """Shape-independent predictions tagged by version and input for exact comparisons."""

    requests = Counter()

    def __init__(self, tag):
        super().__init__()
        self.tag = torch.nn.Parameter(torch.tensor(tag, dtype=torch.float32))

    def trunk(self, features):
        return features

    def legal_heads(self, hidden, ids):
        for row, legal in zip(hidden.numpy(), ids.numpy(), strict=True):
            h = hashlib.sha256(row)
            h.update(legal[legal >= 0])
            self.requests[float(self.tag), h.digest()] += 1
        return (ids.remainder(17).float() * .01 + self.tag,
                (self.tag + hidden[:, 2] * .01).tanh())


class FixedNet(torch.nn.Module):
    def __init__(self, tag):
        super().__init__()
        self.policy = FixedPolicy(tag)

    def inputs(self, obs, order=None):
        return obs


class CollectionTest(unittest.TestCase):
    @unittest.skipUnless(torch.cuda.is_available(), "requires a CUDA service")
    def test_current_graph_cache_only_expands_for_gb10_overlap(self):
        model = FixedNet(.25).cuda()
        with patch("tools.ai.ladder.s3b.rollout.gb10_runtime", return_value=True):
            c = Collector(model)
            self.assertEqual(c.schedule, "overlap")
            self.assertEqual(c.current.graphs.limit, 512)
            old = c._services([(PILOT, 0, "history", 0)], {0: FixedNet(.75).state_dict()})[0]
            self.assertEqual(old.graphs.limit, 64)
            self.assertEqual(Collector(model, schedule="serial").current.graphs.limit, 64)
        with patch("tools.ai.ladder.s3b.rollout.gb10_runtime", return_value=False):
            c = Collector(model)
            self.assertEqual(c.schedule, "serial")
            self.assertEqual(c.current.graphs.limit, 64)

    def test_delayed_snapshot_tails_preserve_requests_labels_and_replay(self):
        # No version can ever reach 16. Delayed roots must still make progress.
        # Version 0 is not the current net. Its two blocks are non-adjacent.
        start = PILOT + 320
        blocks = [Block("self", range(start, start + 2))]
        for i, version in enumerate((0, 16, 0)):
            blocks.append(Block("history", range(start+2+i*2, start+4+i*2), version))
        history = {0: FixedNet(-.5).state_dict(), 16: FixedNet(.75).state_dict()}
        reference = None
        for schedule in SCHEDULES:
            with self.subTest(schedule=schedule), tempfile.TemporaryDirectory() as tmp:
                c = Collector(FixedNet(.25), jobs=2, teacher="political", schedule=schedule)
                raw = Path(tmp) / "games"
                FixedPolicy.requests.clear()
                batch, report = c.collect(blocks, None, history, raw)
                self.assertEqual(len(report["example_sha256"]), 4)
                self.assertFalse(any(x.is_inference() for x in batch))
                self.assertEqual(set(report["networks"]), {-1, 0, 16})
                self.assertEqual(set(report["snapshot_latency_ms"]), {0, 16})
                for values in report["snapshot_latency_ms"].values():
                    self.assertEqual(len(values), 3)
                    self.assertEqual(sorted(values), values)
                self.assertEqual(report["forward_rows"], sum(FixedPolicy.requests.values()))
                self.assertEqual(report["forwards"],
                                 sum(x["calls"] for x in report["networks"].values()))
                self.assertEqual([json.loads(x)["snapshot"] for x in raw.read_bytes().splitlines()],
                                 [None, None, 0, 0, 16, 16, 0, 0])
                evidence = (raw.read_bytes(), report["example_sha256"], FixedPolicy.requests.copy())
                if reference is None:
                    reference = evidence
                else:
                    self.assertEqual(evidence, reference)
        FixedPolicy.requests.clear()

    def test_history_slot_reloads_and_rejects_missing_versions(self):
        c = Collector(FixedNet(.25), jobs=1)
        self.assertEqual(c.schedule, "serial")
        rows = [(PILOT, 0, "history", 0)]
        old = c._services(rows, {0: FixedNet(.75).state_dict()})[0]
        ptr = old.net.policy.tag.data_ptr()
        rows = [(PILOT, 0, "history", 32)]
        with self.assertRaises(ValueError):
            c._services(rows, {})
        new = c._services(rows, {32: FixedNet(-.25).state_dict()})[32]
        self.assertEqual(ptr, new.net.policy.tag.data_ptr())
        self.assertEqual(float(new.net.policy.tag), -.25)
        self.assertEqual(float(c.current.net.policy.tag.detach()), .25)
        with self.assertRaises(ValueError):
            c._services([(PILOT, 0, "self", 0)], {0: FixedNet(.75).state_dict()})
        with self.assertRaises(ValueError):
            Collector(FixedNet(.25), schedule="unknown")


if __name__ == "__main__":
    unittest.main()
