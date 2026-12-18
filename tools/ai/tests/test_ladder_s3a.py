"""S3a invariants. No 704 files, Development positions or GPU required."""

from collections import Counter
from copy import deepcopy
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np
import pyspiel
import torch

from tools.ai.ladder.perspective import Learner
from tools.ai.ladder.rollouts import _ladder
from tools.ai.ladder.s3a import DIGEST, REFERENCE_ROOTS, ROOT, ROOTS, STRATEGIST, VERSION
from tools.ai.ladder.s3a.audit import LIMIT, completed, gumbel, replay, verify_root, verify_tree
from tools.ai.ladder.s3a.diagnosis import aggregate, probe_word
from tools.ai.ladder.s3a.runner import Runner, games
from tools.ai.ladder.s3a.stages import (
    MAIN, SEARCH, development, evaluate, pilot_deals, require_report, throughput,
)


class Capture:
    def __init__(self):
        self.rows = []

    def add(self, state, legal, logits, value, bare=None):
        if legal != state.legal_actions() or len(legal) != len(logits):
            raise ValueError("different prediction columns")
        self.rows.append(value)


class SearchTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.old_threads = torch.get_num_threads()
        torch.set_num_threads(1)
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(20261216)
            cls.runner = Runner(Learner().eval(), jobs=2)
        cls.game = cls.runner.game
        cls.opening = cls.game.new_initial_state()
        while cls.opening.is_chance_node():
            cls.opening.apply_action(cls.opening.legal_actions()[0])

    @classmethod
    def tearDownClass(cls):
        torch.set_num_threads(cls.old_threads)

    def test_exact_probabilities_survive_sample_counts_and_json(self):
        records = []
        for topic in ("science", "political"):
            for side in (0, 1):
                records.append(dict(
                    risk=topic, feat=1, side=side, exact=dict(risky=.1, blocked=.2),
                    bare=Counter(played_good=0, played_bad=1, removed_danger=1),
                    search=Counter(played_good=0, played_bad=0, removed_danger=0,
                                   target_good=.3, target_bad=.3)))
            records.append(dict(risk=topic, lines=[(3,)], exact=dict(opening=.3, complete=.2),
                                bare=Counter(opening=8), search=Counter(opening=32, complete=24)))
        saved = json.loads(json.dumps(records))
        self.assertEqual(aggregate(saved), aggregate(records))
        for stats in aggregate(saved).values():
            self.assertEqual((stats["opening"], stats["complete"]), (.3, .2))
            self.assertEqual(stats["exact"], dict(correct=1, flips=1))
            self.assertEqual(stats["teacher"], dict(correct=0, flips=0))
            self.assertEqual(stats["bare"]["opening"], .25)
            self.assertEqual(stats["bare"]["complete"], 0.)
            self.assertEqual(stats["search"]["complete"], .75)

    def test_not_visit_labels(self):
        pi = completed(np.log([.98, .02]), 0., [8, 8], [0., -8.])
        self.assertAlmostEqual(pi[1], .000061783014)
        self.assertNotEqual(pi, [.5, .5])
        np.testing.assert_allclose(completed(np.log([.5, .3, .2]), .1, [7, 9, 0],
                                            [.7, .9, 0]), [.5, .3, .2])
        self.assertTrue(np.isfinite(gumbel(0, 0)))

    def test_frozen_decision_words_and_replay(self):
        self.assertEqual(STRATEGIST, _ladder.strategist_hash())
        words = [probe_word(11, repeat, 0) for repeat in range(4)]
        states = [self.opening] * len(words)
        for policy in ("search", "bare"):
            rows = self.runner.decisions(states, words, policy)
            self.assertEqual(rows, self.runner.decisions(states, words, policy))
            for row, word in zip(rows, words, strict=True):
                self.assertEqual(row["word"], word)
                verify_root(row, policy == "search")
                if policy == "search":
                    verify_tree(self.opening, row, Capture())

    def test_depth_limit_on_concentrated_prior(self):
        # Finish the first wonder draft. Its next reveal would split
        # simulations across different information sets. Use a concentrated
        # prior from the second draft to exercise the fifth choice.
        state = self.opening.clone()
        for _ in range(3):
            state.apply_action(state.legal_actions()[0])
        work = _ladder.SearchBatch([state], [93], [0],
                                   "search", "search", 1, True, True)
        output = None
        while (batch := work.step(output)) is not None:
            _, ids, _ = batch
            output = np.full((1, ids.shape[1]+1), -60, dtype=np.float32)
            output[0, 0] = output[0, -1] = 0
        row = json.loads(work.finish()[0][0])["rows"][0]
        self.assertTrue(any(t[2:4] == [5, LIMIT] for t in row["trials"]))
        verify_root(row, True)
        verify_tree(state, row, Capture())

    def test_replay_and_corruption(self):
        with TemporaryDirectory() as tmp:
            work = Path(tmp) / "play"
            deals = pilot_deals(0, 2)
            result = self.runner.play(work, deals, 2, MAIN, audit=True)
            data = list(games(work))
            self.assertEqual([(g["root_seed"], g["candidate_seat"]) for g in data], deals)
            counts, probes = Counter(), set()
            for g in data:
                replay(self.game, g, MAIN, Capture(), probes, counts, True)
            self.assertEqual(counts["inference"], result["rows"])
            self.assertEqual(result["times"]["queued_rows"], counts["inference"])
            self.assertGreater(result["times"]["queue_ns"], 0)
            self.assertGreater(counts["terminal"], 0)
            self.assertGreater(counts["forced"], 0)
            self.assertEqual(counts["tree_checks"], 2)
            original = next(row for row in data[0]["rows"] if row["kind"] == "search")
            for field in ("N", "W", "target"):
                row = deepcopy(original)
                row[field][0] += 1
                with self.assertRaises(ValueError):
                    verify_root(row, True)
            row = deepcopy(original)
            row["trials"][0][0] ^= 1
            with self.assertRaisesRegex(ValueError, "world draw"):
                verify_tree(self.opening_for(data[0]), row, Capture())
            data[0]["transcript"][0][1] += 1
            with self.assertRaisesRegex(ValueError, "real chance"):
                replay(self.game, data[0], MAIN, Capture(), probes, Counter())
            with self.assertRaises(FileExistsError):
                self.runner.play(work, deals, 2, SEARCH)

    def opening_for(self, game):
        state = self.game.new_initial_state()
        for p, a in game["transcript"]:
            if p >= 0:
                break
            state.apply_action(a)
        return state

    def test_reject_bad_gpu_response_and_worker_error(self):
        work = _ladder.SearchBatch([self.opening] * 2, [3, 5], [0, 1],
                                   "search", "bare", 2, True, False)
        _, ids, _ = work.step(None)
        with self.assertRaises(ValueError):
            work.step(np.zeros(ids.shape, dtype=np.float32))
        invalid = np.full((2, ids.shape[1]+1), np.nan, dtype=np.float32)
        with self.assertRaises(ValueError):
            work.step(invalid)

    def test_bounds_and_gate(self):
        self.assertEqual(len(development(ROOTS)), 1528)
        self.assertEqual(len(development(REFERENCE_ROOTS)), 128)
        self.assertEqual(pilot_deals(704, 1536)[-1][0], ROOT + 2239)
        with self.assertRaises(ValueError):
            pilot_deals(704, 1537)
        with self.assertRaises(ValueError):
            development(ROOTS + 1)
        with TemporaryDirectory() as tmp:
            directory = Path(tmp) / "pilot/throughput"
            directory.mkdir(parents=True)
            with self.assertRaises(FileNotFoundError):
                evaluate(self.runner, Path(tmp))
            (directory / "result.json").write_text(json.dumps({"passed": True}))
            with self.assertRaises(ValueError):
                require_report(directory, "passed")
            self.assertFalse((Path(tmp)/"evaluations").exists())

    def test_only_reserved_rounds_count_and_no_rounding_at_five(self):
        calls = []

        class Service:
            device = "cpu"
            net = None
            jobs = 18

            def __init__(self, net=None, jobs=18):
                pass

            def play(self, path, deals, width, policies):
                calls.append((path.name, deals, width, policies))
                ns = 102_400_000_000 + (int(path.name == "2") * excess)
                return dict(trajectory_sha256="A", elapsed_ns=ns, seconds=ns/1e9,
                            games_per_second={192: 4., 384: 7., 512: 7.}[width])

        for excess in (0, 1):
            calls.clear()
            with (TemporaryDirectory() as tmp,
                  patch("tools.ai.ladder.s3a.stages.NetworkCheck"),
                  patch("tools.ai.ladder.s3a.stages.audit"),
                  patch("builtins.print")):
                pilot = Path(tmp)
                (pilot / "verify").mkdir()
                (pilot / "verify/result.json").write_text(json.dumps(dict(
                    verified=True, version=VERSION, actor=DIGEST,
                    checks={"first": {"trajectory_sha256": "A"}})))
                result = throughput(Service(), pilot)
                self.assertEqual(result["passed"], excess == 0)
                self.assertEqual(result["width"], 384)
                self.assertEqual([d for name, ds, _, _ in calls if name.isnumeric() for d in ds],
                                 pilot_deals(704, 1536))
                self.assertTrue(all(mode == SEARCH for _, _, _, mode in calls))
