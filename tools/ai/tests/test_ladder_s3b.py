from collections import Counter
import json
from pathlib import Path
import random
from tempfile import TemporaryDirectory
import unittest

import numpy as np
import pyspiel
import torch

from tools.ai.ladder.model import MASKED_LOGIT
from tools.ai.ladder.opponents import tuned_opponent
from tools.ai.ladder.rollouts import _ladder
from tools.ai.ladder.s3a.audit import verify_root, verify_tree
from tools.ai.ladder.s3b import (
    BASE, CAP, END, GAMES, LIMIT_NS, PILOT, expected, plan, stop,
)
from tools.ai.ladder.s3b.objective import terms
from tools.ai.ladder.s3b.measure import select, speed_deals
from tools.ai.ladder.s3b.review import delta
from tools.ai.ladder.s3b.rollout import groups
from tools.ai.ladder.s3b.storage import (
    bind, check_files, load_state, persist, publish, rate, start_row, timeline, write_step,
)
from tools.ai.ladder.selfplay import terminal
from tools.ai.ladder.train import Schedule


class PlanTest(unittest.TestCase):
    def test_exact_roster_and_stream(self):
        first = 2026123502240
        history = list(range(0, 705, 16))
        blocks = plan(first, history, tuned_opponent("s1"))
        roster = list(expected(blocks))
        self.assertEqual(len(history), 45)
        self.assertEqual(Counter(r[2] for r in roster),
                         dict(greedy=316, tuned_greedy=314, one_step=10, self=1280, history=640))
        self.assertEqual([r[0] for r in roster], list(range(first, first + GAMES)))
        rng = random.Random(f"snapshot/{first}")
        self.assertEqual([b.snapshot for b in blocks[4:]], [rng.choice(history) for _ in range(5)])
        for group in groups(roster):
            self.assertLessEqual(len(group), 512)
            self.assertEqual(len({x[3] for x in group}), 1)
            for seed, p, name, version in group:
                self.assertEqual(p, None if name == "self" else seed % 2)
                self.assertEqual(name == "history", version is not None)

    def test_training_budget_and_warmup(self):
        s = Schedule()
        self.assertAlmostEqual(rate("search", 705, s), 3e-5 / 8)
        self.assertAlmostEqual(rate("search", 712, s), 3e-5)
        self.assertAlmostEqual(rate("search", 768, s), 3e-5)
        self.assertFalse(stop("search", dict(update=720, elapsed_ns=2)))
        self.assertTrue(stop("search", dict(update=END, elapsed_ns=3)))
        self.assertFalse(stop("ppo", dict(update=END, elapsed_ns=100), 100))
        self.assertTrue(stop("ppo", dict(update=END + 1, elapsed_ns=101), 100))
        self.assertFalse(stop("ppo", dict(update=END - 1, elapsed_ns=101), 100))
        self.assertTrue(stop("ppo", dict(update=BASE + CAP, elapsed_ns=5), 100))
        self.assertTrue(stop("ppo", dict(update=705, elapsed_ns=LIMIT_NS), LIMIT_NS))

    def test_lock_exact_time_and_reject_overrun(self):
        def row(u, ns):
            return dict(update=u, elapsed_ns=ns)
        s = [row(END, 100)]
        p = [row(END, 30), row(900, 100), row(901, 101)]
        endpoints, times = select(s, p)
        self.assertEqual(endpoints["equal_games"], p[0])
        self.assertEqual(endpoints["equal_time"], p[1])
        self.assertEqual([r["difference_ns"] for r in times["bracket"]], [0, 1])
        with self.assertRaises(ValueError):
            select(s, p[:-1])
        with self.assertRaises(ValueError):
            select(s, p + [row(902, 103)])
        incomplete, _ = select(s, [p[0], row(BASE + CAP, 40)])
        self.assertNotIn("equal_time", incomplete)

    def test_reserved_speed_and_paired_difference(self):
        blocks = [speed_deals(i) for i in (-1, 0, 1, 2)]
        self.assertEqual(list(map(len, blocks)), [128, 512, 512, 512])
        self.assertEqual(len(set(sum(blocks, []))), 1664)
        left = np.array([[0., 1.], [1., 0.]])
        self.assertEqual(delta(left, 1 - left)["ci95"], [0., 0.])
        self.assertEqual(delta(left, left)["verdict"], "inconclusive")
        self.assertEqual(delta(left, left * 0)["verdict"], "higher")
        self.assertEqual(delta(left * 0, left)["verdict"], "lower")


class TargetTest(unittest.TestCase):
    def test_soft_targets_are_frozen_and_padding_has_zero_gradient(self):
        logits = torch.tensor([[0., 0., 8.], [0., 7., 6.]], requires_grad=True)
        values = torch.tensor([0., 0.], requires_grad=True)
        target = torch.tensor([[.125, .875, 0.], [1., 0., 0.]], requires_grad=True)
        margin = torch.zeros(2, 45, requires_grad=True)
        outcome = torch.zeros(2, 5, requires_grad=True)
        labels = torch.tensor([[5, 0, -1, 2, 35, 0], [5, 1, 1, 2, -35, 0]])
        parts = terms(logits, values, outcome, margin, torch.tensor([[10, 50, -1], [0, -1, -1]]),
                      target, labels)
        sum(parts.values()).backward()
        torch.testing.assert_close(logits.grad, torch.tensor([[.1875, -.1875, 0.], [0., 0., 0.]]))
        self.assertIsNone(target.grad)
        torch.testing.assert_close(values.grad, torch.tensor([.5, -.5]))
        self.assertEqual(margin.grad.argmin(1).tolist(), [44, 0])
        self.assertEqual(outcome.grad.argmin(1).tolist(), [1, 1])

    def test_draw_targets(self):
        value = torch.tensor([0.], requires_grad=True)
        out = torch.zeros(1, 5, requires_grad=True)
        margin = torch.zeros(1, 45, requires_grad=True)
        parts = terms(torch.tensor([[0., MASKED_LOGIT]]), value, out, margin,
                      torch.tensor([[8, -1]]), torch.tensor([[1., 0.]]),
                      torch.tensor([[5, 1, 0, 5, 0, 0]]))
        sum(parts.values()).backward()
        self.assertEqual(out.grad.argmin().item(), 4)
        self.assertEqual(margin.grad.argmin().item(), 22)
        self.assertEqual(value.grad.item(), 0.)


class NativeTest(unittest.TestCase):
    def setUp(self):
        self.game = pyspiel.load_game("seven_wonders_duel")
        self.seeds = list(range(PILOT + 256, PILOT + 262))

    def batch(self):
        return _ladder.SearchBatch(
            [self.game.new_initial_state() for _ in self.seeds], self.seeds,
            [s % 2 for s in self.seeds], "search", "bare", 2, False, False)

    def test_invalid_inputs_and_short_stream(self):
        work = self.batch()
        with self.assertRaises(ValueError):
            work.train([], [])
        work.train([b""] * 6, ["self"] * 6)
        with self.assertRaises(ValueError):
            work.train([b""] * 6, ["self"] * 6)
        with self.assertRaises(RuntimeError):
            work.step(None)
        with self.assertRaises(RuntimeError):
            work.examples()

    def test_invalid_last_opponent_leaves_the_entire_batch_unconfigured(self):
        work = self.batch()
        draws = [random.Random(s).randbytes(8192) for s in self.seeds]
        names = ["self"] * len(draws)
        with self.assertRaisesRegex(ValueError, "unknown S3b opponent"):
            work.train(draws, names[:-1] + ["invalid"])
        work.train(draws, names)
        self.assertIsNotNone(work.step(None))
        self.assertEqual(work.historical(), [])

    def test_real_decisions_only_history_leaves_and_signed_labels(self):
        work = self.batch()
        names = ["self", "self", "history", "history", "greedy", tuned_opponent("s1").token]
        work.train([random.Random(s).randbytes(8192) for s in self.seeds], names)
        response = None
        while (request := work.step(response)) is not None:
            size, width = request[1].shape
            response = np.zeros((size, width + 1), dtype=np.float32)
            response[:, -1] = .25
            response[work.historical(), -1] = -.75
        records = work.finish()[0]
        obs, ids, logits, targets, visits, labels = work.examples()
        cursor = 0
        counts = Counter()

        class Leaves:
            def add(_, state, legal, logit, v):
                self.assertEqual(v, .25)
                counts["leaves"] += 1

        for seed, raw in zip(self.seeds, records, strict=True):
            entry = json.loads(raw)
            s = self.game.new_initial_state()
            rng = random.Random(seed)
            rows = iter(entry["rows"])
            start = cursor
            tested = set()
            for p, a in entry["transcript"]:
                self.assertEqual(s.current_player(), p)
                self.assertIn(a, s.legal_actions())
                if s.is_chance_node():
                    self.assertEqual(a, rng.choice(s.chance_outcomes())[0])
                else:
                    row = next(rows)
                    self.assertEqual(row["action"], a)
                    if p == seed % 2 or entry["opponent"] == "self":
                        verify_root(row, True)
                        if row["kind"] == "search" and p not in tested:
                            verify_tree(s, row, Leaves())
                            tested.add(p)
                        self.assertEqual(row["v"], .25)
                        np.testing.assert_array_equal(s.observation_tensor(p), obs[cursor])
                        n = len(row["legal"])
                        self.assertEqual(ids[cursor, :n].tolist(), s.legal_actions())
                        self.assertTrue((ids[cursor, n:] == -1).all())
                        np.testing.assert_array_equal(row["L"], logits[cursor, :n])
                        np.testing.assert_allclose(row["target"], targets[cursor, :n])
                        np.testing.assert_array_equal(row["N"], visits[cursor, :n])
                        self.assertEqual(labels[cursor, :2].tolist(), [seed, p])
                        counts[p] += 1
                        cursor += 1
                    elif entry["opponent"] == "history":
                        verify_root(row, False)
                        self.assertEqual(row["v"], -.75)
                        counts["historical"] += 1
                s.apply_action(a)
            z, reason, margin = terminal(s)
            for _, p, reward, kind, points, _ in labels[start:cursor]:
                self.assertEqual((reward, kind, points), (z[p], reason, (1 - 2*p)*margin))
            self.assertIsNone(next(rows, None))
        self.assertEqual(cursor, len(labels))
        self.assertTrue(all(counts[k] for k in (0, 1, "historical", "leaves")))


class StorageTest(unittest.TestCase):
    def test_partial_directories_and_corrupt_file(self):
        with TemporaryDirectory() as tmp:
            folder = Path(tmp) / "search"
            base = bind(folder, {"version": 1})
            with self.assertRaises(ValueError):
                bind(folder, {"version": 2})
            scratch = folder / ".pending-705"
            scratch.mkdir()
            self.assertEqual(timeline(folder, "search", Schedule()), [start_row(base)])
            model = torch.nn.Linear(2, 1)
            optimizer = torch.optim.Adam(model.parameters())
            (scratch / "games.jsonl").write_text("[]")
            persist(scratch, model, optimizer, {"update": 705})
            row = write_step(scratch, {"update": 705})
            target = folder / "00705"
            publish(scratch, target)
            check_files(target, row)
            (target / "games.jsonl").write_text("corrupt")
            with self.assertRaises(ValueError):
                load_state(folder, row, model, optimizer)
