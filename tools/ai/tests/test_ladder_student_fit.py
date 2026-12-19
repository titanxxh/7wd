"""Learning examples use the search teacher on both sides of self-play."""

from collections import Counter
import json
import random
import unittest
from unittest.mock import patch

import numpy as np
import pyspiel
import torch

from tools.ai.ladder.model import ActorCritic, OBSERVATION
from tools.ai.ladder.perspective import Perspective
from tools.ai.ladder.rollouts import _ladder
from tools.ai.ladder.s3a.audit import verify_root
from tools.ai.ladder.s3b.objective import Batch, terms
from tools.ai.ladder.student_fit import ARMS, shuffle_seed
from tools.ai.ladder.student_fit import verify
from tools.ai.ladder.student_fit.analysis import bootstrap, decision, pair_intervals, summarize
from tools.ai.ladder.student_fit.audit import Overlap
from tools.ai.ladder.student_fit.defense import discarded_senators, inspect
from tools.ai.ladder.student_fit.metrics import contributions, log_probs, score
from tools.ai.ladder.student_fit.objective import route, steps, trunk_gradients
from tools.ai.ladder.student_fit.scores import CURVE, FIELDS, probabilities, sum_rows, tag


class TeacherTest(unittest.TestCase):
    def setUp(self):
        self.game = pyspiel.load_game("seven_wonders_duel")
        self.seeds = list(range(2026422300000, 2026422300006))
        self.chance = [random.Random(s).randbytes(8192) for s in self.seeds]
        self.modes = ["self", "self", "history", "history", "greedy", "greedy"]

    def batch(self, mode):
        return _ladder.SearchBatch(
            [self.game.new_initial_state() for _ in self.seeds], self.seeds,
            [s % 2 for s in self.seeds], mode, "bare", 2, False, False)

    def test_no_other_mode_can_teach(self):
        for mode in ("greedy", "one_step", "strategist", "political_uncached", "bare"):
            with self.subTest(mode=mode), self.assertRaises(ValueError):
                self.batch(mode).train(self.chance, self.modes)

    def test_hidden_world_cannot_change_teacher_or_student_inputs(self):
        s = self.game.new_initial_state()
        rng = random.Random(self.seeds[0])
        while s.is_chance_node() or len(s.legal_actions()) < 2:
            s.apply_action(rng.choice(s.legal_actions()))
        p = s.current_player()
        worlds = _ladder.legacy_worlds(s)[2]
        alt = next(other for _, _, other in worlds if s.serialize() != other.serialize())
        self.assertEqual(s.information_state_string(p), alt.information_state_string(p))
        work = _ladder.SearchBatch([s, alt], [7, 7], [p, p], "political", "bare", 2, True, True)
        result = None
        inputs = Perspective()
        while (request := work.step(result)) is not None:
            x, ids, order = (torch.from_numpy(t) for t in request)
            self.assertEqual(len(ids), 2)
            self.assertTrue(torch.equal(ids[0], ids[1]))
            encoded = inputs(x, order)
            self.assertTrue(torch.equal(encoded[0], encoded[1]))
            self.assertTrue(torch.equal(encoded, inputs(x)))
            result = np.zeros((2, ids.shape[1] + 1), dtype=np.float32)
        a, b = [json.loads(item)["rows"][0] for item in work.finish()[0]]
        self.assertEqual(a, b)

    def test_political_examples_follow_the_actual_learning_seats(self):
        work = self.batch("political")
        with self.assertRaisesRegex(ValueError, "unknown S3b opponent"):
            work.train(self.chance, self.modes[:-1] + ["invalid"])
        work.train(self.chance, self.modes)
        response = None
        while (request := work.step(response)) is not None:
            n, width = request[1].shape
            response = np.zeros((n, width + 1), dtype=np.float32)
            response[work.historical(), -1] = .75
        games = work.finish()[0]
        obs, ids, logits, target, visits, labels = work.examples()
        cursor, search = 0, Counter()
        for data, seed, mode in zip(games, self.seeds, self.modes, strict=True):
            game = json.loads(data)
            seat = seed % 2
            state = self.game.new_initial_state()
            rows = iter(game["rows"])
            for player, action in game["transcript"]:
                if player >= 0:
                    row = next(rows)
                    self.assertEqual((row["player"], row["action"]), (player, action))
                    if player == seat or mode == "self":
                        verify_root(row, True, political=True)
                        if row["kind"] == "search":
                            search[mode, player] += 1
                            self.assertEqual(len(row["replies"]), 16)
                        self.assertEqual(row["v"], 0.)
                        np.testing.assert_array_equal(obs[cursor], state.observation_tensor(player))
                        np.testing.assert_array_equal(ids[cursor, :len(row["legal"])], row["legal"])
                        n = len(row["legal"])
                        for values, key in ((logits, "L"), (target, "target"), (visits, "N")):
                            np.testing.assert_array_equal(values[cursor, :n],
                                                          np.asarray(row[key], dtype=np.float32))
                            self.assertFalse(values[cursor, n:].any())
                        self.assertTrue((ids[cursor, n:] == -1).all())
                        self.assertEqual(labels[cursor, :3].tolist(),
                                         [seed, player, game["returns"][player]])
                        self.assertEqual(labels[cursor, 4], game["candidate_score_difference"]
                                         * (1 if player == seat else -1))
                        cursor += 1
                    elif mode == "history":
                        self.assertEqual(row["v"], .75)
                        self.assertNotIn("replies", row)
                state.apply_action(action)
            self.assertTrue(state.is_terminal())
        self.assertEqual(len(labels), cursor)
        self.assertEqual(set(search), {(mode, p) for mode in self.modes for p in (0, 1)})


class StudentTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)

    def setUp(self):
        torch.manual_seed(20261216)
        self.policy = ActorCritic()
        self.x = torch.randn(3, OBSERVATION)
        self.ids = torch.tensor([[2, 7, -1], [3, -1, -1], [7, 2, 5]])
        self.target = torch.tensor([[.15, .85, 0.], [1., 0., 0.], [0., .3, .7]])
        self.labels = torch.tensor([
            [1, 0, -1, 3, 37, 0], [2, 1, 1, 2, -29, 0], [2, 0, 0, 5, 0, 0]])

    def test_equal_forward_head_gradients_and_exact_routes(self):
        policy = self.policy
        for arm in ARMS:
            outputs = route(policy, policy.trunk(self.x), self.ids, arm)
            loss = terms(*outputs, self.ids, self.target, self.labels)
            grads = trunk_gradients(policy, loss)
            head_grads = {key: torch.autograd.grad(term, tuple(getattr(policy, key).parameters()),
                                                  retain_graph=True)
                          for key, term in loss.items()}
            if arm == "full":
                ref, heads, baseline = outputs, head_grads, grads
                target = {k: v.item() for k, v in loss.items()}
            self.assertTrue(all(torch.equal(a, b) for a, b in zip(outputs, ref, strict=True)))
            self.assertEqual({k: v.item() for k, v in loss.items()}, target)
            for key, value in head_grads.items():
                for a, b in zip(value, heads[key], strict=True):
                    self.assertTrue(a.norm() > 0 and torch.equal(a, b))
                detached = (key == "value" and arm in ("value_off_trunk", "policy_only_trunk")
                            or key in ("outcome", "margin") and
                            arm in ("aux_off_trunk", "policy_only_trunk"))
                self.assertGreater(baseline[key].norm().item(), 0)
                expected = torch.zeros_like(baseline[key]) if detached else baseline[key]
                self.assertTrue(torch.equal(grads[key], expected))
            policy.zero_grad(set_to_none=True)
            sum(loss.values()).backward()
            actual = torch.cat([p.grad.flatten() for p in policy.trunk.parameters()])
            torch.testing.assert_close(actual, sum(grads.values()), atol=1e-6, rtol=1e-5)

    def test_forced_roots_and_padding_have_zero_policy_gradient(self):
        for rows in (slice(None), slice(1, 2)):
            ids, x = self.ids[rows], self.x[rows]
            logits, *other = route(self.policy, self.policy.trunk(x), ids, "policy_only_trunk")
            loss = terms(logits, *other, ids, self.target[rows], self.labels[rows])["policy"]
            g, w = torch.autograd.grad(loss, (logits, self.policy.policy.weight))
            self.assertFalse(g[ids < 0].any())
            self.assertFalse(g[(ids >= 0).sum(1) == 1].any())
            self.assertFalse(w[[0, 1, 3, 4]].any())
            self.assertEqual(bool(w.any()), len(ids) > 1)

    def test_overlap_uses_exact_inputs_and_legal_sequence_without_padding(self):
        seen = Overlap()
        seen.add_games("train", {"11": "game"})
        for r in ({"11": "other"}, {"20": "game"}):
            with self.assertRaises(ValueError):
                seen.add_games("held", r)
        x, y = self.x[:1], self.labels[:1]
        def one(split, ids, q, features=x):
            data = Batch(features, torch.tensor([ids]), None, torch.tensor([q]), None, y)
            return seen.add_rows(split, data)
        one("train", [2, 7], [.4, .6])
        counts, novel = one("held", [2, 7, -1], [.4000001, .5999999, 0.])
        self.assertEqual((counts["cross"], counts["conflict"], bool(novel[0])), (1, 0, False))
        self.assertEqual(one("held", [2, 7], [.1, .9])[0]["cross_conflict"], 1)
        self.assertTrue(one("held", [7, 2], [.6, .4])[1][0])
        self.assertTrue(one("held", [2, 7], [.4, .6], -x)[1][0])

    def test_decomposition_schedule_and_tail(self):
        row = contributions(.8, .5, .9, .6)
        self.assertAlmostEqual(row["trunk"], .1)
        self.assertAlmostEqual(row["head"], -.3)
        self.assertEqual([steps(n) for n in (1, 4096, 4097, 8193)], [2, 2, 4, 6])
        self.assertEqual(shuffle_seed(16, 2), 20261216 + 704 + 16 + 200000)
        with self.assertRaises(ValueError):
            shuffle_seed(17, 0)

    def test_scoring_uses_current_student_and_only_legal_columns(self):
        visits = torch.tensor([[16, 0, 0], [0, 0, 0], [5, 5, 6]])
        prior = torch.tensor([[9., 0., 100.], [.1, 50., 50.], [3., 3., 3.]])
        batch = Batch(self.x, self.ids, prior, self.target, visits, self.labels)
        rows, p = score(self.policy, batch)
        logits, values = self.policy.legal_heads(self.policy.trunk(self.x), self.ids)
        self.assertEqual(p.dtype, torch.float64)
        for i, n in enumerate((2, 1, 3)):
            ref = logits[i, :n].double().log_softmax(0)
            torch.testing.assert_close(p[i, :n], ref.exp())
            self.assertFalse(p[i, n:].any())
            self.assertAlmostEqual(rows["ce"][i].item(), -(ref*self.target[i, :n]).sum().item())
            self.assertAlmostEqual(rows["mse"][i].item(),
                                   (values[i].item()-self.labels[i, 2].item())**2)
        self.assertEqual(rows["ce"][1].item(), 0)
        self.assertEqual(rows["rare"][0], p[0, 1])
        self.assertEqual(rows["unvisited"][0], p[0, 1])
        self.assertFalse(torch.equal(p, log_probs(prior, self.ids).exp()))


class ReviewTest(unittest.TestCase):
    def test_nested_political_lines_and_distinct_openings(self):
        from tools.ai.tests.test_ladder_political_reply import incident
        s = incident()
        result = inspect(s, discarded_senators(), Counter())
        self.assertIn(188, result["selected"]["H"])
        self.assertIn(188, result["selected"]["discard"])
        self.assertEqual(result["selected"]["F"].count(97), 1)
        self.assertGreater(sum(line[0] == 97 for line in result["lines"]["safe"]), 1)
        self.assertTrue(set(result["selected"]["F"]) <= set(result["selected"]["recruit"]))

    def test_sum_probabilities_by_whole_games(self):
        starts = np.array([0, 2])
        p = torch.tensor([[.25, .75], [.5, .5], [1., 0.]], dtype=torch.float64)
        members = dict(F=[(0, 1), (1, 1)], H=[(0, 0)], recruit=[(0, 1)], discard=[])
        marks = {k: np.array(v, dtype=np.int64).reshape(-1, 2).T for k, v in members.items()}
        expected = np.array([[1.25, .25, .75, 0.], [0., 0., 0., 0.]])
        np.testing.assert_array_equal(probabilities(p, marks, starts), expected)
        np.testing.assert_array_equal(sum_rows(np.ones(len(p)), starts), [2, 1])

    def test_weighted_paired_stratified_resampling(self):
        group = np.array([1, 0, 1, 0, 1])
        count = np.array([2, 1, 0, 3, 1])
        delta = np.array([1., -.3, 0., .7, .3])[:, None]*np.array([1., 2., 3.])
        values = np.column_stack((count, delta.mean(1)))
        n = 200
        manual = np.zeros((n, 2))
        rng = np.random.default_rng(20261216)
        for key in (0, 1):
            idx = np.flatnonzero(group == key)
            samples = rng.choice(idx, size=(n, len(idx)))
            manual += values[samples].sum(1)
        np.testing.assert_allclose(bootstrap(group, values, n), manual, atol=1e-14)
        result = pair_intervals(group, {"metric": (count, delta)}, n)["metric"]
        self.assertEqual(result["games"], 4)
        self.assertEqual(result["rows"], 7)
        self.assertAlmostEqual(result["mean"], delta.mean(1).sum()/7)
        np.testing.assert_allclose(result["repeats"], delta.sum(0)/7)
        np.testing.assert_allclose(result["ci95"], np.quantile(manual[:, 1]/manual[:, 0],
                                                              [.025, .975]))

    def test_empty_denominator_and_one_useful_game_are_inconclusive(self):
        group = np.zeros(8, dtype=int)
        for k in (0, 1, 2):
            n = (np.arange(8) < k).astype(int)
            result = pair_intervals(group, {"f": (n, np.zeros((8, 3)))}, 200)["f"]
            self.assertGreater(result["empty"], 0)
            self.assertNotIn("ci95", result)

    def test_political_decline_overrides_fit_and_no_cherry_picking(self):
        example = {"ci95": [.001, .005], "repeats": [.001, .002, .003]}
        all_good = {f"search/{name}": example for name in ("primary", "baseline", "value_cost")}
        for key in ("target", *ARMS):
            all_good[f"all/F/{key}-704"] = example
        h = "all/H/value_off_trunk-704"
        all_good[h] = {"ci95": [-.05, .005]}
        self.assertTrue(decision(all_good)["recommend_review"])
        for key, change in (
                ("search/primary", {"ci95": [0., .005]}),
                ("search/primary", {"repeats": [.003, 0., .1]}),
                ("search/baseline", {"ci95": [-.01, .01]}),
                ("search/value_cost", {"ci95": [.003, .00501]}),
                ("all/F/value_off_trunk-704", {"ci95": [-.04, -.01]}),
                (h, {"ci95": [.01, .04]})):
            bad = {**all_good, key: {**example, **change}}
            self.assertFalse(decision(bad)["recommend_review"])

    def test_end_to_end_pairing_and_independent_recalculation(self):
        # Four synthetic shards, each with five opponent strata, three games per stratum.
        rng = np.random.default_rng(704)
        n = 60
        data = dict(seed=np.arange(n), opponent=np.tile(np.repeat(np.arange(5), 3), 4),
                    shard=np.repeat(np.arange(1, 5), 15), rows=np.full(n, 50),
                    search=np.full(n, 45), novel=np.full(n, 43),
                    win=np.full(n, 3), forced=np.full(n, 2),
                    high=np.ones(n), defense=np.ones(n),
                    target=rng.random((n, 4)), prior=rng.random((n, 4)))
        for col in ("F", "H"):
            for prefix in ("", "covered_", "any_"):
                data[prefix+col] = np.ones(n)
        base = rng.random((n, len(FIELDS)))
        for col in ("c01", "c10"):
            base[:, FIELDS.index(col)] = base[:, FIELDS.index("search_ce")]
        data["704"] = base
        for a in ARMS:
            for r in range(3):
                for step in CURVE:
                    data[tag(a, r, step)] = rng.random(base.shape)
        result = summarize(data, "held")
        # Simulate the JSON interface between scoring and verification.
        record = json.loads(json.dumps(result, allow_nan=False, sort_keys=True))
        self.assertEqual(record["politics"]["rule"]["high"]["rows"], 36)
        self.assertEqual(len(record["curves"]), 12)
        errors = {}
        with patch.object(verify, "read", return_value={"fields": list(FIELDS)}):
            verify.verify_summary([data], record, errors)
        self.assertLess(max(errors.values()), 1e-12)
        self.assertEqual(record["intervals"]["search/primary"]["games"], n)
