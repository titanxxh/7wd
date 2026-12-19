"""Continuation contracts, public Senate data and online comparison coverage."""

from copy import deepcopy
import gzip
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np
import pyspiel
import torch

from tools.ai.ladder.evaluation import FIRST_ROOT, paired_interval, paired_scores
from tools.ai.ladder.model import ACTIONS, INFORMATION, OBSERVATION
from tools.ai.ladder.ppo_growth import BASE, DIGEST, END, FIRST, senate, train
from tools.ai.ladder.ppo_growth.audit import age_group
from tools.ai.ladder.ppo_growth.online import plan
from tools.ai.ladder.ppo_growth.pilot import PILOT
from tools.ai.ladder.ppo_growth.review import decide, opponents
from tools.ai.ladder.ppo_growth.train import source_snapshot
from tools.ai.ladder.ppo_growth.verify import compare, numbers, recount
from tools.ai.ladder.progress import save_actor
from tools.ai.ladder.rollouts import _ladder
from tools.ai.ladder.s3a import sha256
from tools.ai.ladder.s3a.stages import development
from tools.ai.ladder.s3b import GAMES, storage
from tools.ai.ladder.s3b.review import delta
from tools.ai.ladder.selfplay import Lane
from tools.ai.ladder.train import Schedule, initialize, snapshot


class Protocol(unittest.TestCase):
    def test_no_self_mirror_and_reference_is_secondary(self):
        matches = list(plan())
        self.assertEqual(len(set(matches)), 11)
        self.assertNotIn(("bare", "bare", 764), matches)
        self.assertEqual(sum(len(development(n)) for _, _, n in matches), 12608)
        for mode in ("bare", "search", "political"):
            self.assertIn((mode, "strategist", 64), matches)
            for rival in ("one_step", "greedy"):
                self.assertIn((mode, rival, 764), matches)
        self.assertEqual([a for a,b,_ in matches if b == "bare"], ["search", "political"])

    def test_seeds_and_history_boundaries(self):
        self.assertEqual(FIRST, Schedule.first_game + BASE * GAMES)
        self.assertEqual((END - BASE) * GAMES, 327680)
        self.assertLess(FIRST + 327680, PILOT)
        self.assertEqual(END * GAMES, 3627520)
        self.assertEqual(len({source_snapshot(u) for u in range(0, BASE, 16)}), 81)
        for u, expected in [(192, "/s1/ppo-fixed/history-00192.pt"),
                            (208, "/s2/ppo-s2/history-00208.pt"),
                            (704, "/s2/ppo-s2/history-00704.pt"),
                            (720, "/out/s3b/ppo/00720/history.pt"),
                            (1280, "/out/s3b/ppo/01280/history.pt")]:
            self.assertEqual(source_snapshot(u), Path(expected))

    def test_fork_uses_new_chain_and_refuses_skip(self):
        marker = dict(update=BASE, train_games=BASE*GAMES, digest="only this contract")
        with TemporaryDirectory() as tmp:
            folder = Path(tmp)
            self.assertEqual(storage.timeline(folder, "ppo", Schedule(), initial=marker), [marker])
            jump = storage.checkpoint(folder, BASE + 2)
            jump.mkdir()
            (jump / "step.json").write_text('{"update":1291}')
            with self.assertRaisesRegex(ValueError, "broken S3b step"):
                storage.timeline(folder, "ppo", Schedule(), initial=marker)

    def test_senate_requires_verified_control_artifact_not_a_favorable_score(self):
        with TemporaryDirectory() as tmp, patch.object(train, "ROOT", Path(tmp)):
            actor = train.actor_path("control")
            actor.parent.mkdir()
            actor.write_bytes(b"locked control")
            report = actor.parent / "result.json"
            report.write_text('{"decision":{"recommend":false}}')
            marker = actor.parent / "verified.json"
            fields = dict(stage="control", games=9168, verified=True, origin=DIGEST,
                          actor=sha256(actor), report=sha256(report))
            for key, invalid in (("stage", "online"), ("games", 9167), ("verified", False),
                                 ("origin", "unrelated"), ("actor", DIGEST), ("report", "stale")):
                marker.write_text(json.dumps({**fields, key: invalid}))
                with self.assertRaisesRegex(ValueError, "review incomplete"):
                    train.require_review("senate")
            marker.write_text(json.dumps(fields))
            train.require_review("senate")
            actor.write_bytes(b"other control")
            with self.assertRaisesRegex(ValueError, "review incomplete"):
                train.require_review("senate")


class Review(unittest.TestCase):
    def test_snapshot_ages_and_endpoint_coverage(self):
        lags = (0, 1, 64, 65, 128, 129, 256, 257)
        self.assertEqual([age_group(lag) for lag in lags],
                         ["same", "1-64", "1-64", "65-128", "65-128", "129-256",
                          "129-256", "257+"])
        with self.assertRaisesRegex(ValueError, "future"):
            age_group(-1)
        pure = set(opponents("control"))
        self.assertEqual(pure, {"1289", "704", "Greedy", "TunedGreedy", "OneStep", "Random"})
        self.assertEqual(set(opponents("senate")), pure | {"control"})

    def test_direct_result_loss_reduction_and_regression_are_separate(self):
        results = {"1289": {"comparison": "stronger"}, "control": {"comparison": "inconclusive"}}
        effects = {"Greedy": {"score": {"verdict": "higher"}},
                   "OneStep": {"score": {"verdict": "inconclusive"},
                               "political_loss": {"verdict": "inconclusive"}}}
        gates = {"random": True, "above_704": True}
        self.assertTrue(decide("control", results, effects, gates)["recommend"])
        self.assertFalse(decide("senate", results, effects, gates)["recommend"])
        results["control"]["comparison"] = "stronger"
        self.assertFalse(decide("senate", results, effects, gates)["recommend"])
        effects["OneStep"]["political_loss"]["verdict"] = "lower"
        self.assertTrue(decide("senate", results, effects, gates)["recommend"])
        gates["above_704"] = False
        self.assertFalse(decide("senate", results, effects, gates)["recommend"])
        gates["above_704"] = True
        effects["Greedy"]["score"]["verdict"] = "lower"
        self.assertFalse(decide("senate", results, effects, gates)["recommend"])
        self.assertFalse(decide("control", results, effects, gates)["recommend"])

    def test_verify_both_formats_both_seats_draw_and_political_denominator(self):
        rows = []
        for i, (why, reward) in enumerate([("civilian", 1), ("draw", 0), ("political", -1),
                                           ("political", 1), ("military", -1), ("science", -1)]):
            seat = i % 2
            rows.append(dict(root_seed=FIRST_ROOT+i//2, candidate_seat=seat, terminal_reason=why,
                             returns=[-reward, reward] if seat else [reward, -reward], candidate_score=(1+reward)/2,
                             candidate_score_difference=0))
        report = paired_scores(rows, 3)
        with TemporaryDirectory() as tmp:
            for zipped in (False, True):
                file = Path(tmp) / ("games.jsonl.gz" if zipped else "games.jsonl")
                with (gzip.open(file, "wt") if zipped else file.open("w")) as stream:
                    for g in rows:
                        print(json.dumps(g), file=stream)
                field = "sha256" if zipped else "trajectory_sha256"
                report["audit"] = {field: sha256(file)}
                scores, loss = recount(file, report, 3)
                self.assertEqual(scores.tolist(), [[1, .5], [0, 1], [0, 0]])
                self.assertEqual(loss.mean(), 1/6)
                with self.assertRaisesRegex(ValueError, "score disagrees"):
                    recount(file, dict(report, wdl=[1, 1, 4]), 3)
                with self.assertRaisesRegex(ValueError, "source differs"):
                    recount(file, dict(report, audit={field: "other"}), 3)
            rows[0]["returns"][1] = 1
            file = Path(tmp) / "games.jsonl"
            file.write_text("".join(json.dumps(g)+"\n" for g in rows))
            with self.assertRaisesRegex(ValueError, "inconsistent returns"):
                recount(file, dict(report, audit={"sha256": sha256(file)}), 3)

    def test_recount_uses_whole_deals_and_strict_interval_bounds(self):
        left = np.array([[0, 1], [1, .5], [1, 0], [0, 0]])
        right = np.array([[0, 1], [1, .5], [0, 0], [0, 0]])
        self.assertEqual(numbers(left - right), (.125, paired_interval(left - right)))
        d = {"score": delta(left, right), "political_loss": delta(right, left)}
        self.assertEqual(d["score"]["ci95"][0], 0)
        self.assertEqual(d["political_loss"]["ci95"][1], 0)
        compare((left, right), (right, left), d)
        d["score"]["verdict"] = "higher"
        with self.assertRaisesRegex(ValueError, "wrong paired difference"):
            compare((left, right), (right, left), d)


class PublicSenate(unittest.TestCase):
    def setUp(self):
        self.model, self.adam = initialize(Schedule(), "cpu")

    def test_both_seats_ties_and_all_counts(self):
        x = torch.zeros(14, OBSERVATION)
        for n in range(7):
            for side in (0, 1):
                row = x[2*n + side]
                row[2] = side + 1
                row[22:22+n] = 1
                row[28+n:34] = 2
        f = senate.control_features(self.model.inputs(x))
        self.assertEqual(tuple(f.shape), (14, 26))
        for n in range(7):
            a, b = f[2*n:2*n+2]
            self.assertEqual(a[:6].tolist(), [1]*n + [0]*(6-n))
            self.assertTrue(torch.equal(a[:6], b[6:12]))
            self.assertTrue(torch.equal(a[6:12], b[:6]))
            for row, count in ((a, n), (b, 6-n)):
                self.assertEqual(row[12:].nonzero().flatten().tolist(), [count, 13-count])
        x[:, 22:34] = 2
        tied = senate.control_features(self.model.inputs(x))
        self.assertEqual(tied.sum(1).tolist(), [2]*14)
        self.assertTrue(tied[:, [12, 19]].all())

    def test_observation_equivalence_in_distinct_worlds_and_ignored_history(self):
        lane = Lane(pyspiel.load_game("seven_wonders_duel"), PILOT)
        senate.extend(self.model)
        with torch.no_grad():
            self.model.policy.trunk[0].senate.normal_()
        found = set()
        while len(found) < 2 and lane.advance():
            state = lane.state
            p = state.current_player()
            if p not in found and len(state.legal_actions()) > 1:
                worlds = _ladder.legacy_worlds(state)[2]
                alt = next((s for _, _, s in worlds if s.serialize() != state.serialize()), None)
                if alt is not None:
                    self.assertEqual(state.information_state_string(p), alt.information_state_string(p))
                    self.assertEqual(state.legal_actions(), alt.legal_actions())
                    x = torch.tensor([s.information_state_tensor(p) for s in (state, alt)])
                    x[1, OBSERVATION:] = 50
                    mask = torch.zeros((2, ACTIONS), dtype=torch.bool)
                    mask[:, state.legal_actions()] = True
                    for tensor in (*self.model(x, mask), senate.control_features(self.model.inputs(x))):
                        self.assertTrue(torch.equal(tensor[0], tensor[1]))
                    found.add(p)
            state.apply_action(lane.policy[p].choice(state.legal_actions()))
        self.assertEqual(found, {0, 1})

    def test_zero_start_gradient_history_and_export(self):
        old = snapshot(self.model)
        x = torch.zeros((4, INFORMATION))
        x[:, 2] = 1
        x[1:, 22] = 1
        x[2:, 23] = 1
        x[3, 30] = 2
        mask = torch.zeros((4, ACTIONS), dtype=torch.bool)
        mask[:, [23, 300, 4000]] = True
        before = self.model(x, mask)
        senate.extend(self.model, self.adam)
        for a, b in zip(before, self.model(x, mask), strict=True):
            self.assertTrue(torch.equal(a, b))
        self.assertNotIn(senate.KEY, old)
        self.model.load_state_dict(senate.lift(old))
        self.model(x, mask)[0][:, 23].sum().backward()
        layer = self.model.policy.trunk[0]
        self.assertGreater(layer.senate.grad.abs().sum().item(), 0)
        self.adam.step()
        self.assertTrue(layer.senate.count_nonzero())
        with self.assertRaises(ValueError):
            senate.lift(self.model.state_dict())
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "actor.ts"
            save_actor(self.model, path)
            actor = torch.jit.load(str(path)).eval()
            for expected, actual in zip(self.model(x, mask), actor(x, mask), strict=True):
                torch.testing.assert_close(actual, expected)
            for i in range(len(x)):
                xx, m = x[i:i+1], mask[i:i+1]
                compact, value = actor.ladder_cpu_logits(xx, m)
                logits, other = actor(xx, m)
                self.assertTrue(torch.equal(compact != -1e9, m))
                torch.testing.assert_close(compact[m], logits[m], atol=5e-4, rtol=0)
                torch.testing.assert_close(value, other)
        self.model.load_state_dict(senate.lift(old))
        self.assertFalse(layer.senate.count_nonzero())

    def test_optimizer_clocks_are_independent_and_resume_in_order(self):
        def update(model, optimizer):
            optimizer.zero_grad(set_to_none=True)
            for p in model.parameters():
                p.grad = torch.full_like(p, .125)
            optimizer.step()
        update(self.model, self.adam)
        old = tuple(self.model.parameters())
        senate.extend(self.model, self.adam)
        self.assertEqual(tuple(self.adam.param_groups[0]["params"]), old)
        senate.check_clocks(self.adam, 1, 1)
        update(self.model, self.adam)
        senate.check_clocks(self.adam, 2, 1)
        restored, opt = initialize(Schedule(), "cpu")
        senate.extend(restored, opt)
        restored.load_state_dict(self.model.state_dict())
        opt.load_state_dict(deepcopy(self.adam.state_dict()))
        update(restored, opt)
        update(self.model, self.adam)
        senate.check_clocks(opt, 3, 1)
        with self.assertRaises(ValueError):
            senate.check_clocks(opt, 3, 0)
        for a, b in zip(restored.parameters(), self.model.parameters(), strict=True):
            self.assertTrue(torch.equal(a, b))
