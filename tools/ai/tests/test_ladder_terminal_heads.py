"""Training-only terminal targets for the S2 checkpoint trials."""

import math
import random
import shutil
import tempfile
import unittest
from dataclasses import replace
from hashlib import sha256
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pyspiel
import torch

from tools.ai.ladder import optimization, progress, selfplay, train
from tools.ai.ladder.model import (
    ACTIONS, INFORMATION, MARGIN_BINS, OBSERVATION, ActorCritic, gb10_runtime, objective, ppo_loss,
)
from tools.ai.ladder.rollouts import Match
from tools.ai.ladder.selfplay import Decision, Episode
from tools.ai.ladder.terminal_heads import TerminalHeads, reason_probabilities
from tools.ai.ladder.terminal_trial import TerminalTrial


def match(seed, reason, returns, difference, seats=(0, 0, 1), learner=None):
    steps = []
    for i, seat in enumerate(seats):
        obs = np.zeros(OBSERVATION, dtype=np.float32)
        obs[2] = seat + 1
        legal = [16, 17] if i % 2 == 0 else [18]
        steps.append(Decision(seat, obs, legal, legal[0], -math.log(len(legal)), 0.0))
    episode = Episode(seed, [], steps, returns, reason, difference)
    return Match(episode, "self" if learner is None else "greedy", learner)


class TerminalLabelsTest(unittest.TestCase):
    def test_swap_gives_both_seats_science_and_an_unscored_draw(self):
        # S3b training deal. Rebuild all chance events from S2's deal stream.
        moves = iter([
            3, 8, 4, 9, 6, 15, 34, 36, 35, 22, 1419, 182, 101, 2325,
            3822, 1873, 334, 1916, 551, 2276, 2293, 4403, 1913, 18, 183, 31, 25, 33,
            20, 1887, 184, 21, 1882, 37, 19, 120, 374, 40, 32, 23, 118, 17,
            53, 1663, 51, 54, 45, 153, 1958, 2104, 152, 138, 56, 48, 1982, 2078,
            2261, 2019, 1806, 154, 52, 1659, 49, 103, 2326, 2340, 2344, 57, 99, 2326,
            2338, 2344, 41, 189, 149, 876, 1788, 1974, 2153, 137, 43, 2740, 100, 2326,
            2335, 2343, 55, 3585, 16, 3809, 3820, 3839, 3828, 76, 3812, 976, 1676, 70,
            193, 173, 168, 71, 1170, 3734, 171, 2029, 2225, 69, 1666, 187, 67, 3814,
            4305,
        ])
        game = match(2026124885785, 5, [0, 0], 11, seats=(0, 1))
        ep = game.episode
        rng = random.Random(ep.seed)
        state = pyspiel.load_game("seven_wonders_duel").new_initial_state()
        while not state.is_terminal():
            action = rng.choice(state.chance_outcomes())[0] if state.is_chance_node() else next(moves)
            self.assertIn(action, state.legal_actions())
            state.apply_action(action)
        self.assertIsNone(next(moves, None))
        self.assertEqual(selfplay.terminal(state), ([0, 0], 5, 11))
        ep.history = state.history()
        for heads, draw in ((TerminalHeads(), 4), (TerminalHeads(True, True), 8)):
            self.assertEqual(selfplay.terminal_labels(ep, heads), ((draw, draw), (11, -11), False))
            with self.assertRaises(ValueError):
                selfplay.terminal_labels(replace(ep, difference=-11), heads)
        model, adam = train.initialize(train.Schedule(), "cpu", heads=TerminalHeads(True, True))
        batch, _ = optimization.tensors([game], model)
        self.assertEqual(batch[-1].tolist(), [False, False])
        with torch.no_grad():
            for layer in (model.policy.policy, model.policy.value):
                layer.weight.zero_()
                layer.bias.zero_()
        stats = optimization.optimize(model, adam, [game], 115, epochs=1)
        self.assertEqual(stats["margin"], 0)
        self.assertEqual(stats["margin_valid_rows"], 0)
        self.assertEqual(stats["margin_valid_fraction"], 0)
        self.assertIsNone(stats["margin_valid_ce"])

    def test_both_winners_each_reason_and_draw_by_decision_seat(self):
        games = []
        outcomes, original, margins, valid = [], [], [], []
        for reason in range(1, 5):
            for winner in (0, 1):
                reward = 1 - 2 * winner
                # Win with fewer points by supremacy, or by the blue tie-break.
                difference = -reward * 23 if reason != 4 else 0
                games.append(match(len(games), reason, [reward, -reward], difference))
                pair = (2 * (reason - 1), 2 * (reason - 1) + 1)
                outcomes.extend([pair[winner], pair[winner], pair[1 - winner]])
                original.extend([reason - 1] * 3)
                margins.extend([difference, difference, -difference])
                valid.extend([reason == 4] * 3)
        games.append(match(8, 5, [0, 0], 0))
        games.append(match(9, 4, [-1, 1], -22, seats=(1, 1), learner=1))
        base, _ = train.initialize(train.Schedule(), "cpu")
        reference, stats = optimization.tensors(games, base)
        self.assertEqual(len(reference), 8)
        for seat_outcomes in (False, True):
            for scoring_margin in (False, True):
                heads = TerminalHeads(seat_outcomes, scoring_margin)
                model, _ = train.initialize(train.Schedule(), "cpu", heads=heads)
                batch, metrics = optimization.tensors(games, model)
                self.assertEqual(len(batch), 8 + scoring_margin)
                self.assertEqual(metrics, stats)
                for old, new in zip(reference[:6], batch[:6], strict=True):
                    self.assertTrue(torch.equal(old, new))
                self.assertEqual(batch[6].tolist(), outcomes + [8, 8, 8, 6, 6] if seat_outcomes
                                 else original + [4, 4, 4, 3, 3])
                self.assertEqual(batch[7].tolist(), margins + [0, 0, 0, 22, 22])
                if scoring_margin:
                    self.assertEqual(batch[8].dtype, torch.bool)
                    self.assertEqual(batch[8].tolist(), valid + [True] * 5)
                self.assertEqual(model.policy.outcome.out_features, 9 if seat_outcomes else 5)

    def test_prepacked_suffix_and_rule_prefix_use_the_same_targets(self):
        model, _ = train.initialize(train.Schedule(), "cpu", heads=TerminalHeads(True, True))
        rules = match(0, 2, [-1, 1], 18, seats=(0,), learner=0)
        games = [rules, match(1, 4, [1, -1], 21), match(2, 3, [-1, 1], 1)]
        cache = optimization.TrainingFeatures()
        cache.prepare(games[:0:-1], model)
        other, _ = train.initialize(train.Schedule(), "cpu", heads=TerminalHeads(False, True))
        with self.assertRaisesRegex(ValueError, "terminal"):
            optimization.tensors(games, other, cache)
        expected, stats = optimization.tensors(games, model)
        packed, metrics = optimization.tensors(games, model, cache)
        self.assertEqual(metrics, stats)
        for a, b in zip(packed, expected, strict=True):
            self.assertTrue(torch.equal(a, b))
        self.assertEqual(packed[6].tolist(), [3, 6, 6, 7, 5, 5, 4])
        self.assertEqual(packed[8].tolist(), [False, True, True, True, False, False, False])

    def test_reject_invalid_labels_before_advantages(self):
        model, _ = train.initialize(train.Schedule(), "cpu", heads=TerminalHeads(True, True))
        for invalid in (
            match(1, 0, [0, 0], 0), match(2, 6, [1, -1], 0),
            match(3, 5, [-1, 1], 0), match(4, 4, [0, 0], 0),
            match(5, 2, [1, 1], 0), match(6, 1, [0.5, -0.5], 0),
            match(7, 3, [1], 0), match(8, 5, [0, 0], 1),
            match(9, 1, [1, -1], 1, seats=(-1,)), match(10, 2, [1, -1], 0, seats=(2,)),
            match(11, 4, [1, -1], 1, learner=0), match(12, 2, [1, -1], 0, seats=()),
            match(13, 4, [1, -1], -1), match(14, 2, [1, -1], 1, seats=(0.0,)),
            replace(match(15, 2, [1, -1], 1), opponent="history", snapshot=16),
            replace(match(16, 2, [1, -1], 1), opponent="one_step"),
            match(17, 2, [1, -1], 1, seats=(0,), learner=False),
            match(18, 1, [1, -1], 1.5),
        ):
            with self.subTest(seed=invalid.episode.seed), self.assertRaises(ValueError):
                optimization.tensors([invalid], model)


class TerminalTrialTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        tmp = tempfile.TemporaryDirectory()
        cls.addClassCleanup(tmp.cleanup)
        cls.source = Path(tmp.name) / "paused-602"
        cls.source.mkdir()
        cls.schedule = train.Schedule(snapshot_every=1024)
        cls.old, cls.adam = train.initialize(cls.schedule, "cpu")
        train.atomic_save(train.snapshot(cls.old), cls.source / "history-00000.pt")
        for p in cls.old.parameters():
            p.grad = torch.randn_like(p)
        cls.adam.step()
        cls.adam.zero_grad()
        cls.row = {"update": 602, "train_games": 602 * 2560, "train_decisions": 123456789,
                   "games": 2560, "learning_rate": cls.schedule.rate(601 * 2560)}
        cls.adam.param_groups[0]["lr"] = cls.row["learning_rate"]
        train.checkpoint(cls.source, cls.schedule, cls.old, cls.adam, cls.row)
        cls.seed_hash = sha256((cls.source / "latest.pt").read_bytes()).hexdigest()

    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.source = shutil.copytree(self.source, Path(tmp.name) / "paused-602")

    def trial(self, heads):
        return TerminalTrial(heads, self.source, self.seed_hash)

    @torch.no_grad()
    def test_marginal_probabilities_unchanged_and_history_exports_are_exact(self):
        torch.manual_seed(51)
        hidden = torch.randn(97, 512)
        old = self.old.policy.outcome(hidden).softmax(1)
        info = torch.zeros(1, INFORMATION)
        info[0, 2] = 2
        mask = torch.zeros(1, ACTIONS, dtype=torch.bool)
        mask[0, [3, 699, 4511]] = True
        for heads in (TerminalHeads(False, True), TerminalHeads(True, False),
                      TerminalHeads(True, True)):
            model, _, _, history = self.trial(heads).restore(self.schedule, "cpu")
            logits = model.policy.outcome(hidden)
            torch.testing.assert_close(reason_probabilities(logits), old, rtol=0, atol=1e-5)
            if heads.seat_outcomes:
                for side in (0, 1):
                    torch.testing.assert_close(logits.softmax(1)[:, side:8:2], old[:, :4] * 0.5,
                                               rtol=0, atol=1e-5)
            original, _ = train.initialize(self.schedule, "cpu")
            for prior, saved in ((self.old, model.state_dict()), (original, history[0])):
                model.load_state_dict(saved)
                path = self.source.parent / "actor.ts"
                progress.save_actor(model, path)
                exported = torch.jit.load(str(path))
                for width in (1, 3):
                    legal = mask.clone()
                    if width == 1:
                        legal[0, 4:] = False
                    for name in ("forward", "ladder_cpu_logits"):
                        expected = getattr(prior, name)(info, legal)
                        actual = getattr(exported, name)(info, legal)
                        self.assertEqual(actual[0].softmax(1)[~legal].count_nonzero(), 0)
                        for a, b in zip(actual, expected, strict=True):
                            self.assertTrue(torch.equal(a, b))

    def test_initialization_keeps_rng_and_other_parameters(self):
        old, _ = train.initialize(self.schedule, "cpu")
        after = torch.random.get_rng_state()
        model, _ = train.initialize(self.schedule, "cpu", heads=TerminalHeads(True, True))
        self.assertTrue(torch.equal(after, torch.random.get_rng_state()))
        for key, value in old.state_dict().items():
            if not key.startswith("policy.outcome."):
                self.assertTrue(torch.equal(value, model.state_dict()[key]), key)

    def test_migrate_all_weights_and_adam_rows_once_in_memory(self):
        for heads in (TerminalHeads(), TerminalHeads(False, True),
                      TerminalHeads(True, False), TerminalHeads(True, True)):
            trial = self.trial(heads)
            model, adam, row, snapshots = trial.restore(self.schedule, "cpu")
            self.assertEqual(row, self.row)
            self.assertEqual(list(snapshots), [0])
            self.assertEqual(adam.param_groups[0]["lr"], self.row["learning_rate"])
            expected = 5083607 if heads.seat_outcomes else 5081555
            self.assertEqual(sum(p.numel() for p in model.parameters()), expected)
            old = dict(self.old.named_parameters())
            for name, p in model.named_parameters():
                prior = old[name]
                split = heads.seat_outcomes and name.startswith("policy.outcome.")
                self.assertEqual(adam.state[p].keys(), self.adam.state[prior].keys())
                for key, value in {"parameter": p, **adam.state[p]}.items():
                    before = prior if key == "parameter" else self.adam.state[prior][key]
                    if not split or key == "step":
                        self.assertTrue(torch.equal(value, before), (name, key))
                        continue
                    self.assertTrue(torch.equal(value[-1], before[-1]))
                    first = before[:4]
                    if key == "parameter" and name.endswith("bias"):
                        first = first - math.log(2)
                    elif key == "exp_avg":
                        first = first / 2
                    elif key == "exp_avg_sq":
                        first = first / 4
                    for side in (0, 1):
                        self.assertTrue(torch.equal(value[side:8:2], first), (name, key, side))
            model.load_state_dict(snapshots[0])
            self.assertEqual(sha256((self.source / "latest.pt").read_bytes()).hexdigest(),
                             self.seed_hash)
            self.assertFalse(trial.directory.exists())

    def test_resume_requires_exact_metadata_and_does_not_resplit(self):
        trial = self.trial(TerminalHeads(True, True))
        model, opt, row, pool = trial.restore(self.schedule, "cpu")
        self.assertEqual(row["update"], 602)
        row = dict(row, update=603, train_games=603 * 2560, history=[0],
                   learning_rate=self.schedule.rate(602 * 2560))
        opt.param_groups[0]["lr"] = row["learning_rate"]
        with torch.no_grad():
            model.policy.outcome.bias[1].add_(1)
            opt.state[model.policy.outcome.bias]["exp_avg"][0].add_(1)
        trial.checkpoint(self.schedule, model, opt, row)
        path = trial.directory / "latest.pt"
        other, adam, restored, snapshots = trial.restore(self.schedule, "cpu")
        self.assertEqual(row, restored)
        self.assertEqual(pool.keys(), snapshots.keys())
        for left, right in zip(model.parameters(), other.parameters(), strict=True):
            self.assertTrue(torch.equal(left, right))
            for k, v in opt.state[left].items():
                self.assertTrue(torch.equal(v, adam.state[right][k]))
        state = torch.load(path, weights_only=True)
        meta = state["terminal_heads"]
        self.assertTrue(meta["scoring_margin"] and meta["seat_outcomes"])
        self.assertEqual(meta["source_sha256"], self.seed_hash)
        self.assertEqual(meta["labels"], ("military_win", "military_loss", "science_win",
                         "science_loss", "political_win", "political_loss", "civilian_win",
                         "civilian_loss", "draw"))
        for wrong in (dict(meta, version=-1), dict(meta, labels=meta["labels"][::-1]),
                      dict(meta, scoring_margin=False), dict(meta, source_sha256="")):
            torch.save(dict(state, terminal_heads=wrong), path)
            with self.assertRaisesRegex(ValueError, "terminal"):
                trial.restore(self.schedule, "cpu")
        torch.save({k: v for k, v in state.items() if k != "terminal_heads"}, path)
        with self.assertRaisesRegex(ValueError, "terminal"):
            trial.restore(self.schedule, "cpu")

    def test_same_shape_groups_and_official_state_cannot_mix(self):
        original = self.trial(TerminalHeads())
        masked = self.trial(TerminalHeads(False, True))
        baseline, adam, row, _ = original.restore(self.schedule, "cpu")
        model, opt, _, _ = masked.restore(self.schedule, "cpu")
        with self.assertRaises(ValueError):
            train.checkpoint(self.source, self.schedule, model, opt, row)
        with self.assertRaises(ValueError):
            train.restore(self.source, self.schedule, model, opt)
        with self.assertRaises(ValueError):
            masked.checkpoint(self.schedule, model, adam, row)
        original.checkpoint(self.schedule, baseline, adam, row)
        masked.checkpoint(self.schedule, model, opt, row)
        self.assertNotEqual(original.directory, masked.directory)
        with self.assertRaisesRegex(ValueError, "terminal"):
            train.restore(masked.directory, self.schedule, baseline, adam)
        path = masked.directory / "latest.pt"
        state = torch.load(path, weights_only=True)
        other = torch.load(original.directory / "latest.pt", weights_only=True)
        torch.save(dict(state, optimizer=other["optimizer"]), path)
        with self.assertRaisesRegex(ValueError, "Adam"):
            masked.restore(self.schedule, "cpu")
        self.assertEqual(sha256((self.source / "latest.pt").read_bytes()).hexdigest(),
                         self.seed_hash)

    def test_reject_damaged_checkpoint_or_history(self):
        trial = self.trial(TerminalHeads(True, False))
        with self.assertRaisesRegex(ValueError, "hash"):
            replace(trial, source_sha256="bad").restore(self.schedule, "cpu")
        with self.assertRaisesRegex(ValueError, "schedule"):
            trial.restore(replace(self.schedule, seed=123), "cpu")
        model, adam, row, _ = trial.restore(self.schedule, "cpu")
        trial.checkpoint(self.schedule, model, adam, row)
        path = trial.directory / "latest.pt"
        good = torch.load(path, weights_only=True)
        state = good["optimizer"]["state"]
        groups = good["optimizer"]["param_groups"]
        for invalid in (
            dict(good, model=dict(good["model"], unexpected=torch.zeros(1))),
            dict(good, row=dict(row, history=[608])),
            dict(good, row=dict(row, learning_rate=1.0)),
            dict(good, optimizer=dict(good["optimizer"], state={**state, 1: state[0]})),
            dict(good, optimizer=dict(good["optimizer"], state={**state, 1: {"step": 0}})),
            dict(good, optimizer=dict(good["optimizer"], state={
                **state, 1: dict(state[1], step=0)
            })),
            dict(good, optimizer=dict(good["optimizer"], names=good["optimizer"]["names"][::-1])),
            dict(good, optimizer=dict(good["optimizer"], state={
                **state, 1: dict(state[1], exp_avg=state[1]["exp_avg"].double())
            })),
            dict(good, optimizer=dict(good["optimizer"], param_groups=[
                dict(groups[0], params=groups[0]["params"][::-1])
            ])),
        ):
            torch.save(invalid, path)
            with self.assertRaises(ValueError):
                trial.restore(self.schedule, "cpu")
        torch.save(good, path)
        torch.save({}, self.source / "history-00000.pt")
        with self.assertRaisesRegex(ValueError, "parameter"):
            trial.restore(self.schedule, "cpu")

    def test_existing_progress_must_not_silently_restart_at_602(self):
        trial = self.trial(TerminalHeads(False, True))
        folder = trial.directory
        folder.mkdir(parents=True)
        log = folder / "updates.jsonl"
        log.write_text('{"update":603}\n')
        with self.assertRaisesRegex(ValueError, "missing checkpoint"):
            trial.restore(self.schedule, "cpu")
        self.assertEqual(log.read_text(), '{"update":603}\n')
        self.assertFalse((folder / "latest.pt").exists())


class MarginLossTest(unittest.TestCase):
    def test_gb10_graph_and_tail_match_eager_updates(self):
        if not torch.cuda.is_available():
            self.skipTest("requires the pinned GB10 training runtime")
        for seat_outcomes in (False, True):
            for scoring_margin in (False, True):
                heads = TerminalHeads(seat_outcomes, scoring_margin)
                fast, opt = train.initialize(train.Schedule(), "cuda", heads=heads)
                if not gb10_runtime(next(fast.parameters()).device):
                    self.skipTest("requires the pinned GB10 training runtime")
                reference, adam = train.initialize(train.Schedule(), "cuda", heads=heads)
                # Fixed synthetic rows. Force four warmups, graph capture and replay,
                # then an eager tail in each epoch without sampling any training games.
                early = match(0, 2, [-1, 1], 18)
                last = match(1, 4 if seat_outcomes else 3, [1, -1], 23)
                early.episode.decisions *= 4096
                last.episode.decisions = (last.episode.decisions * 4110)[:3 * 4096 + 37]
                games = [early, last]
                with torch.no_grad():
                    for model in (fast, reference):
                        for layer in (model.policy.policy, model.policy.value):
                            layer.weight.zero_()
                            layer.bias.zero_()
                with patch.object(optimization, "_BackwardGraph",
                                  wraps=optimization._BackwardGraph) as captures:
                    result = optimization.optimize(fast, opt, games, 557, epochs=2)
                    self.assertEqual(captures.call_count, 1)
                with patch.object(optimization, "_full_heads", return_value=reference.policy.legal_heads):
                    expected = optimization.optimize(reference, adam, games, 557, epochs=2)
                self.assertEqual(result, expected)
                self.assertEqual(result["decisions"], 6 * 4096 + 37)
                if scoring_margin:
                    self.assertEqual(result["margin_valid_rows"], 3 * 4096 + 37 if seat_outcomes else 0)
                for p, q in zip(fast.parameters(), reference.parameters(), strict=True):
                    self.assertTrue(torch.equal(p, q))
                    for k, v in opt.state[p].items():
                        self.assertTrue(torch.equal(v, adam.state[q][k]))

    def test_dense_rejects_missing_masks_and_illegal_actions(self):
        model, _ = train.initialize(train.Schedule(), "cpu", heads=TerminalHeads(True, True))
        (obs, _, _, *labels), _ = optimization.tensors([match(0, 3, [1, -1], -5)], model)
        legal = torch.zeros(len(obs), ACTIONS, dtype=torch.bool)
        legal[:, 16] = True
        actions = torch.full((len(obs),), 16)
        with self.assertRaisesRegex(ValueError, "mask"):
            ppo_loss(model.policy, obs, legal, actions, *labels[:-1])
        with self.assertRaisesRegex(ValueError, "illegal"):
            ppo_loss(model.policy, obs, legal, actions + 1, *labels)

    def test_immediate_only_zeroes_margin_gradients_and_keeps_other_heads(self):
        model, _ = train.initialize(train.Schedule(), "cpu", heads=TerminalHeads(True, True))
        games = [match(0, 1, [1, -1], -9), match(1, 2, [-1, 1], 18),
                 match(2, 3, [-1, 1], 0)]
        (obs, ids, *targets), _ = optimization.tensors(games, model)
        policy = model.policy
        hidden = policy.trunk(obs)
        outputs = (*policy.legal_heads(hidden, ids), policy.outcome(hidden), policy.margin(hidden))
        losses = objective(*outputs, *targets)
        self.assertEqual(losses["margin"].item(), 0)
        gradients = torch.autograd.grad(losses["margin"], (hidden, *policy.margin.parameters()),
                                        retain_graph=True)
        for gradient in gradients:
            self.assertEqual(gradient.count_nonzero(), 0)
        losses["total"].backward()
        for layer in (policy.trunk[0], policy.policy, policy.value, policy.outcome):
            self.assertGreater(layer.weight.grad.count_nonzero(), 0)
        self.assertEqual(policy.margin.weight.grad.count_nonzero(), 0)

    def test_bad_mask_cannot_broadcast_over_examples(self):
        with self.assertRaises(ValueError):
            self.loss(torch.zeros(8, MARGIN_BINS), torch.ones(8, 1, dtype=torch.bool))

    def test_valid_counts_and_conditional_ce_include_draws_and_partial_minibatches(self):
        civil = match(1, 4, [-1, 1], -1)
        draw = match(2, 5, [0, 0], 0)
        early = match(3, 1, [1, -1], 0, seats=(0, 1))
        for games, valid in (([civil], 3), ([draw], 3), ([early], 0), ([civil, early, draw], 6)):
            model, adam = train.initialize(train.Schedule(), "cpu", heads=TerminalHeads(True, True))
            with torch.no_grad():
                for layer in (model.policy.policy, model.policy.value, model.policy.margin):
                    layer.weight.zero_()
                    layer.bias.zero_()
            adam.param_groups[0]["lr"] = 0.0
            result = optimization.optimize(model, adam, games, 115, epochs=2, minibatch=3)
            n = sum(len(game.episode.decisions) for game in games)
            self.assertEqual(result["margin_valid_rows"], valid)
            self.assertEqual(result["margin_valid_fraction"], valid / n)
            self.assertAlmostEqual(result["margin"], math.log(45) * valid / n, places=5)
            if valid:
                self.assertAlmostEqual(result["margin_valid_ce"], math.log(45), places=5)
            else:
                self.assertIsNone(result["margin_valid_ce"])
            self.assertEqual(adam.state[model.policy.margin.weight]["step"], 2 * math.ceil(n / 3))

    def test_verified_dry_loss_uses_same_labels_as_optimization(self):
        torch.set_num_threads(1)
        torch.manual_seed(42)
        model = ActorCritic(TerminalHeads(True, True))
        with torch.no_grad():
            model.outcome.weight.zero_()
            model.outcome.bias.copy_(torch.arange(9))
            model.margin.weight.zero_()
            model.margin.bias.zero_()
        episodes = selfplay.play(range(110, 114), model)
        result = selfplay.dry_loss(model, episodes, batch_size=87)
        labels = [2 * (ep.reason - 1) + int(ep.returns[d.seat] < 0)
                  for ep in episodes for d in ep.decisions]
        valid = sum(len(ep.decisions) for ep in episodes if ep.reason >= 4)
        expected = -model.outcome.bias.log_softmax(0)[labels].mean()
        self.assertAlmostEqual(result["outcome"], expected.item(), places=5)
        self.assertAlmostEqual(result["margin"], math.log(45) * valid / len(labels), places=5)
        self.assertEqual(result["margin_valid_rows"], valid)
        self.assertLess(result["ratio_error"], 5e-4)

    def loss(self, logits, valid=None):
        n = len(logits)
        outputs = (torch.zeros(n, 2), torch.zeros(n), torch.zeros(n, 5), logits)
        actions = torch.zeros(n, dtype=torch.long)
        old_logp = torch.full((n,), -math.log(2))
        return objective(*outputs, actions, old_logp, torch.zeros(n), torch.arange(n).float(),
                         torch.tensor([1, 3, 2, 4, 3, 3, 3, 0]),
                         torch.tensor([18, -23, 1, 0, 22, 23, -22, -8]),
                         margin_valid=valid)

    def test_kept_rows_preserve_original_gradient_and_denominator(self):
        logits = torch.zeros(8, MARGIN_BINS, requires_grad=True)
        valid = torch.tensor([False, True, False, True, True, True, True, False])
        original = self.loss(logits)
        masked = self.loss(logits, valid)
        self.assertAlmostEqual(masked["margin"].item(), math.log(45) * 5 / 8, places=6)
        for key in ("value", "policy", "entropy", "outcome"):
            self.assertTrue(torch.equal(original[key], masked[key]))
        before, = torch.autograd.grad(original["total"], logits)
        after, = torch.autograd.grad(masked["total"], logits)
        self.assertEqual(after[~valid].count_nonzero(), 0)
        torch.testing.assert_close(after[valid], before[valid], rtol=0, atol=0)
        self.assertEqual(after[valid].argmin(1).tolist(), [0, 22, 44, 44, 0])
