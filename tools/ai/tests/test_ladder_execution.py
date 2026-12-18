"""Exact replay checks for the S2 execution paths."""

import os
import random
import unittest
from copy import deepcopy
from dataclasses import replace
from unittest.mock import patch

import numpy as np
import pyspiel
import torch

from tools.ai.ladder import rollouts
from tools.ai.ladder.opponents import tuned_opponent
from tools.ai.ladder.model import ACTIONS, INFORMATION, OBSERVATION, compact_cpu_policy
from tools.ai.ladder.optimization import TrainingFeatures, _full_heads, optimize, tensors
from tools.ai.ladder.replay import replay
from tools.ai.ladder.rollouts import (
    Features, NeuralSampler, Observer, _ladder, batches, padded_actions, play_matches,
)
from tools.ai.ladder.selfplay import Decision, Lane, verify
from tools.ai.ladder.train import Schedule, initialize


@torch.inference_mode()
def reference_games(model, seeds, history=None):
    """Use separate Python draws and the full CPU policy for each original batch."""
    game = pyspiel.load_game("seven_wonders_duel")
    observer = Observer(game)
    lanes = [Lane(game, seed) for seed in seeds]
    active = lanes
    while active := [lane for lane in active if lane.advance()]:
        groups = {True: [], False: []}
        for lane in active:
            learner = history is None or lane.seed % 2 == lane.state.current_player()
            groups[learner].append(lane)
        for learner, network in ((True, model), (False, history)):
            group = groups[learner]
            if not group:
                continue
            obs = np.empty((len(group), OBSERVATION), dtype=np.float32)
            legal = []
            for row, lane in enumerate(group):
                observer.write(lane.state, lane.state.current_player(), obs[row])
                legal.append(lane.state.legal_actions())
            ids = torch.from_numpy(padded_actions(legal))
            hidden = network.policy.trunk(network.inputs(torch.from_numpy(obs)))
            logits, values = network.policy.legal_heads(hidden, ids)
            logp = logits.log_softmax(1).numpy()
            probabilities = np.exp(logp)
            for row, lane in enumerate(group):
                seat = lane.state.current_player()
                actions = legal[row]
                weights = probabilities[row, :len(actions)].tolist()
                column = lane.policy[seat].choices(range(len(actions)), weights=weights)[0]
                action = actions[column]
                if learner:
                    lane.decisions.append(Decision(seat, obs[row], actions, action,
                                                   float(logp[row, column]), values[row].item()))
                lane.state.apply_action(action)
    return [lane.episode() for lane in lanes]


class LadderExecutionTest(unittest.TestCase):
    def assert_same_episodes(self, actual, expected):
        for game, reference in zip(actual, expected, strict=True):
            self.assertEqual(game.transcript(), reference.transcript())
            for step, prior in zip(game.decisions, reference.decisions, strict=True):
                self.assertEqual(step.observation.tobytes(), prior.observation.tobytes())
                self.assertEqual((step.seat, step.legal, step.action),
                                 (prior.seat, prior.legal, prior.action))
                self.assertEqual(step.logp.hex(), prior.logp.hex())
                self.assertEqual(step.value.hex(), prior.value.hex())

    def test_native_draws_and_compact_heads_match_python_dense_batches(self):
        model, _ = initialize(Schedule(), "cpu")
        other, _ = initialize(replace(Schedule(), seed=42), "cpu")
        for history in (None, other):
            seeds = range(112, 120)
            reference = reference_games(model, seeds, history)
            args = ("history", history, 16) if history else ()
            matches = play_matches(model, seeds, *args)
            self.assert_same_episodes([m.episode for m in matches], reference)

    def test_cpu_dispatch_preserves_each_original_batch_and_rng(self):
        model, _ = initialize(Schedule(), "cpu")
        if not compact_cpu_policy():
            return
        work = [("one_step", range(42, 43)), ("greedy", range(50, 58)),
                ("greedy", range(58, 66)), (tuned_opponent("s1"), range(67, 70))]
        with patch.dict(os.environ, DUEL_BOT_SERIAL="1"), patch.object(
                rollouts, "_actor", model, create=True):
            reference = [m for name, seeds in work for m in play_matches(model, seeds, name)]
            for threads in (2, 3):
                result = rollouts._rule_games(work, threads)
                self.assertTrue(result[1].is_shared())
                actual = sorted(rollouts._receive_rules(result), key=lambda m: m.episode.seed)
                self.assertEqual([(m.learner, m.opponent) for m in reference],
                                 [(m.learner, m.opponent) for m in actual])
                self.assert_same_episodes([m.episode for m in actual],
                                          [m.episode for m in reference])

    def test_native_strategist_opponent_matches_its_python_bot(self):
        model, _ = initialize(Schedule(), "cpu")
        matches = play_matches(model, range(244, 246), "strategist")
        game = pyspiel.load_game("seven_wonders_duel")
        bots = [pyspiel.load_bot("duel_strategist", game, seat) for seat in (0, 1)]
        self.assertEqual([m.learner for m in matches], [0, 1])
        for match in matches:
            episode = match.episode
            self.assertEqual(match.opponent, "strategist")
            verify(episode, match.learner)
            state = game.new_initial_state()
            for action in episode.history:
                if not state.is_chance_node() and state.current_player() != match.learner:
                    self.assertEqual(bots[state.current_player()].step(state), action)
                state.apply_action(action)
            record = [episode.seed, episode.history, episode.returns, episode.reason,
                      episode.difference, match.learner, "strategist", None]
            self.assertEqual(replay(record), replay(record, native=True))
            with self.assertRaisesRegex(ValueError, "roles"):
                replay([*record[:5], 1 - match.learner, *record[6:]])

    def test_audit_replays_every_chance_and_rejects_truncated_or_illegal_moves(self):
        model, _ = initialize(Schedule(), "cpu")
        episode = play_matches(model, [1320])[0].episode
        record = [episode.seed, episode.history, episode.returns, episode.reason,
                  episode.difference, None, "self", None]
        self.assertEqual(replay(record), replay(record, native=True))
        game = pyspiel.load_game("seven_wonders_duel")
        alternative = next(a for a in game.new_initial_state().legal_actions()
                           if a != episode.history[0])
        for message, history in (("wrong chance", [alternative, *episode.history[1:]]),
                                 ("illegal action", [*episode.history, 0]),
                                 ("illegal action", [-1]),
                                 ("premature", episode.history[:-1])):
            for native in (False, True):
                with self.assertRaisesRegex(ValueError, message):
                    replay([record[0], history, *record[2:]], native=native)

    def test_buffered_verifier_rejects_changed_observations_for_each_seat(self):
        model, _ = initialize(Schedule(), "cpu")
        episode = play_matches(model, [1320])[0].episode
        verify(episode)
        for seat in (0, 1):
            index = next(i for i, step in enumerate(episode.decisions) if step.seat == seat)
            for column in (0, OBSERVATION - 1):
                steps = episode.decisions.copy()
                wrong = steps[index].observation.copy()
                wrong[column] += 1
                steps[index] = replace(steps[index], observation=wrong)
                with self.assertRaisesRegex(ValueError, f"invalid decision {index}"):
                    verify(replace(episode, decisions=steps))

    def test_batch_rejects_stale_and_wrong_shape_predictions(self):
        game = pyspiel.load_game("seven_wonders_duel")
        lane = Lane(game, 182)
        batch = _ladder.Batch([lane], True, None)
        self.assertTrue(batch.advance())
        _, _, actions, _ = batch.observe(True)
        original = lane.state.history()
        with self.assertRaises(RuntimeError):
            batch.observe(True)
        with self.assertRaises(RuntimeError):
            batch.advance()
        weights = np.ones(actions.shape, np.float32)
        values = np.zeros(1, np.float32)
        with self.assertRaises(ValueError):
            batch.apply(weights[:, :0], weights, values, Decision)
        with self.assertRaises(ValueError):
            batch.apply(weights * 0, weights, values, Decision)
        with self.assertRaises(ValueError):
            batch.apply(-weights, weights, values, Decision)
        self.assertEqual(lane.state.history(), original)
        self.assertFalse(lane.decisions)
        batch.apply(weights, weights * 0, values, Decision)
        self.assertEqual(len(lane.decisions), 1)
        with self.assertRaises(RuntimeError):
            batch.apply(weights, weights, values, Decision)

    def test_packed_actions_preserve_padding_and_selected_columns(self):
        decisions = [
            Decision(0, None, [1, 18, 3010, 4511], 3010, -1.0, 0.0),
            Decision(1, None, [0], 0, 0.0, 1.0),
            Decision(0, None, [4, 71], 71, -0.5, -0.5),
        ]
        ids, columns, total = _ladder.pack_actions(decisions)
        self.assertEqual(ids.dtype, np.int64)
        self.assertEqual(columns.dtype, np.int64)
        self.assertEqual(ids.tobytes(), padded_actions([s.legal for s in decisions]).tobytes())
        self.assertEqual(columns.tolist(), [2, 0, 1])
        self.assertEqual(total, 7)
        with self.assertRaises(ValueError):
            _ladder.pack_actions([replace(decisions[0], action=45)])
        with self.assertRaises(ValueError):
            _ladder.pack_actions([replace(decisions[0], legal=[])])

    def test_overlapping_pack_keeps_seed_order_and_global_legal_width(self):
        model, _ = initialize(Schedule(), "cpu")
        for narrow_rules in (True, False):
            cache = TrainingFeatures()
            rules = play_matches(model, range(242, 244), "greedy")
            neural = play_matches(model, range(244, 248), cache=cache)
            # Force different local widths in each direction. A single
            # legal action still has to occupy the right padded column.
            for match in rules if narrow_rules else neural:
                for step in match.episode.decisions:
                    step.legal = [step.action]
            matches = rules + neural
            expected, stats = tensors(matches, model, cache)
            cache.prepare(neural[::-1], model)
            with self.assertRaisesRegex(ValueError, "neural suffix"):
                tensors(rules + neural[::-1], model, cache)
            actual, metrics = tensors(matches, model, cache)
            self.assertEqual(stats, metrics)
            for a, b in zip(expected, actual, strict=True):
                self.assertEqual(a.dtype, b.dtype)
                self.assertEqual(a.shape, b.shape)
                self.assertTrue(torch.equal(a.view(torch.uint8), b.view(torch.uint8)))

    def test_legal_projection_including_one_column_matches_the_full_head(self):
        model, _ = initialize(Schedule(), "cpu")
        scripted = torch.jit.script(model)
        with torch.inference_mode():
            for rows in (1, 2, 5, 8):
                hidden = torch.randn(rows, 512)
                for width in (1, 3, 4, 13, 63):
                    ids = torch.randperm(ACTIONS)[:width].expand(rows, -1).contiguous()
                    original = model.policy.legal_heads(hidden, ids)
                    projected = model.policy.legal_heads(hidden, ids, compact_cpu_policy())
                    for a, b in zip(original, projected, strict=True):
                        self.assertEqual(a.numpy().tobytes(), b.numpy().tobytes())
            info = torch.zeros(1, INFORMATION)
            info[0, :OBSERVATION] = torch.from_numpy(
                play_matches(model, [141])[0].episode.decisions[0].observation
            )
            for width in (1, 5, 128):
                mask = torch.zeros(1, ACTIONS, dtype=torch.bool)
                mask[0, torch.randperm(ACTIONS)[:width]] = True
                forecast = scripted.ladder_cpu_logits(info, mask)
                for a, b in zip(scripted(info, mask), forecast, strict=True):
                    if compact_cpu_policy():
                        self.assertEqual(a.numpy().tobytes(), b.numpy().tobytes())
                    else:
                        torch.testing.assert_close(a, b, rtol=1e-4, atol=1e-5)

    def test_only_ordered_full_cuda_batches_can_use_specialized_gradients(self):
        device = "cuda" if torch.cuda.is_available() else "cpu"
        model, _ = initialize(Schedule(), device)
        policy = model.policy
        ids = torch.tensor([[0, 147, 1504, 3010, ACTIONS - 1, -1]],
                           device=device).repeat(4096, 1)
        self.assertEqual(_full_heads(policy, ids, 2048), policy.legal_heads)
        single = _full_heads(policy, ids[:1], 4096)
        self.assertEqual(single, policy.legal_heads)
        if device == "cpu":
            self.assertEqual(_full_heads(policy, ids, 4096), policy.legal_heads)
            return

        for bad in ([0, 0], [2, 1], [-1, 2], [1, -2], [0, ACTIONS]):
            invalid = torch.tensor([bad], device=device).repeat(4096, 1)
            self.assertEqual(_full_heads(policy, invalid, 4096), policy.legal_heads)
        ids[::3, 1:] = -1
        before = torch.cuda.get_rng_state()
        project = _full_heads(policy, ids, 4096)
        self.assertTrue(torch.equal(before, torch.cuda.get_rng_state()))
        if compact_cpu_policy() and torch.cuda.get_device_name(0) == "NVIDIA GB10":
            self.assertNotEqual(project, policy.legal_heads)
        x = torch.randn(4096, 512, device=device, requires_grad=True)
        grad = torch.randn_like(ids, dtype=torch.float32)
        params = (x, policy.policy.weight, policy.policy.bias)

        def run(heads):
            logits, values = heads(x, ids)
            return logits, values, *torch.autograd.grad(logits, params, grad)

        for a, b in zip(run(project), run(policy.legal_heads), strict=True):
            self.assertTrue(torch.equal(a.contiguous().view(torch.uint8),
                                        b.contiguous().view(torch.uint8)))

    def test_full_updates_and_partial_minibatches_preserve_adam(self):
        if not torch.cuda.is_available():
            return
        model, optimizer = initialize(Schedule(), "cuda")
        if not compact_cpu_policy() or torch.cuda.get_device_name() != "NVIDIA GB10":
            return
        # Production captures rollout graphs before the first PPO graph.
        # Both use CUDA's shared generator bookkeeping.
        sampler = NeuralSampler(model)
        sampler.collect(model, 1500, 32, 8, {0: model.state_dict()}, Features())
        self.assertTrue(sampler.graphs.graphs)
        n = 6 * 4096 + 37
        inputs = torch.randn(n, OBSERVATION, device="cuda")
        ids = torch.tensor([[3, 7, 389, 1504, 3800, -1]], device="cuda").repeat(n, 1)
        ids[::4, 1:] = -1
        zeros = torch.zeros(n, dtype=torch.long, device="cuda")
        reference, adam = initialize(Schedule(), "cuda")
        # The next capture on the same stream must still see the new policy,
        # fresh minibatches and the current Adam moments.
        for seed in (114, 115):
            with torch.no_grad():
                hidden = reference.policy.trunk(inputs)
                logits, values = reference.policy.legal_heads(hidden, ids)
                old = logits.log_softmax(1)[:, 0]
            batch = (inputs, ids, zeros, old, values, torch.randn_like(values), zeros, zeros)
            with patch("tools.ai.ladder.optimization.tensors", return_value=(batch, {})):
                result = optimize(model, optimizer, [], seed, epochs=2)
                with patch("tools.ai.ladder.optimization._full_heads",
                           return_value=reference.policy.legal_heads):
                    expected = optimize(reference, adam, [], seed, epochs=2)
            self.assertEqual(result, expected)

        def same(a, b):
            self.assertEqual(a.dtype, b.dtype)
            self.assertEqual(a.shape, b.shape)
            self.assertTrue(torch.equal(a.contiguous().view(-1).view(torch.uint8),
                                        b.contiguous().view(-1).view(torch.uint8)))

        for left, right in zip(model.parameters(), reference.parameters(), strict=True):
            same(left, right)
            self.assertEqual(optimizer.state[left].keys(), adam.state[right].keys())
            for key, tensor in optimizer.state[left].items():
                same(tensor, adam.state[right][key])

    def test_interleaved_batches_restore_exact_rows_and_updated_parameters(self):
        device = "cuda" if torch.cuda.is_available() else "cpu"
        model, _ = initialize(Schedule(), device)
        other, _ = initialize(replace(Schedule(), seed=91), device)
        history = deepcopy(model)
        snapshots = {0: deepcopy(model.state_dict()), 16: deepcopy(other.state_dict())}
        sampler = NeuralSampler(model)
        for start in (1800, 1850):
            actual_cache, serial_cache = Features(), Features()
            actual = sampler.collect(model, start, 48, 8, snapshots, actual_cache)
            actual.sort(key=lambda m: m.episode.seed)
            reference = []
            for seeds in batches(start + 12, 24, 8):
                reference.extend(play_matches(model, seeds, cache=serial_cache))
            rng = random.Random(f"snapshot/{start}")
            for seeds in batches(start + 36, 12, 8):
                index = rng.choice(sorted(snapshots))
                history.load_state_dict(snapshots[index])
                reference.extend(play_matches(model, seeds, "history", history, index, serial_cache))
            self.assertEqual([m.snapshot for m in actual], [m.snapshot for m in reference])
            self.assert_same_episodes([m.episode for m in actual], [m.episode for m in reference])
            before, _ = tensors(reference, model, serial_cache)
            after, _ = tensors(actual, model, actual_cache)
            for a, b in zip(before, after, strict=True):
                self.assertTrue(torch.equal(a.view(torch.uint8), b.view(torch.uint8)))
            model.load_state_dict(other.state_dict())
