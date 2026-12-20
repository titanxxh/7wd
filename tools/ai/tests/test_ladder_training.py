import json
from copy import deepcopy
from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch
from xml.etree import ElementTree

import numpy as np
import pyspiel
import torch

from tools.ai.ladder.audit import audit
from tools.ai.ladder.diff_policy import choose
from tools.ai.ladder.evaluation import BOTS, ROOTS, bot_hash
from tools.ai.ladder.model import ACTIONS, INFORMATION, OBSERVATION, objective, ppo_loss
from tools.ai.ladder.opponents import TunedGreedy, tuned_opponent
from tools.ai.ladder.optimization import optimize, summarize, tensors, verify_sample
from tools.ai.ladder.progress import (
    assess, paired_gates, plot, progress_rows, rolling_reference, save_actor,
)
from tools.ai.ladder.replay import lookup, replay
from tools.ai.ladder.rollouts import (
    FEATURE_BLOCK_ROWS, Features, Observer, Pool, play_matches, reorder_features,
)
from tools.ai.ladder.selfplay import Lane, verify
from tools.ai.ladder.train import Schedule, checkpoint, initialize, restore, save_games
from tools.ai.run_rule_diff import ROOT, SeededPolicy, run_case


class PerspectiveTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.actor, _ = initialize(Schedule(), "cpu")

    def test_every_prefix_uses_only_the_acting_view_and_keeps_values_bounded(self):
        game = pyspiel.load_game("seven_wonders_duel")
        viewer = Observer(game)
        raw = np.empty(OBSERVATION, np.float32)
        lane = Lane(game, 2026121700000)
        seats = set()
        observations = []
        while lane.advance():
            state = lane.state
            seat = state.current_player()
            seats.add(seat)
            viewer.write(state, seat, raw)
            np.testing.assert_array_equal(raw, state.information_state_tensor(seat)[:OBSERVATION])
            observations.append(raw.copy())
            state.apply_action(lane.policy[seat].choice(state.legal_actions()))
        self.assertEqual(seats, {0, 1})
        prefix = torch.from_numpy(np.stack(observations))
        converted = self.actor.inputs(prefix)
        self.assertEqual(converted.shape, prefix.shape)
        self.assertLess(converted.abs().max().item(), 12)
        self.assertGreater(prefix.abs().max().item(), 3000)
        extended = torch.full((len(prefix), INFORMATION), float("nan"))
        extended[:, :OBSERVATION] = prefix
        self.assertTrue(torch.equal(converted, self.actor.inputs(extended)))

    def test_relative_resources_conflict_and_hidden_materials(self):
        x = torch.zeros(2, OBSERVATION)
        x[:, 2] = torch.tensor([1, 2])
        x[:, 9] = torch.tensor([3, -3])
        x[0, 14:16] = torch.tensor([8, 12])
        x[1, 14:16] = torch.tensor([12, 8])
        x[0, 22], x[1, 28] = 2, 2
        x[0, 28], x[1, 22] = 1, 1
        cards = x[:, 138:].reshape(2, 183, 6)
        cards[0, 0] = torch.tensor([1, 15, 7, 4, 2, 3])
        cards[1, 0] = torch.tensor([1, 15, 7, 4, 3, 3])
        cards[:, 1] = torch.tensor([1, 0, 5, 3402, 1, 0])
        obs = self.actor.inputs(x)
        self.assertTrue(torch.equal(obs[0, 9:], obs[1, 9:]))
        placed = obs[:, 138:].reshape(2, 183, 6)
        self.assertEqual(placed[0, 14, 4], 1)
        self.assertGreater(placed[0, 14, 0], 0)
        self.assertEqual(placed[0, :, 0].count_nonzero().item(), 1)
        self.assertGreater(placed[0, 0, 3], 0)
        # A permutation of visible rows cannot change a known card's slot.
        x2 = x.clone()
        x2[:, 138:].reshape(2, 183, 6)[:, :2] = cards[:, [1, 0]]
        self.assertTrue(torch.equal(obs, self.actor.inputs(x2)))

    def test_export_matches_live_network_without_moving_the_training_model(self):
        device = "cuda" if torch.cuda.is_available() else "cpu"
        model, _ = initialize(Schedule(), device)
        game = play_matches(model, [100])[0].episode
        steps = game.decisions[:16]
        full = torch.zeros(16, INFORMATION)
        full[:, :OBSERVATION] = torch.tensor(np.stack([s.observation for s in steps]))
        mask = torch.zeros(16, ACTIONS, dtype=torch.bool)
        for row, step in enumerate(steps):
            mask[row, step.legal] = True
        with TemporaryDirectory() as folder, torch.no_grad():
            path = Path(folder) / "export.ts"
            save_actor(model, path)
            self.assertEqual(next(model.parameters()).device.type, device)
            self.assertEqual(model.inputs.scale.device.type, device)
            live = model(full.to(device), mask.to(device))
            exported = torch.jit.load(str(path))(full, mask)
            for left, right in zip(live, exported):
                torch.testing.assert_close(left.cpu(), right, rtol=1e-4, atol=1e-5)
            self.assertEqual(exported[0].softmax(1)[~mask].count_nonzero(), 0)


class TrainingTest(unittest.TestCase):
    def test_variable_rollout_lengths_reuse_capacity_without_extra_decisions(self):
        device = "cuda" if torch.cuda.is_available() else "cpu"
        sizes = [FEATURE_BLOCK_ROWS + n for n in (1, 37, FEATURE_BLOCK_ROWS)]
        capacities = []
        for size in sizes:
            x = torch.arange(size * 3, device=device, dtype=torch.float32).reshape(size, 3)
            order = torch.arange(size - 1, -1, -1, device=device)
            packed = reorder_features(x.split(384), order)
            self.assertTrue(packed.is_contiguous())
            self.assertTrue(torch.equal(packed, x.flip(0)))
            capacities.append(packed.untyped_storage().nbytes())
        if device == "cuda":
            self.assertEqual(len(set(capacities)), 1)

    def test_compact_actions_preserve_loss_and_gradients_and_reject_illegal_moves(self):
        model, _ = initialize(Schedule(), "cpu")
        matches = play_matches(model, [71, 72])
        (obs, ids, columns, *labels), _ = tensors(matches, model)
        self.assertTrue((ids < 0).any())
        mask = torch.zeros(len(obs), ACTIONS, dtype=torch.bool)
        steps = [s for match in matches for s in match.episode.decisions]
        for i, step in enumerate(steps):
            mask[i, step.legal] = True
        actions = torch.tensor([s.action for s in steps])
        self.assertTrue(torch.equal(ids.gather(1, columns[:, None])[:, 0], actions))
        dense = ppo_loss(model.policy, obs, mask, actions, *labels)
        dense["total"].backward()
        gradients = [p.grad.clone() for p in model.parameters()]
        model.zero_grad()
        hidden = model.policy.trunk(obs)
        logits, values = model.policy.legal_heads(hidden, ids)
        self.assertEqual(logits.softmax(1)[ids < 0].count_nonzero(), 0)
        compact = objective(logits, values, model.policy.outcome(hidden),
                            model.policy.margin(hidden), columns, *labels)
        compact["total"].backward()
        for k in dense:
            torch.testing.assert_close(dense[k], compact[k], atol=1e-6, rtol=1e-5)
        for grad, p in zip(gradients, model.parameters()):
            torch.testing.assert_close(grad, p.grad, atol=1e-6, rtol=1e-5)
        steps[0].action = -1
        with self.assertRaises(ValueError):
            tensors(matches, model)

    def test_cache_reorders_self_history_and_uncached_rule_games(self):
        device = "cuda" if torch.cuda.is_available() else "cpu"
        model, opt = initialize(Schedule(), device)
        cache = Features()
        selfplay = play_matches(model, [91, 92, 93], cache=cache)
        history = play_matches(model, [94, 95], "history", model, 0, cache)
        rules = play_matches(model, [96, 97], "greedy")
        matches = rules + history + selfplay[::-1]
        raw, _ = tensors(matches, model)
        cached, _ = tensors(matches, model, cache)
        for x, y in zip(raw, cached):
            torch.testing.assert_close(x, y, rtol=0, atol=0)
        self.assertLess(optimize(model, opt, matches, 1, epochs=1, cache=cache)["behavior_error"], 5e-4)
        with self.assertRaisesRegex(ValueError, "unused"):
            tensors(matches[:-1], model, cache)

    def test_schedule_preserves_seat_pairs_and_review_boundary(self):
        schedule = Schedule()
        pilot = schedule.pilot()
        self.assertLessEqual(pilot.first_game + pilot.horizon, schedule.first_game)
        self.assertEqual(pilot.horizon, 2 * schedule.games_per_update)
        self.assertEqual(schedule.rate(0), 3e-4)
        done = 0
        while done < schedule.horizon:
            n, one = schedule.next_batch(done)
            self.assertEqual(n % 8, 0)
            self.assertEqual(one % 2, 0)
            self.assertLess(schedule.rate(done + n), schedule.rate(done))
            done += n
        self.assertEqual(done, 2_000_000)
        self.assertEqual(n, 640)

    def test_parallel_pool_scores_only_learner_and_freezes_past_opponents(self):
        schedule = Schedule()
        model, _ = initialize(schedule, "cpu")
        frozen, _ = initialize(replace(schedule, seed=1), "cpu")
        snapshots = {0: deepcopy(frozen.state_dict())}
        with Pool(model, 2) as pool:
            first, _ = pool.collect(model, 400, 24, 2, snapshots, batch=6)
            second, _ = pool.collect(model, 400, 24, 2, snapshots, batch=6)
            following, _ = pool.collect(model, 424, 24, 2, snapshots, batch=6)
            self.assertEqual(
                [m.episode.transcript() for m in first],
                [m.episode.transcript() for m in second],
            )
            self.assertEqual(verify_sample(first, all_games=True), 24)
            stats = summarize(first)
            self.assertEqual([stats[k]["games"] for k in ("self", "history", "greedy", "one_step")],
                             [12, 6, 4, 2])
            self.assertEqual(verify_sample(first), 7)
            for name in ("history", "greedy", "one_step"):
                games = [m for m in first if m.opponent == name]
                self.assertEqual([m.learner for m in games], [0, 1] * (len(games) // 2))
                for match in games:
                    self.assertEqual({s.seat for s in match.episode.decisions}, {match.learner})
            for k, value in snapshots[0].items():
                self.assertTrue(torch.equal(value, frozen.state_dict()[k]))
            with self.assertRaises(ValueError):
                pool.collect(model, 401, 24, 2, snapshots)
            with self.assertRaises(ValueError):
                pool.collect(model, 400, 24, 3, snapshots)
        mixed = next(m for m in first if m.learner == 1)
        with self.assertRaises(ValueError):
            verify(mixed.episode, 0)
        with self.assertRaises(ValueError):
            tensors([replace(mixed, learner=0)], model)
        with TemporaryDirectory() as folder:
            root = Path(folder)
            path = root / "episodes/00001.jsonl"
            path.parent.mkdir()
            save_games(first, path)
            records = [json.loads(line) for line in path.read_text().splitlines()]
            self.assertEqual(len(records), len(first))
            for record, match in zip(records, first):
                self.assertEqual(record[:5], json.loads(match.episode.transcript()))
                self.assertEqual(record[5:], [match.learner, match.opponent, match.snapshot])
            config = Schedule(first_game=400, games_per_update=24, one_step_games=2)
            decisions = sum(len(m.episode.decisions) for m in first)
            row = dict(update=1, first_seed=400, games=24, train_games=24, history=[0],
                       train_decisions=decisions, ppo={"decisions": decisions}, pool=stats)
            log = root / "updates.jsonl"
            log.write_text(json.dumps(row) + "\n")
            verified = audit(root, 1, 1, config)
            self.assertEqual(verified["counts"]["learner"], decisions)
            self.assertEqual(verified["counts"]["actions"] + verified["counts"]["chance"],
                             sum(len(r[1]) for r in records))
            self.assertEqual(sum(sum(w.values()) for w in verified["by_result"]["greedy"].values()), 4)
            save_games(following, root / "episodes/00002.jsonl")
            added = sum(len(m.episode.decisions) for m in following)
            next_row = dict(update=2, first_seed=424, games=24, train_games=48, history=[0],
                            train_decisions=decisions + added, ppo={"decisions": added},
                            pool=summarize(following))
            log.write_text(json.dumps(row) + "\n" + json.dumps(next_row) + "\n")
            self.assertEqual(audit(root, 1, 2, config, jobs=2), audit(root, 1, 2, config))
            next_row["first_seed"] += 1
            log.write_text(json.dumps(row) + "\n" + json.dumps(next_row) + "\n")
            with self.assertRaisesRegex(ValueError, "incorrect seed"):
                audit(root, 1, 2, config, jobs=2)
            with self.assertRaisesRegex(ValueError, "worker"):
                audit(root, 1, 1, config, jobs=0)
            stats["history"]["games"] += 1
            log.write_text(json.dumps(row) + "\n")
            with self.assertRaisesRegex(ValueError, "incorrect history result"):
                audit(root, 1, 1, config)

    def test_tuned_pool_keeps_the_two_fixed_bots_and_replays_both_seats(self):
        weights = tuned_opponent("s1")
        config = Schedule(first_game=600, games_per_update=24, one_step_games=2, tuned=weights)
        model, optimizer = initialize(config, "cpu")
        with Pool(model, 2) as pool:
            matches, _ = pool.collect(model, 600, 24, 2, {0: model.state_dict()}, tuned=weights)
        stats = summarize(matches)
        self.assertEqual([stats[k]["games"] for k in ("one_step", "greedy", "tuned_greedy")],
                         [2, 2, 2])
        self.assertEqual([m.learner for m in matches if m.opponent == "tuned_greedy"], [0, 1])
        self.assertEqual(verify_sample(matches, all_games=True), 24)
        cases = sum(len(m.episode.decisions) for m in matches)
        with TemporaryDirectory() as folder:
            root = Path(folder)
            (root / "episodes").mkdir()
            save_games(matches, root / "episodes" / "00001.jsonl")
            row = dict(update=1, train_games=24, first_seed=600, games=24, history=[0],
                       train_decisions=cases, ppo={"decisions": cases}, pool=stats,
                       tuned_bot_hash=weights.policy_hash)
            (root / "updates.jsonl").write_text(json.dumps(row) + "\n")
            self.assertEqual(audit(root, 1, 1, config)["counts"]["learner"], cases)
            checkpoint(root, config, model, optimizer, row)
            changed = replace(config, tuned=TunedGreedy())
            with self.assertRaisesRegex(ValueError, "tuned policy"):
                audit(root, 1, 1, changed)
            with self.assertRaisesRegex(ValueError, "schedule"):
                restore(root, changed, model, optimizer)

    def test_on_policy_training_changes_weights_and_rejects_stale_samples(self):
        model, optimizer = initialize(Schedule(), "cpu")
        state = deepcopy(model.state_dict())
        matches = play_matches(model, [101, 102, 103, 104])
        rows, values = tensors(matches, model)
        self.assertTrue(np.isfinite(list(values.values())).all())
        expected = [m.episode.difference * (1 - 2*s.seat)
                    for m in matches for s in m.episode.decisions]
        self.assertEqual(rows[-1].tolist(), expected)
        stats = optimize(model, optimizer, matches, 10, epochs=2, minibatch=128)
        self.assertTrue(np.isfinite(list(stats.values())).all())
        self.assertEqual(stats["decisions"], len(expected))
        self.assertGreater(stats["gradient_norm"], 0)
        for head in ("policy", "value", "margin", "outcome"):
            key = f"policy.{head}.weight"
            self.assertFalse(torch.equal(model.state_dict()[key], state[key]))
        with self.assertRaisesRegex(ValueError, "behavior policy"):
            optimize(model, optimizer, matches, 11, epochs=1)

    def test_replay_checks_seeded_chance_and_labels_without_a_checkpoint(self):
        model, _ = initialize(Schedule(), "cpu")
        matches = play_matches(model, [202, 203])
        with TemporaryDirectory() as folder:
            root = Path(folder)
            (root / "episodes").mkdir()
            save_games(matches, root / "episodes/00002.jsonl")
            (root / "updates.jsonl").write_text(json.dumps(
                dict(first_seed=202, games=2, update=2)
            ) + "\n")
            with self.assertRaisesRegex(ValueError, "seed not in"):
                lookup(root, 204)
            record = lookup(root, 203)
            self.assertEqual(sum(replay(record)["decisions"]), len(matches[1].episode.decisions))
            record[4] += 1
            with self.assertRaisesRegex(ValueError, "terminal"):
                replay(record)
            record[1][0] = (record[1][0] + 1) % 16
            with self.assertRaisesRegex(ValueError, "chance"):
                replay(record)

    def test_resume_checks_rule_opponents_before_recovering_an_unlogged_update(self):
        schedule = Schedule()
        model, optimizer = initialize(schedule, "cpu")
        with TemporaryDirectory() as folder:
            root = Path(folder)
            restore(root, schedule, model, optimizer)
            checkpoint(root, schedule, model, optimizer, {"update": 1, "train_games": 2560})
            path = root / "latest.pt"
            state = torch.load(path, weights_only=True)
            previous = {"Greedy": "a35b785804e78525", "OneStep": "770259415840d80e"}
            with patch("tools.ai.ladder.train._ladder.reply_opponent_hashes",
                       return_value=tuple(previous.values())):
                with self.assertRaisesRegex(ValueError, "rebuild pyspiel"):
                    restore(root, schedule, model, optimizer)
            for old in (None, previous):
                if old is None:
                    state.pop("rule_bot_hashes", None)
                else:
                    state["rule_bot_hashes"] = old
                torch.save(state, path)
                with self.assertRaisesRegex(ValueError, "rule opponents"):
                    restore(root, schedule, model, optimizer)
                self.assertFalse((root / "updates.jsonl").exists())

    def test_resume_recovers_log_and_reproduces_the_next_update_exactly(self):
        config = Schedule(snapshot_every=1)
        model, optimizer = initialize(config, "cpu")
        with TemporaryDirectory() as folder:
            root = Path(folder)
            row, history = restore(root, config, model, optimizer)
            matches = play_matches(model, [301, 302])
            optimize(model, optimizer, matches, 1, epochs=1)
            row["update"], row["train_games"] = 1, 2
            checkpoint(root, config, model, optimizer, row)
            clone, second = initialize(config, "cpu")
            with self.assertRaisesRegex(ValueError, "schedule"):
                restore(root, replace(config, seed=100), clone, second)
            with patch("builtins.print"):
                recovered, saved = restore(root, config, clone, second)
            self.assertEqual(recovered, row)
            self.assertEqual(list(saved), [0, 1])
            for k, v in history[0].items():
                self.assertTrue(torch.equal(v, saved[0][k]))
            self.assertEqual(len((root / "updates.jsonl").read_text().splitlines()), 1)
            for active, opt in ((model, optimizer), (clone, second)):
                batch = play_matches(active, [303, 304])
                optimize(active, opt, batch, 2, epochs=1)
            for v, w in zip(model.parameters(), clone.parameters()):
                self.assertTrue(torch.equal(v, w))


class PolicyDiffTest(unittest.TestCase):
    def test_only_the_acting_information_and_legal_mask_go_to_the_checkpoint(self):
        lane = Lane(pyspiel.load_game("seven_wonders_duel"), 714)
        self.assertTrue(lane.advance())
        state = lane.state
        seat = state.current_player()
        ids = state.legal_actions()
        self.assertGreater(len(ids), 1)

        def fixed(information, legal):
            self.assertEqual(information.shape, (1, INFORMATION))
            self.assertEqual(information[0].tolist(), state.information_state_tensor(seat))
            self.assertEqual(legal[0].nonzero().flatten().tolist(), ids)
            logits = torch.full((1, ACTIONS), -1e9)
            logits[0, ids[-1]] = 0
            return logits, torch.zeros(1)

        stream = SeededPolicy(23, 0).stream(seat)
        self.assertEqual(choose(fixed, state, stream), state.action_to_string(seat, ids[-1]))
        unmasked = lambda info, legal: (torch.zeros_like(legal, dtype=torch.float32), torch.zeros(1))
        with self.assertRaisesRegex(ValueError, "illegal action"):
            choose(unmasked, state, stream)

    def test_recording_failure_keeps_checkpoint_and_stream_for_reproduction(self):
        model, _ = initialize(Schedule(), "cpu")
        with TemporaryDirectory() as folder:
            root = Path(folder)
            checkpoint_file = root / "actor.ts"
            save_actor(model, checkpoint_file)
            with patch("tools.ai.run_rule_diff.CppAdapter.legal_actions", return_value=set()):
                with self.assertRaisesRegex(RuntimeError, "rule difference"):
                    run_case(ROOT, 10001, 1, root, checkpoint=checkpoint_file)
            failure = json.loads((root / "seed-10001-seat-1-step-0.json").read_text())
            self.assertEqual(failure["component"], "legal_actions")
            self.assertEqual(failure["canonical_action_history"], [])
            self.assertIn(f"--seed 10001 --seat 1 --checkpoint {checkpoint_file}", failure["replay_command"])


class ProgressTest(unittest.TestCase):
    def test_saturated_bot_stays_in_the_gate_and_adds_the_last_actor_once(self):
        model, _ = initialize(Schedule(), "cpu")
        calls = []

        def fake(runner, candidate, opponent, jobs):
            calls.append(str(opponent))
            high = opponent == "Random" and candidate.stem == "actor-00064"
            return dict(candidate=str(candidate), opponent=str(opponent), score=0.98 if high else 0.85,
                        opponent_bot_hash=bot_hash(opponent), ci95=[0.83, 0.99],
                        roots=ROOTS, seat_scores=[0.85, 0.85])

        with TemporaryDirectory() as folder, patch("builtins.print"), patch(
            "tools.ai.ladder.progress.evaluate", side_effect=fake
        ):
            root = Path(folder)
            board = root / "board.jsonl"
            for i in (0, 64, 64, 128):
                gates = assess(model, root, board, "runner", 2, i, i * 2560)
                self.assertEqual(gates["random"], i == 64)
            rows = progress_rows(board, root.name)
            self.assertIsNone(rolling_reference(rows, 0))
            self.assertEqual(calls, [
                *BOTS, *BOTS, str(root / "actor-00000.ts"), *BOTS, str(root / "actor-00064.ts"),
            ])
            self.assertEqual([r["update"] for r in rows if r.get("rolling")], [64, 128])
            self.assertIn("Previous", (root / "scores.svg").read_text())
            ElementTree.parse(root / "scores.svg")

    def test_gate_requires_strict_paired_bound_both_seats_and_random(self):
        rows = [dict(opponent=name, roots=ROOTS, run="test", update=32, train_games=100,
                     candidate="candidate.ts", score=0.95 if name == "Random" else 0.54,
                     ci95=[0.51, 0.57], seat_scores=[0.50, 0.58]) for name in BOTS]
        self.assertTrue(all(paired_gates(rows).values()))
        for i, change in [(0, {"score": 0.9499}), (1, {"ci95": [0.5, 0.58]}),
                          (1, {"seat_scores": [0.49, 0.59]})]:
            altered = deepcopy(rows)
            altered[i].update(change)
            self.assertFalse(all(paired_gates(altered).values()))
        with self.assertRaises(ValueError):
            paired_gates(rows[:2])
        with self.assertRaises(ValueError):
            paired_gates(rows + rows[:1])
        with TemporaryDirectory() as folder:
            path = Path(folder) / "scores.svg"
            plot(rows, path)
            ElementTree.parse(path)

    def test_resume_only_completes_unfinished_opponents(self):
        model, _ = initialize(Schedule(), "cpu")
        calls = []

        def fake(runner, candidate, opponent, jobs):
            calls.append(opponent)
            if len(calls) == 2:
                raise RuntimeError("simulated interruption")
            return dict(candidate=str(candidate), opponent=opponent, score=0.4,
                        opponent_bot_hash=bot_hash(opponent), ci95=[0.35, 0.45],
                        roots=ROOTS, seat_scores=[0.4, 0.4])

        with TemporaryDirectory() as folder, patch("builtins.print"), patch(
            "tools.ai.ladder.progress.evaluate", side_effect=fake
        ):
            root = Path(folder)
            board = root / "scoreboard.jsonl"
            args = model, root, board, "runner", 2, 8, 64
            with self.assertRaisesRegex(RuntimeError, "interruption"):
                assess(*args)
            assess(*args)
            assess(*args)
            self.assertEqual(calls, ["Random", "Greedy", "Greedy", "OneStep"])
            rows = progress_rows(board, root.name)
            self.assertEqual(len(rows), 3)
            rows[1]["opponent_bot_hash"] = "a35b785804e78525"
            # An interrupted or older run must fail before writing even the
            # first missing matchup or exporting a later checkpoint.
            board.write_text(json.dumps(rows[1]) + "\n")
            with self.assertRaisesRegex(ValueError, "Greedy opponent changed"):
                assess(*args)
            with self.assertRaisesRegex(ValueError, "Greedy opponent changed"):
                assess(model, root, board, "runner", 2, 128, 128 * 2560)
            self.assertFalse((root / "actor-00128.ts").exists())
            self.assertEqual(progress_rows(board, root.name), [rows[1]])
            self.assertEqual(calls, ["Random", "Greedy", "Greedy", "OneStep"])
            rows[1]["opponent_bot_hash"] = bot_hash("Greedy")
            board.write_text("\n".join(map(json.dumps, rows)))
            with torch.no_grad():
                next(model.parameters()).add_(1)
            with self.assertRaisesRegex(ValueError, "changed"):
                assess(*args)


if __name__ == "__main__":
    unittest.main()
