import hashlib
import json
import os
import subprocess
import tempfile
import unittest
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch

from tools.ai import bga_canonical as canonical
from tools.ai.ladder.__main__ import initialize
from tools.ai.ladder.calibration import development_games
from tools.ai.ladder.evaluation import FIRST_ROOT, ROOTS, evaluate, paired_interval, summarize
from tools.ai.ladder.model import ACTIONS, INFORMATION, MASKED_LOGIT, OBSERVATION, advantages
from tools.ai.ladder.selfplay import dry_loss, inputs, play, verify


class SelfPlayTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.model = initialize("cpu")
        cls.seeds = range(20261216, 20261220)
        cls.episodes = play(cls.seeds, cls.model)

    def test_full_input_and_prefix_match_and_mask_is_exact(self):
        steps = self.episodes[0].decisions[:8]
        obs, mask = inputs([s.observation for s in steps], [s.legal for s in steps], "cpu")
        self.assertEqual(mask.shape, (8, ACTIONS))
        for i, step in enumerate(steps):
            self.assertEqual(mask[i].nonzero().flatten().tolist(), step.legal)
        information = torch.full((8, INFORMATION), 123.0)
        information[:, :OBSERVATION] = obs
        exported = torch.jit.script(self.model)
        logits, values = exported(information, mask)
        compact = self.model(obs, mask)
        self.assertTrue(torch.equal(logits, compact[0]))
        self.assertTrue(torch.equal(values, compact[1]))
        self.assertEqual(values.shape, (8,))
        self.assertTrue((values.abs() <= 1).all())
        self.assertTrue((logits[~mask] == MASKED_LOGIT).all())
        self.assertTrue((logits.softmax(1)[~mask] == 0).all())
        self.assertTrue(torch.isfinite(logits).all())
        with self.assertRaises(ValueError):
            inputs([steps[0].observation], [[]], "cpu")

    def test_deterministic_games_and_replay(self):
        self.assertEqual(
            [g.transcript() for g in self.episodes],
            [g.transcript() for g in play(self.seeds, initialize("cpu"))],
        )
        self.assertEqual(
            self.episodes[0].transcript(),
            play([self.seeds[0]], self.model)[0].transcript(),
        )
        for game in self.episodes:
            verify(game)
            self.assertEqual({step.seat for step in game.decisions}, {0, 1})
        random_games = play(self.seeds)
        self.assertEqual(
            [g.transcript() for g in random_games],
            [g.transcript() for g in play(self.seeds)],
        )

    def test_rejects_bad_sign_seat_mask_action_and_value(self):
        game = self.episodes[0]
        first = game.decisions[0]
        for changes in (
            {"seat": 1 - first.seat},
            {"legal": first.legal[1:]},
            {"action": -1},
            {"value": float("nan")},
            {"logp": float("inf")},
        ):
            with self.subTest(changes=changes), self.assertRaises(ValueError):
                verify(replace(game, decisions=[replace(first, **changes), *game.decisions[1:]]))
        with self.assertRaises(ValueError):
            verify(replace(game, returns=game.returns[::-1]))

    def test_gae_uses_each_seats_subsequence_including_extra_turns(self):
        steps = [
            SimpleNamespace(seat=p, value=v)
            for p, v in [(0, 0.2), (1, -0.3), (1, -0.4), (0, 0.5)]
        ]
        np.testing.assert_allclose(advantages(steps, [1, -1]), [0.775, -0.67, -0.6, 0.5])
        np.testing.assert_allclose(advantages(steps, [0, 0], 1), [-0.2, 0.3, 0.4, -0.5])
        np.testing.assert_allclose(advantages(steps, [-1, 1], 1), [-1.2, 1.3, 1.4, -1.5])

    def test_loss_recomputes_policy_without_updating(self):
        before = [p.detach().clone() for p in self.model.parameters()]
        losses = dry_loss(self.model, self.episodes, batch_size=128)
        self.assertTrue(np.isfinite(list(losses.values())).all())
        self.assertLess(losses["ratio_error"], 1e-4)
        for p, previous in zip(self.model.parameters(), before):
            self.assertTrue(torch.equal(p, previous))
            self.assertIsNone(p.grad)

    @unittest.skipUnless(torch.cuda.is_available(), "requires DGX CUDA runtime")
    def test_cuda_reproducibility_and_gradients(self):
        model = initialize("cuda")
        first = play(self.seeds, model)
        second = play(self.seeds, initialize("cuda"))
        self.assertEqual([g.transcript() for g in first], [g.transcript() for g in second])
        self.assertLess(dry_loss(model, first)["ratio_error"], 1e-4)


class CalibrationTest(unittest.TestCase):
    def test_development_only_and_rejects_split_drift(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            salt = b"synthetic"
            tables = b"1\n2\n"
            (root / ".corpus-hmac-salt").write_bytes(salt)
            (root / "corpus-live-source-v2.txt").write_bytes(tables)
            game = canonical._anonymous_ids(salt, 1, (1, 2))
            held = canonical._anonymous_ids(salt, 2, (3, 4))
            train = {
                "game_ids": [game["game_id"]],
                "group_ids": [game["group_id"]],
                "counts": {"games": 1, "samples": 2},
            }
            holdout = {"game_ids": [held["game_id"]], "group_ids": [held["group_id"]]}
            schema = canonical.ROOT / "cpp/generated/schema_manifest.json"
            manifest = {
                "contracts": {
                    "source_list_sha256": hashlib.sha256(tables).hexdigest(),
                    "salt_sha256": hashlib.sha256(salt).hexdigest(),
                    "converter_sha256": hashlib.sha256(Path(canonical.__file__).read_bytes()).hexdigest(),
                    "schema_manifest_sha256": hashlib.sha256(schema.read_bytes()).hexdigest(),
                },
                "dataset": {"games": [dict(game, split="bc_train", samples=2)]},
                "split": {"bc_train": train, "bc_holdout": holdout},
            }

            def write():
                (root / "manifest.json").write_text(
                    json.dumps(dict(manifest, manifest_sha256=canonical.semantic_hash(manifest)))
                )

            write()
            _, tasks = development_games(root, root)
            self.assertEqual([path for _, path, _ in tasks], [root / "1.json"])
            for key in ("group_ids", "game_ids"):
                holdout[key].append(train[key][0])
                write()
                with self.assertRaisesRegex(ValueError, "overlapping"):
                    development_games(root, root)
                holdout[key].pop()
            train["counts"]["samples"] += 1
            write()
            with self.assertRaisesRegex(ValueError, "count mismatch"):
                development_games(root, root)
            (root / "corpus-live-source-v2.txt").write_bytes(b"2\n")
            with self.assertRaisesRegex(ValueError, "source_list"):
                development_games(root, root)


class EvaluationTest(unittest.TestCase):
    def test_interval_keeps_deals_paired(self):
        self.assertEqual(paired_interval([[1, 0], [0, 1], [0.5, 0.5]]), [0.5, 0.5])

    def test_summary_checks_seats_draws_and_domain(self):
        games = [
            dict(
                root_seed=FIRST_ROOT,
                candidate_seat=seat,
                terminal_reason=reason,
                candidate_score=score,
                returns=returns,
                candidate_score_difference=margin,
                game_ns=1,
                decision_ns=[1],
                opponent_decision_ns=[1],
            )
            for seat, reason, score, returns, margin in (
                (0, "military", 1, [1, -1], -10),
                (1, "draw", 0.5, [0, 0], 0),
            )
        ]
        result = summarize(games, 1)
        self.assertEqual(result["wdl"], [1, 1, 0])
        self.assertEqual(result["score"], 0.75)
        self.assertEqual(result["mean_difference"], -5)
        self.assertEqual(result["seat_scores"], [1, 0.5])
        self.assertEqual(result["terminal_rates"]["draw"], 0.5)
        self.assertEqual(result["terminal_wdl"]["military"], [1, 0, 0])
        self.assertEqual(result["terminal_wdl"]["draw"], [0, 1, 0])
        self.assertEqual(result["terminal_wdl"]["civilian"], [0, 0, 0])
        loss = dict(games[0], candidate_score=0, returns=[-1, 1])
        self.assertEqual(summarize([loss, games[1]], 1)["terminal_wdl"]["military"], [0, 0, 1])
        for invalid in (
            games[:1],
            games[::-1],
            [games[0]] * 2,
            [games[0], dict(games[1], root_seed=FIRST_ROOT + ROOTS)],
            [games[0], dict(games[1], returns=[1, -1])],
        ):
            with self.assertRaises(ValueError):
                summarize(invalid, 1)

    @unittest.skipUnless(os.environ.get("DUEL_AI_RUNNER"), "requires built runner")
    def test_batch_workers_keep_both_bot_policies_identical(self):
        command = [
            os.environ["DUEL_AI_RUNNER"],
            "--evaluation-set",
            "ladder-development",
            "--root-start",
            str(FIRST_ROOT),
            "--root-count",
            "1",
            "--candidate",
            "one_step:v1",
            "--opponent",
            "greedy:v1",
        ]

        def games(serial):
            env = {**os.environ, "DUEL_BOT_SERIAL": serial}
            return json.loads(subprocess.check_output(command, env=env))["games"]

        parallel, serial = games("0"), games("1")
        self.assertEqual(len(parallel), 2)
        for left, right in zip(parallel, serial, strict=True):
            self.assertEqual(left["transcript"], right["transcript"])
            self.assertEqual(
                left["candidate_score_difference"], right["candidate_score_difference"]
            )
            self.assertEqual(left["returns"], right["returns"])

    @unittest.skipUnless(os.environ.get("DUEL_AI_RUNNER"), "requires built runner")
    def test_exported_actor_plays_both_seats_in_real_runner(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "actor.ts"
            torch.jit.script(initialize("cpu")).save(str(path))
            row = evaluate(os.environ["DUEL_AI_RUNNER"], path, "Random", 1, roots=1)
            self.assertEqual(row["games"], 2)
            self.assertEqual(sum(row["terminals"].values()), 2)

    @unittest.skipUnless(os.environ.get("DUEL_AI_RUNNER"), "requires built runner")
    def test_runner_preserves_paired_games_with_strided_logits(self):
        class StridedActor(torch.nn.Module):
            def __init__(self, actor):
                super().__init__()
                self.actor = actor

            def forward(self, information, legal):
                logits, values = self.actor(information, legal)
                logits = logits.to(torch.float64)
                interleaved = torch.stack((logits, torch.zeros_like(logits)), dim=2)
                return interleaved.flatten(1)[:, ::2], values

        with tempfile.TemporaryDirectory() as tmp:
            actor = initialize("cpu")
            strided_actor = torch.jit.script(StridedActor(actor))
            information = torch.zeros((1, INFORMATION))
            legal = torch.ones((1, ACTIONS), dtype=torch.bool)
            self.assertFalse(strided_actor(information, legal)[0].is_contiguous())
            contiguous = Path(tmp) / "actor.ts"
            strided = Path(tmp) / "strided-actor.ts"
            torch.jit.script(actor).save(str(contiguous))
            strided_actor.save(str(strided))

            def games(path):
                command = [
                    os.environ["DUEL_AI_RUNNER"],
                    "--evaluation-set", "ladder-development",
                    "--root-start", str(FIRST_ROOT),
                    "--root-count", "1",
                    "--candidate-logits", str(path),
                    "--candidate-id", "2026121601",
                    "--opponent", "uniform",
                ]
                report = json.loads(subprocess.check_output(command))
                return [
                    {key: value for key, value in game.items() if not key.endswith("_ns")}
                    for game in report["games"]
                ]

            expected = games(contiguous)
            self.assertEqual([game["candidate_seat"] for game in expected], [0, 1])
            self.assertEqual(games(strided), expected)


if __name__ == "__main__":
    unittest.main()
