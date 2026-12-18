"""Local play serves S2 logits actors with the ladder's sampling contract."""
import hashlib
import json
import os
import subprocess
import tempfile
import unittest
from pathlib import Path

import torch

from tools.ai.ladder.perspective import Learner
from tools.ai.ladder.progress import save_actor

RUNNER = os.environ.get("DUEL_AI_RUNNER")
POLICY_ID = "2026121601"
POLICY_HASH = "2b848e9e5a6e69c9630a1a00e96349dae742838f65ef86fefeb690861a812f6b"
S2_704_SHA256 = "3ca8d6fe1d4010a77531729afcba5183f9b0db73f8163f321f26742384ded07b"


@unittest.skipUnless(RUNNER, "requires built runner")
class LocalPlayServeTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.directory = tempfile.TemporaryDirectory()
        torch.manual_seed(20261218)
        cls.actor = Path(cls.directory.name) / "actor.ts"
        save_actor(Learner().eval(), cls.actor)

    @classmethod
    def tearDownClass(cls):
        cls.directory.cleanup()

    def run_runner(self, *args):
        completed = subprocess.run([RUNNER, *args], capture_output=True, text=True, timeout=600)
        self.assertEqual(completed.returncode, 0, completed.stderr)
        return json.loads(completed.stdout)

    def logits_args(self):
        return ["--policy-logits", str(self.actor), "--policy-id", POLICY_ID, "--policy-hash", POLICY_HASH]

    def test_serve_matches_ladder_decisions_on_fixed_roots(self):
        for opponent in ("greedy:v1", "one_step:v1"):
            report = self.run_runner("--mode", "serve-parity", *self.logits_args(), "--opponent", opponent,
                                     "--root-start", "31322", "--root-count", "2")
            self.assertTrue(report["ok"], report)
            self.assertEqual(report["policy_kind"], "torchscript_logits_stochastic")
            self.assertEqual(report["policy_id"], POLICY_ID)
            self.assertGreater(report["compared_decisions"], 40)
            self.assertEqual([game["candidate_seat"] for game in report["games"]], [0, 1, 0, 1])
            self.assertEqual(report["atomic_payment_decisions"],
                             sum(game["atomic_payment_decisions"] for game in report["games"]))

    def test_serve_parity_accepts_development_roots_only(self):
        # Held-out, validation, ladder and sealed test roots stay closed.
        for start in ("31279", "31408", "31664", "40000", "202612160000"):
            completed = subprocess.run(
                [RUNNER, "--mode", "serve-parity", *self.logits_args(), "--opponent", "greedy:v1",
                 "--root-start", start, "--root-count", "1"],
                capture_output=True, text=True, timeout=120)
            self.assertNotEqual(completed.returncode, 0, start)
            self.assertIn("Development roots", completed.stdout + completed.stderr, start)
            self.assertNotIn('"games"', completed.stdout, start)

    def test_serve_transcripts_equal_the_batch_runner(self):
        parity = self.run_runner("--mode", "serve-parity", *self.logits_args(), "--opponent", "greedy:v1",
                                 "--root-start", "31322", "--root-count", "1")
        batch = self.run_runner("--evaluation-set", "development", "--root-start", "31322", "--root-count", "1",
                                "--candidate-logits", str(self.actor), "--candidate-id", POLICY_ID,
                                "--opponent", "greedy:v1")
        self.assertEqual([game["transcript"] for game in parity["games"]],
                         [game["transcript"] for game in batch["games"]])

    def test_serve_ready_line_and_atomic_payment_use_logits(self):
        completed = subprocess.run([RUNNER, "--mode", "serve", *self.logits_args()], input="",
                                   capture_output=True, text=True, timeout=120)
        ready = json.loads(completed.stdout.splitlines()[0])
        self.assertEqual((ready["policy_id"], ready["policy_hash"]), (POLICY_ID, POLICY_HASH))
        # A random actor may decline the fixture's construction; the runner
        # then reports exactly that, so the logits path was exercised.
        completed = subprocess.run([RUNNER, "--mode", "atomic-payment", *self.logits_args()],
                                   capture_output=True, text=True, timeout=120)
        if completed.returncode == 0:
            payment = json.loads(completed.stdout)
            self.assertEqual(len(payment["canonical_actions"]), 2)
            self.assertTrue(payment["ladder_agrees"], payment)
        else:
            self.assertIn("fixture policy did not choose atomic payment", completed.stderr)

    @unittest.skipUnless(os.environ.get("LOCAL_PLAY_S2_ACTOR"), "requires the exported 602 actor")
    def test_exported_602_actor_pays_atomically_and_matches_the_ladder(self):
        actor = os.environ["LOCAL_PLAY_S2_ACTOR"]
        args = ["--policy-logits", actor, "--policy-id", POLICY_ID, "--policy-hash", POLICY_HASH]
        payment = self.run_runner("--mode", "atomic-payment", *args)
        self.assertEqual(payment["canonical_actions"],
                         ["construct_building(buildingId=39)", "choose_payment_symbol(coin)"])
        # The ladder samples the same construction and, one decision later,
        # the same payment.
        self.assertTrue(payment["ok"], payment)
        self.assertEqual(payment["ladder_action_ids"], payment["action_ids"])
        report = self.run_runner("--mode", "serve-parity", *args, "--opponent", "greedy:v1",
                                 "--root-start", "31322", "--root-count", "1")
        self.assertTrue(report["ok"], report)

    @unittest.skipUnless(os.environ.get("LOCAL_PLAY_S2_704_ACTOR"), "requires the formal 704 actor")
    def test_formal_704_actor_is_served_as_the_ladder_ran_it(self):
        actor = Path(os.environ["LOCAL_PLAY_S2_704_ACTOR"])
        with actor.open("rb") as stream:
            self.assertEqual(hashlib.file_digest(stream, "sha256").hexdigest(), S2_704_SHA256)
        args = ["--policy-logits", str(actor), "--policy-id", POLICY_ID, "--policy-hash", S2_704_SHA256]
        completed = subprocess.run([RUNNER, "--mode", "serve", *args], input="",
                                   capture_output=True, text=True, timeout=120)
        ready = json.loads(completed.stdout.splitlines()[0])
        self.assertEqual((ready["policy_id"], ready["policy_hash"]), (POLICY_ID, S2_704_SHA256))
        payment = self.run_runner("--mode", "atomic-payment", *args)
        self.assertTrue(payment["ok"], payment)
        self.assertEqual(payment["canonical_actions"][0], "construct_building(buildingId=39)")
        self.assertEqual(payment["ladder_action_ids"], payment["action_ids"])
        parity = self.run_runner("--mode", "serve-parity", *args, "--opponent", "one_step:v1",
                                 "--root-start", "31322", "--root-count", "1")
        self.assertTrue(parity["ok"], parity)
        batch = self.run_runner("--evaluation-set", "development", "--root-start", "31322", "--root-count", "1",
                                "--candidate-logits", str(actor), "--candidate-id", POLICY_ID,
                                "--opponent", "one_step:v1")
        self.assertEqual([game["transcript"] for game in parity["games"]],
                         [game["transcript"] for game in batch["games"]])

    def test_serve_rejects_a_logits_file_without_the_ladder_method(self):
        plain = Path(self.directory.name) / "plain.ts"

        class Plain(torch.nn.Module):
            def forward(self, information, legal):
                return torch.zeros(legal.shape, dtype=torch.float32), torch.zeros(1)

        torch.jit.script(Plain()).save(str(plain))
        completed = subprocess.run(
            [RUNNER, "--mode", "serve", "--policy-logits", str(plain), "--policy-id", POLICY_ID],
            input="", capture_output=True, text=True, timeout=120)
        failure = json.loads(completed.stdout.splitlines()[0])
        self.assertFalse(failure["ok"])
        self.assertEqual(failure["error"]["code"], "policy_unavailable")
        self.assertIn("ladder_cpu_logits", failure["error"]["message"])


if __name__ == "__main__":
    unittest.main()
