import copy
import tempfile
import unittest
from pathlib import Path

from tools.ai.ppo.evaluation import (
    EvaluationError,
    ROOT_DOMAINS,
    policy_id_from_checkpoint,
    run_validation,
    summarize_runner_output,
)
from tools.ai.tests.test_agent_evaluation import (
    payload,
    policies,
    policy,
    runner_config,
    write_protocol_runner,
)


class PpoEvaluationTest(unittest.TestCase):
    def test_population_crossplay_root_domains_are_registered_exactly(self):
        self.assertEqual(
            ROOT_DOMAINS["learner-population-crossplay-v1-development"],
            (57_216, 57_280),
        )
        self.assertEqual(
            ROOT_DOMAINS["learner-population-crossplay-v1-confirmation"],
            (57_280, 57_344),
        )

    def test_rapid_v18_root_domains_are_registered_exactly(self):
        self.assertEqual(
            ROOT_DOMAINS["learner-anchored-structured-v1-screen"],
            (54_400, 54_416),
        )
        self.assertEqual(
            ROOT_DOMAINS["learner-anchored-structured-v1-confirmation"],
            (54_528, 54_560),
        )
        self.assertEqual(
            ROOT_DOMAINS["learner-anchored-structured-v1-replication"],
            (54_656, 54_720),
        )
        self.assertEqual(
            ROOT_DOMAINS["learner-anchored-frozen-v1-screen"],
            (54_784, 54_800),
        )
        self.assertEqual(
            ROOT_DOMAINS["learner-anchored-frozen-v1-confirmation"],
            (54_912, 54_944),
        )
        self.assertEqual(
            ROOT_DOMAINS["learner-anchored-frozen-v1-replication"],
            (55_040, 55_104),
        )
        self.assertEqual(
            ROOT_DOMAINS["learner-anchored-runtime-frozen-v1-screen"],
            (55_168, 55_184),
        )
        self.assertEqual(
            ROOT_DOMAINS["learner-anchored-runtime-frozen-v1-confirmation"],
            (55_296, 55_328),
        )
        self.assertEqual(
            ROOT_DOMAINS["learner-anchored-runtime-frozen-v1-replication"],
            (55_424, 55_488),
        )

    def test_rapid_v15_root_domains_are_registered_exactly(self):
        self.assertEqual(
            ROOT_DOMAINS["learner-one-step-preference-v1-screen"],
            (53_632, 53_648),
        )
        self.assertEqual(
            ROOT_DOMAINS["learner-one-step-preference-v1-confirmation"],
            (53_760, 53_792),
        )
        self.assertEqual(
            ROOT_DOMAINS["learner-one-step-preference-v1-replication"],
            (53_888, 53_952),
        )

    def test_bc_ppo_v1_root_domains_replace_sealed_domains(self):
        for evaluation_set, root_start in (
            ("development", 31280),
            ("tune", 31408),
            ("holdout", 31536),
            ("validation", 31664),
        ):
            with self.subTest(evaluation_set=evaluation_set):
                summarize_runner_output(
                    payload(
                        evaluation_set=evaluation_set,
                        root_start=root_start,
                    )
                )

        for evaluation_set, root_start in (
            ("development", 24224),
            ("tune", 24352),
            ("holdout", 24480),
            ("validation", 30000),
            ("validation", 31024),
        ):
            with self.subTest(
                evaluation_set=evaluation_set,
                sealed_root_start=root_start,
            ):
                with self.assertRaisesRegex(EvaluationError, "root domain"):
                    summarize_runner_output(
                        payload(
                            evaluation_set=evaluation_set,
                            root_start=root_start,
                        )
                    )

    def test_derives_stable_policy_id_from_checkpoint(self):
        checkpoint_id = "0123456789abcdef" + "a" * 48
        self.assertEqual(policy_id_from_checkpoint(checkpoint_id), 0x0123456789ABCDEF)

    def test_runs_validation_binary_and_keeps_games(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            runner = root / "runner"
            candidate = root / "policy.ts"
            candidate.write_bytes(b"policy")
            token = str(candidate.resolve())
            policy_map = policies(
                {token: policy(token, "torchscript_stochastic", policy_id=11)}
            )
            write_protocol_runner(runner, runner_config(policy_map))
            report = run_validation(
                runner,
                candidate,
                11,
                "uniform",
                0x554E49464F524D01,
                evaluation_set="validation",
                root_start=31664,
                root_count=3,
                root_batch_size=1,
                workers=2,
                scratch_dir=root / "scratch",
            )

            self.assertEqual(report["summary"]["pair_count"], 3)
            self.assertEqual(len(report["runner_sha256"]), 64)
            self.assertGreater(report["peak_rss_kb"], 0)
            self.assertIsNotNone(
                report["summary"]["timings_ns"]["candidate"]["inference"]
            )
            self.assertIsNone(
                report["summary"]["timings_ns"]["opponent"]["inference"]
            )
            with self.assertRaisesRegex(EvaluationError, "scope registry"):
                run_validation(
                    runner,
                    candidate,
                    11,
                    "uniform",
                    0x554E49464F524D01,
                    evaluation_set="validation",
                    root_start=31664,
                    root_count=3,
                    root_batch_size=1,
                    expected_scope_registry_sha256="b" * 64,
                    scratch_dir=root / "other-scratch",
                )

    def test_runs_explicit_masked_logits_torchscript_policy(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            runner = root / "runner"
            candidate = root / "policy.ts"
            candidate.write_bytes(b"masked-logits-policy")
            token = str(candidate.resolve())
            policy_map = policies(
                {
                    token: policy(
                        token,
                        "torchscript_logits_stochastic",
                        policy_id=13,
                    )
                }
            )
            write_protocol_runner(runner, runner_config(policy_map))
            report = run_validation(
                runner,
                candidate,
                13,
                "uniform",
                0x554E49464F524D01,
                evaluation_set="validation",
                root_start=31664,
                root_count=1,
                scratch_dir=root / "scratch",
                candidate_logits=True,
            )

            self.assertEqual(
                report["candidate_policy_kind"],
                "torchscript_logits_stochastic",
            )
            self.assertIsNotNone(
                report["summary"]["timings_ns"]["candidate"]["inference"]
            )
            with self.assertRaisesRegex(
                EvaluationError, "logits policy must be a TorchScript file"
            ):
                run_validation(
                    runner,
                    "greedy:v1",
                    None,
                    "uniform",
                    0x554E49464F524D01,
                    evaluation_set="validation",
                    root_start=31664,
                    root_count=1,
                    candidate_logits=True,
                )

    def test_summarizes_fixed_double_seat_pairs(self):
        summary = summarize_runner_output(payload(root_count=3))

        self.assertEqual(summary["game_count"], 6)
        self.assertEqual(summary["pair_count"], 3)
        self.assertEqual(summary["wins_draws_losses"], [2, 2, 2])
        self.assertEqual(summary["paired_mean_score"], 0.5)
        self.assertEqual(sum(summary["terminal_counts"].values()), 6)
        self.assertEqual(summary["by_seat"]["0"]["games"], 3)
        self.assertEqual(summary["by_seat"]["1"]["games"], 3)
        self.assertEqual(summary["timings_ns"]["game"]["max"], 101)
        self.assertIsNone(summary["timings_ns"]["candidate"]["information_state"])

    def test_result_hash_ignores_timing_but_includes_trace(self):
        value = payload(candidate_token="greedy:v1", opponent_token="one_step:v1")
        changed = copy.deepcopy(value)
        changed["games"][0]["decision_ns"] = [999]
        changed["games"][0]["opponent_decision_ns"] = [999]
        changed["games"][0]["game_ns"] = 999

        self.assertEqual(
            summarize_runner_output(value)["canonical_result_sha256"],
            summarize_runner_output(changed)["canonical_result_sha256"],
        )
        changed["games"][0]["candidate_verbose_trace_hash"] = "f" * 16
        self.assertNotEqual(
            summarize_runner_output(value)["canonical_result_sha256"],
            summarize_runner_output(changed)["canonical_result_sha256"],
        )

    def test_rejects_test_roots_incomplete_pairs_and_protocol_drift(self):
        test_payload = payload(root_start=40000)
        with self.assertRaisesRegex(EvaluationError, "root domain"):
            summarize_runner_output(test_payload)

        incomplete = payload()
        incomplete["games"].pop()
        with self.assertRaisesRegex(EvaluationError, "double-seat pair"):
            summarize_runner_output(incomplete)

        drifted = payload()
        drifted["policy_split_id"] += 1
        with self.assertRaisesRegex(EvaluationError, "policy split"):
            summarize_runner_output(drifted)


if __name__ == "__main__":
    unittest.main()
