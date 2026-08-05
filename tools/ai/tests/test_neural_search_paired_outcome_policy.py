import math
import unittest

import numpy as np
import torch

from tools.ai.neural_search.paired_outcome_policy import (
    PairedOutcomePolicyError,
    PairedRowSampler,
    audit_gates,
    pair_bootstrap_interval,
    paired_policy_objective,
    regression_gates,
    sealed_payload,
)


class _FakeCorpus:
    def __init__(self):
        self.strata = {}
        cursor = 0
        for pair in range(4):
            for seat in (0, 1):
                for actor in (0, 1):
                    self.strata[(pair, seat, actor)] = np.arange(
                        cursor, cursor + 3, dtype=np.int64
                    )
                    cursor += 3

    @staticmethod
    def discordant_pairs(bounds):
        return tuple(pair for pair in range(*bounds) if pair in (1, 3))


class PairedOutcomePolicyTest(unittest.TestCase):
    def test_sampler_is_hierarchical_deterministic_and_discordant_only(self):
        corpus = _FakeCorpus()
        first = PairedRowSampler(corpus, bounds=(0, 4), seed=20260805)
        second = PairedRowSampler(corpus, bounds=(0, 4), seed=20260805)
        first_rows = first.sample(128)
        second_rows = second.sample(128)
        self.assertTrue(np.array_equal(first_rows, second_rows))
        self.assertEqual(first.initial_state_sha256, second.initial_state_sha256)
        allowed = np.concatenate(
            [
                corpus.strata[(pair, seat, actor)]
                for pair in (1, 3)
                for seat in (0, 1)
                for actor in (0, 1)
            ]
        )
        self.assertTrue(np.all(np.isin(first_rows, allowed)))
        self.assertEqual(first.rows_sampled, 128)
        self.assertEqual(first.final_state_sha256(), second.final_state_sha256())

    def test_objective_matches_frozen_weighting(self):
        expert_logits = torch.tensor([[2.0, 0.0], [0.0, 2.0]])
        expert_legal = torch.ones((2, 2), dtype=torch.bool)
        expert_action = torch.tensor([0, 1])
        paired_logits = torch.tensor([[1.0, 0.0], [0.0, 1.0]])
        parent_logits = torch.zeros((2, 2))
        chosen = torch.tensor([0, 1])
        advantage = torch.tensor([1.0, -1.0])
        total, expert, paired, kl = paired_policy_objective(
            expert_logits=expert_logits,
            expert_legal=expert_legal,
            expert_action=expert_action,
            paired_logits=paired_logits,
            parent_logits=parent_logits,
            chosen_action=chosen,
            advantage=advantage,
        )
        self.assertAlmostEqual(
            float(total), 0.25 * float(expert) + 0.75 * float(paired) + 2 * float(kl)
        )
        self.assertAlmostEqual(float(paired), 0.0)
        with self.assertRaises(PairedOutcomePolicyError):
            paired_policy_objective(
                expert_logits=expert_logits,
                expert_legal=expert_legal,
                expert_action=expert_action,
                paired_logits=paired_logits,
                parent_logits=parent_logits,
                chosen_action=chosen,
                advantage=torch.tensor([1.0, 0.0]),
            )

    @staticmethod
    def _passing_metrics():
        paired = {
            "macro_gain": 0.0015,
            "micro_gain": 0.0014,
            "actor_0_gain": 0.001,
            "actor_1_gain": 0.002,
            "positive_pairs": 9,
            "discordant_pairs": 40,
            "positive_discordant_pairs": 28,
            "kl": 0.001,
            "argmax_changed": 0.03,
        }
        parent_bga = {"nll": 1.0, "accuracy": 0.63}
        candidate_bga = {
            "nll": 0.999,
            "accuracy": 0.631,
            "kl": 0.001,
        }
        return paired, parent_bga, candidate_bga

    def test_regression_gates_cover_both_actors_and_bga_anchor(self):
        paired, parent_bga, candidate_bga = self._passing_metrics()
        gates = regression_gates(
            paired=paired,
            parent_bga=parent_bga,
            candidate_bga=candidate_bga,
            value_frozen=True,
        )
        self.assertTrue(gates["passed"])
        paired["actor_0_gain"] = 0.0
        failed = regression_gates(
            paired=paired,
            parent_bga=parent_bga,
            candidate_bga=candidate_bga,
            value_frozen=True,
        )
        self.assertFalse(failed["actor_0_gain"])
        self.assertFalse(failed["passed"])

    def test_pair_bootstrap_is_fixed_type_7_and_deterministic(self):
        values = [0.001 + index * 1e-6 for index in range(64)]
        first = pair_bootstrap_interval(values)
        second = pair_bootstrap_interval(values)
        self.assertEqual(first, second)
        self.assertEqual(first["pairs"], 64)
        self.assertEqual(first["repetitions"], 10_000)
        self.assertEqual(first["quantile"], "Hyndman-Fan-type-7")
        self.assertGreater(first["lower"], 0)
        self.assertTrue(math.isfinite(first["upper"]))

    def test_audit_gates_keep_concordant_pairs_in_denominator(self):
        paired, parent_bga, candidate_bga = self._passing_metrics()
        bootstrap = {"lower": 0.0001}
        gates = audit_gates(
            paired=paired,
            bootstrap=bootstrap,
            parent_bga=parent_bga,
            candidate_bga=candidate_bga,
            identity=True,
        )
        self.assertTrue(gates["passed"])
        paired["positive_discordant_pairs"] = 27
        failed = audit_gates(
            paired=paired,
            bootstrap=bootstrap,
            parent_bga=parent_bga,
            candidate_bga=candidate_bga,
            identity=True,
        )
        self.assertFalse(failed["positive_discordant_fraction"])

    def test_sealed_payload_hash_excludes_only_its_seal(self):
        sealed = sealed_payload({"contract_id": "fixture", "value": 3}, "sha256")
        self.assertEqual(len(sealed["sha256"]), 64)
        with self.assertRaises(PairedOutcomePolicyError):
            sealed_payload(sealed, "sha256")


if __name__ == "__main__":
    unittest.main()
