import unittest
from unittest import mock

import numpy as np
import torch

from tools.ai.neural_search.human_outcome_contextual_policy import (
    PARTITION_COUNTS,
    GroupUniformRowSampler,
    HumanOutcomeContextualPolicyError,
    build_outcome_partition,
    contextual_policy_objective,
    development_gates,
    select_endpoint,
)
from tools.ai.neural_search.outcome_values import OutcomeValueBatch


class _FakeOutcome:
    def __init__(self):
        self.manifest = {
            "games": [
                {
                    "partition": "update",
                    "group_id": "g0",
                    "row_start": 0,
                    "decisions": 2,
                },
                {
                    "partition": "update",
                    "group_id": "g0",
                    "row_start": 2,
                    "decisions": 2,
                },
                {
                    "partition": "update",
                    "group_id": "g1",
                    "row_start": 4,
                    "decisions": 4,
                },
            ]
        }
        self.target = np.asarray((1, 1, -1, -1, 1, -1, -1, 1), dtype=np.float32)
        self.actor = np.asarray((0, 1, 0, 1, 0, 0, 1, 1), dtype=np.int64)
        self.age = np.asarray((0, 1, 2, 3, 0, 1, 2, 3), dtype=np.int64)

    def batch_rows(self, rows):
        return OutcomeValueBatch(
            self.target[rows], self.actor[rows], self.age[rows]
        )


def _metric(*, gain=0.001, kl=0.001, changed=0.03, rows=64):
    view = {
        "outcome_gain": gain,
        "nll_delta": 0.001,
        "kl": kl,
        "accuracy_delta": -0.001,
        "argmax_changed": changed,
        "actor": {
            "0": {"outcome_gain": gain},
            "1": {"outcome_gain": gain},
        },
        "age": {
            str(age): {"outcome_gain": gain} for age in range(4)
        },
    }
    return {"rows": rows, "macro": view, "micro": dict(view)}


class HumanOutcomeContextualPolicyTest(unittest.TestCase):
    def test_partition_centers_every_group_actor_and_weights_groups_equally(self):
        expected = {"groups": 2, "games": 3, "samples": 8}
        with mock.patch.dict(PARTITION_COUNTS, {"update": expected}):
            partition = build_outcome_partition(_FakeOutcome(), "update")
        self.assertAlmostEqual(float(partition.weights.sum()), 1.0)
        for group in (0, 1):
            self.assertAlmostEqual(
                float(partition.weights[partition.group_index == group].sum()), 0.5
            )
            for actor in (0, 1):
                selected = (partition.group_index == group) & (
                    partition.labels.actor == actor
                )
                self.assertAlmostEqual(
                    float(
                        np.dot(
                            partition.weights[selected],
                            partition.residual[selected],
                        )
                    ),
                    0.0,
                )

    def test_sampler_is_group_uniform_hierarchical_and_deterministic(self):
        expected = {"groups": 2, "games": 3, "samples": 8}
        with mock.patch.dict(PARTITION_COUNTS, {"update": expected}):
            partition = build_outcome_partition(_FakeOutcome(), "update")
        first = GroupUniformRowSampler(partition)
        second = GroupUniformRowSampler(partition)
        first_positions = first.sample_positions(4_000)
        second_positions = second.sample_positions(4_000)
        self.assertTrue(np.array_equal(first_positions, second_positions))
        self.assertEqual(first.initial_state_sha256, second.initial_state_sha256)
        sampled_groups = partition.group_index[first_positions]
        self.assertLess(abs(float(np.mean(sampled_groups)) - 0.5), 0.03)
        self.assertEqual(first.rows_sampled, 4_000)
        self.assertEqual(first.final_state_sha256(), second.final_state_sha256())
        with self.assertRaises(HumanOutcomeContextualPolicyError):
            first.sample_positions(0)

    def test_objective_matches_frozen_contextual_weighting(self):
        logits = torch.tensor([[2.0, 0.0], [0.0, 2.0]])
        parent_logits = torch.zeros((2, 2))
        legal = torch.ones((2, 2), dtype=torch.bool)
        action = torch.tensor([0, 1])
        advantage = torch.tensor([0.5, -0.5])
        total, expert, outcome, kl = contextual_policy_objective(
            logits=logits,
            parent_logits=parent_logits,
            legal_mask=legal,
            expert_action=action,
            advantage=advantage,
        )
        self.assertAlmostEqual(float(outcome), 0.0)
        self.assertAlmostEqual(
            float(total),
            0.25 * float(expert) + 0.75 * float(outcome) + 2.0 * float(kl),
        )
        with self.assertRaises(HumanOutcomeContextualPolicyError):
            contextual_policy_objective(
                logits=logits,
                parent_logits=parent_logits,
                legal_mask=legal,
                expert_action=action,
                advantage=torch.tensor([2.1, 0.0]),
            )

    def test_development_gates_cover_both_consumed_partitions(self):
        control = _metric(rows=70)
        audit = _metric(rows=30)
        gates = development_gates(
            control, audit, value_frozen=True, parent_unchanged=True
        )
        self.assertTrue(gates["passed"])
        audit["macro"]["actor"]["1"]["outcome_gain"] = 0.0
        failed = development_gates(
            control, audit, value_frozen=True, parent_unchanged=True
        )
        self.assertFalse(failed["partition_actor_1_positive"])
        self.assertFalse(failed["passed"])

    def test_endpoint_selection_uses_frozen_lexicographic_order(self):
        first_control = _metric(gain=0.0010)
        first_audit = _metric(gain=0.0008)
        second_control = _metric(gain=0.0009)
        second_audit = _metric(gain=0.0009)
        endpoints = [
            {
                "updates": 8,
                "control": first_control,
                "audit": first_audit,
                "gates": {"passed": True},
            },
            {
                "updates": 16,
                "control": second_control,
                "audit": second_audit,
                "gates": {"passed": True},
            },
        ]
        self.assertEqual(select_endpoint(endpoints)["updates"], 16)
        endpoints[1]["gates"]["passed"] = False
        self.assertEqual(select_endpoint(endpoints)["updates"], 8)
        endpoints[0]["gates"]["passed"] = False
        self.assertIsNone(select_endpoint(endpoints))


if __name__ == "__main__":
    unittest.main()

