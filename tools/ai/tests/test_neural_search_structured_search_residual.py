from __future__ import annotations

import copy
import unittest

import numpy as np
import torch

from tools.ai.neural_search.bundle import ACTION_COUNT, INFORMATION_STATE_SIZE
from tools.ai.neural_search.selfplay import MappedSelfPlayGeneration
from tools.ai.neural_search.structured_search_residual import (
    StructuredSearchResidualError,
    endpoint_gates,
    partition_generation_games,
    residual_objective,
    visit_cross_entropy,
)


def _manifest(generation: int) -> dict[str, object]:
    rows = []
    row_start = 0
    expected = {
        "update": {1: 19_992, 2: 19_383, 3: 19_709, 4: 19_537},
        "control": {1: 6_211, 2: 5_945, 3: 5_808, 4: 5_917},
        "audit": {1: 5_832, 2: 5_812, 3: 5_944, 4: 6_043},
    }
    ranges = ((0, 80, "update"), (80, 104, "control"), (104, 128, "audit"))
    decisions_by_pair = {}
    for start, stop, partition in ranges:
        total = expected[partition][generation]
        games = (stop - start) * 2
        base, remainder = divmod(total, games)
        values = [base + (index < remainder) for index in range(games)]
        for offset, pair_index in enumerate(range(start, stop)):
            decisions_by_pair[pair_index] = values[offset * 2 : offset * 2 + 2]
    for pair_index in range(128):
        for seat_swap in (0, 1):
            decisions = decisions_by_pair[pair_index][seat_swap]
            rows.append(
                {
                    "pair_index": pair_index,
                    "seat_swap": seat_swap,
                    "root_seed": pair_index + 10,
                    "row_start": row_start,
                    "decisions": decisions,
                }
            )
            row_start += decisions
    return {
        "collection_generation": generation,
        "training_shard": {"games": rows},
    }


class StructuredSearchPartitionTest(unittest.TestCase):
    def test_partitions_keep_both_seats_and_frozen_row_counts(self):
        manifest = _manifest(1)
        update = partition_generation_games(1, manifest, "update")
        control = partition_generation_games(1, manifest, "control")
        audit = partition_generation_games(1, manifest, "audit")
        self.assertEqual(len(update), 160)
        self.assertEqual(len(control), 48)
        self.assertEqual(len(audit), 48)
        self.assertEqual(sum(decisions for _, decisions in update), 19_992)
        self.assertEqual(sum(decisions for _, decisions in control), 6_211)
        self.assertEqual(sum(decisions for _, decisions in audit), 5_832)

    def test_incomplete_double_seat_pair_is_rejected(self):
        manifest = _manifest(1)
        games = manifest["training_shard"]["games"]
        games[1]["seat_swap"] = 0
        with self.assertRaisesRegex(
            StructuredSearchResidualError, "double-seat complete"
        ):
            partition_generation_games(1, manifest, "update")


class StructuredSearchObjectiveTest(unittest.TestCase):
    def test_policy_batch_does_not_read_terminal_return(self):
        class ForbiddenTerminalReturn:
            def __getitem__(self, key):
                raise AssertionError("terminal return payload was read")

        mapped = MappedSelfPlayGeneration.__new__(MappedSelfPlayGeneration)
        mapped.information_state = np.zeros(
            (1, INFORMATION_STATE_SIZE), dtype=np.int16
        )
        mapped.actor = np.zeros((1,), dtype=np.int8)
        mapped.terminal_return = ForbiddenTerminalReturn()
        mapped.visit_offsets = np.asarray([0, 1], dtype=np.int64)
        mapped.visit_actions = np.asarray([3], dtype=np.int32)
        mapped.visit_counts = np.asarray([256], dtype=np.uint16)
        information, legal, visits = mapped.policy_batch([0])
        self.assertEqual(information.shape, (1, INFORMATION_STATE_SIZE))
        self.assertEqual(legal.shape, (1, ACTION_COUNT))
        self.assertTrue(legal[0, 3])
        self.assertEqual(float(visits[0, 3]), 1.0)

    def test_visit_cross_entropy_and_frozen_objective(self):
        logits = torch.tensor([[2.0, 0.0, -9.0], [0.0, 1.0, -9.0]])
        legal = torch.tensor([[True, True, False], [True, True, False]])
        visits = torch.tensor([[0.75, 0.25, 0.0], [0.25, 0.75, 0.0]])
        loss = visit_cross_entropy(logits, legal, visits)
        expected = -(
            visits * torch.log_softmax(logits, dim=1)
        ).sum(dim=1).mean()
        self.assertTrue(torch.equal(loss, expected))
        total = residual_objective(
            torch.tensor(2.0), torch.tensor(4.0), torch.tensor(0.5)
        )
        self.assertEqual(float(total), 4.75)

    def test_illegal_visit_mass_is_rejected(self):
        logits = torch.zeros((1, 2))
        legal = torch.tensor([[True, False]])
        visits = torch.tensor([[0.5, 0.5]])
        with self.assertRaises(StructuredSearchResidualError):
            visit_cross_entropy(logits, legal, visits)

    def test_all_preregistered_endpoint_gates_are_required(self):
        baseline = {
            "search": {"visit_loss": 1.0, "top1_accuracy": 0.50},
            "bga": {"nll": 1.0, "accuracy": 0.60},
            "teacher": {
                "pairwise_loss": 1.0,
                "pairwise_accuracy": 0.50,
                "top1_accuracy": 0.25,
            },
        }
        endpoint = {
            "search": {
                "visit_loss": 0.98,
                "top1_accuracy": 0.505,
                "reference_kl": 0.02,
                "argmax_changed": 0.01,
            },
            "bga": {
                "nll": 1.002,
                "accuracy": 0.5975,
                "reference_kl": 0.02,
            },
            "teacher": {
                "pairwise_loss": 1.01,
                "pairwise_accuracy": 0.495,
                "top1_accuracy": 0.245,
                "reference_kl": 0.02,
            },
        }
        self.assertTrue(endpoint_gates(baseline, endpoint)["passed"])
        failed = copy.deepcopy(endpoint)
        failed["search"]["visit_loss"] = 0.981
        gates = endpoint_gates(baseline, failed)
        self.assertFalse(gates["search_visit_loss"])
        self.assertFalse(gates["passed"])


if __name__ == "__main__":
    unittest.main()
