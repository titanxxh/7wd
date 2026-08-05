import copy
import unittest

from tools.ai.neural_search.actor_canonical_probe import (
    COMPILED_LOGIT_ATOL,
    EXPECTED_PARTITION_GROUPS,
    EXPECTED_PARTITION_SAMPLES,
    EXPECTED_STRUCTURAL_ZERO_CELLS,
    EXPECTED_SUPPORTED_CELL_SAMPLES,
    FIRST_PROGRESS_DEADLINE_SECONDS,
    FIRST_PROGRESS_UPDATE,
    TOTAL_DEADLINE_SECONDS,
    TRAIN_BATCH_SIZE,
    TRAIN_UPDATES,
    partition_gates,
    reproducible_view,
)


def _metric(nll, accuracy, samples=100):
    return {"nll": nll, "accuracy": accuracy, "samples": samples}


def _view(nll, accuracy, input_hash="a" * 64):
    return {
        "overall": _metric(nll, accuracy, 400),
        "actors": {
            "0": _metric(nll, accuracy, 200),
            "1": _metric(nll, accuracy, 200),
        },
        "cells": {
            "actor_0|starter_true": _metric(nll, accuracy, 200),
            "actor_1|starter_false": _metric(nll, accuracy, 200),
        },
        "structural_zero_cells": {
            "actor_0|starter_false": 0,
            "actor_1|starter_true": 0,
        },
        "input_sha256": input_hash,
        "legal_mask_exact": True,
        "zero_value": True,
        "canonical_identity": True,
    }


class ActorCanonicalProbeContractTest(unittest.TestCase):
    def test_training_and_feedback_budget_are_frozen(self):
        self.assertEqual(TRAIN_UPDATES, 256)
        self.assertEqual(TRAIN_BATCH_SIZE, 2048)
        self.assertEqual(FIRST_PROGRESS_UPDATE, 32)
        self.assertEqual(FIRST_PROGRESS_DEADLINE_SECONDS, 60.0)
        self.assertEqual(TOTAL_DEADLINE_SECONDS, 1200.0)
        self.assertEqual(COMPILED_LOGIT_ATOL, 1.0e-5)
        self.assertEqual(
            EXPECTED_PARTITION_GROUPS,
            {"update": 329, "control": 64, "audit": 64},
        )
        self.assertEqual(
            EXPECTED_PARTITION_SAMPLES,
            {"update": 118_347, "control": 27_686, "audit": 19_264},
        )
        self.assertEqual(
            EXPECTED_SUPPORTED_CELL_SAMPLES["control"],
            {
                "actor_0|starter_true": 14_157,
                "actor_1|starter_false": 13_529,
            },
        )
        self.assertEqual(
            EXPECTED_STRUCTURAL_ZERO_CELLS,
            ("actor_0|starter_false", "actor_1|starter_true"),
        )

    def test_partition_gates_accept_only_the_frozen_improvements(self):
        raw = _view(1.2, 0.50)
        canonical = _view(1.19, 0.505)
        gates = partition_gates(raw, canonical)
        self.assertTrue(gates["passed"])
        self.assertTrue(gates["overall_nll"])
        self.assertTrue(gates["overall_accuracy"])

    def test_overall_gain_cannot_hide_an_actor_regression(self):
        raw = _view(1.2, 0.50)
        canonical = _view(1.18, 0.51)
        canonical["actors"]["1"] = _metric(1.201, 0.49, 200)
        gates = partition_gates(raw, canonical)
        self.assertFalse(gates["actors"]["1"]["passed"])
        self.assertFalse(gates["passed"])

    def test_cell_tolerances_and_input_identity_are_fail_closed(self):
        raw = _view(1.2, 0.50)
        canonical = _view(1.18, 0.51)
        canonical["cells"]["actor_1|starter_false"]["nll"] = 1.2021
        self.assertFalse(partition_gates(raw, canonical)["passed"])
        canonical = _view(1.18, 0.51, input_hash="b" * 64)
        self.assertFalse(partition_gates(raw, canonical)["passed"])

    def test_structurally_impossible_cells_must_remain_zero(self):
        raw = _view(1.2, 0.50)
        canonical = _view(1.18, 0.51)
        canonical["structural_zero_cells"]["actor_1|starter_true"] = 1
        gates = partition_gates(raw, canonical)
        self.assertFalse(gates["structural_zero_cells"])
        self.assertFalse(gates["passed"])

    def test_reproducible_view_ignores_only_resources_and_time(self):
        repetition = {
            "repetition_contract": "v1",
            "initial_state_sha256": "a" * 64,
            "arms": {
                "raw": {
                    "state_sha256": "b" * 64,
                    "elapsed_seconds": 1.0,
                    "peak_cuda_bytes": 10,
                },
                "canonical": {
                    "state_sha256": "c" * 64,
                    "elapsed_seconds": 2.0,
                    "peak_cuda_bytes": 20,
                },
            },
            "control": {"raw": _view(1.2, 0.5), "canonical": _view(1.1, 0.6)},
            "control_gates": {"passed": True},
        }
        second = copy.deepcopy(repetition)
        second["arms"]["raw"]["elapsed_seconds"] = 9.0
        self.assertEqual(reproducible_view(repetition), reproducible_view(second))
        second["arms"]["raw"]["state_sha256"] = "d" * 64
        self.assertNotEqual(reproducible_view(repetition), reproducible_view(second))


if __name__ == "__main__":
    unittest.main()
