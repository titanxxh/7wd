import unittest

from tools.ai.neural_search.crossfit_distillation import (
    EXPECTED_FROZEN_VALUE_STATE_SHA256,
    audit_gates,
    control_gates,
    partition_crossfit_bga_groups,
    partition_crossfit_pairs,
    select_endpoint,
)


def metric(nll, accuracy, kl=0.0, changed=0.0):
    return {
        "nll": nll,
        "accuracy": accuracy,
        "g0_legal_kl": kl,
        "argmax_changed": changed,
        "samples": 4096,
    }


def endpoint(update, *, eligible, teacher_nll, bga_nll):
    return {
        "update": update,
        "control": {
            "teacher": metric(teacher_nll, 0.5),
            "bga": metric(bga_nll, 0.6),
        },
        "control_gates": {"passed": eligible},
    }


class CrossfitPartitionTest(unittest.TestCase):
    def test_teacher_partition_excludes_history_and_keeps_pairs_disjoint(self):
        pairs = [
            {"pair_index": index, "root_seed": 10_000 + index} for index in range(128)
        ]
        historical = set(range(64))

        first = partition_crossfit_pairs(pairs, historical)
        second = partition_crossfit_pairs(pairs, historical)

        self.assertEqual(first, second)
        self.assertEqual(len(first["update"]), 32)
        self.assertEqual(len(first["control"]), 16)
        self.assertEqual(len(first["audit"]), 16)
        identities = [
            {pair["pair_index"] for pair in first[name]}
            for name in ("update", "control", "audit")
        ]
        self.assertFalse(identities[0] & identities[1])
        self.assertFalse(identities[0] & identities[2])
        self.assertFalse(identities[1] & identities[2])
        self.assertFalse(set().union(*identities) & historical)
        self.assertEqual(len(set().union(*identities)), 64)

    def test_bga_partition_has_historical_control_audit_and_update_layers(self):
        groups = [f"group-{index:04d}" for index in range(457)]

        first = partition_crossfit_bga_groups(groups)
        second = partition_crossfit_bga_groups(groups)

        self.assertEqual(first, second)
        self.assertEqual(
            {name: len(values) for name, values in first.items()},
            {"historical": 64, "control": 64, "audit": 64, "update": 265},
        )
        layers = [set(values) for values in first.values()]
        self.assertEqual(len(set().union(*layers)), 457)
        self.assertEqual(sum(len(layer) for layer in layers), 457)


class CrossfitEndpointTest(unittest.TestCase):
    def baseline(self):
        return {
            "teacher": metric(2.0, 0.25),
            "bga": metric(1.0, 0.60),
        }

    def candidate(self):
        return {
            "teacher": metric(1.98, 0.255, 0.01, 0.01),
            "bga": metric(1.002, 0.599, 0.01, 0.02),
        }

    def test_control_thresholds_are_inclusive_and_any_failure_rejects(self):
        gates = control_gates(self.baseline(), self.candidate(), value_frozen=True)
        self.assertTrue(gates["passed"])
        self.assertTrue(all(gates.values()))

        candidate = self.candidate()
        candidate["bga"]["nll"] = 1.002001
        gates = control_gates(self.baseline(), candidate, value_frozen=True)
        self.assertFalse(gates["bga_nll"])
        self.assertFalse(gates["passed"])

    def test_endpoint_ranking_uses_teacher_then_bga_then_earlier_update(self):
        trajectory = [
            endpoint(1, eligible=False, teacher_nll=1.8, bga_nll=1.0),
            endpoint(2, eligible=True, teacher_nll=1.9, bga_nll=1.001),
            endpoint(3, eligible=True, teacher_nll=1.8, bga_nll=1.002),
            endpoint(4, eligible=True, teacher_nll=1.8, bga_nll=1.001),
            endpoint(5, eligible=True, teacher_nll=1.8, bga_nll=1.001),
        ]

        self.assertEqual(select_endpoint(trajectory), 4)
        self.assertIsNone(select_endpoint(trajectory[:1]))

    def test_fresh_audit_uses_stricter_frozen_gates(self):
        audit = {
            "baseline": {
                "teacher": metric(2.0, 0.25),
                "bga": metric(1.0, 0.60),
            },
            "candidate": {
                "teacher": metric(1.98, 0.26, 0.02, 0.10),
                "bga": metric(1.005, 0.5975, 0.02, 0.02),
            },
            "value_state_sha256": EXPECTED_FROZEN_VALUE_STATE_SHA256,
        }

        gates = audit_gates(audit)

        self.assertTrue(gates["passed"])
        audit["candidate"]["teacher"]["accuracy"] = 0.259999
        self.assertFalse(audit_gates(audit)["passed"])


if __name__ == "__main__":
    unittest.main()
