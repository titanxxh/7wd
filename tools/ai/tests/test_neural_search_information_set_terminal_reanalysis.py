from __future__ import annotations

import unittest
from unittest.mock import patch

import numpy as np

from tools.ai.neural_search import information_set_terminal_reanalysis as terminal


def _root(
    partition: str,
    generation: int,
    pair_index: int,
    advantage: float,
    actor: int,
) -> terminal.ReanalyzedRoot:
    chosen = 30 if advantage > 0.0 else 10 if advantage < 0.0 else 20
    returns = (
        (-1, -1, -1, -1),
        (-1, 0, 0, 1),
        (1, 1, 1, 1),
    )
    return terminal.ReanalyzedRoot(
        partition=partition,
        generation=generation,
        pair_index=pair_index,
        seat_swap=(generation + pair_index) % 2,
        decision_index=10 + generation,
        branching_index=3,
        actor=actor,
        age=generation - 1,
        chosen_action=chosen,
        actions=(10, 20, 30),
        visits=(64, 128, 64),
        terminal_returns=returns,
        terminal_reasons=tuple(
            ("military", "science", "political", "civilian")
            for _ in range(3)
        ),
        action_families=(0, 1, 2),
        advantage=advantage,
        source_terminal_reason="civilian",
        v33_score=(-0.5, 0.0, 0.5),
        unique_worlds=4,
        repeated_quantiles=0,
    )


def _partition(name: str) -> terminal.ReanalysisPartition:
    roots = tuple(
        _root(name, generation, 0, advantage, generation % 2)
        for generation, advantage in zip(
            terminal.GENERATIONS, (1.0, -1.0, 0.0, 1.0)
        )
    )
    with (
        patch.dict(terminal.EXPECTED_PARTITION_ROOTS, {name: 4}),
        patch.dict(terminal.EXPECTED_DISCORDANT_ROOTS, {name: 3}),
    ):
        return terminal.build_partition(name, roots)


class InformationSetTerminalReanalysisTest(unittest.TestCase):
    def test_splitmix_and_source_chance_match_cpp_vectors(self):
        self.assertEqual(terminal.splitmix64(0), 0xE220A8397B1DCDaf)
        self.assertEqual(terminal.splitmix64(1), 0x910A2DEC89025CC1)
        self.assertEqual(
            terminal.source_chance_word(30_000, 0, 0, [1, 2, 3]),
            0x22358A048A7E578F,
        )
        self.assertEqual(terminal.sample_index([0.2, 0.3, 0.5], 0.2), 1)
        self.assertEqual(terminal.sample_index([0.2, 0.3, 0.5], 0.5), 2)

    def test_terminal_chance_is_action_free_and_domain_separated(self):
        arguments = dict(
            generation=1,
            pair_index=2,
            quantile_index=3,
            chance_ordinal=4,
            semantic_scope_id=5,
            invocation_index=6,
            sorted_candidate_ids=[1, 7, 12],
        )
        self.assertEqual(
            terminal.terminal_chance_word(**arguments), 0x22D88E04AF308A31
        )
        self.assertNotEqual(
            terminal.terminal_chance_word(**arguments),
            terminal.source_chance_word(terminal.RUN_SEED, 5, 6, [1, 7, 12]),
        )
        changed = dict(arguments)
        changed["chance_ordinal"] = 5
        self.assertNotEqual(
            terminal.terminal_chance_word(**arguments),
            terminal.terminal_chance_word(**changed),
        )

    def test_root_selection_depends_only_on_frozen_identity(self):
        self.assertEqual(terminal.select_root_decision(1, 7, 0, [0, 1, 2, 3]), 0)
        self.assertEqual(
            terminal.select_root_decision(1, 7, 0, [5, 7, 11, 19, 23]), 11
        )
        # Outcome, value, and information payloads are intentionally absent
        # from this selector API.
        with self.assertRaises(terminal.TerminalReanalysisError):
            terminal.select_root_decision(1, 7, 0, [])

    def test_behavior_uses_v33_early_and_late_temperatures(self):
        early = terminal.behavior_probability([64, 128, 64], 23)
        late = terminal.behavior_probability([64, 128, 64], 24)
        np.testing.assert_allclose(early, [0.25, 0.5, 0.25], atol=0.0)
        np.testing.assert_allclose(late, [1 / 18, 16 / 18, 1 / 18])
        np.testing.assert_array_equal(
            terminal.behavior_probability([0, 256, 0], 0), [0.0, 1.0, 0.0]
        )

    def test_partition_scale_and_evaluation_preserve_zero_support(self):
        data = _partition("tiny")
        with (
            patch.dict(terminal.EXPECTED_PARTITION_ROOTS, {"tiny": 4}),
            patch.dict(terminal.EXPECTED_DISCORDANT_ROOTS, {"tiny": 3}),
        ):
            scale, fit = terminal.fit_tilt_scale(data)
            report, arrays = terminal.evaluate_partition(
                data, scale=scale, v33_scale=scale
            )
        self.assertAlmostEqual(fit["update_macro_kl"], terminal.TARGET_KL)
        self.assertGreater(report["macro_gain"], 0.0)
        self.assertEqual(report["supported_q_range_positive_fraction"], 1.0)
        self.assertEqual(report["maximum_concordant_absolute_gain"], 0.0)
        self.assertTrue(np.all(arrays["gain"][data.advantage != 0.0] > 0.0))

        zero_support_root = terminal.ReanalyzedRoot(
            **{
                **_root("tiny", 1, 0, 1.0, 0).__dict__,
                "visits": (0, 256, 0),
                "chosen_action": 20,
            }
        )
        with (
            patch.dict(terminal.EXPECTED_PARTITION_ROOTS, {"tiny": 1}),
            patch.dict(terminal.EXPECTED_DISCORDANT_ROOTS, {"tiny": 1}),
        ):
            supported = terminal.build_partition("tiny", (zero_support_root,))
            view = terminal.tilt_probabilities(supported, supported.q_value, 1.0)
        np.testing.assert_array_equal(
            view["candidate_probability"], [0.0, 1.0, 0.0]
        )
        self.assertTrue(view["missed_better_action"][0])

    def test_partition_accepts_the_exact_four_quantile_q_lattice(self):
        root = terminal.ReanalyzedRoot(
            **{
                **_root("tiny", 1, 0, 1.0, 0).__dict__,
                "terminal_returns": (
                    (-1, -1, -1, 0),
                    (-1, 0, 0, 0),
                    (0, 0, 0, 1),
                ),
            }
        )
        with (
            patch.dict(terminal.EXPECTED_PARTITION_ROOTS, {"tiny": 1}),
            patch.dict(terminal.EXPECTED_DISCORDANT_ROOTS, {"tiny": 1}),
        ):
            data = terminal.build_partition("tiny", (root,))
        np.testing.assert_array_equal(data.q_value, [-0.75, -0.25, 0.25])
        self.assertEqual(
            terminal.TERMINAL_Q_LATTICE,
            (-1.0, -0.75, -0.5, -0.25, 0.0, 0.25, 0.5, 0.75, 1.0),
        )

    def test_partition_supports_a_frozen_calibration_subset(self):
        roots = (
            _root("update", 1, 0, 1.0, 0),
            _root("update", 2, 1, 0.0, 1),
        )
        data = terminal.build_partition(
            "update",
            roots,
            expected_roots=2,
            expected_discordant_roots=None,
        )
        self.assertEqual(data.expected_roots, 2)
        self.assertIsNone(data.expected_discordant_roots)
        terminal.validate_partition(data)

    def test_combined_bootstrap_is_reproducible(self):
        control = _partition("control")
        audit = _partition("audit")
        with (
            patch.dict(
                terminal.EXPECTED_PARTITION_ROOTS,
                {"control": 4, "audit": 4},
            ),
            patch.dict(
                terminal.EXPECTED_DISCORDANT_ROOTS,
                {"control": 3, "audit": 3},
            ),
        ):
            scale, _ = terminal.fit_tilt_scale(control)
            _, control_arrays = terminal.evaluate_partition(
                control, scale=scale, v33_scale=scale
            )
            _, audit_arrays = terminal.evaluate_partition(
                audit, scale=scale, v33_scale=scale
            )
            first = terminal.combine_evaluations(control_arrays, audit_arrays)
            second = terminal.combine_evaluations(control_arrays, audit_arrays)
        self.assertEqual(first, second)
        self.assertGreater(first["bootstrap_95"][0], 0.0)

    def test_development_gates_enforce_every_frozen_threshold(self):
        partition = {
            "macro_gain": 0.002,
            "macro_kl": 0.002,
            "supported_q_range_positive_fraction": 0.75,
            "teacher_argmax_family_max_fraction": 0.5,
            "actors": {
                "0": {"macro_gain": 0.002},
                "1": {"macro_gain": 0.002},
            },
            "generations": {
                str(value): {"macro_gain": 0.002}
                for value in terminal.GENERATIONS
            },
        }
        combined = {
            "macro_gain": 0.002,
            "bootstrap_95": [0.001, 0.003],
            "improvement_over_v33": 0.0003,
            "discordant_roots": 88,
            "positive_discordant_fraction": 0.60,
            "maximum_concordant_absolute_gain": 0.0,
            "argmax_changed_fraction": 0.05,
        }
        gates = terminal.development_gates(
            update=partition,
            control=partition,
            audit=partition,
            combined=combined,
            update_kl=terminal.TARGET_KL,
            reproducible=True,
            integrity=True,
            within_deadline=True,
            first_progress_within_deadline=True,
        )
        self.assertTrue(gates["passed"])
        combined["improvement_over_v33"] = 0.000249
        gates = terminal.development_gates(
            update=partition,
            control=partition,
            audit=partition,
            combined=combined,
            update_kl=terminal.TARGET_KL,
            reproducible=True,
            integrity=True,
            within_deadline=True,
            first_progress_within_deadline=True,
        )
        self.assertFalse(gates["improvement_over_v33"])
        self.assertFalse(gates["passed"])

    def test_reproducible_view_drops_only_runtime_fields(self):
        report = {
            "repetition": 1,
            "elapsed_seconds": 3.0,
            "first_progress_seconds": 1.0,
            "peak_cuda_bytes": 10,
            "peak_rss_kib": 20,
            "progress_events": [{"elapsed_seconds": 1.0}],
            "semantic_hash": "kept",
        }
        self.assertEqual(
            terminal.reproducible_view(report), {"semantic_hash": "kept"}
        )


if __name__ == "__main__":
    unittest.main()
