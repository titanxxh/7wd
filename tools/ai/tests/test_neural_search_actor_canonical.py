import tempfile
import unittest
from pathlib import Path

import torch

from tools.ai.neural_search.actor_canonical import (
    CANONICALIZATION_CONTRACT_SHA256,
    EVENT_WIDTH,
    HEADER_WIDTH,
    MATERIAL_COUNT,
    MAX_VISIBLE_EVENTS,
    MODEL_ARCHITECTURE,
    OBSERVATION_SIZE,
    PLACEMENT_WIDTH,
    ActorCanonicalDenseResMlp,
    DensePolicyTrainingAdapter,
    canonicalize_actor_input,
    export_torchscript,
)
from tools.ai.neural_search.bundle import ACTION_COUNT, INFORMATION_STATE_SIZE
from tools.ai.neural_search.model import DenseResMlp


class ActorCanonicalInputTest(unittest.TestCase):
    def _synthetic_information(self):
        information = torch.arange(
            2 * INFORMATION_STATE_SIZE, dtype=torch.float32
        ).reshape(2, INFORMATION_STATE_SIZE)
        information[0, 2] = 1
        information[1, 2] = 2
        information[:, 4] = torch.tensor([5, 6])
        for index in (7, 8, 13, 37):
            information[:, index] = torch.tensor([4, 5])
        information[:, 14:18] = torch.tensor(
            [[11, 12, 13, 14], [21, 22, 23, 24]], dtype=torch.float32
        )
        information[:, 22:36] = torch.arange(
            2 * 14, dtype=torch.float32
        ).reshape(2, 14) + 100
        for index in range(32):
            information[0, 43 + 3 * index] = 5
            information[1, 43 + 3 * index] = 5 if index % 2 else 6

        placements = information[:, HEADER_WIDTH:OBSERVATION_SIZE].reshape(
            2, MATERIAL_COUNT, PLACEMENT_WIDTH
        )
        placements[:, :, 4] = 1
        placements[0, :3, 4] = torch.tensor([2, 3, 1])
        placements[1, :3, 4] = torch.tensor([2, 3, 1])

        events = information[:, OBSERVATION_SIZE:].reshape(
            2, MAX_VISIBLE_EVENTS, EVENT_WIDTH
        )
        events[:, :, 2] = 3
        events[:, :, 12] = 1
        events[0, :3, 2] = torch.tensor([4, 5, 3])
        events[1, :3, 2] = torch.tensor([4, 5, 3])
        events[0, :3, 12] = torch.tensor([2, 3, 1])
        events[1, :3, 12] = torch.tensor([2, 3, 1])
        return information

    def test_contract_dimensions_and_identity_are_frozen(self):
        self.assertEqual(INFORMATION_STATE_SIZE, 18_134)
        self.assertEqual(HEADER_WIDTH, 138)
        self.assertEqual(MATERIAL_COUNT, 183)
        self.assertEqual(PLACEMENT_WIDTH, 6)
        self.assertEqual(OBSERVATION_SIZE, 1_236)
        self.assertEqual(EVENT_WIDTH, 14)
        self.assertEqual(MAX_VISIBLE_EVENTS, 1_207)
        self.assertEqual(
            CANONICALIZATION_CONTRACT_SHA256,
            "1e09338517a17af0f9e7ded4edb058eac819e7f4ca979567ad9d8859e51bfef4",
        )
        self.assertEqual(MODEL_ARCHITECTURE, "actor-canonical-dense-resmlp-v1")

    def test_player_zero_is_an_exact_no_op_and_source_is_unchanged(self):
        source = self._synthetic_information()
        before = source.clone()
        actual = canonicalize_actor_input(source)
        self.assertTrue(torch.equal(actual[0], source[0]))
        self.assertTrue(torch.equal(source, before))
        self.assertNotEqual(actual.data_ptr(), source.data_ptr())

    def test_player_one_swaps_every_frozen_header_field(self):
        source = self._synthetic_information()
        actual = canonicalize_actor_input(source)
        self.assertEqual(float(actual[1, 2]), 1)
        self.assertEqual(float(actual[1, 4]), 5)
        for index in (7, 8, 13, 37):
            self.assertEqual(float(actual[1, index]), 4)
        self.assertEqual(actual[1, 14:18].tolist(), [22, 21, 24, 23])
        for left, right in (
            (22, 28),
            (23, 29),
            (24, 30),
            (25, 31),
            (26, 32),
            (27, 33),
            (34, 35),
        ):
            self.assertEqual(actual[1, left], source[1, right])
            self.assertEqual(actual[1, right], source[1, left])
        for index in range(32):
            expected = 6 if index % 2 else 5
            self.assertEqual(float(actual[1, 43 + 3 * index]), expected)

    def test_player_one_swaps_placement_and_event_codes_only(self):
        source = self._synthetic_information()
        actual = canonicalize_actor_input(source)
        source_placements = source[1, HEADER_WIDTH:OBSERVATION_SIZE].reshape(
            MATERIAL_COUNT, PLACEMENT_WIDTH
        )
        actual_placements = actual[1, HEADER_WIDTH:OBSERVATION_SIZE].reshape(
            MATERIAL_COUNT, PLACEMENT_WIDTH
        )
        self.assertEqual(actual_placements[:3, 4].tolist(), [3, 2, 1])
        self.assertTrue(
            torch.equal(actual_placements[:, :4], source_placements[:, :4])
        )
        self.assertTrue(
            torch.equal(actual_placements[:, 5], source_placements[:, 5])
        )
        source_events = source[1, OBSERVATION_SIZE:].reshape(
            MAX_VISIBLE_EVENTS, EVENT_WIDTH
        )
        actual_events = actual[1, OBSERVATION_SIZE:].reshape(
            MAX_VISIBLE_EVENTS, EVENT_WIDTH
        )
        self.assertEqual(actual_events[:3, 2].tolist(), [5, 4, 3])
        self.assertEqual(actual_events[:3, 12].tolist(), [3, 2, 1])
        preserved = [index for index in range(EVENT_WIDTH) if index not in (2, 12)]
        self.assertTrue(
            torch.equal(actual_events[:, preserved], source_events[:, preserved])
        )

    def test_transform_is_idempotent_and_preserves_dtype(self):
        source = self._synthetic_information().to(torch.float64)
        once = canonicalize_actor_input(source)
        twice = canonicalize_actor_input(once)
        self.assertTrue(torch.equal(once, twice))
        self.assertEqual(once.dtype, source.dtype)
        self.assertEqual(once.device, source.device)

    def test_shape_mismatch_is_rejected(self):
        with self.assertRaisesRegex(ValueError, "shape differs"):
            canonicalize_actor_input(torch.zeros((1, INFORMATION_STATE_SIZE - 1)))
        with self.assertRaisesRegex(ValueError, "shape differs"):
            canonicalize_actor_input(torch.zeros(INFORMATION_STATE_SIZE))

    def test_wrapper_has_identical_backbone_and_preserves_legal_mask(self):
        torch.manual_seed(19)
        raw = DenseResMlp().eval()
        canonical = ActorCanonicalDenseResMlp().eval()
        canonical.backbone.load_state_dict(raw.state_dict())
        information = self._synthetic_information()
        legal = torch.zeros((2, ACTION_COUNT), dtype=torch.bool)
        legal[0, [0, 7, 19]] = True
        legal[1, [1, 8, 20]] = True
        before = legal.clone()
        logits, values = canonical(information, legal)
        self.assertTrue(torch.equal(legal, before))
        self.assertTrue(torch.all(logits[~legal] == -1.0e9))
        self.assertTrue(torch.all(torch.isfinite(logits[legal])))
        self.assertTrue(torch.all(values == 0))
        self.assertEqual(
            sum(parameter.numel() for parameter in canonical.parameters()),
            sum(parameter.numel() for parameter in raw.parameters()),
        )

    def test_policy_training_adapter_excludes_value_head_from_gradient(self):
        torch.manual_seed(21)
        backbone = DenseResMlp()
        adapter = DensePolicyTrainingAdapter(backbone, canonical=True)
        information = self._synthetic_information()
        legal = torch.zeros((2, ACTION_COUNT), dtype=torch.bool)
        legal[:, [0, 18, 91]] = True
        action = torch.tensor([0, 18], dtype=torch.long)
        expected = ActorCanonicalDenseResMlp()
        expected.backbone.load_state_dict(backbone.state_dict())
        expected_logits, _ = expected(information, legal)
        logits, values = adapter(information, legal)
        self.assertTrue(torch.equal(logits, expected_logits))
        self.assertTrue(torch.all(values == 0))
        torch.nn.functional.cross_entropy(logits, action).backward()
        self.assertTrue(
            all(parameter.grad is None for parameter in backbone.value.parameters())
        )
        self.assertTrue(
            any(parameter.grad is not None for parameter in backbone.policy.parameters())
        )

    def test_eager_torchscript_and_compiled_outputs_are_exact(self):
        torch.manual_seed(23)
        model = ActorCanonicalDenseResMlp().eval()
        information = self._synthetic_information()
        legal = torch.zeros((2, ACTION_COUNT), dtype=torch.bool)
        legal[:, [0, 18, 91]] = True
        eager = model(information, legal)
        scripted = torch.jit.script(model)
        scripted_output = scripted(information, legal)
        compiled = torch.compile(model, backend="eager", fullgraph=True)
        compiled_output = compiled(information, legal)
        for expected, actual in (
            (eager, scripted_output),
            (eager, compiled_output),
        ):
            self.assertTrue(torch.equal(expected[0], actual[0]))
            self.assertTrue(torch.equal(expected[1], actual[1]))

    def test_torchscript_file_round_trip_is_exact(self):
        torch.manual_seed(29)
        model = ActorCanonicalDenseResMlp().eval()
        information = self._synthetic_information()
        legal = torch.ones((2, ACTION_COUNT), dtype=torch.bool)
        expected = model(information, legal)
        with tempfile.TemporaryDirectory() as directory:
            path = export_torchscript(model, Path(directory) / "policy.ts")
            actual = torch.jit.load(str(path))(information, legal)
        self.assertTrue(torch.equal(expected[0], actual[0]))
        self.assertTrue(torch.equal(expected[1], actual[1]))

    def test_real_pyspiel_views_are_not_mutated_and_cover_both_actors(self):
        try:
            import pyspiel
        except ImportError:
            self.skipTest("pyspiel is not available on this focused test path")
        game = pyspiel.load_game("seven_wonders_duel")
        state = game.new_initial_state()
        seen = set()
        for _ in range(500):
            if state.is_terminal() or seen == {0, 1}:
                break
            if state.is_chance_node():
                state.apply_action(state.chance_outcomes()[0][0])
                continue
            actor = state.current_player()
            information_string = state.information_state_string(actor)
            official = torch.tensor(
                state.information_state_tensor(actor), dtype=torch.float32
            ).reshape(1, -1)
            official_before = official.clone()
            legal_before = tuple(state.legal_actions())
            canonical = canonicalize_actor_input(official)
            self.assertTrue(torch.equal(official, official_before))
            self.assertEqual(state.information_state_string(actor), information_string)
            self.assertEqual(tuple(state.legal_actions()), legal_before)
            self.assertEqual(int(canonical[0, 2].item()), 1)
            if actor == 0:
                self.assertTrue(torch.equal(canonical, official))
            else:
                self.assertTrue(torch.equal(canonicalize_actor_input(canonical), canonical))
            seen.add(actor)
            state.apply_action(legal_before[0])
        self.assertEqual(seen, {0, 1})


if __name__ == "__main__":
    unittest.main()
