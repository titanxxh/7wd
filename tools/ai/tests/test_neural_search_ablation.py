import copy
import unittest

import torch

from tools.ai.neural_search.ablation import (
    EXPECTED_WARM_START_MANIFEST_SHA256,
    PROFILES,
    AblationProfile,
    final_verdict,
    learner_ablation_step,
    select_screen_profile,
)
from tools.ai.neural_search.bundle import ACTION_COUNT, INFORMATION_STATE_SIZE
from tools.ai.neural_search.learner import build_learner_optimizer, learner_step
from tools.ai.neural_search.model import DenseResMlp
from tools.ai.neural_search.warmstart import semantic_state_sha256


def summary(overall, seat_zero, seat_one):
    return {
        "summary": {
            "paired_mean_score": overall,
            "by_seat": {
                "0": {"mean_score": seat_zero},
                "1": {"mean_score": seat_one},
            },
        }
    }


def one_step_report(seat_zero_wins, seat_one_wins, roots=32):
    games = []
    for offset in range(roots):
        games.append(
            {
                "root_seed": 50640 + offset,
                "candidate_seat": 0,
                "candidate_score": float(offset < seat_zero_wins),
            }
        )
        games.append(
            {
                "root_seed": 50640 + offset,
                "candidate_seat": 1,
                "candidate_score": float(offset < seat_one_wins),
            }
        )
    return {"opponent_policy_hash": "one-step", "games": games}


class LearnerAblationContractTest(unittest.TestCase):
    def test_profiles_are_the_frozen_two_by_two(self):
        self.assertEqual(
            EXPECTED_WARM_START_MANIFEST_SHA256,
            "7bbe64e005394874490e705734b996a6a2ad862d98a2d0fc0395b8a58393389f",
        )
        self.assertEqual(
            PROFILES,
            (
                AblationProfile("current", 0.25, 0.75, 1.0),
                AblationProfile("no-value", 0.25, 0.75, 0.0),
                AblationProfile("demo-heavy", 0.75, 0.25, 1.0),
                AblationProfile("demo-heavy-no-value", 0.75, 0.25, 0.0),
            ),
        )

    def _batch(self):
        generator = torch.Generator().manual_seed(20260803)
        demonstration_information = torch.randn(
            2, INFORMATION_STATE_SIZE, generator=generator
        )
        self_play_information = torch.randn(
            6, INFORMATION_STATE_SIZE, generator=generator
        )
        demonstration_mask = torch.zeros(2, ACTION_COUNT, dtype=torch.bool)
        self_play_mask = torch.zeros(6, ACTION_COUNT, dtype=torch.bool)
        demonstration_mask[:, [3, 11, 4505]] = True
        self_play_mask[:, [3, 11, 4505]] = True
        expert_action = torch.tensor([3, 11], dtype=torch.long)
        visits = torch.zeros(6, ACTION_COUNT)
        visits[:, 3] = 0.25
        visits[:, 11] = 0.75
        terminal_return = torch.tensor([1.0, -1.0, 1.0, -1.0, 1.0, -1.0])
        return (
            demonstration_information,
            demonstration_mask,
            expert_action,
            self_play_information,
            self_play_mask,
            visits,
            terminal_return,
        )

    def test_current_profile_exactly_matches_production_learner_step(self):
        torch.manual_seed(20260803)
        expected_model = DenseResMlp()
        actual_model = copy.deepcopy(expected_model)
        expected_optimizer = build_learner_optimizer(expected_model)
        actual_optimizer = build_learner_optimizer(actual_model)
        batch = self._batch()

        expected_metric = learner_step(
            expected_model, expected_optimizer, *batch
        )
        actual_metric = learner_ablation_step(
            actual_model,
            actual_optimizer,
            *batch,
            profile=PROFILES[0],
        )

        self.assertEqual(expected_metric, actual_metric)
        self.assertEqual(
            semantic_state_sha256(expected_model.state_dict()),
            semantic_state_sha256(actual_model.state_dict()),
        )
        self.assertEqual(
            semantic_state_sha256(expected_optimizer.state_dict()),
            semantic_state_sha256(actual_optimizer.state_dict()),
        )

    def test_no_value_profile_does_not_move_zero_value_head(self):
        torch.manual_seed(20260803)
        model = DenseResMlp()
        optimizer = build_learner_optimizer(model)
        before = {
            name: tensor.detach().clone()
            for name, tensor in model.value.state_dict().items()
        }

        learner_ablation_step(
            model,
            optimizer,
            *self._batch(),
            profile=PROFILES[1],
        )

        self.assertTrue(
            all(
                torch.equal(tensor, model.value.state_dict()[name])
                for name, tensor in before.items()
            )
        )

    def test_screen_selection_uses_frozen_gates_and_tie_break(self):
        reports = {
            "current": summary(0.50, 0.50, 0.50),
            "no-value": summary(0.5625, 0.625, 0.50),
            "demo-heavy": summary(0.5625, 0.50, 0.625),
            "demo-heavy-no-value": summary(0.53125, 0.625, 0.4374),
        }

        self.assertEqual(select_screen_profile(reports), "no-value")
        reports["no-value"] = summary(0.50, 0.50, 0.50)
        reports["demo-heavy"] = summary(0.50, 0.50, 0.50)
        self.assertIsNone(select_screen_profile(reports))

    def test_confirmation_requires_direct_and_onestep_gates(self):
        passed = final_verdict(
            direct=summary(0.53125, 0.53125, 0.53125),
            g0_vs_one_step=one_step_report(12, 11),
            selected_vs_one_step=one_step_report(13, 11),
        )
        self.assertEqual(passed.verdict, "GO")
        self.assertTrue(passed.direct_gate)
        self.assertTrue(passed.one_step_gate)

        failed = final_verdict(
            direct=summary(0.50, 0.50, 0.50),
            g0_vs_one_step=one_step_report(12, 12),
            selected_vs_one_step=one_step_report(11, 12),
        )
        self.assertEqual(failed.verdict, "NO-GO")
        self.assertFalse(failed.direct_gate)
        self.assertFalse(failed.one_step_gate)


if __name__ == "__main__":
    unittest.main()
