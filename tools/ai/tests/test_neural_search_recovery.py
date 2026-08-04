import copy
import unittest

import torch
from torch import nn

from tools.ai.neural_search.recovery import (
    CONFIRMATION_EVALUATION_SET,
    CONFIRMATION_ROOT_COUNT,
    CONFIRMATION_ROOT_START,
    PROFILE_BY_ID,
    PROFILES,
    RETRY_CONFIRMATION_EVALUATION_SET,
    RETRY_CONFIRMATION_ROOT_COUNT,
    RETRY_CONFIRMATION_ROOT_START,
    RETRY_SCREEN_EVALUATION_SET,
    RETRY_SCREEN_ROOT_COUNT,
    RETRY_SCREEN_ROOT_START,
    SCREEN_EVALUATION_SET,
    SCREEN_ROOT_COUNT,
    SCREEN_ROOT_START,
    RecoveryError,
    final_verdict,
    outcome_kl_step,
    select_screen_profile,
)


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


def one_step_report(seat_zero_wins, seat_one_wins):
    games = []
    for offset in range(CONFIRMATION_ROOT_COUNT):
        games.append(
            {
                "root_seed": CONFIRMATION_ROOT_START + offset,
                "candidate_seat": 0,
                "candidate_score": float(offset < seat_zero_wins),
            }
        )
        games.append(
            {
                "root_seed": CONFIRMATION_ROOT_START + offset,
                "candidate_seat": 1,
                "candidate_score": float(offset < seat_one_wins),
            }
        )
    return {"opponent_policy_hash": "one-step", "games": games}


class TinyPolicy(nn.Module):
    def __init__(self):
        super().__init__()
        self.policy = nn.Linear(3, 4)
        self.value = nn.Linear(1, 1)
        nn.init.zeros_(self.value.weight)
        nn.init.zeros_(self.value.bias)

    def forward(self, information, legal_mask):
        logits = self.policy(information)
        logits = torch.where(legal_mask, logits, torch.full_like(logits, -1e9))
        value = torch.tanh(self.value(information[:, :1])).squeeze(1)
        return logits, value


class NeuralSearchRecoveryTest(unittest.TestCase):
    def test_frozen_root_contract(self):
        self.assertEqual(SCREEN_EVALUATION_SET, "learner-recovery-v1-screen")
        self.assertEqual((SCREEN_ROOT_START, SCREEN_ROOT_COUNT), (50928, 16))
        self.assertEqual(
            CONFIRMATION_EVALUATION_SET,
            "learner-recovery-v1-confirmation",
        )
        self.assertEqual(
            (CONFIRMATION_ROOT_START, CONFIRMATION_ROOT_COUNT),
            (51056, 32),
        )
        self.assertEqual(RETRY_SCREEN_EVALUATION_SET, "learner-recovery-v2-screen")
        self.assertEqual(
            (RETRY_SCREEN_ROOT_START, RETRY_SCREEN_ROOT_COUNT), (51200, 16)
        )
        self.assertEqual(
            RETRY_CONFIRMATION_EVALUATION_SET,
            "learner-recovery-v2-confirmation",
        )
        self.assertEqual(
            (RETRY_CONFIRMATION_ROOT_START, RETRY_CONFIRMATION_ROOT_COUNT),
            (51328, 32),
        )

    def test_outcome_step_keeps_value_head_frozen(self):
        torch.manual_seed(7)
        model = TinyPolicy()
        reference = copy.deepcopy(model)
        optimizer = torch.optim.AdamW(model.parameters(), lr=1e-4)
        value_before = copy.deepcopy(model.value.state_dict())
        demo_information = torch.tensor([[1.0, 0.0, -1.0]])
        demo_mask = torch.tensor([[True, True, False, False]])
        expert_action = torch.tensor([1], dtype=torch.long)
        self_information = torch.tensor(
            [[1.0, 1.0, 0.0], [0.0, 1.0, -1.0], [-1.0, 0.0, 1.0]]
        )
        self_mask = torch.tensor(
            [
                [True, True, False, False],
                [True, False, True, False],
                [False, True, True, False],
            ]
        )
        visits = torch.tensor(
            [[0.75, 0.25, 0.0, 0.0], [0.25, 0.0, 0.75, 0.0], [0.0, 0.5, 0.5, 0.0]]
        )
        returns = torch.tensor([1.0, -1.0, 0.0])

        metric = outcome_kl_step(
            model,
            reference,
            optimizer,
            demo_information,
            demo_mask,
            expert_action,
            self_information,
            self_mask,
            visits,
            returns,
            profile=PROFILE_BY_ID["signed-kl1"],
        )

        self.assertEqual(model.value.state_dict(), value_before)
        self.assertEqual(metric.reference_kl, 0.0)
        self.assertTrue(torch.isfinite(torch.tensor(metric.total_loss)))

    def test_invalid_terminal_return_is_rejected(self):
        model = TinyPolicy()
        reference = copy.deepcopy(model)
        optimizer = torch.optim.AdamW(model.parameters(), lr=1e-4)
        with self.assertRaisesRegex(RecoveryError, "terminal returns"):
            outcome_kl_step(
                model,
                reference,
                optimizer,
                torch.zeros((1, 3)),
                torch.ones((1, 4), dtype=torch.bool),
                torch.tensor([0], dtype=torch.long),
                torch.zeros((3, 3)),
                torch.ones((3, 4), dtype=torch.bool),
                torch.full((3, 4), 0.25),
                torch.tensor([1.0, -0.5, 0.0]),
                profile=PROFILE_BY_ID["winner-kl1"],
            )

    def test_screen_selection_uses_frozen_tie_break(self):
        reports = {
            profile.profile_id: summary(0.50, 0.50, 0.50)
            for profile in PROFILES
        }
        self.assertEqual(select_screen_profile(reports), "signed-kl2")
        reports["winner-kl1"] = summary(0.5625, 0.625, 0.50)
        self.assertEqual(select_screen_profile(reports), "winner-kl1")

    def test_screen_can_select_nothing(self):
        reports = {
            profile.profile_id: summary(0.46875, 0.4375, 0.50)
            for profile in PROFILES
        }
        self.assertIsNone(select_screen_profile(reports))

    def test_go_requires_direct_and_one_step_gates(self):
        verdict = final_verdict(
            direct=summary(0.53125, 0.5, 0.5625),
            g0_vs_one_step=one_step_report(12, 14),
            selected_vs_one_step=one_step_report(13, 14),
        )
        self.assertEqual(verdict.verdict, "GO")
        self.assertTrue(verdict.direct_gate)
        self.assertTrue(verdict.one_step_gate)

    def test_one_step_seat_regression_is_no_go(self):
        verdict = final_verdict(
            direct=summary(0.53125, 0.5, 0.5625),
            g0_vs_one_step=one_step_report(12, 14),
            selected_vs_one_step=one_step_report(14, 12),
        )
        self.assertEqual(verdict.verdict, "NO-GO")
        self.assertTrue(verdict.direct_gate)
        self.assertFalse(verdict.one_step_gate)
        self.assertEqual(verdict.one_step_delta.by_seat, (0.0625, -0.0625))


if __name__ == "__main__":
    unittest.main()
