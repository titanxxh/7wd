import unittest

from tools.ai.audit_migrated_replays import (
    FORBIDDEN_POLICY_FIELDS,
    _distribution,
    _elo_distribution,
    _legacy_exposure,
    _policy_row,
)


class MigratedReplayAuditTest(unittest.TestCase):
    def test_policy_row_omits_value_terminal_and_source_labels(self):
        exported = _policy_row(
            "anonymous-game",
            {
                "source_digest": "private-source",
                "terminal": "civilian",
                "target_return": 1,
                "source_decision_index": 4,
                "information_state": [1, 2, 3],
                "legal_action_ids": [7, 9],
                "expert_action_id": 9,
                "actor": 1,
                "phase": 6,
                "age": 2,
                "subdecision": "actionConstructBuilding",
            },
        )

        self.assertFalse(FORBIDDEN_POLICY_FIELDS & set(exported))
        self.assertEqual(exported["expert_action_id"], 9)
        self.assertEqual(exported["game_id"], "anonymous-game")

    def test_payment_subdecision_is_not_an_expert_policy_sample(self):
        self.assertIsNone(
            _policy_row(
                "anonymous-game",
                {
                    "subdecision": "choose_payment_symbol",
                },
            )
        )

    def test_distribution_uses_stable_nearest_rank_indices(self):
        self.assertEqual(
            _distribution([5, 1, 4, 2, 3]),
            {
                "count": 5,
                "min": 1.0,
                "p25": 2.0,
                "median": 3.0,
                "p75": 4.0,
                "max": 5.0,
                "mean": 3.0,
            },
        )

    def test_legacy_exposure_counts_games_and_snapshot_groups(self):
        records = [
            {"legacy_exposure": "legacy_train", "group_id": "a"},
            {"legacy_exposure": "legacy_train", "group_id": "a"},
            {"legacy_exposure": "consumed_legacy_holdout", "group_id": "b"},
        ]

        self.assertEqual(
            _legacy_exposure(records),
            {
                "games": {
                    "consumed_legacy_holdout": 1,
                    "legacy_train": 2,
                },
                "snapshot_groups": {
                    "consumed_legacy_holdout": 1,
                    "legacy_train": 1,
                },
            },
        )

    def test_elo_distribution_reports_missing_source_rows(self):
        report = _elo_distribution(
            [
                {"elo_low": 1801, "elo_high": 2000},
                {"elo_low": None, "elo_high": None},
            ]
        )

        self.assertEqual(report["missing_games"], 1)
        self.assertEqual(report["lower_rated_player"]["count"], 1)


if __name__ == "__main__":
    unittest.main()
