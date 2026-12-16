import copy
import unittest

from tools.ai.replay_migration_evidence import (
    _select_sample,
    _semantic_hash,
    _without_capture_time,
)


class ReplayMigrationEvidenceTest(unittest.TestCase):
    def test_sample_is_deterministic_and_balances_quartiles(self):
        records = []
        terminals = ("civilian", "military", "scientific", "political", "draw")
        for index in range(160):
            records.append(
                {
                    "game_id": f"game-{index:03d}",
                    "group_id": f"group-{index:03d}",
                    "terminal": terminals[index % len(terminals)],
                    "time_bin": index % 4,
                    "size_bin": (index // 4) % 4,
                }
            )
        selected, targets = _select_sample(records)
        repeated, repeated_targets = _select_sample(list(reversed(records)))
        self.assertEqual([row["game_id"] for row in selected], [row["game_id"] for row in repeated])
        self.assertEqual(targets, repeated_targets)
        self.assertEqual(len(selected), 64)
        self.assertEqual(len({row["group_id"] for row in selected}), 64)
        self.assertEqual({row["time_bin"] for row in selected}, {0, 1, 2, 3})
        self.assertEqual({row["size_bin"] for row in selected}, {0, 1, 2, 3})

    def test_only_capture_time_is_removed_from_semantic_comparison(self):
        original = {"source": {"captured_at": "first", "table_id": 1}, "payload": [1, 2]}
        recaptured = copy.deepcopy(original)
        recaptured["source"]["captured_at"] = "second"
        self.assertEqual(
            _semantic_hash(_without_capture_time(original)),
            _semantic_hash(_without_capture_time(recaptured)),
        )
        recaptured["payload"].append(3)
        self.assertNotEqual(
            _semantic_hash(_without_capture_time(original)),
            _semantic_hash(_without_capture_time(recaptured)),
        )


if __name__ == "__main__":
    unittest.main()
