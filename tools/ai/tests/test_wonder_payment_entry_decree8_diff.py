import unittest
from pathlib import Path

from tools.ai.rule_diff import CppAdapter, PhpAdapter


ROOT = Path(__file__).resolve().parents[3]
SEED_36_PREFIX = (
    "select_wonder(wonderId=11)",
    "select_wonder(wonderId=12)",
    "select_wonder(wonderId=5)",
    "select_wonder(wonderId=13)",
    "choose_conspiracy(conspiracyId=9)",
    "choose_conspire_remnant_position(top=0)",
    "select_wonder(wonderId=1)",
    "select_wonder(wonderId=4)",
    "discard_building(buildingId=76)",
    "discard_building(buildingId=77)",
    "choose_and_place_divinity(divinityId=13,space=1)",
    "discard_building(buildingId=3)",
    "discard_building(buildingId=8)",
    "discard_building(buildingId=16)",
    "construct_wonder(buildingId=23,wonderId=6)",
    "choose_progress_token_from_box(progressTokenId=3)",
)


def material(state, kind, material_id):
    return next(
        item
        for item in state["materials"]
        if item["kind"] == kind and item["id"] == material_id
    )


class WonderPaymentEntryDecree8DiffTest(unittest.TestCase):
    def assert_synced(self, php, cpp, message=""):
        self.assertEqual(php.chance_cursor, cpp.chance_cursor, message)
        self.assertEqual(php.canonical_state(), cpp.canonical_state(), message)
        self.assertEqual(php.legal_actions(), cpp.legal_actions(), message)
        for player in range(2):
            self.assertEqual(php.observe(player), cpp.observe(player), message)

    def apply_synced(self, php, cpp, action, message=""):
        self.assert_synced(php, cpp, message)
        self.assertIn(action, php.legal_actions(), message)
        events = php.apply_action(action)
        cpp.apply_action(action, events)
        self.assert_synced(php, cpp, message)

    def test_seed36_decree8_equivalent_payment_enters_wonder_chain_without_choice(self):
        php = PhpAdapter(ROOT).start_recording(36)
        cpp = CppAdapter().start(php.chance_tape)
        try:
            for step, action in enumerate(SEED_36_PREFIX):
                self.apply_synced(php, cpp, action, f"seed=36 prefix={step}")

            state = php.canonical_state()
            self.assertEqual(material(state, "progress_token", 3)["owner"], 1)
            decree = material(state, "decree", 8)
            self.assertEqual(decree["position"], 11)
            self.assertIn("face_up", decree["flags"])

            self.apply_synced(
                php,
                cpp,
                "construct_building(buildingId=75)",
                "seed=36 Senator",
            )
            self.apply_synced(
                php,
                cpp,
                "place_influence(chamber=1)",
                "seed=36 control Decree 8",
            )
            state = php.canonical_state()
            self.assertEqual(state["senate_influence"][0][0], 1)
            self.assertEqual(state["senate_influence"][1][0], 0)

            self.apply_synced(
                php,
                cpp,
                "discard_building(buildingId=1)",
                "seed=36 opponent discard",
            )
            self.apply_synced(
                php,
                cpp,
                "choose_and_place_divinity(divinityId=1,space=2)",
                "seed=36 resolve reveal",
            )

            action = "construct_wonder(buildingId=14,wonderId=1)"
            before = php.canonical_state()
            self.assertEqual(before["phase"], "player_turn")
            self.assertEqual(before["actor"], 0)
            self.assertEqual(material(before, "progress_token", 3)["owner"], 1)
            self.assertIn("face_up", material(before, "decree", 8)["flags"])
            self.assertEqual(before["senate_influence"][0][0], 1)
            self.assertEqual(before["senate_influence"][1][0], 0)
            self.assertIn(action, php.legal_actions())
            family, data = php._decode_action(action)
            snapshot = php.response["snapshot"]
            options = php._request(
                {
                    "type": "payment_options",
                    "snapshot": snapshot,
                    "viewerId": snapshot["activePlayerId"],
                    "action": family["controller"],
                    "data": data,
                }
            )
            self.assertEqual(options["options"], [])
            self.assertEqual(options["snapshot"], snapshot)
            self.assertEqual(options["chanceCursor"], php.chance_cursor)

            self.apply_synced(php, cpp, action, "seed=36 build W01")
            after = php.canonical_state()
            self.assertNotEqual(after["phase"], "choose_payment_plan")
            self.assertFalse(
                any(
                    candidate.startswith("choose_payment_symbol(")
                    for candidate in php.legal_actions()
                )
            )
            self.assertEqual(before["players"][0]["coins"] - after["players"][0]["coins"], 6)
            self.assertEqual(after["players"][1]["coins"] - before["players"][1]["coins"], 6)
            self.assertEqual(
                after["players"][0]["score_categories"][5]
                - before["players"][0]["score_categories"][5],
                9,
            )
            self.assertIn("constructed", material(after, "wonder", 1)["flags"])
            foundation = material(after, "building", 14)
            self.assertEqual(foundation["zone"], "wonder_foundation")
            self.assertEqual(foundation["position"], 1)
            self.assertEqual(foundation["owner"], 0)
            self.assertEqual(after["phase"], "player_turn")
            self.assertEqual(after["actor"], 1)
        finally:
            php.close()


if __name__ == "__main__":
    unittest.main()
