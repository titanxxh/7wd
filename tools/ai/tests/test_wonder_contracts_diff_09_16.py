import unittest
from pathlib import Path

from tools.ai.rule_diff import CppAdapter, PhpAdapter, profile_trace, wonder_trace
from tools.ai.run_rule_diff import record_trace, replay_trace


ROOT = Path(__file__).resolve().parents[3]


class WonderContractsDiff0916Test(unittest.TestCase):
    def assert_synced(self, php, cpp, message=""):
        self.assertEqual(php.chance_cursor, cpp.chance_cursor, message)
        self.assertEqual(php.canonical_state(), cpp.canonical_state(), message)
        self.assertEqual(php.legal_actions(), cpp.legal_actions(), message)
        for player in range(2):
            self.assertEqual(php.observe(player), cpp.observe(player), message)

    def apply_synced(self, php, cpp, action, message=""):
        events = php.apply_action(action)
        cpp.apply_action(action, events)
        self.assert_synced(php, cpp, message)
        while php.canonical_state()["phase"] == "choose_payment_plan":
            payment = sorted(php.legal_actions())[0]
            events = php.apply_action(payment)
            cpp.apply_action(payment, events)
            self.assert_synced(php, cpp, message)

    def assert_actions_in_order(self, history, expected):
        position = 0
        for action in expected:
            position = history.index(action, position) + 1

    def replay_scripted_trace(self, trace):
        php = PhpAdapter(ROOT).start_recording(seed=trace["seed"])
        cpp = CppAdapter().start(php.chance_tape)
        phases = []
        try:
            for step, entry in enumerate(trace["history"]):
                message = f"step={step} state={entry['state']}"
                self.assert_synced(php, cpp, message)
                phases.append(php.canonical_state()["phase"])
                action = php.canonical_action(entry["action"], entry["data"])
                self.apply_synced(php, cpp, action, message)
            self.assert_synced(php, cpp, "final")
            return php, cpp, phases
        except Exception:
            php.close()
            raise

    def test_seed_10005_w09_w12_targets_and_military_interruptions_match(self):
        trace = record_trace(ROOT, 10005, 1)
        self.assert_actions_in_order(
            trace["history"],
            [
                "construct_wonder(buildingId=20,wonderId=9)",
                "choose_opponent_building(buildingId=6)",
                "place_influence(chamber=1)",
                "construct_wonder(buildingId=34,wonderId=12)",
                "choose_opponent_building(buildingId=7)",
                "skip_move_influence()",
            ],
        )
        result = replay_trace(ROOT, 10005, trace)
        self.assertEqual(result["terminal"], trace["terminal"]["reason"])

    def test_seed_10007_w10_removal_rebuild_and_w16_two_card_choice_match(self):
        trace = record_trace(ROOT, 10007, 1)
        self.assert_actions_in_order(
            trace["history"],
            [
                "construct_wonder(buildingId=23,wonderId=10)",
                "construct_wonder(buildingId=33,wonderId=16)",
                "choose_divinity_deck(type=2)",
                "choose_divinity_from_deck(divinityId=5,divinityIdToTop=_)",
                "choose_divinity_from_top_cards(divinityId=10)",
                "deconstruct_wonder(wonderId=10)",
                "construct_wonder(buildingId=49,wonderId=10)",
            ],
        )
        result = replay_trace(ROOT, 10007, trace)
        self.assertEqual(result["terminal"], trace["terminal"]["reason"])

    def test_w09_w12_no_target_paths_match_without_a_choice_state(self):
        for wonder_id in (9, 12):
            with self.subTest(wonder=wonder_id):
                php, _, phases = self.replay_scripted_trace(
                    wonder_trace(ROOT, wonder_id)
                )
                try:
                    self.assertNotIn("choose_opponent_building", phases)
                    wonder = php.canonical_state()["materials"][wonder_id - 1]
                    self.assertIn("constructed", wonder["flags"])
                finally:
                    php.close()

    def test_w13_w14_selection_and_construction_segments_match(self):
        trace = profile_trace(ROOT, "political", seed=1)
        scripted = [
            (entry["action"], entry["data"])
            for entry in trace["history"]
        ]
        expected = [
            ("actionSelectWonder", {"wonderId": 14}),
            ("actionPlaceInfluence", {"chamber": 1}),
            ("actionSelectWonder", {"wonderId": 13}),
            ("actionChooseConspiracy", {"conspiracyId": 5}),
            ("actionConstructWonder", {"buildingId": 6, "wonderId": 14}),
            ("actionPlaceInfluence", {"chamber": 5}),
            ("actionMoveInfluence", {"chamberFrom": 1, "chamberTo": 2}),
            ("actionConstructWonder", {"buildingId": 1, "wonderId": 13}),
            ("actionSkipTriggerUnpreparedConspiracy", {}),
        ]
        position = 0
        for action in expected:
            position = scripted.index(action, position) + 1
        php, _, _ = self.replay_scripted_trace(
            {"seed": 1, "history": trace["history"]}
        )
        php.close()

    def test_w13_invalid_private_candidate_rejects_atomically(self):
        trace = profile_trace(ROOT, "political", seed=1)
        php = PhpAdapter(ROOT).start_recording(seed=1)
        cpp = CppAdapter().start(php.chance_tape)
        try:
            for entry in trace["history"]:
                if php.canonical_state()["phase"] == "choose_conspiracy":
                    break
                action = php.canonical_action(entry["action"], entry["data"])
                self.apply_synced(php, cpp, action)
            self.assertEqual(php.canonical_state()["phase"], "choose_conspiracy")
            legal = php.legal_actions()
            invalid = next(
                entry.text
                for entry in php._action_entries()
                if entry.kind == "choose_conspiracy" and entry.text not in legal
            )
            state = php.canonical_state()
            observations = [php.observe(player) for player in range(2)]
            self.assertEqual(php.reject_action(invalid), "illegal_action")
            self.assertEqual(cpp.reject_action(invalid), "illegal_action")
            self.assertEqual(php.canonical_state(), state)
            for player in range(2):
                self.assertEqual(php.observe(player), observations[player])
            self.assert_synced(php, cpp)
        finally:
            php.close()

    def test_w14_out_of_range_chambers_reject_from_a_reachable_selection(self):
        trace = profile_trace(ROOT, "political", seed=1)
        php = PhpAdapter(ROOT).start_recording(seed=1)
        cpp = CppAdapter().start(php.chance_tape)
        try:
            for entry in trace["history"]:
                if php.canonical_state()["phase"] == "place_influence":
                    break
                action = php.canonical_action(entry["action"], entry["data"])
                self.apply_synced(php, cpp, action)
            self.assertEqual(php.canonical_state()["phase"], "place_influence")
            state = php.canonical_state()
            for chamber in (0, 7):
                action = f"place_influence(chamber={chamber})"
                self.assertEqual(php.reject_action(action), "invalid_action")
                self.assertEqual(cpp.reject_action(action), "invalid_action")
                self.assertEqual(php.canonical_state(), state)
            self.assert_synced(php, cpp)
        finally:
            php.close()

    def test_w16_three_card_free_choice_and_invalid_candidates_match(self):
        trace = wonder_trace(ROOT, 16)
        php = PhpAdapter(ROOT).start_recording(seed=trace["seed"])
        cpp = CppAdapter().start(php.chance_tape)
        try:
            for entry in trace["history"]:
                if php.canonical_state()["phase"] == "choose_divinity_from_deck":
                    break
                action = php.canonical_action(entry["action"], entry["data"])
                self.apply_synced(php, cpp, action)
            self.assertEqual(
                php.canonical_state()["phase"], "choose_divinity_from_deck"
            )
            legal = php.legal_actions()
            self.assertGreaterEqual(len(legal), 3)
            invalid = next(
                entry.text
                for entry in php._action_entries()
                if entry.kind == "choose_divinity_from_deck"
                and entry.text not in legal
            )
            before = php.canonical_state()
            offerings = [
                material
                for material in before["materials"]
                if material["kind"] == "offering_token"
            ]
            self.assertEqual(php.reject_action(invalid), "illegal_action")
            self.assertEqual(cpp.reject_action(invalid), "illegal_action")
            action = sorted(legal)[0]
            actor = before["actor"]
            coins = before["players"][actor]["coins"]
            self.apply_synced(php, cpp, action)
            after = php.canonical_state()
            self.assertEqual(after["players"][actor]["coins"], coins)
            self.assertEqual(
                [
                    material
                    for material in after["materials"]
                    if material["kind"] == "offering_token"
                ],
                offerings,
            )
        finally:
            php.close()


if __name__ == "__main__":
    unittest.main()
