import json
import unittest
from pathlib import Path

from tools.ai.rule_diff import (
    CppAdapter,
    PHP_PHASES,
    PhpAdapter,
    profile_trace,
    wonder_trace,
)


ROOT = Path(__file__).resolve().parents[3]


class RuleDiffTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.php = PhpAdapter(ROOT).start_recording(seed=10000)
        cls.cpp = CppAdapter().start(cls.php.chance_tape)
        manifest = json.loads((ROOT / "tools/ai/wonder_contracts.json").read_text())
        cls.wonder_contracts = {
            entry["wonder_id"]: entry for entry in manifest["contracts"]
        }

    @classmethod
    def tearDownClass(cls):
        cls.php.close()

    def apply_synced_action(self, php, cpp, action, message=""):
        events = php.apply_action(action)
        cpp.apply_action(action, events)
        self.assertEqual(php.canonical_state(), cpp.canonical_state(), message)
        while php.canonical_state()["phase"] == "choose_payment_plan":
            for player in range(2):
                self.assertEqual(php.observe(player), cpp.observe(player), message)
            self.assertEqual(php.legal_actions(), cpp.legal_actions(), message)
            payment_action = sorted(php.legal_actions())[0]
            events = php.apply_action(payment_action)
            cpp.apply_action(payment_action, events)
            self.assertEqual(php.canonical_state(), cpp.canonical_state(), message)

    def test_setup_chance_tape_is_consumed_exactly(self):
        self.assertEqual(self.php.chance_scope_registry_hash, self.cpp.chance_scope_registry_hash)
        self.assertEqual(self.php.chance_cursor, 26)
        self.assertEqual(self.cpp.chance_cursor, 26)
        self.assertEqual(self.cpp.chance_invocation_counts, [1] * 26 + [0] * 5)

    def test_php_adapter_reuses_one_jsonl_runtime(self):
        php = PhpAdapter(ROOT).start_replaying(seed=10000, chance_tape=self.php.chance_tape)
        process_id = php.runtime_pid
        php.apply_action("select_wonder(wonderId=1)")
        self.assertEqual(php.runtime_pid, process_id)
        self.assertIsNone(php.runtime_returncode)
        php.close()
        self.assertIsNotNone(php.runtime_returncode)

    def test_adapter_registry_coverage(self):
        payment_actions = {
            "choose_payment_symbol(coin)",
            "choose_payment_symbol(clay)",
            "choose_payment_symbol(wood)",
            "choose_payment_symbol(stone)",
            "choose_payment_symbol(glass)",
            "choose_payment_symbol(papyrus)",
        }
        self.assertEqual(len(PHP_PHASES), 44)
        self.assertEqual(self.php.action_family_count, 41)
        self.assertEqual(self.php.action_registry_size, 4506)
        self.assertEqual(self.cpp.action_registry_size, 4512)
        self.assertEqual(self.cpp.synthetic_payment_action_count, 6)
        self.assertEqual(self.php.synthetic_payment_actions, payment_actions)
        self.assertEqual(self.cpp.synthetic_payment_actions, payment_actions)

    def test_every_action_family_rejects_illegal_injection_atomically(self):
        php = PhpAdapter(ROOT).start_replaying(seed=10000, chance_tape=self.php.chance_tape)
        cpp = CppAdapter().start(self.php.chance_tape)
        legal = php.legal_actions()
        injections = {}
        for entry in php._action_entries():
            if entry.text not in legal and entry.kind not in injections:
                injections[entry.kind] = entry.text
        self.assertEqual(len(injections), 41)
        actions = list(injections.values()) + sorted(php.synthetic_payment_actions)
        php_state = php.canonical_state()
        cpp_state = cpp.canonical_state()
        php_observations = [php.observe(player) for player in range(2)]
        cpp_observations = [cpp.observe(player) for player in range(2)]
        php_cursor = php.chance_cursor
        cpp_cursor = cpp.chance_cursor

        for action in actions:
            self.assertEqual(php.reject_action(action), "illegal_action", action)
            self.assertEqual(cpp.reject_action(action), "illegal_action", action)
            self.assertEqual(php.canonical_state(), php_state, action)
            self.assertEqual(cpp.canonical_state(), cpp_state, action)
            self.assertEqual(php.legal_actions(), legal, action)
            self.assertEqual(cpp.legal_actions(), legal, action)
            self.assertEqual(php.chance_cursor, php_cursor, action)
            self.assertEqual(cpp.chance_cursor, cpp_cursor, action)
            for player in range(2):
                self.assertEqual(php.observe(player), php_observations[player], action)
                self.assertEqual(cpp.observe(player), cpp_observations[player], action)

    def test_initial_canonical_state_matches(self):
        php_state = self.php.canonical_state()
        cpp_state = self.cpp.canonical_state()

        self.assertEqual(php_state["phase"], "select_wonder")
        self.assertEqual(php_state["actor"], 0)
        self.assertEqual(len(php_state["materials"]), 183)
        self.assertEqual(
            php_state["players"],
            [
                {
                    "coins": 7,
                    "astarte_coins": 0,
                    "produced_resources": [0, 0, 0, 0, 0],
                    "science_symbols": 0,
                    "score_categories": [0] * 10,
                    "score_total": 0,
                },
                {
                    "coins": 7,
                    "astarte_coins": 0,
                    "produced_resources": [0, 0, 0, 0, 0],
                    "science_symbols": 0,
                    "score_categories": [0] * 10,
                    "score_total": 0,
                },
            ],
        )
        self.assertEqual(php_state, cpp_state)

    def test_gate_candidate_positions_follow_mythology_decks(self):
        php = PhpAdapter(ROOT)
        php.knowledge = {}
        cards = [
            {"id": 1, "type": 1, "location": "selection", "location_arg": 0},
            {"id": 5, "type": 2, "location": "selection", "location_arg": 0},
            {"id": 8, "type": 3, "location": "selection", "location_arg": 0},
            {"id": 10, "type": 4, "location": "selection", "location_arg": 0},
            {"id": 14, "type": 5, "location": "selection", "location_arg": 0},
        ]
        php.response = {"snapshot": {"stateId": 59, "decks": {"divinity": cards}}}

        self.assertEqual(
            [php._placement("divinity", card["id"], card)["position"] for card in cards],
            [1, 2, 3, 4, 5],
        )

    def test_initial_legal_actions_match(self):
        expected = {
            "select_wonder(wonderId=1)",
            "select_wonder(wonderId=2)",
            "select_wonder(wonderId=12)",
            "select_wonder(wonderId=14)",
        }
        self.assertEqual(self.php.legal_actions(), expected)
        self.assertEqual(self.cpp.legal_actions(), expected)

    def test_php_controller_action_maps_to_one_legal_canonical_action(self):
        self.assertEqual(
            self.php.canonical_action("actionSelectWonder", {"wonderId": 1}),
            "select_wonder(wonderId=1)",
        )

    def test_initial_observations_match_for_both_players(self):
        for player in range(2):
            observation = self.php.observe(player)
            self.assertEqual(observation, self.cpp.observe(player))
            self.assertEqual(observation["player"], player)
            self.assertEqual(len(observation["materials"]), 183)

    def test_simple_wonder_selection_matches(self):
        php = PhpAdapter(ROOT).start_replaying(seed=10000, chance_tape=self.php.chance_tape)
        cpp = CppAdapter().start(self.php.chance_tape)

        self.apply_synced_action(php, cpp, "select_wonder(wonderId=1)")

        self.assertEqual(php.knowledge[("wonder", 1)], 3)
        self.assertEqual(php.chance_cursor, 26)
        self.assertEqual(cpp.chance_cursor, 26)
        self.assertEqual(php.legal_actions(), cpp.legal_actions())
        self.assertEqual(php.canonical_state(), cpp.canonical_state())

    def test_removed_drafted_wonder_stays_public(self):
        php = PhpAdapter(ROOT)
        php.knowledge = {("wonder", 14): 3}
        php.response = {"snapshot": {}}
        card = {"location": "box", "location_arg": 0, "type_arg": 0}

        self.assertEqual(
            php._placement("wonder", 14, card),
            {
                "kind": "wonder",
                "id": 14,
                "zone": "box",
                "position": 0,
                "owner": None,
                "known_to": 3,
                "flags": ["face_up"],
            },
        )

    def test_private_box_buildings_are_read_from_age_groups(self):
        php = PhpAdapter(ROOT)
        gamedatas = {
            "gamestate": {
                "args": {
                    "_private": {
                        "buildingsFromBox": {"1": [3, 4], "2": [29]},
                    },
                },
            },
        }

        self.assertEqual(
            php._visible_materials(gamedatas),
            {("building", 3), ("building", 4), ("building", 29)},
        )

    def test_divine_theater_omits_redundant_order_for_two_candidates(self):
        php = PhpAdapter(ROOT)
        php.response = {
            "gamedatas": {
                "gamestate": {
                    "name": "chooseDivinityFromDeck",
                    "args": {"divinities": {4: {"id": 4}, 5: {"id": 5}}},
                },
            },
        }

        self.assertTrue(
            php._candidate_matches_args(
                "choose_divinity_from_deck", {"divinityId": 4}
            )
        )
        self.assertFalse(
            php._candidate_matches_args(
                "choose_divinity_from_deck",
                {"divinityId": 4, "divinityIdToTop": 5},
            )
        )

    def test_automatically_assigned_wonders_stay_public(self):
        php = PhpAdapter(ROOT).start_replaying(seed=10000, chance_tape=self.php.chance_tape)
        cpp = CppAdapter().start(self.php.chance_tape)
        prefix = [
            "select_wonder(wonderId=12)",
            "select_wonder(wonderId=2)",
            "select_wonder(wonderId=14)",
            "place_influence(chamber=2)",
            "select_wonder(wonderId=6)",
            "select_wonder(wonderId=8)",
            "select_wonder(wonderId=15)",
        ]
        try:
            for action in prefix:
                self.apply_synced_action(php, cpp, action)
            owned = {
                card["id"]
                for card in php.response["snapshot"]["decks"]["wonder"]
                if card["location"] in (1, 2)
            }

            self.assertEqual(len(owned), 8)
            self.assertEqual(
                {wonder_id for kind, wonder_id in php.knowledge if kind == "wonder"},
                owned,
            )
        finally:
            php.close()

    def test_mythology_divinity_candidates_are_exact(self):
        php = PhpAdapter(ROOT).start_replaying(seed=10000, chance_tape=self.php.chance_tape)
        cpp = CppAdapter().start(self.php.chance_tape)
        prefix = [
            "select_wonder(wonderId=1)",
            "select_wonder(wonderId=12)",
            "select_wonder(wonderId=14)",
            "place_influence(chamber=1)",
            "select_wonder(wonderId=15)",
            "select_wonder(wonderId=4)",
            "select_wonder(wonderId=6)",
            "discard_building(buildingId=1)",
            "discard_building(buildingId=10)",
        ]
        for action in prefix:
            self.apply_synced_action(php, cpp, action)

        self.assertEqual(php.response["gamedatas"]["gamestate"]["name"], "chooseAndPlaceDivinity")
        self.assertEqual(php.legal_actions(), cpp.legal_actions())
        for player in range(2):
            self.assertEqual(php.observe(player), cpp.observe(player))

    def test_private_divinity_choice_hides_placement_and_returned_card(self):
        # In the first deal seat 0 put divinity 1 back after seeing it.
        # In the second the Divine Theater made both remaining cards public.
        cases = (
            (10072, (
                "select_wonder(wonderId=2)", "select_wonder(wonderId=6)",
                "select_wonder(wonderId=1)", "select_wonder(wonderId=16)",
                "select_wonder(wonderId=3)", "select_wonder(wonderId=9)",
                "discard_building(buildingId=9)", "construct_building(buildingId=5)",
                "construct_building(buildingId=78)", "place_influence(chamber=4)",
                "choose_and_place_divinity(divinityId=2,space=6)",
                "discard_building(buildingId=14)",
            ), (1, 3), 2, {1}),
            (10211, (
                "select_wonder(wonderId=9)", "select_wonder(wonderId=6)",
                "select_wonder(wonderId=11)", "select_wonder(wonderId=12)",
                "select_wonder(wonderId=3)", "select_wonder(wonderId=14)",
                "place_influence(chamber=3)", "discard_building(buildingId=12)",
                "discard_building(buildingId=14)", "construct_wonder(buildingId=3,wonderId=16)",
                "choose_divinity_deck(type=4)",
                "choose_divinity_from_deck(divinityId=10,divinityIdToTop=11)",
                "deconstruct_wonder(wonderId=16)", "construct_building(buildingId=77)",
                "place_influence(chamber=4)",
            ), (11, 12), 1, {11, 12}),
        )
        for seed, opening, cards, space, known in cases:
            with self.subTest(seed=seed):
                views = []
                for card in cards:
                    php = PhpAdapter(ROOT).start_recording(seed=seed)
                    try:
                        cpp = CppAdapter().start(php.chance_tape)
                        for action in opening:
                            self.apply_synced_action(php, cpp, action)
                        self.assertEqual(cpp.state.current_player(), 1)
                        self.assertEqual(
                            {c for c in cards if php.knowledge.get(("divinity", c), 0) & 1},
                            known,
                        )
                        choice = f"choose_and_place_divinity(divinityId={card},space={space})"
                        self.assertIn(choice, php.legal_actions())
                        self.apply_synced_action(php, cpp, choice)
                        pair = [php.observe(player) for player in (0, 1)]
                        self.assertEqual(pair, [cpp.observe(player) for player in (0, 1)])
                        views.append(pair)
                    finally:
                        php.close()
                left, right = views
                self.assertEqual(left[0], right[0])
                self.assertNotEqual(left[1], right[1])

    def test_discard_only_game_matches_at_every_player_boundary(self):
        php = PhpAdapter(ROOT).start_recording(seed=10000)
        cpp = CppAdapter().start(php.chance_tape)

        for _ in range(160):
            self.assertEqual(php.canonical_state(), cpp.canonical_state())
            for player in range(2):
                self.assertEqual(php.observe(player), cpp.observe(player))
            php_actions = php.legal_actions()
            cpp_actions = cpp.legal_actions()
            self.assertEqual(php_actions, cpp_actions)
            if not php_actions:
                break
            preferred = [
                action
                for action in php_actions
                if action.startswith("discard_building(")
            ]
            action = sorted(preferred or php_actions)[0]
            self.apply_synced_action(php, cpp, action)
        else:
            self.fail("discard-only differential game exceeded 160 actions")

        self.assertEqual(php.response["gamedatas"]["gamestate"]["name"], "gameEnd")
        self.assertTrue(cpp.state.is_terminal())

    def assert_profile_matches(self, profile, terminal_reason):
        trace = profile_trace(ROOT, profile, seed=1)
        php = PhpAdapter(ROOT).start_recording(seed=1)
        cpp = CppAdapter().start(php.chance_tape)

        for step, entry in enumerate(trace["history"]):
            message = f"{profile} step={step} state={entry['state']} action={entry['action']}"
            self.assertEqual(php.canonical_state(), cpp.canonical_state(), message)
            for player in range(2):
                self.assertEqual(php.observe(player), cpp.observe(player), message)
            self.assertEqual(php.legal_actions(), cpp.legal_actions(), message)
            action = php.canonical_action(entry["action"], entry["data"])
            self.apply_synced_action(php, cpp, action, message)

        self.assertEqual(php.canonical_state(), cpp.canonical_state())
        self.assertEqual(php.canonical_state()["terminal"]["reason"], terminal_reason)

    def assert_wonder_contract_matches(self, wonder_id):
        trace = wonder_trace(ROOT, wonder_id)
        php = PhpAdapter(ROOT).start_recording(seed=trace["seed"])
        cpp = CppAdapter().start(php.chance_tape)
        contract = self.wonder_contracts[wonder_id]
        construction = None

        for step, entry in enumerate(trace["history"]):
            message = f"W{wonder_id:02d} step={step} state={entry['state']} action={entry['action']}"
            php_state = php.canonical_state()
            self.assertEqual(php_state, cpp.canonical_state(), message)
            for player in range(2):
                self.assertEqual(php.observe(player), cpp.observe(player), message)
            self.assertEqual(php.legal_actions(), cpp.legal_actions(), message)
            is_construction = (
                entry["action"] == "actionConstructWonder"
                and entry["data"]["wonderId"] == wonder_id
            )
            if is_construction:
                actor = php_state["actor"]
                situation = php.response["gamedatas"]["gamestate"]["args"]["wondersSituation"]
                wonder = next(
                    item
                    for item in situation[str(actor + 1)]
                    if item["wonder"] == wonder_id
                )
                construction = {
                    "actor": actor,
                    "building_id": entry["data"]["buildingId"],
                    "cost": wonder["cost"],
                    "before": php_state,
                }
            action = php.canonical_action(entry["action"], entry["data"])
            self.apply_synced_action(php, cpp, action, message)
            if is_construction:
                construction["after"] = php.canonical_state()

        final_state = php.canonical_state()
        self.assertEqual(final_state, cpp.canonical_state())
        for player in range(2):
            self.assertEqual(php.observe(player), cpp.observe(player))
        self.assertEqual(php.legal_actions(), cpp.legal_actions())
        self.assertIsNotNone(construction)
        actor = construction["actor"]
        before = construction["before"]
        after = construction["after"]
        wonder = final_state["materials"][wonder_id - 1]
        self.assertEqual(wonder["kind"], "wonder")
        self.assertIn("constructed", wonder["flags"])
        foundation = final_state["materials"][15 + construction["building_id"]]
        self.assertEqual(foundation["zone"], "wonder_foundation")
        self.assertEqual(foundation["position"], wonder_id)
        self.assertEqual(foundation["owner"], actor)
        self.assertEqual(
            after["players"][actor]["score_categories"][5]
            - before["players"][actor]["score_categories"][5],
            contract["victory_points"],
        )
        self.assertEqual(
            after["players"][actor]["coins"] - before["players"][actor]["coins"],
            contract["coin_reward"] - construction["cost"],
        )
        direction = 1 if actor == before["tracks"]["game_start_player"] else -1
        self.assertEqual(
            after["tracks"]["conflict_position"]
            - before["tracks"]["conflict_position"],
            direction * contract["military"],
        )
        if final_state["terminal"]["reason"] == "ongoing":
            self.assertEqual(
                final_state["actor"],
                actor if contract["extra_turn"] else 1 - actor,
            )
        if wonder_id == 5:
            self.assertEqual(
                self._owned_material_count(final_state, actor, "building")
                - self._owned_material_count(before, actor, "building"),
                1,
            )
        if wonder_id == 6:
            self.assertEqual(
                self._owned_material_count(final_state, actor, "progress_token")
                - self._owned_material_count(before, actor, "progress_token"),
                1,
            )
        if wonder_id == 11:
            opponent = 1 - actor
            self.assertEqual(
                after["players"][opponent]["coins"],
                max(0, before["players"][opponent]["coins"] - 3),
            )
        if wonder_id == 14:
            self.assertEqual(
                before["senate_reserve"][actor] - final_state["senate_reserve"][actor],
                1,
            )
        if wonder_id == 16:
            self.assertEqual(
                self._owned_material_count(final_state, actor, "divinity")
                - self._owned_material_count(before, actor, "divinity"),
                1,
            )

    def _owned_material_count(self, state, player, kind):
        return sum(
            material["kind"] == kind
            and material["zone"] == "player_area"
            and material["owner"] == player
            for material in state["materials"]
        )

    def test_W01_pyramids_contract_matches(self):
        self.assert_wonder_contract_matches(1)

    def test_W02_colossus_contract_matches(self):
        self.assert_wonder_contract_matches(2)

    def test_W03_great_lighthouse_contract_matches(self):
        self.assert_wonder_contract_matches(3)

    def test_W04_temple_of_artemis_contract_matches(self):
        self.assert_wonder_contract_matches(4)

    def test_W05_mausoleum_contract_matches(self):
        self.assert_wonder_contract_matches(5)

    def test_W06_great_library_contract_matches(self):
        self.assert_wonder_contract_matches(6)

    def test_W07_piraeus_contract_matches(self):
        self.assert_wonder_contract_matches(7)

    def test_W08_hanging_gardens_contract_matches(self):
        self.assert_wonder_contract_matches(8)

    def test_W09_statue_of_zeus_contract_matches(self):
        self.assert_wonder_contract_matches(9)

    def test_W10_sphinx_contract_matches(self):
        self.assert_wonder_contract_matches(10)

    def test_W11_appian_way_contract_matches(self):
        self.assert_wonder_contract_matches(11)

    def test_W12_circus_maximus_contract_matches(self):
        self.assert_wonder_contract_matches(12)

    def test_W13_curia_julia_contract_matches(self):
        self.assert_wonder_contract_matches(13)

    def test_curia_then_rival_private_pick_hides_both_destinations(self):
        # A sees 8 and 10 through Curia Julia and puts 10 on top. B draws
        # 10 and 6. Exhaust B's two legal choices for each public return end.
        opening = (
            "select_wonder(wonderId=8)", "select_wonder(wonderId=16)",
            "select_wonder(wonderId=6)", "select_wonder(wonderId=15)",
            "select_wonder(wonderId=13)", "choose_conspiracy(conspiracyId=8)",
            "choose_conspire_remnant_position(top=1)", "select_wonder(wonderId=12)",
            "prepare_conspiracy(buildingId=1,conspiracyId=8)",
            "construct_building(buildingId=86)", "conspire()",
        )
        choices = ("choose_conspiracy(conspiracyId=6)", "choose_conspiracy(conspiracyId=10)")
        for top in (0, 1):
            views = []
            for choice in choices:
                php = PhpAdapter(ROOT).start_recording(seed=10038)
                try:
                    cpp = CppAdapter().start(php.chance_tape)
                    for action in opening:
                        self.apply_synced_action(php, cpp, action)
                    self.assertEqual(set(php.legal_actions()), set(choices))
                    self.assertEqual(php.knowledge["conspiracy", 10], 3)
                    branch = []
                    for action in (choice, f"choose_conspire_remnant_position(top={top})"):
                        self.apply_synced_action(php, cpp, action)
                        pair = [php.observe(player) for player in (0, 1)]
                        self.assertEqual(pair, [cpp.observe(player) for player in (0, 1)])
                        branch.append(pair)
                    views.append(branch)
                finally:
                    php.close()
            for left, right in zip(*views, strict=True):
                self.assertEqual(left[0], right[0])
                self.assertNotEqual(left[1], right[1])

    def test_W14_knossos_contract_matches(self):
        self.assert_wonder_contract_matches(14)

    def test_W15_sanctuary_contract_matches(self):
        self.assert_wonder_contract_matches(15)

    def test_W16_divine_theater_contract_matches(self):
        self.assert_wonder_contract_matches(16)

    def test_scientific_profile_matches_at_every_player_boundary(self):
        self.assert_profile_matches("scientific", "scientific")

    def test_military_profile_matches_at_every_player_boundary(self):
        self.assert_profile_matches("military", "military")

    def test_political_profile_matches_at_every_player_boundary(self):
        self.assert_profile_matches("political", "political")

    def test_civilian_profile_matches_at_every_player_boundary(self):
        self.assert_profile_matches("civilian", "civilian")

    def test_draw_profile_matches_at_every_player_boundary(self):
        self.assert_profile_matches("draw", "draw")

    def test_coverage_profile_matches_at_every_player_boundary(self):
        self.assert_profile_matches("coverage", "civilian")


if __name__ == "__main__":
    unittest.main()
