import json
import subprocess
import unittest
from pathlib import Path

from tools.ai.rule_diff import CppAdapter, PhpAdapter, profile_trace


ROOT = Path(__file__).resolve().parents[3]


class WonderContractsDiff0108Test(unittest.TestCase):
    def assert_boundary_matches(self, php, cpp, message=""):
        self.assertEqual(php.canonical_state(), cpp.canonical_state(), message)
        self.assertEqual(php.legal_actions(), cpp.legal_actions(), message)
        for player in range(2):
            self.assertEqual(php.observe(player), cpp.observe(player), message)

    def apply_synced_action(self, php, cpp, action, message=""):
        self.assert_boundary_matches(php, cpp, message)
        events = php.apply_action(action)
        cpp.apply_action(action, events)
        self.assertEqual(php.canonical_state(), cpp.canonical_state(), message)
        while php.canonical_state()["phase"] == "choose_payment_plan":
            self.assert_boundary_matches(php, cpp, message)
            payment_action = sorted(php.legal_actions())[0]
            events = php.apply_action(payment_action)
            cpp.apply_action(payment_action, events)
        self.assert_boundary_matches(php, cpp, message)

    def wonder_trace(self, wonder_id, seed):
        result = subprocess.run(
            ["node", "tools/ai/wonder_trace.mjs", str(wonder_id), str(seed)],
            cwd=ROOT,
            text=True,
            capture_output=True,
            check=True,
        )
        return json.loads(result.stdout)

    def start_pair(self, seed):
        php = PhpAdapter(ROOT).start_recording(seed)
        return php, CppAdapter().start(php.chance_tape)

    def replay_entry(self, php, cpp, entry):
        action = php.canonical_action(entry["action"], entry["data"])
        self.apply_synced_action(
            php,
            cpp,
            action,
            f"state={entry['state']} action={entry['action']}",
        )

    def test_W02_directions_match_from_legal_fixed_seeds(self):
        for seed, expected_delta in ((1, -2), (2, 2)):
            with self.subTest(seed=seed):
                trace = self.wonder_trace(2, seed)
                php, cpp = self.start_pair(seed)
                try:
                    before = None
                    for entry in trace["history"]:
                        if (
                            entry["action"] == "actionConstructWonder"
                            and entry["data"]["wonderId"] == 2
                        ):
                            before = php.canonical_state()["tracks"]["conflict_position"]
                        self.replay_entry(php, cpp, entry)
                    self.assertIsNotNone(before)
                    self.assertEqual(
                        php.canonical_state()["tracks"]["conflict_position"] - before,
                        expected_delta,
                    )
                finally:
                    php.close()

    def test_W02_military_interruptions_match_from_legal_profile(self):
        trace = profile_trace(ROOT, "military", seed=1)
        php, cpp = self.start_pair(1)
        constructed = False
        try:
            for entry in trace["history"]:
                before = php.canonical_state()
                self.replay_entry(php, cpp, entry)
                if (
                    entry["action"] == "actionConstructWonder"
                    and entry["data"]["wonderId"] == 2
                ):
                    constructed = True
                    after = php.canonical_state()
                    self.assertEqual(before["tracks"]["conflict_position"], 2)
                    self.assertEqual(after["tracks"]["conflict_position"], 3)
                    self.assertEqual(after["phase"], "place_influence_forced")
                    self.assertTrue(
                        all(
                            action.startswith("place_influence(")
                            for action in php.legal_actions()
                        )
                    )
                elif constructed and entry["action"] == "actionPlaceInfluence":
                    self.assertEqual(
                        php.canonical_state()["tracks"]["conflict_position"], 4
                    )
                    break
            self.assertTrue(constructed)
        finally:
            php.close()

    def test_W02_immediate_victory_matches_from_legal_fixed_prefix(self):
        trace = profile_trace(ROOT, "military", seed=1)
        php, cpp = self.start_pair(1)
        shields = {
            9: 1,
            10: 1,
            11: 1,
            12: 1,
            29: 1,
            30: 1,
            31: 2,
            32: 2,
            33: 2,
            47: 2,
            48: 3,
            49: 2,
            50: 2,
            51: 3,
        }
        try:
            for entry in trace["history"]:
                if entry["state"] == "playerTurn":
                    break
                self.replay_entry(php, cpp, entry)
            owner = next(
                material["owner"]
                for material in php.canonical_state()["materials"]
                if material["kind"] == "wonder" and material["id"] == 2
            )
            for _ in range(180):
                state = php.canonical_state()
                legal = sorted(php.legal_actions())
                if state["phase"] == "player_turn" and state["actor"] == owner:
                    wonder = next(
                        (
                            action
                            for action in legal
                            if action.startswith("construct_wonder(")
                            and "wonderId=2" in action
                        ),
                        None,
                    )
                    if state["tracks"]["conflict_position"] >= 7 and wonder:
                        self.apply_synced_action(php, cpp, wonder)
                        terminal = php.canonical_state()
                        self.assertEqual(terminal["tracks"]["conflict_position"], 9)
                        self.assertEqual(terminal["terminal"]["reason"], "military")
                        self.assertEqual(terminal["terminal"]["winner"], owner)
                        return
                    military = []
                    for action in legal:
                        if action.startswith("construct_building("):
                            building_id = int(action.split("buildingId=")[1][:-1])
                            if building_id in shields:
                                military.append((shields[building_id], building_id, action))
                    action = (
                        max(military)[2]
                        if military
                        else next(
                            action
                            for action in legal
                            if action.startswith("discard_building(")
                        )
                    )
                elif state["phase"] == "player_turn":
                    action = next(
                        action
                        for action in legal
                        if action.startswith("discard_building(")
                    )
                else:
                    action = legal[0]
                self.apply_synced_action(php, cpp, action)
            self.fail("legal military prefix did not reach the Colossus capital branch")
        finally:
            php.close()

    def test_W02_strategy_exclusion_matches_from_legal_fixed_prefix(self):
        seed = 6
        trace = self.wonder_trace(2, seed)
        php, cpp = self.start_pair(seed)
        science = {
            13: 6,
            37: 6,
            14: 5,
            35: 5,
            15: 4,
            36: 4,
            16: 7,
            34: 7,
            52: 3,
            54: 3,
            53: 1,
            55: 1,
        }
        try:
            for entry in trace["history"]:
                if entry["state"] == "playerTurn":
                    break
                self.replay_entry(php, cpp, entry)
            owner = next(
                material["owner"]
                for material in php.canonical_state()["materials"]
                if material["kind"] == "wonder" and material["id"] == 2
            )
            for _ in range(200):
                state = php.canonical_state()
                legal = sorted(php.legal_actions())
                owned_buildings = {
                    material["id"]
                    for material in state["materials"]
                    if material["kind"] == "building"
                    and material["zone"] == "player_area"
                    and material["owner"] == owner
                }
                owned_tokens = {
                    material["id"]
                    for material in state["materials"]
                    if material["kind"] == "progress_token"
                    and material["zone"] == "player_area"
                    and material["owner"] == owner
                }
                if state["phase"] == "player_turn" and state["actor"] == owner:
                    wonder = next(
                        (
                            action
                            for action in legal
                            if action.startswith("construct_wonder(")
                            and "wonderId=2" in action
                        ),
                        None,
                    )
                    if 8 in owned_tokens and wonder:
                        before = state["tracks"]["conflict_position"]
                        direction = 1 if owner == state["tracks"]["game_start_player"] else -1
                        self.apply_synced_action(php, cpp, wonder)
                        self.assertEqual(
                            php.canonical_state()["tracks"]["conflict_position"],
                            before + direction * 2,
                        )
                        return
                    owned_symbols = {
                        science[building_id]
                        for building_id in owned_buildings
                        if building_id in science
                    }
                    candidates = []
                    for action in legal:
                        if action.startswith("construct_building("):
                            building_id = int(action.split("buildingId=")[1][:-1])
                            if building_id in science:
                                candidates.append(
                                    (
                                        science[building_id] in owned_symbols,
                                        building_id,
                                        action,
                                    )
                                )
                    action = (
                        max(candidates)[2]
                        if candidates
                        else next(
                            action
                            for action in legal
                            if action.startswith("discard_building(")
                        )
                    )
                elif state["phase"] == "player_turn":
                    action = next(
                        action
                        for action in legal
                        if action.startswith("discard_building(")
                    )
                elif state["phase"] == "choose_progress_token":
                    action = next(action for action in legal if "progressTokenId=8" in action)
                elif state["phase"] == "select_start_player":
                    action = next(
                        (action for action in legal if f"playerId={owner + 1}" in action),
                        legal[0],
                    )
                else:
                    action = legal[0]
                self.apply_synced_action(php, cpp, action)
            self.fail("legal science prefix did not acquire Strategy before the Colossus")
        finally:
            php.close()

    def test_W02_removal_does_not_reverse_military_from_legal_fixed_prefix(self):
        trace = profile_trace(ROOT, "military", seed=1)
        php, cpp = self.start_pair(1)
        anubis_placed = False
        try:
            for entry in trace["history"]:
                self.replay_entry(php, cpp, entry)
                if (
                    entry["action"] == "actionChooseAndPlaceDivinity"
                    and entry["data"]["divinityId"] == 10
                ):
                    anubis_placed = True
                if anubis_placed and entry["action"] == "actionSelectStartPlayer":
                    break
            self.assertTrue(anubis_placed)
            activate = next(
                action
                for action in php.legal_actions()
                if action.startswith("activate_divinity(") and "divinityId=10" in action
            )
            self.apply_synced_action(php, cpp, activate)
            self.assertEqual(php.canonical_state()["phase"], "deconstruct_wonder")
            conflict = php.canonical_state()["tracks"]["conflict_position"]
            self.apply_synced_action(php, cpp, "deconstruct_wonder(wonderId=2)")
            state = php.canonical_state()
            self.assertEqual(state["tracks"]["conflict_position"], conflict)
            wonder = next(
                material
                for material in state["materials"]
                if material["kind"] == "wonder" and material["id"] == 2
            )
            self.assertNotIn("constructed", wonder["flags"])
        finally:
            php.close()


if __name__ == "__main__":
    unittest.main()
