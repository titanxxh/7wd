import unittest
from pathlib import Path

from tools.ai.rule_diff import CppAdapter, PhpAdapter
from tools.ai.run_rule_diff import record_trace


ROOT = Path(__file__).resolve().parents[3]
RED_SHIELDS = {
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


def action_argument(action, name):
    value = action.split(f"{name}=", 1)[1]
    return int(value.split(",", 1)[0].split(")", 1)[0])


class WonderContractsDiff0912EdgesTest(unittest.TestCase):
    def assert_synced(self, php, cpp, message=""):
        self.assertEqual(php.chance_cursor, cpp.chance_cursor, message)
        self.assertEqual(php.canonical_state(), cpp.canonical_state(), message)
        self.assertEqual(php.legal_actions(), cpp.legal_actions(), message)
        for player in range(2):
            self.assertEqual(php.observe(player), cpp.observe(player), message)

    def apply_synced(self, php, cpp, action, message=""):
        self.assert_synced(php, cpp, message)
        events = php.apply_action(action)
        cpp.apply_action(action, events)
        self.assert_synced(php, cpp, message)

    def assert_atomic_rejection(self, php, cpp, action):
        self.assert_synced(php, cpp)
        state = php.canonical_state()
        legal = php.legal_actions()
        observations = [php.observe(player) for player in range(2)]
        cursor = php.chance_cursor
        self.assertEqual(php.reject_action(action), "illegal_action")
        self.assertEqual(cpp.reject_action(action), "illegal_action")
        self.assertEqual(php.canonical_state(), state)
        self.assertEqual(php.legal_actions(), legal)
        self.assertEqual(php.chance_cursor, cursor)
        for player in range(2):
            self.assertEqual(php.observe(player), observations[player])
        self.assert_synced(php, cpp)

    def test_W09_W12_invalid_target_domains_reject_atomically_from_legal_choices(self):
        trace = record_trace(ROOT, 10005, 1)
        php = PhpAdapter(ROOT).start_replaying(10005, trace["chance_tape"])
        cpp = CppAdapter().start(trace["chance_tape"])
        choices = 0
        try:
            for step, action in enumerate(trace["history"]):
                state = php.canonical_state()
                if state["phase"] == "choose_opponent_building":
                    choices += 1
                    actor = state["actor"]
                    legal = php.legal_actions()
                    legal_ids = {
                        action_argument(candidate, "buildingId")
                        for candidate in legal
                    }
                    own = next(
                        material["id"]
                        for material in state["materials"]
                        if material["kind"] == "building"
                        and material["zone"] == "player_area"
                        and material["owner"] == actor
                    )
                    opponent_wrong = next(
                        material["id"]
                        for material in state["materials"]
                        if material["kind"] == "building"
                        and material["zone"] == "player_area"
                        and material["owner"] != actor
                        and material["id"] not in legal_ids
                    )
                    absent = next(
                        material["id"]
                        for material in state["materials"]
                        if material["kind"] == "building"
                        and material["zone"] == "box"
                    )
                    invalid_ids = {own, opponent_wrong, absent}
                    self.assertEqual(len(invalid_ids), 3)
                    for building_id in sorted(invalid_ids):
                        self.assert_atomic_rejection(
                            php,
                            cpp,
                            f"choose_opponent_building(buildingId={building_id})",
                        )
                self.apply_synced(php, cpp, action, f"step={step}")
            self.assertEqual(choices, 2)
        finally:
            php.close()

    def assert_immediate_victory(self, wonder_id, seed):
        php = PhpAdapter(ROOT).start_recording(seed)
        cpp = CppAdapter().start(php.chance_tape)
        owner = None
        try:
            for step in range(300):
                state = php.canonical_state()
                legal = sorted(php.legal_actions())
                if state["phase"] == "select_wonder":
                    target = f"select_wonder(wonderId={wonder_id})"
                    action = target if target in legal else legal[0]
                elif state["phase"] == "player_turn":
                    if owner is None:
                        wonder = next(
                            (
                                material
                                for material in state["materials"]
                                if material["kind"] == "wonder"
                                and material["id"] == wonder_id
                                and material["zone"] == "player_area"
                            ),
                            None,
                        )
                        if wonder is not None:
                            owner = wonder["owner"]
                    if state["actor"] == owner:
                        direction = (
                            1
                            if owner == state["tracks"]["game_start_player"]
                            else -1
                        )
                        progress = direction * state["tracks"]["conflict_position"]
                        wonders = [
                            candidate
                            for candidate in legal
                            if candidate.startswith("construct_wonder(")
                            and f"wonderId={wonder_id}" in candidate
                        ]
                        if progress == 8 and wonders:
                            action = wonders[0]
                            self.apply_synced(
                                php, cpp, action, f"wonder={wonder_id} step={step}"
                            )
                            terminal = php.canonical_state()
                            self.assertEqual(
                                terminal["tracks"]["conflict_position"],
                                9 * direction,
                            )
                            self.assertEqual(terminal["terminal"]["reason"], "military")
                            self.assertEqual(terminal["terminal"]["winner"], owner)
                            self.assertEqual(terminal["phase"], "terminal")
                            self.assertEqual(php.legal_actions(), set())
                            return
                        military = []
                        for candidate in legal:
                            if candidate.startswith("construct_building("):
                                building_id = action_argument(candidate, "buildingId")
                                shields = RED_SHIELDS.get(building_id)
                                if shields and progress + shields <= 8:
                                    military.append((shields, building_id, candidate))
                        action = (
                            max(military)[2]
                            if military
                            else next(
                                candidate
                                for candidate in legal
                                if candidate.startswith("discard_building(")
                            )
                        )
                    else:
                        action = next(
                            candidate
                            for candidate in legal
                            if candidate.startswith("discard_building(")
                        )
                else:
                    action = legal[0]
                self.apply_synced(
                    php, cpp, action, f"wonder={wonder_id} step={step}"
                )
            self.fail(f"W{wonder_id:02d} did not reach its military capital")
        finally:
            php.close()

    def test_W09_W12_immediate_military_victories_stop_before_target_choices(self):
        self.assert_immediate_victory(9, 14)
        self.assert_immediate_victory(12, 1)


if __name__ == "__main__":
    unittest.main()
