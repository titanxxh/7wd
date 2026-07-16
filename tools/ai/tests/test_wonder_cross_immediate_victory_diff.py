import unittest
from pathlib import Path

from tools.ai.rule_diff import CppAdapter, PhpAdapter


ROOT = Path(__file__).resolve().parents[3]
SCIENCE_SYMBOLS = {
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


def building_id(action):
    return int(action.split("buildingId=", 1)[1].split(")", 1)[0])


class WonderCrossImmediateVictoryDiffTest(unittest.TestCase):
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

    def test_scientific_victory_stops_the_great_library_continuation(self):
        php = PhpAdapter(ROOT).start_recording(seed=1)
        cpp = CppAdapter().start(php.chance_tape)
        owner = None
        library_constructed = False
        try:
            for step in range(200):
                state = php.canonical_state()
                legal = sorted(php.legal_actions())
                if state["phase"] == "select_wonder":
                    target = "select_wonder(wonderId=6)"
                    action = target if target in legal else legal[0]
                elif state["phase"] == "player_turn":
                    if owner is None:
                        library = next(
                            (
                                material
                                for material in state["materials"]
                                if material["kind"] == "wonder"
                                and material["id"] == 6
                                and material["zone"] == "player_area"
                            ),
                            None,
                        )
                        if library is not None:
                            owner = library["owner"]
                    owned_symbols = {
                        SCIENCE_SYMBOLS[material["id"]]
                        for material in state["materials"]
                        if material["kind"] == "building"
                        and material["zone"] == "player_area"
                        and material["owner"] == owner
                        and material["id"] in SCIENCE_SYMBOLS
                    }
                    if state["actor"] == owner:
                        wonders = [
                            candidate
                            for candidate in legal
                            if candidate.startswith("construct_wonder(")
                            and "wonderId=6" in candidate
                        ]
                        if len(owned_symbols) == 5 and wonders:
                            action = wonders[0]
                            library_constructed = True
                        else:
                            science = []
                            for candidate in legal:
                                if candidate.startswith("construct_building("):
                                    candidate_id = building_id(candidate)
                                    symbol = SCIENCE_SYMBOLS.get(candidate_id)
                                    if symbol is not None and symbol not in owned_symbols:
                                        science.append((symbol, candidate_id, candidate))
                            action = (
                                max(science)[2]
                                if science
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
                elif state["phase"] == "choose_conspiracy":
                    action = next(
                        (
                            candidate
                            for candidate in legal
                            if "conspiracyId=5" not in candidate
                            and "conspiracyId=10" not in candidate
                        ),
                        legal[-1],
                    )
                elif state["phase"] == "choose_and_place_divinity":
                    action = next(
                        (
                            candidate
                            for candidate in legal
                            if "divinityId=1" not in candidate
                        ),
                        legal[-1],
                    )
                elif state["phase"] == "trigger_unprepared_conspiracy":
                    action = next(
                        candidate for candidate in legal if candidate.startswith("skip_")
                    )
                elif state["phase"] == "choose_progress_token_from_box":
                    self.assertTrue(library_constructed)
                    self.assertEqual(state["actor"], owner)
                    self.assertEqual(state["players"][owner]["science_symbols"], 5)
                    self.assertEqual(state["pending"], ["turn_end"])
                    action = "choose_progress_token_from_box(progressTokenId=4)"
                    self.assertIn(action, legal)
                    self.apply_synced(php, cpp, action, f"step={step}")
                    terminal = php.canonical_state()
                    self.assertEqual(terminal["terminal"]["reason"], "scientific")
                    self.assertEqual(terminal["terminal"]["winner"], owner)
                    self.assertEqual(terminal["phase"], "terminal")
                    self.assertEqual(terminal["pending"], [])
                    self.assertEqual(php.legal_actions(), set())
                    return
                else:
                    action = legal[0]
                self.apply_synced(php, cpp, action, f"step={step}")
            self.fail("the legal science prefix did not reach the Great Library victory")
        finally:
            php.close()


if __name__ == "__main__":
    unittest.main()
