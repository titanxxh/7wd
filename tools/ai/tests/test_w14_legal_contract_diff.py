import unittest
from pathlib import Path

from tools.ai.rule_diff import CppAdapter, PhpAdapter, profile_trace


ROOT = Path(__file__).resolve().parents[3]
EXTRA_TURN_WONDERS = (4, 7, 8, 10, 11, 13, 15)


def action_parameter(action, name):
    marker = f"{name}="
    if marker not in action:
        return None
    return int(action.split(marker, 1)[1].split(",", 1)[0].split(")", 1)[0])


def is_senator_action(action):
    building_id = action_parameter(action, "buildingId")
    return building_id is not None and 74 <= building_id <= 91


def controlled_chambers(state, actor):
    return [
        chamber + 1
        for chamber in range(6)
        if state["senate_influence"][actor][chamber]
        > state["senate_influence"][1 - actor][chamber]
    ]


class W14LegalContractDiffTest(unittest.TestCase):
    def assert_synced(self, php, cpp, message=""):
        self.assertEqual(php.chance_cursor, cpp.chance_cursor, message)
        self.assertEqual(php.canonical_state(), cpp.canonical_state(), message)
        self.assertEqual(php.legal_actions(), cpp.legal_actions(), message)
        for player in range(2):
            self.assertEqual(php.observe(player), cpp.observe(player), message)

    def apply_synced(self, php, cpp, action, message=""):
        self.assert_synced(php, cpp, f"{message} before {action}")
        self.assertIn(action, php.legal_actions(), message)
        events = php.apply_action(action)
        cpp.apply_action(action, events)
        self.assert_synced(php, cpp, f"{message} after {action}")
        while php.canonical_state()["phase"] == "choose_payment_plan":
            payment = sorted(php.legal_actions())[0]
            self.assert_synced(php, cpp, f"{message} before {payment}")
            events = php.apply_action(payment)
            cpp.apply_action(payment, events)
            self.assert_synced(php, cpp, f"{message} after {payment}")

    def start_pair(self, seed):
        php = PhpAdapter(ROOT).start_recording(seed=seed)
        self.addCleanup(php.close)
        cpp = CppAdapter().start(php.chance_tape)
        self.assert_synced(php, cpp, "initial")
        return php, cpp

    def replay_political_selection(self, php, cpp):
        trace = profile_trace(ROOT, "political", seed=1)
        for step, entry in enumerate(trace["history"]):
            if php.canonical_state()["phase"] == "player_turn":
                return trace
            action = php.canonical_action(entry["action"], entry["data"])
            self.apply_synced(php, cpp, action, f"selection step={step}")
        self.fail("political trace did not finish Wonder selection")

    def non_senator_discard(self, legal):
        discards = sorted(
            action for action in legal if action.startswith("discard_building(")
        )
        return next(
            (action for action in discards if not is_senator_action(action)),
            discards[0],
        )

    def test_w14_place_and_move_share_the_legal_optional_skip_action(self):
        php, cpp = self.start_pair(1)
        trace = profile_trace(ROOT, "political", seed=1)
        construction = None
        for step, entry in enumerate(trace["history"]):
            if entry["action"] == "actionConstructWonder" \
                    and entry["data"]["wonderId"] == 14:
                construction = php.canonical_action(entry["action"], entry["data"])
                break
            action = php.canonical_action(entry["action"], entry["data"])
            self.apply_synced(php, cpp, action, f"trace step={step}")
        self.assertIsNotNone(construction)

        self.apply_synced(php, cpp, construction, "construct W14")
        place_state = php.canonical_state()
        self.assertEqual(place_state["phase"], "place_influence")
        self.assertIn("skip_move_influence()", php.legal_actions())

        self.apply_synced(php, cpp, "skip_move_influence()", "skip Place")
        move_state = php.canonical_state()
        self.assertEqual(move_state["phase"], "move_influence")
        self.assertEqual(move_state["senate_influence"], place_state["senate_influence"])
        self.assertEqual(move_state["senate_reserve"], place_state["senate_reserve"])
        self.assertIn("skip_move_influence()", php.legal_actions())

        self.apply_synced(php, cpp, "skip_move_influence()", "skip Move")
        final_state = php.canonical_state()
        self.assertEqual(final_state["phase"], "player_turn")
        self.assertEqual(final_state["senate_influence"], place_state["senate_influence"])
        self.assertEqual(final_state["senate_reserve"], place_state["senate_reserve"])

    def victory_policy_action(self, state, legal):
        actions = sorted(legal)
        phase = state["phase"]
        actor = state["actor"]
        if phase == "player_turn":
            if actor == 0:
                senators = [
                    action
                    for action in actions
                    if action.startswith("construct_building(")
                    and is_senator_action(action)
                ]
                if senators:
                    return senators[0]
            return self.non_senator_discard(actions)
        if phase == "choose_conspirator_action":
            return next(action for action in actions if "place_influence" in action)
        if phase in ("place_influence", "place_influence_forced") \
                or phase.startswith("senate_actions_"):
            placements = [
                action for action in actions if action.startswith("place_influence(")
            ]
            available = [action_parameter(action, "chamber") for action in placements]
            uncontrolled = [
                chamber
                for chamber in available
                if chamber not in controlled_chambers(state, actor)
            ]
            chamber = (uncontrolled or available)[0]
            return f"place_influence(chamber={chamber})"
        if phase == "move_influence":
            return "skip_move_influence()"
        if phase == "select_start_player":
            return "select_start_player(playerId=0)"
        return actions[0]

    def test_w14_final_place_reveals_decree_and_wins_before_move(self):
        php, cpp = self.start_pair(1)
        self.replay_political_selection(php, cpp)

        construction = None
        for step in range(80):
            state = php.canonical_state()
            legal = php.legal_actions()
            candidates = sorted(
                action
                for action in legal
                if action.startswith("construct_wonder(")
                and action_parameter(action, "wonderId") == 14
                and not is_senator_action(action)
            )
            if state["phase"] == "player_turn" \
                    and state["actor"] == 0 \
                    and len(controlled_chambers(state, 0)) == 5 \
                    and candidates:
                construction = candidates[0]
                break
            action = self.victory_policy_action(state, legal)
            self.apply_synced(php, cpp, action, f"victory path step={step}")
        self.assertIsNotNone(construction)

        before_construction = php.canonical_state()
        self.assertEqual(controlled_chambers(before_construction, 0), [1, 2, 3, 4, 5])
        self.apply_synced(php, cpp, construction, "construct W14 for victory")

        before_place = php.canonical_state()
        self.assertEqual(before_place["phase"], "place_influence")
        self.assertEqual(controlled_chambers(before_place, 0), [1, 2, 3, 4, 5])
        target = 6
        hidden = [
            material
            for material in before_place["materials"]
            if material["kind"] == "decree"
            and material["zone"] == "board"
            and material["position"] // 10 == target
        ]
        self.assertEqual(len(hidden), 1)
        self.assertEqual(hidden[0]["known_to"], 0)
        self.assertNotIn("face_up", hidden[0]["flags"])
        for player in range(2):
            observed = [
                material
                for material in php.observe(player)["materials"]
                if material["zone"] == "board"
                and material["position"] == hidden[0]["position"]
            ]
            self.assertEqual(len(observed), 1)
            self.assertIsNone(observed[0]["identity"])

        self.apply_synced(
            php,
            cpp,
            f"place_influence(chamber={target})",
            "W14 political placement",
        )
        terminal = php.canonical_state()
        self.assertEqual(terminal["phase"], "terminal")
        self.assertEqual(controlled_chambers(terminal, 0), [1, 2, 3, 4, 5, 6])
        self.assertEqual(
            terminal["terminal"],
            {"reason": "political", "winner": 0, "returns": [1, -1]},
        )
        self.assertEqual(php.legal_actions(), set())
        revealed = next(
            material
            for material in terminal["materials"]
            if material["kind"] == "decree" and material["id"] == hidden[0]["id"]
        )
        self.assertEqual(revealed["known_to"], 3)
        self.assertIn("face_up", revealed["flags"])
        for player in range(2):
            identities = {
                material["identity"] for material in php.observe(player)["materials"]
            }
            self.assertIn(f"decree:{revealed['id']}", identities)

    def empty_reserve_policy_action(self, state, legal, target, built_wonders):
        actions = sorted(legal)
        phase = state["phase"]
        actor = state["actor"]
        if phase == "select_wonder":
            selections = [
                action for action in actions if action.startswith("select_wonder(")
            ]
            return next(
                (
                    action
                    for action in selections
                    if action_parameter(action, "wonderId") == 14
                ),
                next(
                    (
                        action
                        for action in selections
                        if action_parameter(action, "wonderId")
                        in EXTRA_TURN_WONDERS
                    ),
                    selections[0],
                ),
            )
        if phase == "player_turn":
            if actor == target:
                senators = [
                    action
                    for action in actions
                    if action.startswith("construct_building(")
                    and is_senator_action(action)
                ]
                if senators:
                    return senators[0]
                extra_turns = [
                    action
                    for action in actions
                    if action.startswith("construct_wonder(")
                    and action_parameter(action, "wonderId")
                    in EXTRA_TURN_WONDERS
                    and action_parameter(action, "wonderId") not in built_wonders
                    and not is_senator_action(action)
                ]
                if extra_turns:
                    built_wonders.add(action_parameter(extra_turns[0], "wonderId"))
                    return extra_turns[0]
            return self.non_senator_discard(actions)
        if phase == "choose_conspirator_action":
            if actor == target:
                return next(action for action in actions if "place_influence" in action)
            return actions[0]
        if phase in ("place_influence", "place_influence_forced") \
                or phase.startswith("senate_actions_"):
            placements = [
                action for action in actions if action.startswith("place_influence(")
            ]
            return next(
                (
                    action
                    for action in placements
                    if action == "place_influence(chamber=1)"
                ),
                (placements or actions)[0],
            )
        if phase == "move_influence":
            return "skip_move_influence()"
        if phase == "select_start_player":
            return f"select_start_player(playerId={target})"
        return actions[0]

    def test_w14_empty_reserve_skips_place_on_a_legal_seeded_path(self):
        php, cpp = self.start_pair(3)
        target = None
        built_wonders = set()
        construction = None
        for step in range(180):
            state = php.canonical_state()
            if target is None and state["phase"] == "player_turn":
                target = next(
                    material["owner"]
                    for material in state["materials"]
                    if material["kind"] == "wonder"
                    and material["id"] == 14
                    and material["owner"] is not None
                )
            legal = php.legal_actions()
            candidates = sorted(
                action
                for action in legal
                if action.startswith("construct_wonder(")
                and action_parameter(action, "wonderId") == 14
                and not is_senator_action(action)
            )
            if target is not None \
                    and state["phase"] == "player_turn" \
                    and state["actor"] == target \
                    and state["senate_reserve"][target] == 0 \
                    and candidates:
                construction = candidates[0]
                break
            action = self.empty_reserve_policy_action(
                state,
                legal,
                target,
                built_wonders,
            )
            self.apply_synced(php, cpp, action, f"empty reserve path step={step}")
        self.assertIsNotNone(construction)

        before = php.canonical_state()
        self.assertEqual(before["senate_reserve"][target], 0)
        influence = before["senate_influence"]
        self.apply_synced(php, cpp, construction, "construct W14 without reserve")
        after = php.canonical_state()
        self.assertEqual(after["phase"], "move_influence")
        self.assertEqual(after["senate_reserve"][target], 0)
        self.assertEqual(after["senate_influence"], influence)
        self.assertIn("skip_move_influence()", php.legal_actions())


if __name__ == "__main__":
    unittest.main()
