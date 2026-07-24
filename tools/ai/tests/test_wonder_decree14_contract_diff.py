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
AGE_ONE_PREFIX = (
    "select_wonder(wonderId=16)",
    "select_wonder(wonderId=12)",
    "select_wonder(wonderId=15)",
    "select_wonder(wonderId=14)",
    "place_influence(chamber=4)",
    "select_wonder(wonderId=6)",
    "select_wonder(wonderId=13)",
    "choose_conspiracy(conspiracyId=5)",
    "choose_conspire_remnant_position(top=0)",
)


def action_argument(action, name):
    value = action.split(f"{name}=", 1)[1]
    return int(value.split(",", 1)[0].split(")", 1)[0])


def apply_recorded(php, history, action):
    if action not in php.legal_actions():
        raise AssertionError(f"illegal directed action: {action}")
    php.apply_action(action)
    history.append(action)


def trace_result(php, seed, history):
    return {
        "seed": seed,
        "chance_tape": list(php.chance_tape),
        "history": history,
    }


def record_age_one_relations():
    seed = 1
    php = PhpAdapter(ROOT).start_recording(seed)
    history = []
    built = set()
    try:
        for action in AGE_ONE_PREFIX:
            apply_recorded(php, history, action)
        for _ in range(30):
            state = php.canonical_state()
            legal = sorted(php.legal_actions())
            target = None
            if state["phase"] == "player_turn":
                if state["actor"] == 0 and 10 not in built:
                    target = 10
                elif state["actor"] == 1 and 14 not in built:
                    target = 14
                candidates = [
                    action
                    for action in legal
                    if target is not None
                    and action.startswith("construct_wonder(")
                    and action.endswith(f"wonderId={target})")
                ]
                action = candidates[0] if candidates else next(
                    (
                        candidate
                        for candidate in legal
                        if candidate.startswith("discard_building(")
                    ),
                    legal[0],
                )
            else:
                action = legal[0]
            apply_recorded(php, history, action)
            if action.startswith("construct_wonder("):
                built.add(action_argument(action, "wonderId"))
            if built == {10, 14}:
                return trace_result(php, seed, history)
        raise AssertionError("Age-I Decree 14 relation path did not finish")
    finally:
        php.close()


def record_terminal_reward():
    seed = 1
    wonder_id = 12
    php = PhpAdapter(ROOT).start_recording(seed)
    history = []
    owner = None
    try:
        for _ in range(300):
            state = php.canonical_state()
            legal = sorted(php.legal_actions())
            if state["phase"] == "select_wonder":
                target = f"select_wonder(wonderId={wonder_id})"
                action = target if target in legal else legal[0]
            elif state["phase"] == "place_influence" \
                    and "place_influence(chamber=4)" in legal:
                decree = next(
                    material
                    for material in state["materials"]
                    if material["kind"] == "decree" and material["id"] == 14
                )
                action = (
                    "place_influence(chamber=4)"
                    if decree["position"] // 10 == 4
                    and "face_up" not in decree["flags"]
                    else legal[0]
                )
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
                        and candidate.endswith(f"wonderId={wonder_id})")
                    ]
                    if progress == 8 and wonders:
                        apply_recorded(php, history, wonders[0])
                        if php.canonical_state()["terminal"]["reason"] != "military":
                            raise AssertionError("terminal wonder did not win militarily")
                        return trace_result(php, seed, history)
                    military = []
                    for candidate in legal:
                        if candidate.startswith("construct_building("):
                            building_id = action_argument(candidate, "buildingId")
                            shields = RED_SHIELDS.get(building_id)
                            if shields and progress + shields <= 8:
                                military.append((shields, building_id, candidate))
                    action = max(military)[2] if military else next(
                        candidate
                        for candidate in legal
                        if candidate.startswith("discard_building(")
                    )
                else:
                    action = next(
                        candidate
                        for candidate in legal
                        if candidate.startswith("discard_building(")
                    )
            else:
                action = legal[0]
            apply_recorded(php, history, action)
        raise AssertionError("terminal Decree 14 path did not finish")
    finally:
        php.close()


class WonderDecree14ContractDiffTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.age_one = record_age_one_relations()
        cls.ages_two_three = {
            "seed": 10013,
            **record_trace(ROOT, 10013, 1),
        }
        cls.free = {
            "seed": 10002,
            **record_trace(ROOT, 10002, 0),
        }
        cls.terminal = record_terminal_reward()

    def assert_synced(self, php, cpp, context):
        self.assertEqual(php.chance_cursor, cpp.chance_cursor, context)
        self.assertEqual(php.canonical_state(), cpp.canonical_state(), context)
        self.assertEqual(php.legal_actions(), cpp.legal_actions(), context)
        for player in range(2):
            self.assertEqual(php.observe(player), cpp.observe(player), context)

    def decree_controller(self, state):
        decree = next(
            material
            for material in state["materials"]
            if material["kind"] == "decree" and material["id"] == 14
        )
        if "face_up" not in decree["flags"]:
            return None
        chamber = decree["position"] // 10 - 1
        influence = [state["senate_influence"][player][chamber] for player in range(2)]
        if influence[0] == influence[1]:
            return None
        return 0 if influence[0] > influence[1] else 1

    def replay(self, trace):
        php = PhpAdapter(ROOT).start_replaying(trace["seed"], trace["chance_tape"])
        cpp = CppAdapter().start(trace["chance_tape"])
        transitions = []
        try:
            for step, action in enumerate(trace["history"]):
                context = f"step={step} action={action}"
                self.assert_synced(php, cpp, f"before {context}")
                before = php.canonical_state()
                self.assertIn(action, php.legal_actions(), context)
                events = php.apply_action(action)
                notification = next(
                    (
                        item
                        for item in php.response["notifications"]
                        if item["type"] == "constructWonder"
                    ),
                    None,
                )
                cpp.apply_action(action, events)
                self.assert_synced(php, cpp, f"after {context}")
                transitions.append(
                    (action, before, php.canonical_state(), notification)
                )
            self.assertEqual(php.chance_cursor, len(trace["chance_tape"]))
            return transitions
        finally:
            php.close()

    def rewarded_constructions(self, trace):
        result = []
        for action, before, after, notification in self.replay(trace):
            if notification is None:
                continue
            payment = notification["args"]["payment"]
            if payment["decreeCoinRewardDecreeId"] != 14:
                continue
            controller = self.decree_controller(before)
            self.assertIsNotNone(controller)
            self.assertEqual(payment["decreeCoinReward"], before["tracks"]["age"])
            self.assertEqual(payment["decreeCoinRewardPlayerId"] - 1, controller)
            result.append((action, before, after, payment, controller))
        return result

    def test_decree14_rewards_all_ages_and_either_controller(self):
        rewards = self.rewarded_constructions(self.age_one)
        rewards += self.rewarded_constructions(self.ages_two_three)
        self.assertEqual({entry[1]["tracks"]["age"] for entry in rewards}, {1, 2, 3})
        self.assertEqual({entry[4] for entry in rewards}, {0, 1})
        self.assertEqual(
            {entry[1]["actor"] == entry[4] for entry in rewards},
            {False, True},
        )

    def test_decree14_rewards_free_and_terminal_construction_first(self):
        free = next(
            entry
            for entry in self.rewarded_constructions(self.free)
            if entry[0] == "construct_wonder(buildingId=31,wonderId=13)"
        )
        _, before, after, payment, controller = free
        actor = before["actor"]
        self.assertEqual(before["phase"], "construct_wonder_with_discarded_building")
        self.assertEqual(payment["cost"], 0)
        self.assertNotEqual(actor, controller)
        self.assertEqual(after["players"][actor]["coins"], before["players"][actor]["coins"] + 6)
        self.assertEqual(
            after["players"][controller]["coins"],
            before["players"][controller]["coins"] + 2,
        )

        terminal = self.rewarded_constructions(self.terminal)[-1]
        _, before, after, payment, controller = terminal
        self.assertEqual(before["actor"], controller)
        self.assertEqual(payment["decreeCoinReward"], 2)
        self.assertEqual(after["phase"], "terminal")
        self.assertEqual(after["terminal"]["reason"], "military")
        self.assertEqual(after["terminal"]["winner"], controller)


if __name__ == "__main__":
    unittest.main()
