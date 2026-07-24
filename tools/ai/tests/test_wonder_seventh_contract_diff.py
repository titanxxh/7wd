import unittest
from pathlib import Path

from tools.ai.rule_diff import CppAdapter, PhpAdapter


ROOT = Path(__file__).resolve().parents[3]
SEED = 10002
SELECTION_PREFIX = (
    "select_wonder(wonderId=16)",
    "select_wonder(wonderId=1)",
    "select_wonder(wonderId=4)",
    "select_wonder(wonderId=15)",
    "select_wonder(wonderId=13)",
    "choose_conspiracy(conspiracyId=11)",
    "choose_conspire_remnant_position(top=0)",
    "select_wonder(wonderId=5)",
)
PRE_SEVENTH_WONDERS = frozenset((1, 3, 4, 9, 13, 15))


def action_argument(action, name, default=999):
    marker = f"{name}="
    if marker not in action:
        return default
    value = action.split(marker, 1)[1].split(",", 1)[0].split(")", 1)[0]
    return int(value)


def material(state, kind, material_id):
    return next(
        item
        for item in state["materials"]
        if item["kind"] == kind and item["id"] == material_id
    )


def constructed_wonders(state):
    return {
        item["id"]
        for item in state["materials"]
        if item["kind"] == "wonder" and "constructed" in item["flags"]
    }


def apply_recorded(php, history, action):
    legal = php.legal_actions()
    if action not in legal:
        raise AssertionError(
            f"illegal directed action in {php.canonical_state()['phase']}: {action}"
        )
    php.apply_action(action)
    history.append(action)


def choose_directed_action(state, legal):
    if legal[0].startswith("choose_payment_symbol("):
        return legal[0]
    if state["phase"] == "player_turn":
        constructions = [
            action for action in legal if action.startswith("construct_wonder(")
        ]
        if len(constructed_wonders(state)) < 6:
            targets = [
                action
                for action in constructions
                if action_argument(action, "wonderId") in PRE_SEVENTH_WONDERS
            ]
        else:
            targets = [
                action
                for action in constructions
                if action_argument(action, "wonderId") == 5
            ]
        if targets:
            return min(
                targets,
                key=lambda action: (
                    action_argument(action, "wonderId"),
                    action_argument(action, "buildingId"),
                ),
            )
        discards = [
            action for action in legal if action.startswith("discard_building(")
        ]
        if not discards:
            raise AssertionError("directed player turn has neither target nor discard")
        return min(
            discards,
            key=lambda action: (
                action_argument(action, "buildingId") > 8,
                action_argument(action, "buildingId"),
            ),
        )
    if state["phase"] == "choose_discarded_building":
        return min(
            legal,
            key=lambda action: (
                action_argument(action, "buildingId") > 8,
                action_argument(action, "buildingId"),
            ),
        )
    if state["phase"] == "trigger_unprepared_conspiracy":
        skip = "skip_trigger_unprepared_conspiracy()"
        if skip not in legal:
            raise AssertionError("Curia Julia did not expose its legal skip")
        return skip
    return legal[0]


def record_seventh_mausoleum():
    php = PhpAdapter(ROOT).start_recording(SEED)
    history = []
    boxed_wonder = None
    seventh_index = None
    choice_index = None
    try:
        for action in SELECTION_PREFIX:
            apply_recorded(php, history, action)

        for _ in range(220):
            before = php.canonical_state()
            legal = sorted(php.legal_actions())
            if before["terminal"]["reason"] != "ongoing":
                raise AssertionError(
                    f"game ended before W-SEVENTH: {before['terminal']}"
                )
            if not legal:
                raise AssertionError(
                    f"nonterminal directed state has no action: {before['phase']}"
                )
            if boxed_wonder is not None and any(
                action.startswith("construct_wonder(")
                and action_argument(action, "wonderId") == boxed_wonder
                for action in legal
            ):
                raise AssertionError("boxed eighth wonder became legal again")

            action = choose_directed_action(before, legal)
            apply_recorded(php, history, action)
            after = php.canonical_state()

            if (
                action.startswith("construct_wonder(")
                and action_argument(action, "wonderId") == 5
            ):
                if len(constructed_wonders(before)) != 6:
                    raise AssertionError("Mausoleum was not the global seventh wonder")
                if after["phase"] != "choose_discarded_building":
                    raise AssertionError(
                        "seventh wonder did not enter the Mausoleum choice state"
                    )
                moved = [
                    item["id"]
                    for item in before["materials"]
                    if item["kind"] == "wonder"
                    and item["zone"] == "player_area"
                    and material(after, "wonder", item["id"])["zone"] == "box"
                ]
                if moved != [16]:
                    raise AssertionError(f"expected only W16 to be boxed, got {moved}")
                boxed_wonder = moved[0]
                seventh_index = len(history) - 1

            if (
                boxed_wonder is not None
                and before["phase"] == "choose_discarded_building"
                and after["phase"] == "player_turn"
            ):
                choice_index = len(history) - 1
                final_legal = php.legal_actions()
                if any(
                    candidate.startswith("construct_wonder(")
                    and action_argument(candidate, "wonderId") == boxed_wonder
                    for candidate in final_legal
                ):
                    raise AssertionError("W16 is legal after resolving the nested choice")
                return {
                    "seed": SEED,
                    "chance_tape": list(php.chance_tape),
                    "history": history,
                    "boxed_wonder": boxed_wonder,
                    "seventh_index": seventh_index,
                    "choice_index": choice_index,
                }
        raise AssertionError("directed policy did not complete W-SEVENTH")
    finally:
        php.close()


def assert_boundary(php, cpp, context):
    php_state = php.canonical_state()
    cpp_state = cpp.canonical_state()
    if php.chance_cursor != cpp.chance_cursor:
        raise AssertionError(f"chance cursor differs {context}")
    if php_state != cpp_state:
        raise AssertionError(f"state differs {context}")
    php_legal = php.legal_actions()
    if php_legal != cpp.legal_actions():
        raise AssertionError(f"legal actions differ {context}")
    for player in range(2):
        if php.observe(player) != cpp.observe(player):
            raise AssertionError(f"player {player} observation differs {context}")
    return php_state, php_legal


def replay(trace):
    php = PhpAdapter(ROOT).start_replaying(trace["seed"], trace["chance_tape"])
    cpp = CppAdapter().start(trace["chance_tape"])
    transitions = []
    try:
        for step, action in enumerate(trace["history"]):
            before, legal = assert_boundary(php, cpp, f"before step {step}")
            if step > trace["seventh_index"] and any(
                candidate.startswith("construct_wonder(")
                and action_argument(candidate, "wonderId") == trace["boxed_wonder"]
                for candidate in legal
            ):
                raise AssertionError("replay exposed the boxed eighth wonder")
            if action not in legal:
                raise AssertionError(f"recorded action is illegal at step {step}: {action}")
            events = php.apply_action(action)
            cpp.apply_action(action, events)
            after, _ = assert_boundary(php, cpp, f"after step {step}")
            transitions.append((action, before, after))
        return transitions, assert_boundary(php, cpp, "at final boundary")
    finally:
        php.close()


class WonderSeventhContractDiffTest(unittest.TestCase):
    def test_W_SEVENTH_boxes_eighth_before_mausoleum_choice(self):
        trace = record_seventh_mausoleum()
        transitions, (final_state, final_legal) = replay(trace)
        action, before, after = transitions[trace["seventh_index"]]

        self.assertEqual(action_argument(action, "wonderId"), 5)
        self.assertEqual(len(constructed_wonders(before)), 6)
        self.assertEqual(len(constructed_wonders(after)), 7)
        self.assertEqual(
            {
                item["id"]
                for item in before["materials"]
                if item["kind"] == "wonder"
                and item["zone"] == "player_area"
                and "constructed" not in item["flags"]
            },
            {5, 16},
        )
        self.assertIn("constructed", material(after, "wonder", 5)["flags"])
        self.assertEqual(material(after, "wonder", 16)["zone"], "box")
        self.assertEqual(after["phase"], "choose_discarded_building")
        self.assertEqual(trace["choice_index"], trace["seventh_index"] + 1)
        self.assertTrue(
            transitions[trace["choice_index"]][0].startswith(
                "choose_discarded_building("
            )
        )
        self.assertEqual(final_state["phase"], "player_turn")
        self.assertEqual(material(final_state, "wonder", 16)["zone"], "box")
        self.assertFalse(
            any(
                candidate.startswith("construct_wonder(")
                and action_argument(candidate, "wonderId") == 16
                for candidate in final_legal
            )
        )


if __name__ == "__main__":
    unittest.main()
